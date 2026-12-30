from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from safetensors.torch import load_file as safetensors_load
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from transformers import AutoModel, AutoTokenizer

from .model import WeaveConfig, WeaveModel, choo_siow_log_matching
from .packing import (
    GENERIC_HINT_CRITERIA,
    HINT_NO,
    HINT_OPPOSE,
    HINT_YES,
    detect_pool_token_id,
    format_shared_prefix,
    pack_relational_blocks,
)
from .relation import HINT_TO_LABEL, Index, Plan, Relation, extract_records, resolve_examples

ProgressFn = Callable[[int, int], None]
VALID_STRATEGIES = ("auto", "exact", "interlaced", "blocking")


def _default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _default_max_native_tokens(device: torch.device | str | None = None) -> int:
    dev = torch.device(device) if device is not None else _default_device()
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            total_gb = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
            if total_gb >= 44.0:
                return 32768
        except Exception:
            pass
    return 16000


_FLEX_SEQ_BUCKETS: tuple[int, ...] = (
    1024,
    2048,
    4096,
    8192,
    12288,
    16384,
    20480,
    24576,
    32768,
    40960,
    49152,
)


def _pad_batch_for_flex(batch: Any, pad_token_id: int) -> Any:
    """Bucket-pad packed sequence length T to prevent FlexAttention recompilation storms."""
    seq_len = int(batch.input_ids.shape[1])
    if seq_len <= 512:
        return batch
    target_t = seq_len
    for bkt in _FLEX_SEQ_BUCKETS:
        if seq_len <= bkt:
            target_t = bkt
            break
    else:
        target_t = ((seq_len + 4095) // 4096) * 4096
    pad = target_t - seq_len
    if pad <= 0:
        return batch
    bsz = batch.input_ids.shape[0]
    dev = batch.input_ids.device
    batch.input_ids = torch.cat(
        [batch.input_ids, torch.full((bsz, pad), int(pad_token_id), dtype=batch.input_ids.dtype, device=dev)],
        dim=1,
    )
    batch.position_ids = torch.cat(
        [batch.position_ids, torch.zeros((bsz, pad), dtype=batch.position_ids.dtype, device=dev)],
        dim=1,
    )
    batch.segment_ids = torch.cat(
        [batch.segment_ids, torch.full((bsz, pad), -1, dtype=batch.segment_ids.dtype, device=dev)],
        dim=1,
    )
    batch.cross_key_valid = torch.cat(
        [batch.cross_key_valid, torch.zeros((bsz, pad), dtype=batch.cross_key_valid.dtype, device=dev)],
        dim=1,
    )
    return batch


def _resolve_mode(mode: str, model: WeaveModel | None = None) -> tuple[int, bool, bool]:
    m = str(mode).lower().strip()
    if m == "fast":
        return 1, False, False
    if m == "auto":
        return 1, False, False
    if m == "deep":
        if model is not None and getattr(model, "loop_bridge", None) is None:
            raise ValueError("mode='deep' requires a checkpoint with matrix recycling enabled.")
        return 2, False, True
    raise ValueError(f"mode must be 'fast', 'auto', or 'deep', got {mode!r}.")


def _room_signed_triangle_frustration(pl_blk: np.ndarray, sl_blk: np.ndarray) -> float:
    m = pl_blk.shape[0]
    if m < 3 or m > 200:
        return 0.0
    p_sym = 0.5 * (pl_blk + pl_blk.T)
    s_sym = 0.5 * (sl_blk + sl_blk.T)
    p = 1.0 / (1.0 + np.exp(-np.clip(p_sym, -20.0, 20.0)))
    s = np.tanh(0.5 * np.clip(s_sym, -20.0, 20.0))
    np.fill_diagonal(p, 0.0)
    np.fill_diagonal(s, 0.0)
    w_tri = p[:, :, None] * p[None, :, :] * p[:, None, :]
    den = float(w_tri.sum())
    if den < 1e-4:
        return 0.0
    prod_s = s[:, :, None] * s[None, :, :] * s[:, None, :]
    return float((w_tri * np.maximum(0.0, -prod_s)).sum() / den)


def _room_edge_open_wedge_gap(el_blk: np.ndarray) -> float:
    m = el_blk.shape[0]
    if m < 3 or m > 200:
        return 0.0
    p = 1.0 / (1.0 + np.exp(-np.clip(el_blk, -20.0, 20.0)))
    np.fill_diagonal(p, 0.0)
    two_hop = np.minimum(p[:, :, None], p[None, :, :]).max(axis=1)
    np.fill_diagonal(two_hop, 0.0)
    gap = np.maximum(0.0, two_hop - p)
    return float(gap.mean())


def _validate_strategy(strategy: str) -> str:
    s = str(strategy).lower().strip()
    if s not in VALID_STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; expected one of {VALID_STRATEGIES}.")
    return s


def _validate_prob_param(name: str, val: float | None, *, lo: float = 0.0, hi: float = 1.0, strict_lo: bool = False) -> float | None:
    if val is None:
        return None
    fv = float(val)
    if not math.isfinite(fv) or fv > hi or (fv <= lo if strict_lo else fv < lo):
        raise ValueError(f"{name} must be finite in {'(' if strict_lo else '['}{lo}, {hi}], got {val!r}.")
    return fv


def _resolve_criterion(criterion: str | None, task_mode: str, hints: list[tuple[int, int, int]]) -> str:
    if criterion is not None and str(criterion).strip():
        return str(criterion)
    if not hints:
        raise ValueError(f"{task_mode}() requires either `criterion` or `examples`.")
    return GENERIC_HINT_CRITERIA.get(task_mode, GENERIC_HINT_CRITERIA["same"])[0]


def calibrated_precision_threshold(
    probs: Sequence[float] | np.ndarray,
    target_precision: float = 0.95,
    min_threshold: float = 0.50,
) -> tuple[float, float | None]:
    """Compute the lowest tie-safe cutoff `tau >= min_threshold` whose `mean(p | p >= tau) >= target_precision`.

    Evaluates strictly at complete tie boundaries so applying `p >= tau` never undershoots `target_precision`.
    Returns `(threshold, expected_precision)` where `expected_precision` is `None` if zero pairs qualify.
    """
    arr = np.asarray(probs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return max(min_threshold, target_precision), None
    desc = np.sort(arr)[::-1]
    csum = np.cumsum(desc)
    counts = np.arange(1, desc.size + 1, dtype=np.float64)
    exp_prec = csum / counts

    is_boundary = np.empty(desc.size, dtype=bool)
    is_boundary[:-1] = desc[:-1] != desc[1:]
    is_boundary[-1] = True

    eligible = np.where(is_boundary & (exp_prec >= target_precision) & (desc >= min_threshold))[0]
    if eligible.size == 0:
        return max(min_threshold, float(desc[0]) + 1e-6), None
    k = int(eligible[-1])
    return float(desc[k]), float(exp_prec[k])


def _extract_hint_anchors(hints: list[tuple[int, int, int]], cap: int = 8) -> list[int]:
    anchors: list[int] = []
    seen: set[int] = set()
    for hi, hj, _ in hints:
        for idx in (hi, hj):
            if idx not in seen and len(anchors) < cap:
                seen.add(idx)
                anchors.append(idx)
    return anchors


def _select_order_bridge_anchors(
    n: int,
    existing_anchors: Sequence[int] | None,
    block_size: int,
    item_lens: Sequence[int],
    tok_budget: int,
) -> list[int]:
    """Select deterministic shared bridge anchors across tiles so multi-room `order()` is never gauge-disconnected."""
    max_anch = min(8, max(1, int(block_size) // 4))
    max_tok = int(0.4 * tok_budget)
    chosen: list[int] = []
    seen: set[int] = set()
    used_tok = 0
    for a in existing_anchors or ():
        ia = int(a)
        if 0 <= ia < n and ia not in seen and len(chosen) < max_anch and used_tok + item_lens[ia] <= max_tok:
            seen.add(ia)
            chosen.append(ia)
            used_tok += item_lens[ia]
    if len(chosen) < max_anch and n > 0:
        cand_positions = np.linspace(0, n - 1, num=min(n, max_anch), dtype=int).tolist()
        for ia in cand_positions:
            if len(chosen) >= max_anch:
                break
            if 0 <= ia < n and ia not in seen and used_tok + item_lens[ia] <= max_tok:
                seen.add(ia)
                chosen.append(ia)
                used_tok += item_lens[ia]
    return chosen


def _probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert probabilities in `[0, 1]` to finite log-odds `log(p / (1 - p))`."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _aggregate_same_rooms(
    n: int,
    room_probs: Sequence[tuple[Sequence[int], np.ndarray]],
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], int]]:
    """Aggregate symmetric `same` tile probabilities strictly over observed rooms (`obs_count > 0`).

    Unobserved cross-room pairs are never initialized to `0.0` or averaged into observed pairs,
    preventing cross-room probability dilution and preserving transitive cluster merges.
    """
    prob_sum: dict[tuple[int, int], float] = defaultdict(float)
    obs_count: dict[tuple[int, int], int] = defaultdict(int)
    for room, p_blk in room_probs:
        arr = np.asarray(p_blk, dtype=np.float64)
        m = len(room)
        for li in range(m):
            gi = int(room[li])
            if gi < 0 or gi >= n:
                continue
            for lj in range(li + 1, m):
                gj = int(room[lj])
                if gj < 0 or gj >= n or gi == gj:
                    continue
                val = 0.5 * (float(arr[li, lj]) + float(arr[lj, li]))
                if not math.isfinite(val):
                    continue
                key = (gi, gj) if gi < gj else (gj, gi)
                prob_sum[key] += val
                obs_count[key] += 1
    pair_scores = {k: prob_sum[k] / c for k, c in obs_count.items() if c > 0}
    return pair_scores, dict(obs_count)


def _aggregate_edge_rooms(
    n: int,
    room_outputs: Sequence[tuple[Sequence[int], np.ndarray]],
    *,
    input_is_probs: bool = False,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], int]]:
    """Aggregate directed `edge` tiles in log-odds (logit) space strictly over observed rooms."""
    logit_sum: dict[tuple[int, int], float] = defaultdict(float)
    obs_count: dict[tuple[int, int], int] = defaultdict(int)
    for room, mat in room_outputs:
        el = _probs_to_logits(mat) if input_is_probs else np.asarray(mat, dtype=np.float64)
        m = len(room)
        for li in range(m):
            gi = int(room[li])
            if gi < 0 or gi >= n:
                continue
            for lj in range(m):
                if li == lj:
                    continue
                gj = int(room[lj])
                if gj < 0 or gj >= n or gi == gj:
                    continue
                val = float(el[li, lj])
                if not math.isfinite(val):
                    continue
                logit_sum[(gi, gj)] += val
                obs_count[(gi, gj)] += 1
    logit_means = {k: logit_sum[k] / c for k, c in obs_count.items() if c > 0}
    return logit_means, dict(obs_count)


def _aggregate_stance_rooms(
    n: int,
    room_outputs: Sequence[tuple[Sequence[int], np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate `stance` presence and sign matrices in log-odds (logit) space across observed rooms."""
    obs_count = np.zeros((n, n), dtype=np.int32)
    pl_sum = np.zeros((n, n), dtype=np.float64)
    sl_sum = np.zeros((n, n), dtype=np.float64)
    for room, pl_blk, sl_blk in room_outputs:
        pl_arr = np.asarray(pl_blk, dtype=np.float64)
        sl_arr = np.asarray(sl_blk, dtype=np.float64)
        m = len(room)
        for li in range(m):
            gi = int(room[li])
            if gi < 0 or gi >= n:
                continue
            for lj in range(m):
                if li == lj:
                    continue
                gj = int(room[lj])
                if gj < 0 or gj >= n or gi == gj:
                    continue
                pv = float(pl_arr[li, lj])
                sv = float(sl_arr[li, lj])
                if not (math.isfinite(pv) and math.isfinite(sv)):
                    continue
                pl_sum[gi, gj] += pv
                sl_sum[gi, gj] += sv
                obs_count[gi, gj] += 1
    obs = obs_count > 0
    pl_mat = np.zeros((n, n), dtype=np.float32)
    sl_mat = np.zeros((n, n), dtype=np.float32)
    pl_mat[obs] = (pl_sum[obs] / obs_count[obs]).astype(np.float32)
    sl_mat[obs] = (sl_sum[obs] / obs_count[obs]).astype(np.float32)
    return pl_mat, sl_mat, obs


def _align_tiled_order_potentials(
    n: int,
    room_potentials: Sequence[tuple[Sequence[int], Sequence[float] | np.ndarray]],
    room_weights: Sequence[Sequence[float] | np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Align per-tile `order` potentials across shared anchor/overlap items via weighted least squares.

    Solves `min_{theta, delta} sum_{r, u in V_r} w_{r,u} ((s^{(r)}_u - delta_r) - theta_u)^2`
    so arbitrary per-tile additive gauge shifts `delta_r` never distort global item scores or ranking.
    Returns `(aligned_scores, tile_offsets)` with `tile_offsets[0] == 0.0` and zero-mean `aligned_scores`.
    """
    r_count = len(room_potentials)
    if n <= 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((r_count,), dtype=np.float32)
    if n == 1 or r_count == 0:
        return np.zeros((n,), dtype=np.float32), np.zeros((r_count,), dtype=np.float32)

    tile_items: list[list[int]] = []
    tile_s: list[dict[int, float]] = []
    tile_w: list[dict[int, float]] = []
    total_w = np.zeros((n,), dtype=np.float64)
    weighted_s_sum = np.zeros((n,), dtype=np.float64)
    item_tiles: list[list[int]] = [[] for _ in range(n)]

    for r_idx, (room, s_raw) in enumerate(room_potentials):
        s_arr = np.asarray(s_raw, dtype=np.float64)
        w_arr = (
            np.asarray(room_weights[r_idx], dtype=np.float64)
            if room_weights is not None and r_idx < len(room_weights)
            else np.ones((len(room),), dtype=np.float64)
        )
        s_map: dict[int, float] = {}
        w_map: dict[int, float] = {}
        for pos, g_raw in enumerate(room):
            gi = int(g_raw)
            if gi < 0 or gi >= n:
                continue
            sv = float(s_arr[pos])
            wv = max(1e-6, float(w_arr[pos])) if math.isfinite(float(w_arr[pos])) else 1.0
            if not math.isfinite(sv):
                continue
            if gi in w_map:
                prev_w = w_map[gi]
                new_w = prev_w + wv
                s_map[gi] = (s_map[gi] * prev_w + sv * wv) / new_w
                w_map[gi] = new_w
            else:
                s_map[gi] = sv
                w_map[gi] = wv
        u_list = list(s_map.keys())
        tile_items.append(u_list)
        tile_s.append(s_map)
        tile_w.append(w_map)
        for u in u_list:
            wu = w_map[u]
            total_w[u] += wu
            weighted_s_sum[u] += wu * s_map[u]
            item_tiles[u].append(r_idx)

    m_lap = np.zeros((r_count, r_count), dtype=np.float64)
    b_rhs = np.zeros((r_count,), dtype=np.float64)
    for u in range(n):
        wu_tot = total_w[u]
        if wu_tot <= 0.0 or len(item_tiles[u]) <= 1:
            continue
        mean_su = weighted_s_sum[u] / wu_tot
        t_list = item_tiles[u]
        for r_a in t_list:
            w_a = tile_w[r_a][u]
            b_rhs[r_a] += w_a * (tile_s[r_a][u] - mean_su)
            m_lap[r_a, r_a] += w_a * (1.0 - w_a / wu_tot)
            for r_b in t_list:
                if r_a != r_b:
                    m_lap[r_a, r_b] -= (w_a * tile_w[r_b][u]) / wu_tot

    if r_count == 1:
        deltas = np.zeros((1,), dtype=np.float64)
    else:
        deltas = np.linalg.lstsq(m_lap, b_rhs, rcond=None)[0]
        deltas = deltas - deltas[0]

    theta = np.zeros((n,), dtype=np.float64)
    obs_items = total_w > 0.0
    for r_idx, u_list in enumerate(tile_items):
        dr = float(deltas[r_idx])
        for u in u_list:
            theta[u] += tile_w[r_idx][u] * (tile_s[r_idx][u] - dr)
    theta[obs_items] /= total_w[obs_items]
    if np.any(obs_items):
        theta[obs_items] -= theta[obs_items].mean()
    return theta.astype(np.float32), deltas.astype(np.float32)


def _build_token_aware_shards(
    indices: list[int],
    item_lens: list[int],
    max_items: int,
    tok_budget: int,
) -> list[list[int]]:
    shards: list[list[int]] = []
    cur: list[int] = []
    cur_t = 0
    for idx in indices:
        li = item_lens[idx]
        if cur and (len(cur) >= max_items or cur_t + li > tok_budget):
            shards.append(cur)
            cur = []
            cur_t = 0
        cur.append(idx)
        cur_t += li
    if cur:
        shards.append(cur)
    return shards


def _build_rooms(
    n: int,
    item_lens: list[int],
    header_len: int,
    *,
    strategy: str,
    block_size: int,
    max_native_tokens: int,
    anchors: list[int] | None = None,
    n_passes: int = 3,
    seed: int = 2026,
    neighbor_fn: Callable[[int], list[list[int]]] | None = None,
    ensure_anchor_bridge: bool = False,
) -> tuple[list[list[int]], str]:
    eff = _validate_strategy(strategy)
    if n <= 1:
        return [], "native"
    tok_budget = max(256, max_native_tokens - header_len)
    if n <= block_size and sum(item_lens) <= tok_budget:
        return [list(range(n))], "native"

    if eff == "auto":
        eff = "exact" if n <= 600 else ("blocking" if neighbor_fn is not None else "interlaced")

    raw_anchors = list(anchors or [])
    if ensure_anchor_bridge and eff in ("interlaced", "blocking"):
        raw_anchors = _select_order_bridge_anchors(n, raw_anchors, block_size, item_lens, tok_budget)

    anch = [a for a in raw_anchors if 0 <= a < n]
    anch_tok = sum(item_lens[a] for a in anch)
    if anch_tok > 0.4 * tok_budget or len(anch) > max(1, block_size // 4):
        anch = []
        anch_tok = 0

    avail_items = max(2, block_size - len(anch))
    avail_tok = max(256, tok_budget - anch_tok)

    if eff == "exact":
        half_items = max(1, avail_items // 2)
        half_tok = max(128, avail_tok // 2)
        non_anch = [i for i in range(n) if i not in set(anch)]
        shards = _build_token_aware_shards(non_anch, item_lens, half_items, half_tok)
        if len(shards) <= 1:
            return [list(dict.fromkeys(anch + non_anch))], "exact"
        rooms: list[list[int]] = []
        for a in range(len(shards)):
            for b in range(a + 1, len(shards)):
                rooms.append(list(dict.fromkeys(anch + shards[a] + shards[b])))
        return rooms, "exact"

    if eff == "interlaced":
        rng = np.random.default_rng(seed)
        non_anch = [i for i in range(n) if i not in set(anch)]
        rooms = []
        for _ in range(max(1, int(n_passes))):
            perm = rng.permutation(non_anch).tolist()
            shards = _build_token_aware_shards(perm, item_lens, avail_items, avail_tok)
            for sh in shards:
                room = list(dict.fromkeys(anch + sh))
                if len(room) == 1 and n > 1:
                    room.append(0 if room[0] != 0 else 1)
                rooms.append(room)
        return rooms, "interlaced"

    if eff == "blocking":
        if neighbor_fn is None:
            non_anch = [i for i in range(n) if i not in set(anch)]
            shards = _build_token_aware_shards(non_anch, item_lens, avail_items, avail_tok)
            rooms = []
            for sh in shards:
                rm = list(dict.fromkeys(anch + sh))
                if len(rm) == 1 and n > 1:
                    rm.append(0 if rm[0] != 0 else 1)
                rooms.append(rm)
            return rooms, "blocking"
        rooms = neighbor_fn(tok_budget)
        if anch:
            pinned: list[list[int]] = []
            for rm in rooms:
                comb = list(dict.fromkeys(anch + rm))
                trimmed: list[int] = []
                cur_t = 0
                for idx in comb:
                    if len(trimmed) >= block_size or (trimmed and cur_t + item_lens[idx] > tok_budget):
                        break
                    trimmed.append(idx)
                    cur_t += item_lens[idx]
                if len(trimmed) >= 2:
                    pinned.append(trimmed)
            rooms = pinned
        return rooms, "blocking"

    raise ValueError(f"Unknown strategy {strategy!r}.")


def _build_link_rooms(
    nl: int,
    nr: int,
    l_lens: list[int],
    r_lens: list[int],
    header_len: int,
    *,
    strategy: str,
    block_size: int,
    max_native_tokens: int,
    n_passes: int = 3,
    seed: int = 2026,
    neighbor_fn: Callable[[int, int], list[tuple[list[int], list[int]]]] | None = None,
) -> tuple[list[tuple[list[int], list[int]]], str]:
    eff = _validate_strategy(strategy)
    if nl == 0 or nr == 0:
        return [], "native"
    tok_budget = max(256, max_native_tokens - header_len)
    if (nl + nr) <= block_size and (sum(l_lens) + sum(r_lens)) <= tok_budget:
        return [(list(range(nl)), list(range(nr)))], "native"

    if eff == "auto":
        eff = "exact" if (nl + nr) <= 400 else "blocking"

    half_n = max(1, block_size // 2)
    half_t = max(128, tok_budget // 2)

    if eff == "exact":
        l_shards = _build_token_aware_shards(list(range(nl)), l_lens, half_n, half_t)
        r_shards = _build_token_aware_shards(list(range(nr)), r_lens, half_n, half_t)
        return [(ls, rs) for ls in l_shards for rs in r_shards], "exact"

    if eff == "interlaced":
        rng = np.random.default_rng(seed)
        room_pairs: list[tuple[list[int], list[int]]] = []
        for _ in range(max(1, int(n_passes))):
            lp = _build_token_aware_shards(rng.permutation(nl).tolist(), l_lens, half_n, half_t)
            rp = _build_token_aware_shards(rng.permutation(nr).tolist(), r_lens, half_n, half_t)
            for idx in range(max(len(lp), len(rp))):
                room_pairs.append((lp[idx % len(lp)], rp[idx % len(rp)]))
        return room_pairs, "interlaced"

    if eff == "blocking":
        l_cap = max(1, block_size // 4)
        l_tok = max(128, tok_budget // 4)
        if neighbor_fn is None:
            l_shards = _build_token_aware_shards(list(range(nl)), l_lens, l_cap, l_tok)
            r_cap = min(nr, max(1, block_size - l_cap))
            return [(ls, list(range(r_cap))) for ls in l_shards], "blocking"
        return neighbor_fn(tok_budget, l_cap), "blocking"

    raise ValueError(f"Unknown strategy {strategy!r}.")


def _cluster_from_pairs(
    n: int,
    accepted_pairs: list[tuple[int, int, float]],
    forced: set[tuple[int, int]],
    forbidden: set[tuple[int, int]],
    scores: dict[tuple[int, int], float] | None = None,
    threshold: float | None = None,
) -> tuple[list[tuple[int, int, float]], list[list[int]]]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in forced:
        parent[find(i)] = find(j)
    if any(find(i) == find(j) for i, j in forbidden):
        raise ValueError("Contradictory confirmed same/not-same examples.")

    members: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        members[find(idx)].append(idx)

    for i, j, prob in accepted_pairs:
        a, b = find(i), find(j)
        if a != b:
            if any({find(x), find(y)} == {a, b} for x, y in forbidden):
                continue
            if scores is not None and threshold is not None and (len(members[a]) > 1 or len(members[b]) > 1):
                cross_vals = []
                for u in members[a]:
                    for v in members[b]:
                        key = (u, v) if u < v else (v, u)
                        if key in scores:
                            sv = float(scores[key])
                            if math.isfinite(sv):
                                cross_vals.append(sv)
                if cross_vals and (sum(cross_vals) / len(cross_vals)) < float(threshold):
                    continue
            parent[a] = b
            members[b].extend(members.pop(a))

    kept = [(i, j, prob) for i, j, prob in accepted_pairs if find(i) == find(j)]
    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)
    return kept, sorted([sorted(g) for g in groups.values()], key=lambda g: (-len(g), g[0]))


def _solve_link_assignment(
    p_mat: np.ndarray,
    p_unm_l: np.ndarray,
    cardinality: str,
    threshold: float,
    forced_pairs: list[tuple[int, int]],
    forbidden: set[tuple[int, int]],
) -> list[tuple[int, int, float]]:
    nl, nr = p_mat.shape
    if nl == 0 or nr == 0:
        return []
    forced_set = set(forced_pairs)
    if forced_set & forbidden:
        raise ValueError("Contradictory confirmed link/no-link examples on the same pair.")
    if cardinality == "1:1":
        seen_l, seen_r = set(), set()
        for hi, hj in forced_pairs:
            if hi in seen_l or hj in seen_r:
                raise ValueError("Contradictory 1:1 confirmed links: endpoint forced to multiple partners.")
            seen_l.add(hi)
            seen_r.add(hj)
    elif cardinality == "n:1":
        seen_l = set()
        for hi, hj in forced_pairs:
            if hi in seen_l:
                raise ValueError("Contradictory n:1 confirmed links: left endpoint forced to multiple partners.")
            seen_l.add(hi)

    allowed = (p_mat >= threshold) & np.isfinite(p_mat)
    for i, j in forbidden:
        allowed[i, j] = False
    for i, j in forced_pairs:
        allowed[i, j] = True

    if cardinality == "1:1":
        neg_inf = -1e9
        aug = np.full((nl, nr + nl), neg_inf, dtype=np.float64)
        for i in range(nl):
            aug[i, nr + i] = math.log(max(float(p_unm_l[i]), 1e-12))
            for j in range(nr):
                if allowed[i, j]:
                    aug[i, j] = math.log(max(float(p_mat[i, j]), 1e-12))
        for i, j in forced_pairs:
            aug[i, :] = neg_inf
            aug[:, j] = neg_inf
            aug[i, j] = 0.0
        rows, cols = linear_sum_assignment(-aug)
        pairs = [(int(i), int(j), float(p_mat[i, j])) for i, j in zip(rows, cols) if j < nr and allowed[i, j]]
    elif cardinality == "n:1":
        pairs = []
        forced_l = {hi: hj for hi, hj in forced_pairs}
        for i in range(nl):
            if i in forced_l:
                hj = forced_l[i]
                pairs.append((i, hj, float(p_mat[i, hj])))
                continue
            valid_j = np.where(allowed[i])[0]
            if valid_j.size == 0:
                continue
            best_j = int(valid_j[np.argmax(p_mat[i, valid_j])])
            if float(p_mat[i, best_j]) >= float(p_unm_l[i]):
                pairs.append((i, best_j, float(p_mat[i, best_j])))
    elif cardinality == "n:m":
        ii, jj = np.nonzero(allowed)
        pairs = [(int(i), int(j), float(p_mat[i, j])) for i, j in zip(ii, jj)]
    else:
        raise ValueError(f"Unknown cardinality {cardinality!r}; expected '1:1', 'n:1', or 'n:m'.")
    pairs.sort(key=lambda x: -x[2])
    return pairs


def decode_signed_graph_structured(
    probs: np.ndarray,
    issue_threshold: float = 0.50,
    gate: str = "soft_blend",
    tri_alpha: float = 0.30,
    soft_floor: float = 0.02,
    cluster_method: str = "average",
) -> np.ndarray:
    """Cluster-gated and triangle-smoothed structured decoder for `[N, N, 3]` stance matrices."""
    p_in = np.asarray(probs, dtype=np.float64)
    if p_in.ndim != 3 or p_in.shape[2] != 3 or p_in.shape[0] != p_in.shape[1]:
        raise ValueError(f"Expected [N, N, 3] signed probabilities, got {p_in.shape}")
    n = p_in.shape[0]
    if n <= 1:
        return p_in.astype(probs.dtype, copy=True)

    nan_mask = np.isnan(p_in).any(axis=-1)
    p_clean = np.where(nan_mask[:, :, None], np.array([0.0, 0.0, 1.0]), p_in)
    p_sym = 0.5 * (p_clean + p_clean.transpose(1, 0, 2))
    p_sym = np.clip(p_sym, 0.0, 1.0)
    p_sym = p_sym / np.clip(p_sym.sum(axis=-1, keepdims=True), 1e-12, None)

    p_issue_raw = np.clip(p_sym[:, :, 0] + p_sym[:, :, 1], 0.0, 1.0)
    np.fill_diagonal(p_issue_raw, 1.0)
    p_cond = p_sym[:, :, 0] / np.clip(p_sym[:, :, 0] + p_sym[:, :, 1], 1e-8, None)
    s_raw = 2.0 * p_cond - 1.0
    np.fill_diagonal(s_raw, 1.0)

    dist = np.clip(1.0 - p_issue_raw, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    z_link = linkage(squareform(dist, checks=False), method=cluster_method)
    clusters = fcluster(z_link, t=max(0.0, 1.0 - float(issue_threshold)), criterion="distance")
    same_clust = clusters[:, None] == clusters[None, :]

    s_denoised = s_raw.copy()
    alpha = float(tri_alpha)
    if alpha > 0.0:
        w_full = p_sym[:, :, 0] - p_sym[:, :, 1]
        for cid in np.unique(clusters):
            nodes = np.where(clusters == cid)[0]
            if nodes.size < 3:
                continue
            w = w_full[np.ix_(nodes, nodes)].copy()
            np.fill_diagonal(w, 0.0)
            denom = np.abs(w) @ np.abs(w)
            tri = np.where(denom > 1e-6, (w @ w) / np.maximum(denom, 1e-6), s_raw[np.ix_(nodes, nodes)])
            np.fill_diagonal(tri, 1.0)
            s_denoised[np.ix_(nodes, nodes)] = (1.0 - alpha) * s_raw[np.ix_(nodes, nodes)] + alpha * np.clip(tri, -1.0, 1.0)

    p_cond_final = np.clip(0.5 * (s_denoised + 1.0), 0.0, 1.0)
    if gate == "soft_blend":
        p_iss_out = np.where(same_clust, p_issue_raw, float(soft_floor) * p_issue_raw)
    elif gate == "binary":
        p_iss_out = np.where(same_clust, 1.0, 0.0)
    elif gate == "hard":
        p_iss_out = np.where(same_clust, p_issue_raw, 0.0)
    else:
        raise ValueError(f"Unknown structured gate mode {gate!r}; expected 'soft_blend', 'binary', or 'hard'")
    np.fill_diagonal(p_iss_out, 1.0)

    out = np.zeros_like(p_sym)
    out[:, :, 0] = p_iss_out * p_cond_final
    out[:, :, 1] = p_iss_out * (1.0 - p_cond_final)
    out[:, :, 2] = 1.0 - p_iss_out
    if nan_mask.any():
        out[nan_mask] = np.nan
    return out.astype(probs.dtype, copy=False)


def _compute_hodge(
    n: int,
    logits: np.ndarray,
    comp: np.ndarray,
    observed: np.ndarray | None = None,
) -> tuple[np.ndarray, float | None, list[dict[str, Any]]]:
    if n == 0:
        return np.zeros((0,), dtype=np.float32), None, []
    if n == 1:
        return np.zeros((1,), dtype=np.float32), None, []
    mask = np.ones((n, n), dtype=bool) if observed is None else observed.copy()
    np.fill_diagonal(mask, False)
    w_mat = np.where(mask, np.maximum(0.05, 0.5 * (comp + comp.T)).astype(np.float64), 0.0)
    l_clean = np.where(mask, logits.astype(np.float64), 0.0)
    lap = np.diag(w_mat.sum(axis=1)) - w_mat
    rhs = (w_mat * l_clean).sum(axis=1)
    scores = np.linalg.lstsq(lap + 1e-8 * np.ones((n, n), dtype=np.float64), rhs, rcond=None)[0]
    scores = (scores - scores.mean()).astype(np.float32)

    if n < 3:
        return scores, None, []

    grad = scores[:, None].astype(np.float64) - scores[None, :].astype(np.float64)
    w_sqrt = np.sqrt(w_mat)
    curl = w_sqrt * (l_clean - grad)
    denom = float(np.linalg.norm(w_sqrt * l_clean))
    curl_ratio = float(np.linalg.norm(curl) / denom) if denom > 1e-8 else 0.0

    triples: list[dict[str, Any]] = []
    if n <= 64:
        for i in range(n):
            for j in range(i + 1, n):
                if not mask[i, j]:
                    continue
                for k in range(j + 1, n):
                    if not (mask[j, k] and mask[k, i]):
                        continue
                    cyc = abs(float(l_clean[i, j] + l_clean[j, k] + l_clean[k, i]))
                    if cyc > 1.0:
                        triples.append({"i": i, "j": j, "k": k, "cycle_strength": cyc})
        triples.sort(key=lambda t: -t["cycle_strength"])
    return scores, curl_ratio, triples[:20]


def _chunked_topk_neighbors(emb_q: np.ndarray, emb_k: np.ndarray, top_k: int, chunk: int = 1024) -> np.ndarray:
    nq, nk = emb_q.shape[0], emb_k.shape[0]
    k = min(top_k, nk)
    out = np.empty((nq, k), dtype=np.int32)
    for s in range(0, nq, chunk):
        sim = emb_q[s : s + chunk] @ emb_k.T
        if k < nk:
            part = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
            rows = np.arange(sim.shape[0])[:, None]
            order = np.argsort(-sim[rows, part], axis=1)
            out[s : s + chunk] = part[rows, order]
        else:
            out[s : s + chunk] = np.argsort(-sim, axis=1)
    return out


def _validate_calibration(cal: dict[str, Any]) -> dict[str, dict[str, float]]:
    if not isinstance(cal, dict):
        raise ValueError("signed_calibration.json must be a JSON object.")
    buckets: dict[str, dict[str, float]] = {}
    for bucket, cfg in cal.items():
        if not isinstance(cfg, dict):
            continue
        for tk in ("pres_temp", "sign_temp"):
            if tk in cfg:
                v = float(cfg[tk])
                if not math.isfinite(v) or v <= 0.0:
                    raise ValueError(f"Invalid calibration {bucket}.{tk}={v!r} (must be finite and > 0).")
        for bk in ("pres_bias", "sign_bias"):
            if bk in cfg:
                v = float(cfg[bk])
                if not math.isfinite(v):
                    raise ValueError(f"Invalid calibration {bucket}.{bk}={v!r} (must be finite).")
        buckets[bucket] = cfg
    known_buckets = {"n2", "graph", "holistic"}
    if not (set(buckets.keys()) & known_buckets):
        raise ValueError(f"signed_calibration.json contains no recognized buckets ({sorted(known_buckets)}).")
    return buckets


class Weave:
    """High-level inference interface (`same`, `link`, `order`, `edge`, `stance`, `plan`, `index`)."""

    def __init__(
        self,
        model: WeaveModel,
        tokenizer: Any,
        device: torch.device | str | None = None,
        max_item_tokens: int = 2048,
        max_header_tokens: int = 512,
        immutable_header: bool | None = None,
    ) -> None:
        self.device = torch.device(device) if device is not None else _default_device()
        if immutable_header is not None:
            model.set_immutable_header(bool(immutable_header))
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.pool_token_id = detect_pool_token_id(tokenizer)
        self.max_item_tokens = int(max_item_tokens)
        self.max_header_tokens = int(max_header_tokens)
        self.signed_calibration: dict[str, dict[str, float]] | None = None
        self.verb_calibration: dict[str, dict[str, float]] | None = None

    @property
    def immutable_header(self) -> bool:
        return bool(self.model.cfg.immutable_header)

    def set_immutable_header(self, enabled: bool) -> None:
        self.model.set_immutable_header(bool(enabled))

    def _calibrate_binary_logit(self, logit: float, verb_key: str, *, calibrated: bool = True) -> float:
        if not calibrated or not self.verb_calibration:
            return logit
        cfg = self.verb_calibration.get(verb_key)
        if not cfg:
            return logit
        t = float(cfg.get("temp", 1.0))
        b = float(cfg.get("bias", 0.0))
        return logit / t + b

    @classmethod
    def from_pretrained(
        cls,
        ckpt_dir: str | Path,
        *,
        base_model_id: str | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        max_item_tokens: int = 2048,
        max_header_tokens: int = 512,
        immutable_header: bool | None = None,
        local_files_only: bool = False,
        attention_backend: str = "auto",
    ) -> "Weave":
        """Load a validated Weave checkpoint from a local folder or HuggingFace Hub repo ID.

        Keeps the Qwen3 backbone in `dtype` (BF16 on CUDA/MPS, FP32 on CPU) while preserving FP32
        precision on relational heads, cross-attention gates, and LoRA weights.
        """
        ckpt = Path(ckpt_dir)
        if not ckpt.exists():
            from huggingface_hub import snapshot_download

            ckpt = Path(snapshot_download(repo_id=str(ckpt_dir), local_files_only=local_files_only))

        meta_path = ckpt / "meta.json"
        head_path = ckpt / "weave_head.safetensors"
        adapter_dir = ckpt / "lora_adapter"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Incomplete Weave checkpoint {ckpt}: missing meta.json")
        if not head_path.is_file():
            raise FileNotFoundError(f"Incomplete Weave checkpoint {ckpt}: missing weave_head.safetensors")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        exported_backbone_dir = ckpt / "backbone"
        has_exported_backbone = exported_backbone_dir.is_dir() and (exported_backbone_dir / "config.json").is_file()
        lora_file = adapter_dir / "adapter_model.safetensors"
        is_exported_merged = has_exported_backbone and bool(meta.get("merged_lora", False)) and not lora_file.is_file()
        needs_lora = (not is_exported_merged) and int(meta.get("lora_r", 16)) > 0
        if needs_lora and not lora_file.is_file():
            raise FileNotFoundError(f"Incomplete Weave checkpoint {ckpt}: missing lora_adapter/adapter_model.safetensors")

        cal_path = ckpt / "signed_calibration.json"
        cal_data = _validate_calibration(json.loads(cal_path.read_text(encoding="utf-8"))) if cal_path.is_file() else None

        fallback_model_id = (
            base_model_id
            or meta.get("model_id")
            or meta.get("original_base_model_id")
            or "Qwen/Qwen3-Embedding-8B"
        )
        backbone_source: str | Path = (
            base_model_id
            if base_model_id is not None
            else (exported_backbone_dir if has_exported_backbone else fallback_model_id)
        )
        tok_has_local = has_exported_backbone and any(
            (exported_backbone_dir / fn).is_file()
            for fn in ("tokenizer_config.json", "tokenizer.json", "vocab.json")
        )
        tokenizer_source: str | Path = (
            base_model_id
            if base_model_id is not None
            else (exported_backbone_dir if tok_has_local else fallback_model_id)
        )
        dev = torch.device(device) if device is not None else _default_device()
        if dev.type == "cpu" and dtype == torch.bfloat16:
            dtype = torch.float32

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, local_files_only=local_files_only)
        base = AutoModel.from_pretrained(backbone_source, dtype=dtype, local_files_only=local_files_only)
        backbone: Any = base

        if lora_file.is_file():
            from peft import LoraConfig, get_peft_model

            adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
            layers_to_transform = adapter_cfg.get("layers_to_transform", None)
            layers_pattern = adapter_cfg.get("layers_pattern", "layers" if layers_to_transform is not None else None)
            rank_pattern = dict(adapter_cfg.get("rank_pattern") or {})
            alpha_pattern = dict(adapter_cfg.get("alpha_pattern") or {})
            lora_cfg = LoraConfig(
                r=adapter_cfg["r"],
                lora_alpha=adapter_cfg["lora_alpha"],
                lora_dropout=adapter_cfg.get("lora_dropout", 0.0),
                target_modules=adapter_cfg["target_modules"],
                bias=adapter_cfg.get("bias", "none"),
                layers_to_transform=layers_to_transform,
                layers_pattern=layers_pattern,
                rank_pattern=rank_pattern,
                alpha_pattern=alpha_pattern,
            )
            backbone = get_peft_model(base, lora_cfg)
            lora_state = safetensors_load(str(lora_file))
            mapped_lora = {
                k.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight"): v
                for k, v in lora_state.items()
            }
            own_bb = dict(backbone.named_parameters())
            expected_lora = {k for k in own_bb if "lora_" in k}
            missing_lora = sorted(expected_lora - set(mapped_lora.keys()))
            unexpected_lora = sorted(set(mapped_lora.keys()) - expected_lora)
            if missing_lora or unexpected_lora:
                raise RuntimeError(
                    f"LoRA mismatch in {adapter_dir}: missing={missing_lora[:3]}, unexpected={unexpected_lora[:3]}"
                )
            with torch.no_grad():
                for k, v in mapped_lora.items():
                    if own_bb[k].shape != v.shape:
                        raise RuntimeError(f"LoRA shape mismatch for {k}: checkpoint {tuple(v.shape)} != model {tuple(own_bb[k].shape)}")
                    own_bb[k].copy_(v.to(dtype=own_bb[k].dtype))

        cfg_kwargs = {k: v for k, v in meta.items() if k in WeaveConfig.__dataclass_fields__}
        cfg_kwargs.setdefault("hidden_size", int(base.config.hidden_size))
        cfg_kwargs.setdefault("dropout", 0.0)
        cfg = WeaveConfig(**cfg_kwargs)
        model = WeaveModel(backbone, cfg, patch_backbone=True)

        head_state = safetensors_load(str(head_path))
        own_params = dict(model.named_parameters())
        expected_head = {
            name
            for name in own_params
            if (
                not name.startswith("backbone.")
                or "weave_cross_gate" in name
                or "weave_null_key" in name
                or "weave_null_cnt" in name
                or "weave_null_bias" in name
                or "weave_ssmax_scale" in name
                or "weave_len_bias" in name
            )
        }
        optional_new_head_keys = {"link_nm_log_scale", "link_nm_bias"}
        missing_head = sorted((expected_head - optional_new_head_keys) - set(head_state.keys()))
        unexpected_head = sorted(set(head_state.keys()) - expected_head)
        if missing_head or unexpected_head:
            raise RuntimeError(
                f"Head checkpoint mismatch in {head_path}: missing={missing_head[:5]}, unexpected={unexpected_head[:5]}"
            )
        with torch.no_grad():
            for k, v in head_state.items():
                if own_params[k].shape != v.shape:
                    raise RuntimeError(f"Head shape mismatch for {k}: checkpoint {tuple(v.shape)} != model {tuple(own_params[k].shape)}")
                own_params[k].copy_(v.to(dtype=own_params[k].dtype))

        model.to(dev)
        for name, p in model.named_parameters():
            if (
                not name.startswith("backbone.")
                or "lora_" in name
                or "weave_cross_gate" in name
                or "weave_null_key" in name
                or "weave_null_cnt" in name
                or "weave_null_bias" in name
                or "weave_ssmax_scale" in name
                or "weave_len_bias" in name
            ):
                p.data = p.data.float()
        model.eval()

        backend = attention_backend
        if backend == "auto":
            if dev.type == "cuda":
                if not model.set_flex_attention(True, min_seq_len=512):
                    model.set_attention_backend("fast_dense", fp32_cross=False)
            elif dev.type == "mps":
                model.set_flex_attention(False)
                model.set_attention_backend("fast_dense", fp32_cross=False)
        elif backend == "flex":
            model.set_flex_attention(True, min_seq_len=512, strict=True)
        elif backend == "fast_dense":
            model.set_flex_attention(False)
            model.set_attention_backend("fast_dense", fp32_cross=False)
        elif backend == "reference":
            model.set_flex_attention(False)
            model.set_attention_backend("reference", fp32_cross=False)
        else:
            raise ValueError(f"Unknown attention_backend {backend!r}; expected 'auto', 'flex', 'fast_dense', or 'reference'.")

        eng = cls(
            model=model,
            tokenizer=tokenizer,
            device=dev,
            max_item_tokens=max_item_tokens,
            max_header_tokens=max_header_tokens,
            immutable_header=immutable_header,
        )
        eng.signed_calibration = cal_data
        vcal_path = ckpt / "verb_calibration.json"
        if vcal_path.exists():
            try:
                vc = json.loads(vcal_path.read_text(encoding="utf-8"))
                if isinstance(vc, dict):
                    eng.verb_calibration = vc
            except Exception as exc:
                raise RuntimeError(f"Failed to parse {vcal_path}: {exc}") from exc
        return eng

    def _item_token_lengths(self, items: list[str], mode: str, criterion: str) -> tuple[int, list[int], int]:
        prefix = format_shared_prefix(mode, criterion)
        h_len = min(self.max_header_tokens, max(1, len(self.tokenizer.encode(prefix, add_special_tokens=False))))
        lens: list[int] = []
        trunc = 0
        cap = max(2, self.max_item_tokens - 1)
        for txt in items:
            n_tok = len(self.tokenizer.encode(txt, add_special_tokens=False))
            if n_tok > cap:
                n_tok = cap
                trunc += 1
            lens.append(n_tok + 1)
        return h_len, lens, trunc

    @staticmethod
    def _build_plan_from_tokenizer(
        tokenizer: Any,
        verb: str,
        items: list[str],
        criterion: str,
        *,
        right_items: list[str] | None = None,
        mode: str = "fast",
        strategy: str = "auto",
        block_size: int = 200,
        max_item_tokens: int = 2048,
        max_header_tokens: int = 512,
        max_native_tokens: int | None = None,
        n_passes: int = 3,
    ) -> Plan:
        _resolve_mode(mode)
        _validate_strategy(strategy)
        eff_max_tokens = _default_max_native_tokens() if max_native_tokens is None else int(max_native_tokens)
        task_mode = "signed_edge" if verb == "stance" else verb
        prefix = format_shared_prefix(task_mode, criterion or "Compare items")
        h_len = min(max_header_tokens, max(1, len(tokenizer.encode(prefix, add_special_tokens=False))))
        cap = max(2, max_item_tokens - 1)

        def _lens(xs: list[str]) -> tuple[list[int], int]:
            ls, tr = [], 0
            for txt in xs:
                nt = len(tokenizer.encode(txt, add_special_tokens=False))
                if nt > cap:
                    nt = cap
                    tr += 1
                ls.append(nt + 1)
            return ls, tr

        l_lens, l_tr = _lens(items)
        if verb == "link":
            r_items = right_items or []
            r_lens, r_tr = _lens(r_items)
            room_pairs, eff = _build_link_rooms(
                len(items),
                len(r_items),
                l_lens,
                r_lens,
                h_len,
                strategy=strategy,
                block_size=block_size,
                max_native_tokens=eff_max_tokens,
                n_passes=n_passes,
                neighbor_fn=None,
            )
            seen_p: set[tuple[int, int]] = set()
            for ls, rs in room_pairs:
                for i in ls:
                    for j in rs:
                        seen_p.add((i, j))
            total_p = len(items) * len(r_items)
            cov = (len(seen_p) / total_p) if total_p > 0 else 1.0
            return Plan(
                verb=verb,
                n_items=len(items),
                n_right=len(r_items),
                strategy=eff,
                mode=mode,
                rooms=len(room_pairs),
                pair_coverage=cov,
                total_tokens=h_len + sum(l_lens) + sum(r_lens),
                max_item_tokens=max_item_tokens,
                truncated_items=l_tr + r_tr,
            )

        use_blocking_plan = (strategy == "blocking") or (strategy == "auto" and len(items) > 600 and verb != "order")
        rooms, eff = _build_rooms(
            len(items),
            l_lens,
            h_len,
            strategy="blocking" if use_blocking_plan else strategy,
            block_size=block_size,
            max_native_tokens=eff_max_tokens,
            n_passes=n_passes,
            neighbor_fn=None,
            ensure_anchor_bridge=(verb == "order"),
        )
        seen_pairs: set[tuple[int, int]] = set()
        for rm in rooms:
            for a_i in range(len(rm)):
                for b_i in range(a_i + 1, len(rm)):
                    x, y = rm[a_i], rm[b_i]
                    seen_pairs.add((x, y) if x < y else (y, x))
        total_p = len(items) * (len(items) - 1) // 2
        cov = (len(seen_pairs) / total_p) if total_p > 0 else 1.0
        return Plan(
            verb=verb,
            n_items=len(items),
            n_right=None,
            strategy=eff,
            mode=mode,
            rooms=len(rooms),
            pair_coverage=cov,
            total_tokens=h_len + sum(l_lens),
            max_item_tokens=max_item_tokens,
            truncated_items=l_tr,
        )

    def plan(
        self,
        verb: str,
        data: Any,
        criterion: str | None = None,
        *,
        right: Any = None,
        on: str | Sequence[str] | None = None,
        right_on: str | Sequence[str] | None = None,
        mode: str = "fast",
        strategy: str = "auto",
        block_size: int = 200,
        max_native_tokens: int | None = None,
    ) -> Plan:
        """Preview exact room count, pair coverage, and token truncations using the real room builder."""
        eff_max_tokens = _default_max_native_tokens(self.device) if max_native_tokens is None else int(max_native_tokens)
        texts, _, _, _ = extract_records(data, on=on)
        r_texts = extract_records(right, on=right_on or on)[0] if right is not None else None
        return self._build_plan_from_tokenizer(
            self.tokenizer,
            verb,
            texts,
            criterion or "",
            right_items=r_texts,
            mode=mode,
            strategy=strategy,
            block_size=block_size,
            max_item_tokens=self.max_item_tokens,
            max_header_tokens=self.max_header_tokens,
            max_native_tokens=eff_max_tokens,
        )

    @classmethod
    def plan_with_tokenizer(
        cls,
        model_id: str,
        verb: str,
        items: list[str],
        criterion: str | None = None,
        *,
        right_items: list[str] | None = None,
        mode: str = "fast",
        strategy: str = "auto",
        block_size: int = 200,
        max_item_tokens: int = 2048,
        max_native_tokens: int | None = None,
        local_files_only: bool = False,
    ) -> Plan:
        """Tokenizer-only dry-run planner (zero GPU / 16 GB weight loading)."""
        ckpt = Path(model_id)
        tok_source: str | Path = "Qwen/Qwen3-Embedding-8B"
        bb_dir = ckpt / "backbone"
        if bb_dir.is_dir() and any((bb_dir / fn).is_file() for fn in ("tokenizer_config.json", "tokenizer.json", "vocab.json")):
            tok_source = bb_dir
        elif ckpt.is_dir() and (ckpt / "meta.json").is_file():
            meta = json.loads((ckpt / "meta.json").read_text(encoding="utf-8"))
            tok_source = meta.get("model_id") or meta.get("original_base_model_id") or tok_source
        tok = AutoTokenizer.from_pretrained(tok_source, local_files_only=local_files_only)
        return cls._build_plan_from_tokenizer(
            tok,
            verb,
            items,
            criterion or "",
            right_items=right_items,
            mode=mode,
            strategy=strategy,
            block_size=block_size,
            max_item_tokens=max_item_tokens,
            max_native_tokens=max_native_tokens,
        )

    @torch.no_grad()
    def encode_for_blocking(
        self,
        texts: list[str],
        criterion: str | None = None,
        batch_size: int = 64,
    ) -> np.ndarray:
        """Extract L2-normalized Qwen3-Embedding vectors (adapter disabled internally by model)."""
        if not texts:
            return np.zeros((0, int(self.model.cfg.hidden_size)), dtype=np.float32)
        prefix = f"Instruct: {criterion}\nQuery: " if criterion else ""
        embs: list[np.ndarray] = []
        for s in range(0, len(texts), batch_size):
            chunk = [prefix + t for t in texts[s : s + batch_size]] if prefix else texts[s : s + batch_size]
            enc = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=min(512, self.max_item_tokens),
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(self.device)
            attn_mask = enc["attention_mask"].to(self.device)
            vec = self.model.encode_for_blocking(input_ids, attn_mask)
            embs.append(vec.float().cpu().numpy())
        return np.concatenate(embs, axis=0)

    def _blocking_rooms_1side(
        self,
        items: list[str],
        item_lens: list[int],
        block_size: int,
        tok_budget: int,
        criterion: str | None = None,
    ) -> list[list[int]]:
        n = len(items)
        emb = self.encode_for_blocking(items, criterion=criterion)
        nbrs = _chunked_topk_neighbors(emb, emb, top_k=min(n, block_size))
        covered: set[int] = set()
        rooms: list[list[int]] = []
        for seed in range(n):
            if seed in covered:
                continue
            cand = [seed] + [int(x) for x in nbrs[seed].tolist() if int(x) != seed]
            room: list[int] = []
            cur_t = 0
            for idx in cand:
                if len(room) >= block_size or (room and cur_t + item_lens[idx] > tok_budget):
                    break
                room.append(idx)
                cur_t += item_lens[idx]
            if len(room) == 1 and n > 1:
                room.append(cand[1])
            rooms.append(room)
            covered.add(seed)
            for nb in room[: max(1, len(room) // 2)]:
                covered.add(nb)
        return rooms

    def _blocking_rooms_link(
        self,
        l_items: list[str],
        r_items: list[str],
        l_lens: list[int],
        r_lens: list[int],
        block_size: int,
        tok_budget: int,
        l_cap: int,
        criterion: str | None = None,
    ) -> list[tuple[list[int], list[int]]]:
        nl, nr = len(l_items), len(r_items)
        l_emb = self.encode_for_blocking(l_items, criterion=criterion)
        r_emb = self.encode_for_blocking(r_items, criterion=criterion)
        r_cap = max(2, block_size - l_cap)
        l_tok = max(128, tok_budget // 4)
        r_tok = max(128, tok_budget - l_tok)
        top_r = _chunked_topk_neighbors(l_emb, r_emb, top_k=min(nr, r_cap))
        l_order = np.argsort(top_r[:, 0]).tolist()
        l_shards: list[list[int]] = []
        cur_l: list[int] = []
        cur_lt = 0
        cur_top1_r: set[int] = set()
        cur_top1_rt = 0
        for li in l_order:
            r0 = int(top_r[li, 0])
            add_rt = 0 if r0 in cur_top1_r else r_lens[r0]
            add_rc = 0 if r0 in cur_top1_r else 1
            if cur_l and (
                len(cur_l) >= l_cap
                or cur_lt + l_lens[li] > l_tok
                or len(cur_top1_r) + add_rc > r_cap
                or cur_top1_rt + add_rt > r_tok
            ):
                l_shards.append(cur_l)
                cur_l, cur_lt, cur_top1_r, cur_top1_rt = [], 0, set(), 0
                add_rt = r_lens[r0]
            cur_l.append(li)
            cur_lt += l_lens[li]
            if r0 not in cur_top1_r:
                cur_top1_r.add(r0)
                cur_top1_rt += add_rt
        if cur_l:
            l_shards.append(cur_l)
        room_pairs: list[tuple[list[int], list[int]]] = []
        for ls in l_shards:
            cand_r: list[int] = []
            seen_r: set[int] = set()
            cur_t = 0
            for col_k in range(top_r.shape[1]):
                for li in ls:
                    rj = int(top_r[li, col_k])
                    if rj in seen_r:
                        continue
                    if len(cand_r) >= r_cap or (cand_r and cur_t + r_lens[rj] > r_tok):
                        break
                    seen_r.add(rj)
                    cand_r.append(rj)
                    cur_t += r_lens[rj]
                if len(cand_r) >= r_cap:
                    break
            if cand_r:
                room_pairs.append((ls, cand_r))
        return room_pairs

    @torch.no_grad()
    def _run_packed(
        self,
        block: dict[str, Any],
        *,
        steps: int,
        enable_latent_loop: bool,
        enable_matrix_recycle: bool,
    ) -> tuple[dict[str, Any], int]:
        return self._run_packed_batch(
            [block],
            steps=steps,
            enable_latent_loop=enable_latent_loop,
            enable_matrix_recycle=enable_matrix_recycle,
        )

    @torch.no_grad()
    def _run_packed_batch(
        self,
        blocks: list[dict[str, Any]],
        *,
        steps: int,
        enable_latent_loop: bool,
        enable_matrix_recycle: bool,
    ) -> tuple[dict[str, Any], int]:
        packed = pack_relational_blocks(
            self.tokenizer,
            blocks,
            max_header_tokens=getattr(self, "max_header_tokens", 512),
            max_item_tokens=self.max_item_tokens,
            pool_token_id=self.pool_token_id,
        ).to(self.device)
        if getattr(self.model, "_use_flex_attention", False) and self.device.type == "cuda":
            pad_id = getattr(self.tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = self.pool_token_id if self.pool_token_id is not None else 0
            packed = _pad_batch_for_flex(packed, int(pad_id))
        out = self.model(
            packed,
            loop_steps=int(steps),
            enable_latent_loop=enable_latent_loop,
            enable_matrix_recycle=enable_matrix_recycle,
        )
        return out, int(packed.n_truncated_items)

    def _apply_signed_calibration(
        self,
        pres_logits: np.ndarray,
        sign_logits: np.ndarray,
        n: int,
        calibrated: bool,
    ) -> np.ndarray:
        pl = pres_logits.astype(np.float64)
        sl = sign_logits.astype(np.float64)
        if calibrated and self.signed_calibration:
            bucket = "n2" if n == 2 else "graph"
            cfg = self.signed_calibration.get(bucket) or self.signed_calibration.get("graph") or {}
            pl = pl / float(cfg.get("pres_temp", 1.0)) + float(cfg.get("pres_bias", 0.0))
            sl = sl / float(cfg.get("sign_temp", 1.0)) + float(cfg.get("sign_bias", 0.0))
        p_edge = 1.0 / (1.0 + np.exp(-np.clip(pl, -30.0, 30.0)))
        p_pos = 1.0 / (1.0 + np.exp(-np.clip(sl, -30.0, 30.0)))
        out = np.empty((n, n, 3), dtype=np.float32)
        out[:, :, 0] = p_edge * p_pos
        out[:, :, 1] = p_edge * (1.0 - p_pos)
        out[:, :, 2] = 1.0 - p_edge
        return out

    def _decode_same(
        self,
        *,
        items: list[str],
        ids: list[Any],
        rows: list[dict[str, Any]] | None,
        id_col: str | None,
        crit: str,
        pair_scores: dict[tuple[int, int], float],
        hints: list[tuple[int, int, int]],
        hard_clamp: bool,
        threshold: float,
        precision: float | None,
        rooms: int,
        truncated: int,
        latency_ms: float,
        mode: str,
        strategy: str,
        refine_fn: Callable[[list[tuple[int, int, int]]], Relation] | None,
    ) -> Relation:
        n = len(items)
        scores = dict(pair_scores)
        forced: set[tuple[int, int]] = set()
        forbidden: set[tuple[int, int]] = set()
        if hard_clamp:
            for hi, hj, hv in hints:
                key = (hi, hj) if hi < hj else (hj, hi)
                if hv == HINT_YES:
                    forced.add(key)
                    scores[key] = 1.0
                elif hv == HINT_NO:
                    forbidden.add(key)
                    scores[key] = 0.0

        total_possible = n * (n - 1) // 2
        coverage = (len(pair_scores) / total_possible) if total_possible > 0 else 1.0

        matrix: np.ndarray | None = None
        if n <= 1024:
            matrix = np.full((n, n), np.nan, dtype=np.float32)
            np.fill_diagonal(matrix, 1.0)
            for (i, j), p in scores.items():
                matrix[i, j] = p
                matrix[j, i] = p

        model_probs = [p for k, p in scores.items() if k not in forbidden and k not in forced]
        if precision is not None:
            thr, _ = calibrated_precision_threshold(model_probs, target_precision=precision, min_threshold=threshold)
        else:
            thr = float(threshold)

        candidates = sorted(
            [(i, j, p) for (i, j), p in scores.items() if (i, j) not in forbidden and (p >= thr or (i, j) in forced)],
            key=lambda x: -x[2],
        )
        kept, raw_clusters = _cluster_from_pairs(n, candidates, forced, forbidden, scores=scores, threshold=thr)
        exp_prec = float(np.mean([p for _, _, p in kept])) if kept else None
        clusters = [[ids[idx] for idx in grp] for grp in raw_clusters]

        pairs = [
            {"a": ids[i], "b": ids[j], "p": float(p), "a_text": items[i], "b_text": items[j]}
            for i, j, p in kept
        ]
        review_lo = max(0.15, thr - 0.35)
        review_raw = sorted(
            [(i, j, p) for (i, j), p in scores.items() if review_lo <= p < thr and (i, j) not in forced and (i, j) not in forbidden],
            key=lambda x: abs(x[2] - 0.5),
        )
        review = [
            {"a": ids[i], "b": ids[j], "p": float(p), "a_text": items[i], "b_text": items[j], "label": ""}
            for i, j, p in review_raw
        ]

        def _select(new_thr: float | None, new_prec: float | None) -> Relation:
            t_v = _validate_prob_param("threshold", new_thr if new_thr is not None else threshold)
            p_v = _validate_prob_param("precision", new_prec, strict_lo=True)
            eff_t = t_v if t_v is not None else 0.50

            def _sel_refine(new_hints: list[tuple[int, int, int]]) -> Relation:
                base_r = refine_fn(new_hints) if refine_fn is not None else None
                if base_r is None:
                    raise RuntimeError("No engine callback attached.")
                return base_r.select(threshold=eff_t, precision=p_v)

            return self._decode_same(
                items=items,
                ids=ids,
                rows=rows,
                id_col=id_col,
                crit=crit,
                pair_scores=pair_scores,
                hints=hints,
                hard_clamp=hard_clamp,
                threshold=eff_t,
                precision=p_v,
                rooms=rooms,
                truncated=truncated,
                latency_ms=latency_ms,
                mode=mode,
                strategy=strategy,
                refine_fn=_sel_refine if refine_fn is not None else None,
            )

        return Relation(
            verb="same",
            criterion=crit,
            items=items,
            ids=ids,
            pairs=pairs,
            review=review,
            matrix=matrix,
            threshold=thr,
            expected_precision=exp_prec,
            rooms=rooms,
            coverage=coverage,
            truncated=truncated,
            latency_ms=latency_ms,
            mode=mode,
            strategy=strategy,
            symmetric=True,
            clusters=clusters,
            _rows=rows,
            _id_col=id_col,
            _refine_fn=refine_fn,
            _select_fn=_select,
            _prior_hints=hints,
        )

    def _prepare_1side(
        self,
        task_mode: str,
        data: Any,
        criterion: str | None,
        *,
        on: str | Sequence[str] | None,
        id: str | None,
        examples: Any,
        mode: str,
        strategy: str,
        block_size: int,
        max_native_tokens: int | None,
        n_passes: int,
        auto_blocking: bool = True,
    ):
        eff_max_tokens = _default_max_native_tokens(self.device) if max_native_tokens is None else int(max_native_tokens)
        eff_in_strategy = _validate_strategy(strategy)
        steps, lat, rec = _resolve_mode(mode, self.model)
        items, ids, rows, id_col = extract_records(data, on=on, id=id)
        hints = resolve_examples(examples, ids, explicit_left_ids=(id_col is not None), same_side=True)
        crit = _resolve_criterion(criterion, task_mode, hints)
        h_len, item_lens, _ = self._item_token_lengths(items, task_mode, crit)
        anchors = _extract_hint_anchors(hints)
        allow_blocking = eff_in_strategy in ("auto", "blocking") if auto_blocking else (eff_in_strategy == "blocking")
        rooms, eff_strategy = _build_rooms(
            len(items),
            item_lens,
            h_len,
            strategy=eff_in_strategy,
            block_size=block_size,
            max_native_tokens=eff_max_tokens,
            anchors=anchors,
            n_passes=n_passes,
            neighbor_fn=(
                (lambda tb: self._blocking_rooms_1side(items, item_lens, block_size, tb, criterion=crit))
                if allow_blocking
                else None
            ),
            ensure_anchor_bridge=(task_mode == "order"),
        )
        return items, ids, rows, id_col, hints, crit, rooms, eff_strategy, steps, lat, rec

    def same(
        self,
        data: Any,
        criterion: str | None = None,
        *,
        on: str | Sequence[str] | None = None,
        id: str | None = None,
        examples: Any = None,
        mode: str = "fast",
        strategy: str = "auto",
        threshold: float = 0.50,
        precision: float | None = None,
        hard_clamp: bool = False,
        calibrated: bool = True,
        block_size: int = 200,
        max_native_tokens: int | None = None,
        n_passes: int = 3,
        progress: ProgressFn | None = None,
    ) -> Relation:
        """Group items that mean the same thing under `criterion` (or `examples`)."""
        t0 = time.perf_counter()
        thr_v = _validate_prob_param("threshold", threshold)
        prec_v = _validate_prob_param("precision", precision, strict_lo=True)
        items, ids, rows, id_col, hints, crit, rooms, eff_strategy, steps, lat, rec = self._prepare_1side(
            "same", data, criterion,
            on=on, id=id, examples=examples, mode=mode, strategy=strategy,
            block_size=block_size, max_native_tokens=max_native_tokens, n_passes=n_passes,
        )

        room_probs: list[tuple[list[int], np.ndarray]] = []
        n_trunc = 0
        for r_idx, room in enumerate(rooms):
            lmap = {g: l for l, g in enumerate(room)}
            l_hints = [(lmap[i], lmap[j], h) for i, j, h in hints if i in lmap and j in lmap and i != j]
            out, tr = self._run_packed(
                {"mode": "same", "criterion": crit, "items": [items[g] for g in room], "hints": l_hints},
                steps=steps,
                enable_latent_loop=lat,
                enable_matrix_recycle=rec,
            )
            n_trunc += tr
            m = len(room)
            if calibrated and self.verb_calibration and "same" in self.verb_calibration and "same_logits" in out:
                l_blk = out["same_logits"][0, :m, :m].float().cpu().numpy()
                vc = self.verb_calibration["same"]
                t_v, b_v = float(vc.get("temp", 1.0)), float(vc.get("bias", 0.0))
                p_blk = 1.0 / (1.0 + np.exp(-np.clip(l_blk / t_v + b_v, -25.0, 25.0)))
            elif "same_probs" in out:
                p_blk = out["same_probs"][0, :m, :m].float().cpu().numpy()
            else:
                l_blk = out["same_logits"][0, :m, :m].float().cpu().numpy()
                p_blk = 1.0 / (1.0 + np.exp(-np.clip(l_blk, -25.0, 25.0)))
            room_probs.append((room, p_blk))
            if progress:
                progress(r_idx + 1, len(rooms))

        pair_scores, _ = _aggregate_same_rooms(len(items), room_probs)
        snap = list(rows) if rows is not None else list(items)

        def _refine(new_hints: list[tuple[int, int, int]]) -> Relation:
            return self.same(
                snap,
                criterion=criterion,
                on=on,
                id=id,
                examples=[(ids[i], ids[j], HINT_TO_LABEL[h]) for i, j, h in new_hints],
                mode=mode,
                strategy=strategy,
                threshold=threshold,
                precision=precision,
                hard_clamp=True,
                block_size=block_size,
                max_native_tokens=max_native_tokens,
                n_passes=n_passes,
                progress=progress,
            )

        return self._decode_same(
            items=items,
            ids=ids,
            rows=rows,
            id_col=id_col,
            crit=crit,
            pair_scores=pair_scores,
            hints=hints,
            hard_clamp=hard_clamp,
            threshold=thr_v if thr_v is not None else 0.50,
            precision=prec_v,
            rooms=len(rooms),
            truncated=n_trunc,
            latency_ms=1000.0 * (time.perf_counter() - t0),
            mode=mode,
            strategy=eff_strategy,
            refine_fn=_refine,
        )

    def _decode_link(
        self,
        *,
        l_items: list[str],
        r_items: list[str],
        l_ids: list[Any],
        r_ids: list[Any],
        l_rows: list[dict[str, Any]] | None,
        r_rows: list[dict[str, Any]] | None,
        l_id_col: str | None,
        r_id_col: str | None,
        crit: str,
        cardinality: str,
        p_mat_raw: np.ndarray,
        p_unm_l_raw: np.ndarray,
        p_unm_r_raw: np.ndarray,
        obs: np.ndarray,
        cs_res: float,
        hints: list[tuple[int, int, int]],
        hard_clamp: bool,
        threshold: float,
        precision: float | None,
        rooms: int,
        truncated: int,
        latency_ms: float,
        mode: str,
        strategy: str,
        refine_fn: Callable[[list[tuple[int, int, int]]], Relation] | None,
    ) -> Relation:
        nl, nr = len(l_items), len(r_items)
        p_mat = p_mat_raw.copy()
        p_unm_l = p_unm_l_raw.copy()
        p_unm_r = p_unm_r_raw.copy()
        valid = obs.copy()

        forced_pairs = [(i, j) for i, j, h in hints if h == HINT_YES] if hard_clamp else []
        forbidden = {(i, j) for i, j, h in hints if h == HINT_NO} if hard_clamp else set()
        forced_set = set(forced_pairs)

        if hard_clamp:
            for hi, hj in forced_pairs:
                if cardinality == "1:1":
                    p_mat[hi, :] = 0.0
                    p_mat[:, hj] = 0.0
                    p_unm_l[hi] = 0.0
                    p_unm_r[hj] = 0.0
                elif cardinality == "n:1":
                    p_mat[hi, :] = 0.0
                    p_unm_l[hi] = 0.0
                p_mat[hi, hj] = 1.0
                valid[hi, hj] = True
            for hi, hj in forbidden:
                p_mat[hi, hj] = 0.0
                valid[hi, hj] = True
            if cardinality == "n:1":
                p_unm_r = np.clip(np.prod(1.0 - np.where(valid, p_mat, 0.0), axis=0), 0.0, 1.0).astype(np.float32)
            elif cardinality == "n:m":
                p_unm_l = np.clip(np.prod(1.0 - np.where(valid, p_mat, 0.0), axis=1), 0.0, 1.0).astype(np.float32)
                p_unm_r = np.clip(np.prod(1.0 - np.where(valid, p_mat, 0.0), axis=0), 0.0, 1.0).astype(np.float32)

        matrix = np.where(valid, p_mat, np.nan).astype(np.float32)
        model_obs_mask = obs.copy()
        for hi, hj in forced_set | forbidden:
            model_obs_mask[hi, hj] = False
        obs_probs = matrix[model_obs_mask]

        if precision is not None:
            thr, _ = calibrated_precision_threshold(obs_probs, target_precision=precision, min_threshold=threshold)
        else:
            thr = float(threshold)

        chosen = _solve_link_assignment(
            np.nan_to_num(matrix, nan=-1.0),
            p_unm_l,
            cardinality,
            thr,
            forced_pairs,
            forbidden,
        )
        exp_prec = float(np.mean([p for _, _, p in chosen])) if chosen else None
        matched_l = {i for i, _, _ in chosen}
        matched_r = {j for _, j, _ in chosen}

        pairs = [
            {"a": l_ids[i], "b": r_ids[j], "p": float(p), "a_text": l_items[i], "b_text": r_items[j]}
            for i, j, p in chosen
        ]
        review_lo = max(0.15, thr - 0.35)
        ii, jj = np.where(model_obs_mask & (matrix >= review_lo) & (matrix < thr))
        rev_cands = sorted(
            [(int(i), int(j), float(matrix[i, j])) for i, j in zip(ii, jj)],
            key=lambda x: abs(x[2] - 0.5),
        )
        review = [
            {"a": l_ids[i], "b": r_ids[j], "p": float(p), "a_text": l_items[i], "b_text": r_items[j], "label": ""}
            for i, j, p in rev_cands
        ]
        coverage = float(obs.sum()) / (nl * nr) if (nl * nr) > 0 else 1.0

        def _select(new_thr: float | None, new_prec: float | None) -> Relation:
            t_v = _validate_prob_param("threshold", new_thr if new_thr is not None else threshold)
            p_v = _validate_prob_param("precision", new_prec, strict_lo=True)
            eff_t = t_v if t_v is not None else 0.50

            def _sel_refine(new_hints: list[tuple[int, int, int]]) -> Relation:
                base_r = refine_fn(new_hints) if refine_fn is not None else None
                if base_r is None:
                    raise RuntimeError("No engine callback attached.")
                return base_r.select(threshold=eff_t, precision=p_v)

            return self._decode_link(
                l_items=l_items,
                r_items=r_items,
                l_ids=l_ids,
                r_ids=r_ids,
                l_rows=l_rows,
                r_rows=r_rows,
                l_id_col=l_id_col,
                r_id_col=r_id_col,
                crit=crit,
                cardinality=cardinality,
                p_mat_raw=p_mat_raw,
                p_unm_l_raw=p_unm_l_raw,
                p_unm_r_raw=p_unm_r_raw,
                obs=obs,
                cs_res=cs_res,
                hints=hints,
                hard_clamp=hard_clamp,
                threshold=eff_t,
                precision=p_v,
                rooms=rooms,
                truncated=truncated,
                latency_ms=latency_ms,
                mode=mode,
                strategy=strategy,
                refine_fn=_sel_refine if refine_fn is not None else None,
            )

        return Relation(
            verb="link",
            criterion=crit,
            items=l_items,
            ids=l_ids,
            pairs=pairs,
            review=review,
            matrix=matrix,
            threshold=thr,
            expected_precision=exp_prec,
            rooms=rooms,
            coverage=coverage,
            truncated=truncated,
            latency_ms=latency_ms,
            mode=mode,
            strategy=strategy,
            symmetric=False,
            left=l_items,
            right=r_items,
            left_ids=l_ids,
            right_ids=r_ids,
            cardinality=cardinality,
            unmatched_left=[l_ids[i] for i in range(nl) if i not in matched_l],
            unmatched_right=[r_ids[j] for j in range(nr) if j not in matched_r],
            p_unmatched_left=p_unm_l,
            p_unmatched_right=p_unm_r,
            choo_siow_residual=cs_res,
            _rows=l_rows,
            _right_rows=r_rows,
            _id_col=l_id_col,
            _right_id_col=r_id_col,
            _refine_fn=refine_fn,
            _select_fn=_select,
            _prior_hints=hints,
        )

    def link(
        self,
        left: Any,
        right: Any,
        criterion: str | None = None,
        *,
        on: str | Sequence[str] | None = None,
        left_on: str | Sequence[str] | None = None,
        right_on: str | Sequence[str] | None = None,
        id: str | None = None,
        left_id: str | None = None,
        right_id: str | None = None,
        cardinality: str = "1:1",
        examples: Any = None,
        mode: str = "fast",
        strategy: str = "auto",
        threshold: float = 0.50,
        precision: float | None = None,
        hard_clamp: bool = False,
        calibrated: bool = True,
        bidirectional: bool = False,
        block_size: int = 200,
        max_native_tokens: int | None = None,
        n_passes: int = 3,
        progress: ProgressFn | None = None,
    ) -> Relation:
        """Match rows between `left` and `right` (`1:1` Choo-Siow, `n:1`, or `n:m`), leaving non-matches unmatched.

        Use `cardinality="n:1"` when each left item maps to at most one primary right source (preserves
        per-row ranking monotonically with raw scores without penalizing shared hub/parent right nodes).
        """
        t0 = time.perf_counter()
        eff_max_tokens = _default_max_native_tokens(self.device) if max_native_tokens is None else int(max_native_tokens)
        eff_in_strategy = _validate_strategy(strategy)
        thr_v = _validate_prob_param("threshold", threshold)
        prec_v = _validate_prob_param("precision", precision, strict_lo=True)
        steps, lat, rec = _resolve_mode(mode, self.model)
        if cardinality not in ("1:1", "n:1", "n:m"):
            raise ValueError(f"Unknown cardinality {cardinality!r}; expected '1:1', 'n:1', or 'n:m'.")

        l_items, l_ids, l_rows, l_id_col = extract_records(left, on=left_on or on, id=left_id or id)
        r_items, r_ids, r_rows, r_id_col = extract_records(right, on=right_on or on, id=right_id or id)
        nl, nr = len(l_items), len(r_items)
        hints = resolve_examples(
            examples,
            l_ids,
            r_ids,
            explicit_left_ids=(l_id_col is not None),
            explicit_right_ids=(r_id_col is not None),
            same_side=False,
        )
        crit = _resolve_criterion(criterion, "link", hints)

        l_snap = list(l_rows) if l_rows is not None else list(l_items)
        r_snap = list(r_rows) if r_rows is not None else list(r_items)

        def _refine(new_hints: list[tuple[int, int, int]]) -> Relation:
            return self.link(
                l_snap,
                r_snap,
                criterion=criterion,
                on=on,
                left_on=left_on,
                right_on=right_on,
                id=id,
                left_id=left_id,
                right_id=right_id,
                cardinality=cardinality,
                examples=[(l_ids[i], r_ids[j], HINT_TO_LABEL[h]) for i, j, h in new_hints],
                mode=mode,
                strategy=strategy,
                threshold=threshold,
                precision=precision,
                hard_clamp=True,
                block_size=block_size,
                max_native_tokens=max_native_tokens,
                n_passes=n_passes,
                progress=progress,
            )

        if nl == 0 or nr == 0:
            return self._decode_link(
                l_items=l_items,
                r_items=r_items,
                l_ids=l_ids,
                r_ids=r_ids,
                l_rows=l_rows,
                r_rows=r_rows,
                l_id_col=l_id_col,
                r_id_col=r_id_col,
                crit=crit,
                cardinality=cardinality,
                p_mat_raw=np.zeros((nl, nr), dtype=np.float32),
                p_unm_l_raw=np.ones((nl,), dtype=np.float32),
                p_unm_r_raw=np.ones((nr,), dtype=np.float32),
                obs=np.zeros((nl, nr), dtype=bool),
                cs_res=0.0,
                hints=hints,
                hard_clamp=hard_clamp,
                threshold=thr_v if thr_v is not None else 0.50,
                precision=prec_v,
                rooms=0,
                truncated=0,
                latency_ms=1000.0 * (time.perf_counter() - t0),
                mode=mode,
                strategy="native",
                refine_fn=_refine,
            )

        h_len, l_lens, _ = self._item_token_lengths(l_items, "link", crit)
        _, r_lens, _ = self._item_token_lengths(r_items, "link", crit)
        room_pairs, eff_strategy = _build_link_rooms(
            nl,
            nr,
            l_lens,
            r_lens,
            h_len,
            strategy=eff_in_strategy,
            block_size=block_size,
            max_native_tokens=eff_max_tokens,
            n_passes=n_passes,
            neighbor_fn=(
                (lambda tb, lc: self._blocking_rooms_link(l_items, r_items, l_lens, r_lens, block_size, tb, lc, criterion=crit))
                if eff_in_strategy in ("auto", "blocking")
                else None
            ),
        )

        raw_s_sum: dict[tuple[int, int], float] = defaultdict(float)
        raw_s_cnt: dict[tuple[int, int], int] = defaultdict(int)
        nm_net_sum: dict[tuple[int, int], float] = defaultdict(float)
        nm_net_cnt: dict[tuple[int, int], int] = defaultdict(int)
        ul_sum: dict[int, float] = defaultdict(float)
        ul_cnt: dict[int, int] = defaultdict(int)
        ur_sum: dict[int, float] = defaultdict(float)
        ur_cnt: dict[int, int] = defaultdict(int)
        n_trunc = 0

        for r_idx, (ls, rs) in enumerate(room_pairs):
            lmap = {g: l for l, g in enumerate(ls)}
            rmap = {g: l for l, g in enumerate(rs)}
            l_hints = [(lmap[i], rmap[j], h) for i, j, h in hints if i in lmap and j in rmap]
            out, tr = self._run_packed(
                {
                    "mode": "link",
                    "cardinality": cardinality,
                    "criterion": crit,
                    "left": [l_items[g] for g in ls],
                    "right": [r_items[g] for g in rs],
                    "hints": l_hints,
                },
                steps=steps,
                enable_latent_loop=lat,
                enable_matrix_recycle=rec,
            )
            n_trunc += tr
            lo = out["link_outputs"][0]
            s_blk = lo["raw_scores"].detach().float().cpu().numpy()
            nm_blk = lo["net_logits"].detach().float().cpu().numpy() if cardinality == "n:m" else None
            ul_blk = out["link_unmatched_left"][0, : len(ls)].detach().float().cpu().numpy()
            ur_blk = out["link_unmatched_right"][0, len(ls) : len(ls) + len(rs)].detach().float().cpu().numpy()
            if bidirectional and len(ls) > 0 and len(rs) > 0:
                r_hints = [(j, i, h) for i, j, h in l_hints]
                out_rev, tr_rev = self._run_packed(
                    {
                        "mode": "link",
                        "cardinality": cardinality,
                        "criterion": crit,
                        "left": [r_items[g] for g in rs],
                        "right": [l_items[g] for g in ls],
                        "hints": r_hints,
                    },
                    steps=steps,
                    enable_latent_loop=lat,
                    enable_matrix_recycle=rec,
                )
                n_trunc += tr_rev
                lo_r = out_rev["link_outputs"][0]
                s_blk = 0.5 * (s_blk + lo_r["raw_scores"].detach().float().cpu().numpy().T)
                if nm_blk is not None:
                    nm_blk = 0.5 * (nm_blk + lo_r["net_logits"].detach().float().cpu().numpy().T)
                ul_r = out_rev["link_unmatched_right"][0, len(rs) : len(rs) + len(ls)].detach().float().cpu().numpy()
                ur_r = out_rev["link_unmatched_left"][0, : len(rs)].detach().float().cpu().numpy()
                ul_blk = 0.5 * (ul_blk + ul_r)
                ur_blk = 0.5 * (ur_blk + ur_r)
            for li, gi in enumerate(ls):
                ul_sum[gi] += float(ul_blk[li])
                ul_cnt[gi] += 1
                for lj, gj in enumerate(rs):
                    raw_s_sum[(gi, gj)] += float(s_blk[li, lj])
                    raw_s_cnt[(gi, gj)] += 1
                    if nm_blk is not None:
                        nm_net_sum[(gi, gj)] += float(nm_blk[li, lj])
                        nm_net_cnt[(gi, gj)] += 1
            for lj, gj in enumerate(rs):
                ur_sum[gj] += float(ur_blk[lj])
                ur_cnt[gj] += 1
            if progress:
                progress(r_idx + 1, len(room_pairs))

        obs = np.zeros((nl, nr), dtype=bool)
        s_t = torch.full((nl, nr), -1e4, dtype=torch.float32)
        for (gi, gj), total in raw_s_sum.items():
            s_t[gi, gj] = total / raw_s_cnt[(gi, gj)]
            obs[gi, gj] = True
        ul_t = torch.tensor([ul_sum[i] / ul_cnt[i] if i in ul_cnt else 0.0 for i in range(nl)], dtype=torch.float32)
        ur_t = torch.tensor([ur_sum[j] / ur_cnt[j] if j in ur_cnt else 0.0 for j in range(nr)], dtype=torch.float32)

        forced_pairs = [(i, j) for i, j, h in hints if h == HINT_YES] if hard_clamp else []
        forbidden_set = {(i, j) for i, j, h in hints if h == HINT_NO} if hard_clamp else set()
        if hard_clamp:
            if set(forced_pairs) & forbidden_set:
                raise ValueError("Contradictory confirmed link/no-link examples on the same pair.")
            if cardinality == "1:1":
                sl_c, sr_c = set(), set()
                for hi, hj in forced_pairs:
                    if hi in sl_c or hj in sr_c:
                        raise ValueError("Contradictory 1:1 confirmed links: endpoint forced to multiple partners.")
                    sl_c.add(hi)
                    sr_c.add(hj)
            for hi, hj in forbidden_set:
                s_t[hi, hj] = -1e4

        cs_res = 0.0
        if cardinality == "1:1":
            phi = s_t - ul_t[:, None] - ur_t[None, :]
            if not obs.all():
                phi = phi.masked_fill(~torch.from_numpy(obs), -1e4)
            if forced_pairs:
                forced_l_set = {hi for hi, _ in forced_pairs}
                forced_r_set = {hj for _, hj in forced_pairs}
                free_l = [i for i in range(nl) if i not in forced_l_set]
                free_r = [j for j in range(nr) if j not in forced_r_set]
                p_mat = np.zeros((nl, nr), dtype=np.float32)
                p_unm_l = np.ones((nl,), dtype=np.float32)
                p_unm_r = np.ones((nr,), dtype=np.float32)
                for hi, hj in forced_pairs:
                    p_mat[hi, hj] = 1.0
                    p_unm_l[hi] = 0.0
                    p_unm_r[hj] = 0.0
                if free_l and free_r:
                    sub_phi = phi[free_l][:, free_r]
                    lp_s, lul_s, lur_s, res_t = choo_siow_log_matching(sub_phi, n_iters=30)
                    p_sub = lp_s.exp().numpy()
                    ul_sub = lul_s.exp().numpy()
                    ur_sub = lur_s.exp().numpy()
                    for ai, gi in enumerate(free_l):
                        p_unm_l[gi] = ul_sub[ai]
                        for bj, gj in enumerate(free_r):
                            p_mat[gi, gj] = p_sub[ai, bj]
                    for bj, gj in enumerate(free_r):
                        p_unm_r[gj] = ur_sub[bj]
                    cs_res = float(res_t.item())
            else:
                log_p, log_ul, log_ur, res_t = choo_siow_log_matching(phi, n_iters=30)
                p_mat = log_p.exp().numpy()
                p_unm_l = log_ul.exp().numpy()
                p_unm_r = log_ur.exp().numpy()
                cs_res = float(res_t.item())
        elif cardinality == "n:1":
            s_eff = s_t.masked_fill(~torch.from_numpy(obs), -1e4)
            lp = torch.log_softmax(torch.cat([s_eff, ul_t[:, None]], dim=1), dim=1)
            p_mat = lp[:, :nr].exp().numpy()
            p_unm_l = lp[:, nr].exp().numpy()
            p_unm_r = np.clip(np.prod(1.0 - p_mat, axis=0), 0.0, 1.0).astype(np.float32)
        else:
            net = torch.full((nl, nr), -1e4, dtype=torch.float32)
            vc_nm = self.verb_calibration.get("link_nm") if (calibrated and self.verb_calibration) else None
            t_nm = float(vc_nm.get("temp", 1.0)) if vc_nm else 1.0
            b_nm = float(vc_nm.get("bias", 0.0)) if vc_nm else 0.0
            for (gi, gj), total in nm_net_sum.items():
                net[gi, gj] = (total / nm_net_cnt[(gi, gj)]) / t_nm + b_nm
            for hi, hj in forbidden_set:
                net[hi, hj] = -1e4
            p_mat = torch.sigmoid(net).numpy()
            p_unm_l = np.clip(np.prod(np.where(obs, 1.0 - p_mat, 1.0), axis=1), 0.0, 1.0).astype(np.float32)
            p_unm_r = np.clip(np.prod(np.where(obs, 1.0 - p_mat, 1.0), axis=0), 0.0, 1.0).astype(np.float32)

        return self._decode_link(
            l_items=l_items,
            r_items=r_items,
            l_ids=l_ids,
            r_ids=r_ids,
            l_rows=l_rows,
            r_rows=r_rows,
            l_id_col=l_id_col,
            r_id_col=r_id_col,
            crit=crit,
            cardinality=cardinality,
            p_mat_raw=p_mat,
            p_unm_l_raw=p_unm_l,
            p_unm_r_raw=p_unm_r,
            obs=obs,
            cs_res=cs_res,
            hints=hints,
            hard_clamp=hard_clamp,
            threshold=thr_v if thr_v is not None else 0.50,
            precision=prec_v,
            rooms=len(room_pairs),
            truncated=n_trunc,
            latency_ms=1000.0 * (time.perf_counter() - t0),
            mode=mode,
            strategy=eff_strategy,
            refine_fn=_refine,
        )

    def _decode_order(
        self,
        *,
        items: list[str],
        ids: list[Any],
        rows: list[dict[str, Any]] | None,
        id_col: str | None,
        crit: str,
        logit_means: dict[tuple[int, int], float],
        comp_means: dict[tuple[int, int], float],
        hints: list[tuple[int, int, int]],
        rooms: int,
        truncated: int,
        latency_ms: float,
        mode: str,
        strategy: str,
        refine_fn: Callable[[list[tuple[int, int, int]]], Relation] | None,
        aligned_scores: np.ndarray | None = None,
    ) -> Relation:
        n = len(items)
        obs = np.zeros((n, n), dtype=bool)
        logits_mat = np.zeros((n, n), dtype=np.float32)
        comp_mat = np.full((n, n), np.nan, dtype=np.float32)
        prob_mat = np.full((n, n), np.nan, dtype=np.float32)
        if n > 0:
            np.fill_diagonal(prob_mat, 0.5)
            np.fill_diagonal(comp_mat, 0.0)
        for (i, j), lv in logit_means.items():
            cv = comp_means[(i, j)]
            p = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lv)))))
            obs[i, j] = obs[j, i] = True
            logits_mat[i, j] = lv
            logits_mat[j, i] = -lv
            comp_mat[i, j] = comp_mat[j, i] = cv
            prob_mat[i, j] = p
            prob_mat[j, i] = 1.0 - p

        scores, curl_ratio, raw_triples = _compute_hodge(n, logits_mat, np.nan_to_num(comp_mat, nan=0.0), obs)
        if aligned_scores is not None and len(aligned_scores) == n:
            scores = aligned_scores.astype(np.float32, copy=False)
        order_idx = np.argsort(-scores).tolist()
        ranking = [
            {"rank": r + 1, "id": ids[idx], "score": float(scores[idx]), "text": items[idx]}
            for r, idx in enumerate(order_idx)
        ]
        pairs = [
            {"a": ids[i], "b": ids[j], "p": float(prob_mat[i, j]), "comparable": float(comp_mat[i, j]), "a_text": items[i], "b_text": items[j]}
            for (i, j) in sorted(logit_means.keys())
        ]
        triples = [
            {"a": ids[t["i"]], "b": ids[t["j"]], "c": ids[t["k"]], "cycle_strength": t["cycle_strength"]}
            for t in raw_triples
        ]
        total_p = n * (n - 1) // 2
        coverage = (len(logit_means) / total_p) if total_p > 0 else 1.0

        return Relation(
            verb="order",
            criterion=crit,
            items=items,
            ids=ids,
            pairs=pairs,
            matrix=prob_mat if n <= 1024 else None,
            rooms=rooms,
            coverage=coverage,
            truncated=truncated,
            latency_ms=latency_ms,
            mode=mode,
            strategy=strategy,
            symmetric=False,
            scores=scores,
            ranking=ranking,
            curl_ratio=curl_ratio,
            comparable_matrix=comp_mat if n <= 1024 else None,
            inconsistent_triples=triples,
            _rows=rows,
            _id_col=id_col,
            _refine_fn=refine_fn,
            _prior_hints=hints,
        )

    def order(
        self,
        data: Any,
        criterion: str | None = None,
        *,
        on: str | Sequence[str] | None = None,
        id: str | None = None,
        examples: Any = None,
        mode: str = "fast",
        strategy: str = "auto",
        block_size: int = 200,
        max_native_tokens: int | None = None,
        n_passes: int = 3,
        progress: ProgressFn | None = None,
    ) -> Relation:
        """Rank items from highest to lowest under `criterion` (or `examples`), with Hodge `curl_ratio` diagnostics."""
        t0 = time.perf_counter()
        items, ids, rows, id_col, hints, crit, rooms, eff_strategy, steps, lat, rec = self._prepare_1side(
            "order", data, criterion,
            on=on, id=id, examples=examples, mode=mode, strategy=strategy,
            block_size=block_size, max_native_tokens=max_native_tokens, n_passes=n_passes,
            auto_blocking=False,
        )

        vc_ord = self.verb_calibration.get("order") if (self.verb_calibration) else None
        t_ord = max(0.05, float(vc_ord.get("temp", 1.0))) if vc_ord else 1.0

        l_sum: dict[tuple[int, int], float] = defaultdict(float)
        c_sum: dict[tuple[int, int], float] = defaultdict(float)
        cnt: dict[tuple[int, int], int] = defaultdict(int)
        room_potentials: list[tuple[list[int], np.ndarray]] = []
        room_weights: list[np.ndarray] = []
        n_trunc = 0
        for r_idx, room in enumerate(rooms):
            lmap = {g: l for l, g in enumerate(room)}
            l_hints = [(lmap[i], lmap[j], h) for i, j, h in hints if i in lmap and j in lmap and i != j]
            out, tr = self._run_packed(
                {"mode": "order", "criterion": crit, "items": [items[g] for g in room], "hints": l_hints},
                steps=steps,
                enable_latent_loop=lat,
                enable_matrix_recycle=rec,
            )
            n_trunc += tr
            m = len(room)
            c_blk = (
                out["order_comparable_probs"][0, :m, :m].float().cpu().numpy()
                if "order_comparable_probs" in out
                else np.ones((m, m), dtype=np.float32)
            )
            has_explicit_logits = "order_logits" in out
            if has_explicit_logits:
                l_blk = out["order_logits"][0, :m, :m].float().cpu().numpy()
            elif "order_scores" in out:
                s_in = out["order_scores"][0, :m].float().cpu().numpy()
                l_blk = (s_in[:, None] - s_in[None, :]).astype(np.float32)
            else:
                l_blk = _probs_to_logits(out["order_probs"][0, :m, :m].float().cpu().numpy()).astype(np.float32)

            if str(mode).lower().strip() == "auto" and m >= 3 and getattr(self.model, "loop_bridge", None) is not None:
                l_skew = 0.5 * (l_blk - l_blk.T)
                c_sym = 0.5 * (c_blk + c_blk.T)
                obs_r = ~np.eye(m, dtype=bool)
                _, room_curl, _ = _compute_hodge(m, l_skew, c_sym, obs_r)
                if room_curl > 0.08:
                    out_d, _ = self._run_packed(
                        {"mode": "order", "criterion": crit, "items": [items[g] for g in room], "hints": l_hints},
                        steps=2,
                        enable_latent_loop=False,
                        enable_matrix_recycle=True,
                    )
                    l_blk = out_d["order_logits"][0, :m, :m].float().cpu().numpy()
                    c_blk = out_d["order_comparable_probs"][0, :m, :m].float().cpu().numpy()

            if len(rooms) > 1:
                l_skew_cal = 0.5 * (l_blk - l_blk.T) / t_ord
                c_sym_r = 0.5 * (c_blk + c_blk.T)
                if (not has_explicit_logits) and ("order_scores" in out):
                    s_room = out["order_scores"][0, :m].float().cpu().numpy().astype(np.float64) / t_ord
                else:
                    s_hodge, _, _ = _compute_hodge(m, l_skew_cal, c_sym_r, ~np.eye(m, dtype=bool))
                    s_room = s_hodge.astype(np.float64)
                if m > 1:
                    c_off = np.maximum(0.05, c_sym_r.astype(np.float64))
                    np.fill_diagonal(c_off, 0.0)
                    w_room = c_off.sum(axis=1) / float(m - 1)
                else:
                    w_room = np.ones((m,), dtype=np.float64)
                room_potentials.append((room, s_room))
                room_weights.append(w_room)

            for li in range(m):
                for lj in range(li + 1, m):
                    gi, gj = room[li], room[lj]
                    val = float(0.5 * (l_blk[li, lj] - l_blk[lj, li]))
                    cv = float(0.5 * (c_blk[li, lj] + c_blk[lj, li]))
                    if gi < gj:
                        l_sum[(gi, gj)] += val
                        c_sum[(gi, gj)] += cv
                        cnt[(gi, gj)] += 1
                    else:
                        l_sum[(gj, gi)] += -val
                        c_sum[(gj, gi)] += cv
                        cnt[(gj, gi)] += 1
            if progress:
                progress(r_idx + 1, len(rooms))

        logit_means = {k: (l_sum[k] / cnt[k]) / t_ord for k in cnt}
        comp_means = {k: c_sum[k] / cnt[k] for k in cnt}
        aligned_scores: np.ndarray | None = None
        if len(rooms) > 1 and len(items) > 1:
            aligned_scores, _ = _align_tiled_order_potentials(len(items), room_potentials, room_weights)
        snap = list(rows) if rows is not None else list(items)

        def _refine(new_hints: list[tuple[int, int, int]]) -> Relation:
            return self.order(
                snap,
                criterion=criterion,
                on=on,
                id=id,
                examples=[(ids[i], ids[j], HINT_TO_LABEL[h]) for i, j, h in new_hints],
                mode=mode,
                strategy=strategy,
                block_size=block_size,
                max_native_tokens=max_native_tokens,
                n_passes=n_passes,
                progress=progress,
            )

        return self._decode_order(
            items=items,
            ids=ids,
            rows=rows,
            id_col=id_col,
            crit=crit,
            logit_means=logit_means,
            comp_means=comp_means,
            hints=hints,
            rooms=len(rooms),
            truncated=n_trunc,
            latency_ms=1000.0 * (time.perf_counter() - t0),
            mode=mode,
            strategy=eff_strategy,
            refine_fn=_refine,
            aligned_scores=aligned_scores,
        )

    def _decode_edge(
        self,
        *,
        items: list[str],
        ids: list[Any],
        rows: list[dict[str, Any]] | None,
        id_col: str | None,
        crit: str,
        logit_means: dict[tuple[int, int], float],
        hints: list[tuple[int, int, int]],
        hard_clamp: bool,
        threshold: float,
        precision: float | None,
        rooms: int,
        truncated: int,
        latency_ms: float,
        mode: str,
        strategy: str,
        refine_fn: Callable[[list[tuple[int, int, int]]], Relation] | None,
    ) -> Relation:
        n = len(items)
        probs_map = {k: float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, v))))) for k, v in logit_means.items()}
        confirmed = {(i, j): h for i, j, h in hints} if hard_clamp else {}
        for (i, j), h in confirmed.items():
            if h == HINT_YES:
                probs_map[(i, j)] = 1.0
            elif h == HINT_NO:
                probs_map[(i, j)] = 0.0

        matrix = np.full((n, n), np.nan, dtype=np.float32) if n <= 1024 else None
        if matrix is not None:
            for (gi, gj), p in probs_map.items():
                matrix[gi, gj] = p

        model_probs = [p for k, p in probs_map.items() if k not in confirmed]
        if precision is not None:
            thr, _ = calibrated_precision_threshold(model_probs, target_precision=precision, min_threshold=threshold)
        else:
            thr = float(threshold)

        pairs: list[dict[str, Any]] = []
        review: list[dict[str, Any]] = []
        rev_lo = max(0.15, thr - 0.30)
        for (gi, gj), p in probs_map.items():
            if confirmed.get((gi, gj)) == HINT_NO:
                continue
            if p >= thr or confirmed.get((gi, gj)) == HINT_YES:
                pairs.append({"a": ids[gi], "b": ids[gj], "p": p, "a_text": items[gi], "b_text": items[gj]})
            elif (gi, gj) not in confirmed and rev_lo <= p < thr:
                review.append({"a": ids[gi], "b": ids[gj], "p": p, "a_text": items[gi], "b_text": items[gj], "label": ""})
        pairs.sort(key=lambda e: -e["p"])
        review.sort(key=lambda e: abs(e["p"] - 0.5))
        exp_prec = float(np.mean([e["p"] for e in pairs])) if pairs else None
        total_p = n * (n - 1)
        coverage = (len(logit_means) / total_p) if total_p > 0 else 1.0

        def _select(new_thr: float | None, new_prec: float | None) -> Relation:
            t_v = _validate_prob_param("threshold", new_thr if new_thr is not None else threshold)
            p_v = _validate_prob_param("precision", new_prec, strict_lo=True)
            eff_t = t_v if t_v is not None else 0.50

            def _sel_refine(new_hints: list[tuple[int, int, int]]) -> Relation:
                base_r = refine_fn(new_hints) if refine_fn is not None else None
                if base_r is None:
                    raise RuntimeError("No engine callback attached.")
                return base_r.select(threshold=eff_t, precision=p_v)

            return self._decode_edge(
                items=items,
                ids=ids,
                rows=rows,
                id_col=id_col,
                crit=crit,
                logit_means=logit_means,
                hints=hints,
                hard_clamp=hard_clamp,
                threshold=eff_t,
                precision=p_v,
                rooms=rooms,
                truncated=truncated,
                latency_ms=latency_ms,
                mode=mode,
                strategy=strategy,
                refine_fn=_sel_refine if refine_fn is not None else None,
            )

        return Relation(
            verb="edge",
            criterion=crit,
            items=items,
            ids=ids,
            pairs=pairs,
            review=review,
            matrix=matrix,
            threshold=thr,
            expected_precision=exp_prec,
            rooms=rooms,
            coverage=coverage,
            truncated=truncated,
            latency_ms=latency_ms,
            mode=mode,
            strategy=strategy,
            symmetric=False,
            _rows=rows,
            _id_col=id_col,
            _refine_fn=refine_fn,
            _select_fn=_select,
            _prior_hints=hints,
        )

    def edge(
        self,
        data: Any,
        criterion: str | None = None,
        *,
        on: str | Sequence[str] | None = None,
        id: str | None = None,
        examples: Any = None,
        mode: str = "fast",
        strategy: str = "auto",
        threshold: float = 0.50,
        precision: float | None = None,
        hard_clamp: bool = False,
        calibrated: bool = True,
        reverse_ensemble: bool = False,
        block_size: int = 200,
        max_native_tokens: int | None = None,
        n_passes: int = 3,
        progress: ProgressFn | None = None,
    ) -> Relation:
        """Predict an asymmetric directed graph (`A -> B`) under `criterion` (or `examples`)."""
        t0 = time.perf_counter()
        thr_v = _validate_prob_param("threshold", threshold)
        prec_v = _validate_prob_param("precision", precision, strict_lo=True)
        items, ids, rows, id_col, hints, crit, rooms, eff_strategy, steps, lat, rec = self._prepare_1side(
            "edge", data, criterion,
            on=on, id=id, examples=examples, mode=mode, strategy=strategy,
            block_size=block_size, max_native_tokens=max_native_tokens, n_passes=n_passes,
        )

        room_edge_logits: list[tuple[list[int], np.ndarray]] = []
        n_trunc = 0
        for r_idx, room in enumerate(rooms):
            lmap = {g: l for l, g in enumerate(room)}
            l_hints = [(lmap[i], lmap[j], h) for i, j, h in hints if i in lmap and j in lmap and i != j]
            out, tr = self._run_packed(
                {"mode": "edge", "criterion": crit, "items": [items[g] for g in room], "hints": l_hints},
                steps=steps,
                enable_latent_loop=lat,
                enable_matrix_recycle=rec,
            )
            n_trunc += tr
            m = len(room)
            if "edge_logits" in out:
                el = out["edge_logits"][0, :m, :m].float().cpu().numpy()
            else:
                el = _probs_to_logits(out["edge_probs"][0, :m, :m].float().cpu().numpy()).astype(np.float32)
            if str(mode).lower().strip() == "auto" and 3 <= m <= 200 and getattr(self.model, "loop_bridge", None) is not None:
                if _room_edge_open_wedge_gap(el) > 0.08:
                    out_d, _ = self._run_packed(
                        {"mode": "edge", "criterion": crit, "items": [items[g] for g in room], "hints": l_hints},
                        steps=2,
                        enable_latent_loop=False,
                        enable_matrix_recycle=True,
                    )
                    el = (
                        out_d["edge_logits"][0, :m, :m].float().cpu().numpy()
                        if "edge_logits" in out_d
                        else _probs_to_logits(out_d["edge_probs"][0, :m, :m].float().cpu().numpy()).astype(np.float32)
                    )
            if reverse_ensemble and m >= 2:
                rev_hints = [(m - 1 - i, m - 1 - j, h) for i, j, h in l_hints]
                out_r, tr_r = self._run_packed(
                    {"mode": "edge", "criterion": crit, "items": [items[g] for g in reversed(room)], "hints": rev_hints},
                    steps=steps,
                    enable_latent_loop=lat,
                    enable_matrix_recycle=rec,
                )
                n_trunc += tr_r
                el_r = (
                    out_r["edge_logits"][0, :m, :m].float().cpu().numpy()
                    if "edge_logits" in out_r
                    else _probs_to_logits(out_r["edge_probs"][0, :m, :m].float().cpu().numpy()).astype(np.float32)
                )
                el = 0.5 * (el + el_r[::-1, ::-1])
            room_edge_logits.append((room, el))
            if progress:
                progress(r_idx + 1, len(rooms))

        raw_logit_means, _ = _aggregate_edge_rooms(len(items), room_edge_logits, input_is_probs=False)
        logit_means = {
            k: self._calibrate_binary_logit(v, "edge", calibrated=calibrated)
            for k, v in raw_logit_means.items()
        }
        snap = list(rows) if rows is not None else list(items)

        def _refine(new_hints: list[tuple[int, int, int]]) -> Relation:
            return self.edge(
                snap,
                criterion=criterion,
                on=on,
                id=id,
                examples=[(ids[i], ids[j], HINT_TO_LABEL[h]) for i, j, h in new_hints],
                mode=mode,
                strategy=strategy,
                threshold=threshold,
                precision=precision,
                hard_clamp=True,
                block_size=block_size,
                max_native_tokens=max_native_tokens,
                n_passes=n_passes,
                progress=progress,
            )

        return self._decode_edge(
            items=items,
            ids=ids,
            rows=rows,
            id_col=id_col,
            crit=crit,
            logit_means=logit_means,
            hints=hints,
            hard_clamp=hard_clamp,
            threshold=thr_v if thr_v is not None else 0.50,
            precision=prec_v,
            rooms=len(rooms),
            truncated=n_trunc,
            latency_ms=1000.0 * (time.perf_counter() - t0),
            mode=mode,
            strategy=eff_strategy,
            refine_fn=_refine,
        )

    def _decode_stance(
        self,
        *,
        items: list[str],
        ids: list[Any],
        rows: list[dict[str, Any]] | None,
        id_col: str | None,
        crit: str,
        probs_raw: np.ndarray,
        obs: np.ndarray,
        symmetric: bool,
        hints: list[tuple[int, int, int]],
        hard_clamp: bool,
        threshold: float,
        precision: float | None,
        rooms: int,
        truncated: int,
        latency_ms: float,
        mode: str,
        strategy: str,
        refine_fn: Callable[[list[tuple[int, int, int]]], Relation] | None,
    ) -> Relation:
        n = len(items)
        probs = probs_raw.copy()
        valid = obs.copy()
        confirmed: dict[tuple[int, int], int] = {}
        if hard_clamp:
            for hi, hj, hv in hints:
                coords = [(hi, hj), (hj, hi)] if symmetric else [(hi, hj)]
                for a_i, b_i in coords:
                    confirmed[(a_i, b_i)] = hv
                    valid[a_i, b_i] = True
                    if hv == HINT_YES:
                        probs[a_i, b_i] = [1.0, 0.0, 0.0]
                    elif hv == HINT_OPPOSE:
                        probs[a_i, b_i] = [0.0, 1.0, 0.0]
                    elif hv == HINT_NO:
                        probs[a_i, b_i] = [0.0, 0.0, 1.0]
        probs[~valid] = np.nan

        p_edge_mat = np.where(valid, probs[:, :, 0].astype(np.float64) + probs[:, :, 1].astype(np.float64), np.nan)
        pair_mask = np.triu(np.ones((n, n), dtype=bool), k=1) if symmetric else ~np.eye(n, dtype=bool)
        if confirmed:
            conf_mask = np.zeros((n, n), dtype=bool)
            for ci, cj in confirmed:
                conf_mask[ci, cj] = True
            edge_probs_model = p_edge_mat[pair_mask & obs & (~conf_mask)].tolist()
        else:
            edge_probs_model = p_edge_mat[pair_mask & obs].tolist()

        if precision is not None:
            thr, _ = calibrated_precision_threshold(edge_probs_model, target_precision=precision, min_threshold=threshold)
        else:
            thr = float(threshold)

        pairs: list[dict[str, Any]] = []
        review: list[dict[str, Any]] = []
        rev_lo = max(0.15, thr - 0.30)
        cand_mask = pair_mask & valid & ((p_edge_mat >= rev_lo) | (p_edge_mat >= thr))
        if confirmed:
            for (ci, cj), hv in confirmed.items():
                if pair_mask[ci, cj] and valid[ci, cj] and hv in (HINT_YES, HINT_OPPOSE):
                    cand_mask[ci, cj] = True
        for i_np, j_np in np.argwhere(cand_mask):
            i, j = int(i_np), int(j_np)
            if confirmed.get((i, j)) == HINT_NO:
                continue
            p_sup = float(probs[i, j, 0])
            p_opp = float(probs[i, j, 1])
            p_neu = float(probs[i, j, 2])
            p_edge = float(p_edge_mat[i, j])
            if p_edge >= thr or confirmed.get((i, j)) in (HINT_YES, HINT_OPPOSE):
                pairs.append(
                    {
                        "a": ids[i],
                        "b": ids[j],
                        "relation": "support" if p_sup >= p_opp else "oppose",
                        "p": p_edge,
                        "p_support": p_sup,
                        "p_oppose": p_opp,
                        "p_neither": p_neu,
                        "a_text": items[i],
                        "b_text": items[j],
                    }
                )
            elif (i, j) not in confirmed and rev_lo <= p_edge < thr:
                review.append(
                    {
                        "a": ids[i],
                        "b": ids[j],
                        "p": p_edge,
                        "p_support": p_sup,
                        "p_oppose": p_opp,
                        "p_neither": p_neu,
                        "a_text": items[i],
                        "b_text": items[j],
                        "label": "",
                    }
                )
        pairs.sort(key=lambda e: -e["p"])
        review.sort(key=lambda e: abs(e["p"] - 0.5))
        exp_prec = float(np.mean([e["p"] for e in pairs])) if pairs else None

        camps: list[list[Any]] = []
        bridges: list[dict[str, Any]] = []
        if n >= 2:
            signed_adj = np.where(valid, np.nan_to_num(probs[:, :, 0] - probs[:, :, 1], nan=0.0), 0.0)
            np.fill_diagonal(signed_adj, 0.0)
            w_sym = 0.5 * (signed_adj + signed_adj.T)
            if float(np.abs(w_sym).max()) > 1e-4:
                _, eigvecs = np.linalg.eigh(w_sym)
                v_top = eigvecs[:, -1]
                pos_idx = [i for i in range(n) if v_top[i] >= 0]
                neg_idx = [i for i in range(n) if v_top[i] < 0]
                raw_camps = [c for c in (pos_idx, neg_idx) if c]
                raw_camps.sort(key=lambda c: -len(c))
                camps = [[ids[i] for i in c] for c in raw_camps]
                if len(raw_camps) == 2:
                    c0, c1 = raw_camps
                    for i in range(n):
                        s0_vals = [probs[i, j, 0] for j in c0 if j != i and valid[i, j]]
                        s1_vals = [probs[i, j, 0] for j in c1 if j != i and valid[i, j]]
                        s0 = float(np.mean(s0_vals)) if s0_vals else 0.0
                        s1 = float(np.mean(s1_vals)) if s1_vals else 0.0
                        bridge_score = min(s0, s1)
                        if bridge_score > 0.15:
                            bridges.append({"id": ids[i], "bridge_score": bridge_score, "text": items[i]})
                    bridges.sort(key=lambda b: -b["bridge_score"])

        total_p = n * (n - 1)
        coverage = (float(obs.sum()) / total_p) if total_p > 0 else 1.0

        def _select(new_thr: float | None, new_prec: float | None) -> Relation:
            t_v = _validate_prob_param("threshold", new_thr if new_thr is not None else threshold)
            p_v = _validate_prob_param("precision", new_prec, strict_lo=True)
            eff_t = t_v if t_v is not None else 0.50

            def _sel_refine(new_hints: list[tuple[int, int, int]]) -> Relation:
                base_r = refine_fn(new_hints) if refine_fn is not None else None
                if base_r is None:
                    raise RuntimeError("No engine callback attached.")
                return base_r.select(threshold=eff_t, precision=p_v)

            return self._decode_stance(
                items=items,
                ids=ids,
                rows=rows,
                id_col=id_col,
                crit=crit,
                probs_raw=probs_raw,
                obs=obs,
                symmetric=symmetric,
                hints=hints,
                hard_clamp=hard_clamp,
                threshold=eff_t,
                precision=p_v,
                rooms=rooms,
                truncated=truncated,
                latency_ms=latency_ms,
                mode=mode,
                strategy=strategy,
                refine_fn=_sel_refine if refine_fn is not None else None,
            )

        return Relation(
            verb="stance",
            criterion=crit,
            items=items,
            ids=ids,
            pairs=pairs,
            review=review,
            matrix=probs if n <= 512 else None,
            threshold=thr,
            expected_precision=exp_prec,
            rooms=rooms,
            coverage=coverage,
            truncated=truncated,
            latency_ms=latency_ms,
            mode=mode,
            strategy=strategy,
            symmetric=symmetric,
            camps=camps,
            bridges=bridges,
            _rows=rows,
            _id_col=id_col,
            _refine_fn=refine_fn,
            _select_fn=_select,
            _prior_hints=hints,
        )

    def stance(
        self,
        data: Any,
        criterion: str | None = None,
        *,
        on: str | Sequence[str] | None = None,
        id: str | None = None,
        examples: Any = None,
        mode: str = "fast",
        strategy: str = "auto",
        threshold: float = 0.50,
        precision: float | None = None,
        hard_clamp: bool = False,
        symmetric: bool = True,
        calibrated: bool = True,
        structured: bool = False,
        structured_tri_alpha: float = 0.30,
        structured_gate: str = "soft_blend",
        focus_topics: bool = False,
        topic_threshold: float = 0.40,
        refine_uncertain: bool = False,
        refine_band: tuple[float, float] = (0.25, 0.75),
        refine_max_pairs: int = 64,
        block_size: int = 200,
        max_native_tokens: int | None = None,
        n_passes: int = 3,
        progress: ProgressFn | None = None,
    ) -> Relation:
        """Predict a 3-class signed stance graph (`support` / `oppose` / `neither`), camps, and bridges."""
        t0 = time.perf_counter()
        thr_v = _validate_prob_param("threshold", threshold)
        prec_v = _validate_prob_param("precision", precision, strict_lo=True)
        items, ids, rows, id_col, hints, crit, rooms, eff_strategy, steps, lat, rec = self._prepare_1side(
            "signed_edge", data, criterion,
            on=on, id=id, examples=examples, mode=mode, strategy=strategy,
            block_size=block_size, max_native_tokens=max_native_tokens, n_passes=n_passes,
        )
        n = len(items)

        obs = np.zeros((n, n), dtype=bool)
        pl_mat = np.zeros((n, n), dtype=np.float32)
        sl_mat = np.zeros((n, n), dtype=np.float32)
        n_trunc = 0
        if len(rooms) == 1 and len(rooms[0]) == n and rooms[0] == list(range(n)):
            l_hints = [(i, j, h) for i, j, h in hints if i != j]
            out, tr = self._run_packed(
                {"mode": "signed_edge", "criterion": crit, "items": items, "hints": l_hints},
                steps=steps,
                enable_latent_loop=lat,
                enable_matrix_recycle=rec,
            )
            n_trunc += tr
            pl_blk = out["edge_presence_logits"][0, :n, :n].float().cpu().numpy()
            sl_blk = out["edge_sign_logits"][0, :n, :n].float().cpu().numpy()
            if str(mode).lower().strip() == "auto" and 3 <= n <= 200 and getattr(self.model, "loop_bridge", None) is not None:
                if _room_signed_triangle_frustration(pl_blk, sl_blk) > 0.05:
                    out_d, _ = self._run_packed(
                        {"mode": "signed_edge", "criterion": crit, "items": items, "hints": l_hints},
                        steps=2,
                        enable_latent_loop=False,
                        enable_matrix_recycle=True,
                    )
                    pl_blk = out_d["edge_presence_logits"][0, :n, :n].float().cpu().numpy()
                    sl_blk = out_d["edge_sign_logits"][0, :n, :n].float().cpu().numpy()
            pl_mat[:, :] = pl_blk
            sl_mat[:, :] = sl_blk
            obs[:, :] = ~np.eye(n, dtype=bool)
            if progress:
                progress(1, 1)
        else:
            room_stance_logits: list[tuple[list[int], np.ndarray, np.ndarray]] = []
            for r_idx, room in enumerate(rooms):
                lmap = {g: l for l, g in enumerate(room)}
                l_hints = [(lmap[i], lmap[j], h) for i, j, h in hints if i in lmap and j in lmap and i != j]
                out, tr = self._run_packed(
                    {"mode": "signed_edge", "criterion": crit, "items": [items[g] for g in room], "hints": l_hints},
                    steps=steps,
                    enable_latent_loop=lat,
                    enable_matrix_recycle=rec,
                )
                n_trunc += tr
                m = len(room)
                if "edge_presence_logits" in out and "edge_sign_logits" in out:
                    pl_blk = out["edge_presence_logits"][0, :m, :m].float().cpu().numpy()
                    sl_blk = out["edge_sign_logits"][0, :m, :m].float().cpu().numpy()
                else:
                    sp = out["signed_edge_probs"][0, :m, :m].float().cpu().numpy()
                    p_pres_b = np.clip(sp[:, :, 0] + sp[:, :, 1], 1e-6, 1.0 - 1e-6)
                    p_sign_b = np.clip(sp[:, :, 0] / np.maximum(sp[:, :, 0] + sp[:, :, 1], 1e-6), 1e-6, 1.0 - 1e-6)
                    pl_blk = _probs_to_logits(p_pres_b).astype(np.float32)
                    sl_blk = _probs_to_logits(p_sign_b).astype(np.float32)
                if str(mode).lower().strip() == "auto" and 3 <= m <= 200 and getattr(self.model, "loop_bridge", None) is not None:
                    if _room_signed_triangle_frustration(pl_blk, sl_blk) > 0.05:
                        out_d, _ = self._run_packed(
                            {"mode": "signed_edge", "criterion": crit, "items": [items[g] for g in room], "hints": l_hints},
                            steps=2,
                            enable_latent_loop=False,
                            enable_matrix_recycle=True,
                        )
                        pl_blk = out_d["edge_presence_logits"][0, :m, :m].float().cpu().numpy()
                        sl_blk = out_d["edge_sign_logits"][0, :m, :m].float().cpu().numpy()
                room_stance_logits.append((room, pl_blk, sl_blk))
                if progress:
                    progress(r_idx + 1, len(rooms))
            pl_mat, sl_mat, obs = _aggregate_stance_rooms(n, room_stance_logits)

        if focus_topics and n >= 4:
            topic_rel = self.same(
                items,
                "Are these statements about the same topic, issue, or proposal?",
                mode="fast",
                strategy=strategy,
                threshold=topic_threshold,
                block_size=block_size,
                max_native_tokens=max_native_tokens,
            )
            tmat = topic_rel.matrix
            if tmat is not None:
                adj = np.isfinite(tmat) & (tmat >= float(topic_threshold)) & (~np.eye(n, dtype=bool))
                seen = [False] * n
                for i0 in range(n):
                    if seen[i0]:
                        continue
                    q = [i0]
                    seen[i0] = True
                    comp: list[int] = []
                    while q:
                        u = q.pop()
                        comp.append(u)
                        for v in np.flatnonzero(adj[u]):
                            vi = int(v)
                            if not seen[vi]:
                                seen[vi] = True
                                q.append(vi)
                    if 2 <= len(comp) < n:
                        comp.sort()
                        cmap = {g: l for l, g in enumerate(comp)}
                        c_hints = [(cmap[i], cmap[j], h) for i, j, h in hints if i in cmap and j in cmap and i != j]
                        out_c, tr_c = self._run_packed(
                            {"mode": "signed_edge", "criterion": crit, "items": [items[g] for g in comp], "hints": c_hints},
                            steps=steps,
                            enable_latent_loop=lat,
                            enable_matrix_recycle=rec,
                        )
                        n_trunc += tr_c
                        mc = len(comp)
                        pl_c = out_c["edge_presence_logits"][0, :mc, :mc].float().cpu().numpy()
                        sl_c = out_c["edge_sign_logits"][0, :mc, :mc].float().cpu().numpy()
                        idx_c = np.asarray(comp, dtype=np.intp)
                        pl_mat[np.ix_(idx_c, idx_c)] = pl_c
                        sl_mat[np.ix_(idx_c, idx_c)] = sl_c
                        obs[np.ix_(idx_c, idx_c)] = ~np.eye(mc, dtype=bool)
        if symmetric and n > 0:
            both = obs & obs.T
            pl_mat = np.where(both, 0.5 * (pl_mat + pl_mat.T), pl_mat)
            sl_mat = np.where(both, 0.5 * (sl_mat + sl_mat.T), sl_mat)

        probs = self._apply_signed_calibration(pl_mat, sl_mat, n, calibrated=calibrated) if n > 0 else np.zeros((0, 0, 3), dtype=np.float32)
        if n > 0:
            probs[~obs] = np.nan

        if refine_uncertain:
            if not symmetric:
                raise ValueError("refine_uncertain=True currently requires symmetric=True.")
            if hints:
                raise ValueError("refine_uncertain=True is not yet supported with few-shot `examples` hints.")
        if refine_uncertain and n > 4 and refine_max_pairs > 0:
            lo_b, hi_b = float(refine_band[0]), float(refine_band[1])
            hinted_pairs = {(min(i, j), max(i, j)) for i, j, _ in hints}
            cands: list[tuple[float, int, int]] = []
            for gi in range(n):
                for gj in range(gi + 1, n):
                    if not obs[gi, gj] or (gi, gj) in hinted_pairs:
                        continue
                    pp_v = float(probs[gi, gj, 0] + probs[gi, gj, 1])
                    if lo_b <= pp_v <= hi_b:
                        cands.append((abs(pp_v - 0.5), gi, gj))
            if cands:
                cands.sort(key=lambda x: x[0])
                picks = cands[: int(refine_max_pairs)]
                picks.sort(key=lambda x: len(items[x[1]]) + len(items[x[2]]))
                n2_cal_cfg = (self.signed_calibration or {}).get("n2") or (self.signed_calibration or {}).get("graph") or {}
                pt2 = float(n2_cal_cfg.get("pres_temp", 1.0)) if calibrated else 1.0
                pb2 = float(n2_cal_cfg.get("pres_bias", 0.0)) if calibrated else 0.0
                st2 = float(n2_cal_cfg.get("sign_temp", 1.0)) if calibrated else 1.0
                sb2 = float(n2_cal_cfg.get("sign_bias", 0.0)) if calibrated else 0.0
                for s0 in range(0, len(picks), 32):
                    ch = picks[s0 : s0 + 32]
                    ch_blocks = [
                        {"mode": "signed_edge", "criterion": crit, "items": [items[gi], items[gj]], "hints": []}
                        for _, gi, gj in ch
                    ]
                    out_p, tr_p = self._run_packed_batch(
                        ch_blocks,
                        steps=1,
                        enable_latent_loop=False,
                        enable_matrix_recycle=False,
                    )
                    n_trunc += tr_p
                    p_all = out_p["edge_presence_logits"][:, :2, :2].detach().float().cpu().numpy()
                    s_all = out_p["edge_sign_logits"][:, :2, :2].detach().float().cpu().numpy()
                    for bi, (_, gi, gj) in enumerate(ch):
                        pm_2 = 0.5 * (float(p_all[bi, 0, 1]) + float(p_all[bi, 1, 0]))
                        sm_2 = 0.5 * (float(s_all[bi, 0, 1]) + float(s_all[bi, 1, 0]))
                        pp_2 = float(1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, pm_2 / pt2 + pb2)))))
                        ps_2 = float(1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, sm_2 / st2 + sb2)))))
                        p_vec = np.array([pp_2 * ps_2, pp_2 * (1.0 - ps_2), 1.0 - pp_2], dtype=np.float32)
                        probs[gi, gj] = p_vec
                        probs[gj, gi] = p_vec

        if structured and n >= 3:
            if not symmetric:
                raise ValueError("structured=True requires symmetric=True.")
            probs = decode_signed_graph_structured(
                probs,
                issue_threshold=thr_v if thr_v is not None else 0.50,
                gate=structured_gate,
                tri_alpha=structured_tri_alpha,
            )

        snap = list(rows) if rows is not None else list(items)

        def _refine(new_hints: list[tuple[int, int, int]]) -> Relation:
            return self.stance(
                snap,
                criterion=criterion,
                on=on,
                id=id,
                examples=[(ids[i], ids[j], HINT_TO_LABEL[h]) for i, j, h in new_hints],
                mode=mode,
                strategy=strategy,
                threshold=threshold,
                precision=precision,
                structured=structured,
                structured_tri_alpha=structured_tri_alpha,
                structured_gate=structured_gate,
                refine_uncertain=(refine_uncertain and not new_hints),
                refine_band=refine_band,
                refine_max_pairs=refine_max_pairs,
                hard_clamp=True,
                symmetric=symmetric,
                calibrated=calibrated,
                block_size=block_size,
                max_native_tokens=max_native_tokens,
                n_passes=n_passes,
                progress=progress,
            )

        return self._decode_stance(
            items=items,
            ids=ids,
            rows=rows,
            id_col=id_col,
            crit=crit,
            probs_raw=probs,
            obs=obs,
            symmetric=symmetric,
            hints=hints,
            hard_clamp=hard_clamp,
            threshold=thr_v if thr_v is not None else 0.50,
            precision=prec_v,
            rooms=len(rooms),
            truncated=n_trunc,
            latency_ms=1000.0 * (time.perf_counter() - t0),
            mode=mode,
            strategy=eff_strategy,
            refine_fn=_refine,
        )

    @torch.no_grad()
    def index(
        self,
        data: Any,
        criterion: str,
        *,
        verb: str = "stance",
        on: str | Sequence[str] | None = None,
        id: str | None = None,
        mode: str = "fast",
        threshold: float = 0.50,
    ) -> Index:
        """Precompute lower layers once for a reference set so new items can be scored incrementally via `.add()`."""
        if verb not in ("same", "order", "edge", "stance"):
            raise ValueError(f"index() supports 'same', 'order', 'edge', or 'stance'; got {verb!r}.")
        _resolve_mode(mode, self.model)
        _validate_prob_param("threshold", threshold)
        items, ids, _, id_col = extract_records(data, on=on, id=id)
        if not items:
            raise ValueError("index() requires at least one reference item.")
        task_mode = "signed_edge" if verb == "stance" else verb
        cache = self.model.precompute_lower_item_cache(
            self.tokenizer,
            mode=task_mode,
            criterion=criterion,
            items=items,
            max_header_tokens=self.max_header_tokens,
            max_item_tokens=self.max_item_tokens,
            pool_token_id=self.pool_token_id,
            batch_size=min(16, len(items)),
            offload_cpu=(len(items) > 512),
        )
        return Index(
            self,
            cache,
            verb=verb,
            criterion=criterion,
            items=items,
            ids=ids,
            on=on,
            id_col=id_col,
            mode=mode,
            threshold=threshold,
        )

    @torch.no_grad()
    def _score_against_index(
        self,
        idx_obj: Index,
        *,
        new_texts: list[str],
        new_ids: list[Any],
        mode: str,
        threshold: float,
    ) -> Relation:
        t0 = time.perf_counter()
        steps, lat, rec = _resolve_mode(mode, self.model)
        _validate_prob_param("threshold", threshold)
        task_mode = "signed_edge" if idx_obj.verb == "stance" else idx_obj.verb
        all_items = idx_obj.items + new_texts
        all_ids = idx_obj.ids + new_ids
        n_all = len(all_items)

        if n_all > 200:
            fn = getattr(self, idx_obj.verb)
            return fn(all_items, idx_obj.criterion, mode=mode, threshold=threshold) if idx_obj.verb != "order" else fn(all_items, idx_obj.criterion, mode=mode)

        if n_all <= 4 and getattr(self.model.cfg, "dialable_cross_start", False):
            out, n_trunc = self._run_packed(
                {"mode": task_mode, "criterion": idx_obj.criterion, "items": all_items, "hints": []},
                steps=steps,
                enable_latent_loop=lat,
                enable_matrix_recycle=rec,
            )
        else:
            new_cache = self.model.precompute_lower_item_cache(
                self.tokenizer,
                mode=task_mode,
                criterion=idx_obj.criterion,
                items=new_texts,
                max_header_tokens=self.max_header_tokens,
                max_item_tokens=self.max_item_tokens,
                pool_token_id=self.pool_token_id,
                batch_size=min(16, len(new_texts)),
                offload_cpu=False,
            )
            merged_h = list(idx_obj._cache["item_h_list"]) + list(new_cache["item_h_list"])
            merged_lens = list(idx_obj._cache["item_lens"]) + list(new_cache["item_lens"])
            merged_cache = {
                **idx_obj._cache,
                "n_items": len(merged_h),
                "item_h_list": merged_h,
                "item_lens": merged_lens,
            }
            n_trunc = int(idx_obj._cache.get("n_truncated_items", 0)) + int(new_cache["n_truncated_items"])
            out = self.model.forward_from_lower_cache(
                merged_cache,
                blocks_item_indices=[list(range(n_all))],
                hints_list=[[]],
                loop_steps=steps,
                enable_latent_loop=lat,
                enable_matrix_recycle=rec,
            )

        lat_ms = 1000.0 * (time.perf_counter() - t0)
        if idx_obj.verb == "same":
            mat = out["same_probs"][0, :n_all, :n_all].float().cpu().numpy()
            pair_scores = {(i, j): float(0.5 * (mat[i, j] + mat[j, i])) for i in range(n_all) for j in range(i + 1, n_all)}
            return self._decode_same(
                items=all_items,
                ids=all_ids,
                rows=None,
                id_col=idx_obj._id_col,
                crit=idx_obj.criterion,
                pair_scores=pair_scores,
                hints=[],
                hard_clamp=False,
                threshold=threshold,
                precision=None,
                rooms=1,
                truncated=n_trunc,
                latency_ms=lat_ms,
                mode=mode,
                strategy="cached",
                refine_fn=None,
            )
        if idx_obj.verb == "order":
            l_blk = out["order_logits"][0, :n_all, :n_all].float().cpu().numpy()
            c_blk = out["order_comparable_probs"][0, :n_all, :n_all].float().cpu().numpy()
            lm = {(i, j): float(0.5 * (l_blk[i, j] - l_blk[j, i])) for i in range(n_all) for j in range(i + 1, n_all)}
            cm = {(i, j): float(0.5 * (c_blk[i, j] + c_blk[j, i])) for i in range(n_all) for j in range(i + 1, n_all)}
            return self._decode_order(
                items=all_items,
                ids=all_ids,
                rows=None,
                id_col=idx_obj._id_col,
                crit=idx_obj.criterion,
                logit_means=lm,
                comp_means=cm,
                hints=[],
                rooms=1,
                truncated=n_trunc,
                latency_ms=lat_ms,
                mode=mode,
                strategy="cached",
                refine_fn=None,
            )
        if idx_obj.verb == "edge":
            el = out["edge_logits"][0, :n_all, :n_all].float().cpu().numpy()
            lm = {(i, j): float(el[i, j]) for i in range(n_all) for j in range(n_all) if i != j}
            return self._decode_edge(
                items=all_items,
                ids=all_ids,
                rows=None,
                id_col=idx_obj._id_col,
                crit=idx_obj.criterion,
                logit_means=lm,
                hints=[],
                hard_clamp=False,
                threshold=threshold,
                precision=None,
                rooms=1,
                truncated=n_trunc,
                latency_ms=lat_ms,
                mode=mode,
                strategy="cached",
                refine_fn=None,
            )

        pl = out["edge_presence_logits"][0, :n_all, :n_all].float().cpu().numpy()
        sl = out["edge_sign_logits"][0, :n_all, :n_all].float().cpu().numpy()
        pl = 0.5 * (pl + pl.T)
        sl = 0.5 * (sl + sl.T)
        obs = ~np.eye(n_all, dtype=bool)
        probs = self._apply_signed_calibration(pl, sl, n_all, calibrated=True)
        return self._decode_stance(
            items=all_items,
            ids=all_ids,
            rows=None,
            id_col=idx_obj._id_col,
            crit=idx_obj.criterion,
            probs_raw=probs,
            obs=obs,
            symmetric=True,
            hints=[],
            hard_clamp=False,
            threshold=threshold,
            precision=None,
            rooms=1,
            truncated=n_trunc,
            latency_ms=lat_ms,
            mode=mode,
            strategy="cached",
            refine_fn=None,
        )

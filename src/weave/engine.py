from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Sequence

import numpy as np
import torch
from safetensors.torch import load as safetensors_load_bytes
from safetensors.torch import load_file as safetensors_load
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from .edge_role_binder import (
    ROLE_BINDER_SCHEMA_VERSION,
    _RoleBinderHandle,
    canonical_json_bytes,
    compute_export_parent_sha256,
    compute_role_binder_spec_sha256,
    extract_safetensors_metadata_from_bytes,
    loads_json_strict_no_dupes,
    validate_role_binder_descriptor,
)
from .evidence_packing import (
    apply_evidence_preservation_to_blocks,
    preserve_backend_tokenizer_state,
)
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
from .v02_modules import (
    V02_EXPORT_FORMAT_VERSION,
    V02_EXPORT_FORMAT_VERSION_V2,
    V02_HEAD_BUNDLE_FILENAME,
    V02_LICENSE_FILENAME,
    V02_MANIFEST_FILENAME,
    V02_ROLE_BINDER_FILENAME,
    V02_SUPPORTED_EXPORT_FORMAT_VERSIONS,
    WeaveV02Runtime,
    attach_v02_modules,
    compute_deployed_edge_probs,
    dag_marginal_logits_fp64,
    is_custom_weave_backbone_param,
    normalize_v02_head_key,
    resolve_v02_architecture_flags,
    verify_and_normalize_dag_flag,
)

ProgressFn = Callable[[int, int], None]
VALID_STRATEGIES = ("auto", "exact", "interlaced", "blocking")

_WEAVE_V02_RUN_CTX: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "_weave_v02_run_ctx",
    default=None,
)

_NON_EQUIV_SAME_CRITERION_RE = re.compile(
    r"(?:\bnegated\s+(?:equivalence|criterion)\b"
    r"|\bidentify\s+distinct\b"
    r"|\b(?:output|return|matrix\[i\]\[j\])\s*=?\s*1\s+(?:iff|if\s+and\s+only\s+if|if)\b[^.,;]{0,80}\b(?:not\s+(?:refer\s+to\s+the\s+same|the\s+same|share\s+the\s+same|match)|distinct|different)\b"
    r"|\b(?:1|positive)\s+(?:iff|if\s+and\s+only\s+if)\s+(?:distinct|different|not\s+same)\b"
    r"|\bdo\s+not\s+share\s+the\s+same\b"
    r"|^\s*(?:distinct|different|unrelated|not\s+(?:the\s+)?same)\b"
    r"|^\s*(?:find|detect|mark|pair|match|flag)\s+(?:all\s+)?(?:distinct|different|unrelated|non-equivalent)\b)",
    re.IGNORECASE,
)


def _is_non_equivalence_same_criterion(criterion: str | None) -> bool:
    """Return True iff `criterion` expresses distinctness / negated equivalence rather than an equivalence relation."""
    if not criterion:
        return False
    return bool(_NON_EQUIV_SAME_CRITERION_RE.search(str(criterion)))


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


def _aggregate_edge_tiles_preserve_nonfinite(
    n: int,
    room_outputs: Sequence[tuple[Sequence[int], np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate directed `edge` tile logits in FP64 while strictly propagating `NaN`/`Inf`.

    Returns `(z_agg_fp64, obs_mask)` of shape `(n, n)`. Unobserved cells have `obs_mask=False`;
    any cell with a nonfinite tile observation remains `obs_mask=True` with nonfinite `z_agg`.
    """
    logit_sum = np.zeros((n, n), dtype=np.float64)
    obs_count = np.zeros((n, n), dtype=np.int32)
    has_nan = np.zeros((n, n), dtype=bool)
    has_posinf = np.zeros((n, n), dtype=bool)
    has_neginf = np.zeros((n, n), dtype=bool)
    for room, mat in room_outputs:
        r_idx = np.asarray(room, dtype=np.int64)
        m = int(r_idx.size)
        if m < 2:
            continue
        el = np.asarray(mat[:m, :m], dtype=np.float64)
        off_m = ~np.eye(m, dtype=bool)
        gi = np.broadcast_to(r_idx[:, None], (m, m))[off_m]
        gj = np.broadcast_to(r_idx[None, :], (m, m))[off_m]
        vals = el[off_m]
        valid_g = (gi >= 0) & (gi < n) & (gj >= 0) & (gj < n) & (gi != gj)
        gi, gj, vals = gi[valid_g], gj[valid_g], vals[valid_g]
        fin = np.isfinite(vals)
        if np.any(fin):
            np.add.at(logit_sum, (gi[fin], gj[fin]), vals[fin])
            np.add.at(obs_count, (gi[fin], gj[fin]), 1)
        if not np.all(fin):
            bad = ~fin
            b_vals = vals[bad]
            b_gi, b_gj = gi[bad], gj[bad]
            m_nan = np.isnan(b_vals)
            m_pinf = np.isposinf(b_vals)
            m_ninf = np.isneginf(b_vals)
            if np.any(m_nan):
                has_nan[b_gi[m_nan], b_gj[m_nan]] = True
            if np.any(m_pinf):
                has_posinf[b_gi[m_pinf], b_gj[m_pinf]] = True
            if np.any(m_ninf):
                has_neginf[b_gi[m_ninf], b_gj[m_ninf]] = True

    any_nf = has_nan | has_posinf | has_neginf
    obs_mask = (obs_count > 0) | any_nf
    z_agg = np.full((n, n), np.nan, dtype=np.float64)
    fin_cells = (obs_count > 0) & (~any_nf)
    if np.any(fin_cells):
        z_agg[fin_cells] = logit_sum[fin_cells] / obs_count[fin_cells]
    if np.any(has_posinf & (~has_nan) & (~has_neginf)):
        z_agg[has_posinf & (~has_nan) & (~has_neginf)] = np.inf
    if np.any(has_neginf & (~has_nan) & (~has_posinf)):
        z_agg[has_neginf & (~has_nan) & (~has_posinf)] = -np.inf
    if np.any(has_nan | (has_posinf & has_neginf)):
        z_agg[has_nan | (has_posinf & has_neginf)] = np.nan
    return z_agg, obs_mask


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


def _validate_link_decode(decode: str) -> str:
    d = str(decode).lower().strip()
    if d not in ("partial", "full", "scores"):
        raise ValueError(f"Unknown link decode mode {decode!r}; expected 'partial', 'full', or 'scores'.")
    return d


def _safe_unmatched_log(val: Any) -> float:
    v = float(val)
    if not math.isfinite(v):
        v = 1.0
    return math.log(max(v, 1e-12))


def _solve_link_assignment(
    p_mat: np.ndarray,
    p_unm_l: np.ndarray,
    cardinality: str,
    threshold: float,
    forced_pairs: list[tuple[int, int]],
    forbidden: set[tuple[int, int]],
    decode: str = "partial",
    p_unm_r: np.ndarray | None = None,
    min_prob: float | None = None,
) -> list[tuple[int, int, float]]:
    eff_decode = _validate_link_decode(decode)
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
    elif cardinality != "n:m":
        raise ValueError(f"Unknown cardinality {cardinality!r}; expected '1:1', 'n:1', or 'n:m'.")
    if eff_decode == "full" and cardinality == "n:m":
        raise ValueError("decode='full' is only supported for cardinality='1:1' or 'n:1'.")

    if eff_decode == "scores":
        return []

    tie_tol = 1e-12
    thr_f = float(threshold)
    if thr_f <= 0.0:
        lam = -float("inf")
    elif thr_f >= 1.0:
        lam = float("inf")
    else:
        lam = math.log(thr_f / (1.0 - thr_f))

    obs_mask = np.isfinite(p_mat)
    safe_p = np.where(obs_mask, p_mat, -1.0)
    if cardinality in ("1:1", "n:1"):
        allowed = obs_mask.copy()
        if min_prob is not None and eff_decode != "full":
            allowed &= safe_p >= float(min_prob)
    else:
        eff_min_p = thr_f if min_prob is None else max(thr_f, float(min_prob))
        allowed = obs_mask & (safe_p >= eff_min_p)
    for i, j in forbidden:
        allowed[i, j] = False
    for i, j in forced_pairs:
        allowed[i, j] = True

    if cardinality == "1:1":
        if eff_decode == "full":
            n_max = min(nl, nr)
            match_bonus = 32.0 * float(n_max + 1)
            neg_inf = -max(1e12, float(nl + nr + 1) * match_bonus * 10.0)
            aug = np.full((nl, nr + nl), neg_inf, dtype=np.float64)
            for i in range(nl):
                aug[i, nr + i] = 0.0
                for j in range(nr):
                    if allowed[i, j]:
                        pv = float(safe_p[i, j]) if obs_mask[i, j] else 1.0
                        aug[i, j] = match_bonus + math.log(max(pv, 1e-12))
            for i, j in forced_pairs:
                aug[i, :] = neg_inf
                aug[:, j] = neg_inf
                aug[i, j] = match_bonus
            rows, cols = linear_sum_assignment(-aug)
            pairs = [
                (int(i), int(j), float(safe_p[i, j]) if obs_mask[i, j] else 1.0)
                for i, j in zip(rows, cols)
                if j < nr and allowed[i, j]
            ]
        else:
            n_max = min(nl, nr)
            match_bonus = 64.0 * float(n_max + 1)
            neg_inf = -max(1e12, float(nl + nr + 1) * match_bonus * 10.0)
            aug = np.full((nl, nr + nl), neg_inf, dtype=np.float64)
            phi = np.full((nl, nr), -float("inf"), dtype=np.float64)
            log_ur = [_safe_unmatched_log(p_unm_r[j]) for j in range(nr)] if p_unm_r is not None else None
            for i in range(nl):
                aug[i, nr + i] = 0.0
                log_ul = _safe_unmatched_log(p_unm_l[i])
                for j in range(nr):
                    if allowed[i, j]:
                        pv = float(safe_p[i, j]) if obs_mask[i, j] else 1.0
                        if log_ur is not None:
                            phi_ij = math.log(max(pv, 1e-12)) - 0.5 * log_ul - 0.5 * log_ur[j]
                        else:
                            phi_ij = math.log(max(pv, 1e-12)) - log_ul
                        phi[i, j] = phi_ij
                        if lam == -float("inf"):
                            aug[i, j] = match_bonus + phi_ij
                        elif lam < float("inf"):
                            net = phi_ij - lam
                            if net > tie_tol:
                                aug[i, j] = net
            for i, j in forced_pairs:
                aug[i, :] = neg_inf
                aug[:, j] = neg_inf
                aug[i, j] = match_bonus if lam == -float("inf") else 0.0
            rows, cols = linear_sum_assignment(-aug)
            pairs = [
                (int(i), int(j), float(safe_p[i, j]) if obs_mask[i, j] else 1.0)
                for i, j in zip(rows, cols)
                if j < nr
                and allowed[i, j]
                and ((i, j) in forced_set or thr_f <= 0.0 or (thr_f < 1.0 and (phi[i, j] - lam) > tie_tol))
            ]
    elif cardinality == "n:1":
        pairs = []
        forced_l = {hi: hj for hi, hj in forced_pairs}
        for i in range(nl):
            if i in forced_l:
                hj = forced_l[i]
                pairs.append((i, hj, float(safe_p[i, hj]) if obs_mask[i, hj] else 1.0))
                continue
            valid_j = np.where(allowed[i])[0]
            if valid_j.size == 0:
                continue
            best_j = int(valid_j[np.argmax(safe_p[i, valid_j])])
            best_p = float(safe_p[i, best_j])
            if eff_decode == "full" or thr_f <= 0.0:
                pairs.append((i, best_j, best_p))
            elif thr_f < 1.0:
                margin = math.log(max(best_p, 1e-12)) - _safe_unmatched_log(p_unm_l[i])
                if (margin - lam) > tie_tol:
                    pairs.append((i, best_j, best_p))
    else:
        ii, jj = np.nonzero(allowed)
        pairs = [
            (int(i), int(j), float(safe_p[i, j]) if obs_mask[i, j] else 1.0)
            for i, j in zip(ii, jj)
        ]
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


_SIGNED_CAL_FLAT_KEYS: frozenset[str] = frozenset(
    {
        "pres_temp",
        "presence_temp",
        "pres_bias",
        "presence_bias",
        "presence_scale",
        "sign_temp",
        "sign_bias",
        "sign_scale",
    }
)


def _validate_calibration_bucket(bucket_label: str, cfg: Mapping[str, Any]) -> None:
    for tk in ("pres_temp", "presence_temp", "sign_temp"):
        if tk in cfg:
            v = float(cfg[tk])
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"Invalid calibration {bucket_label}.{tk}={v!r} (must be finite and > 0).")
    for sk in ("presence_scale", "sign_scale"):
        if sk in cfg:
            v = float(cfg[sk])
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"Invalid calibration {bucket_label}.{sk}={v!r} (must be finite and > 0).")
    for bk in ("pres_bias", "presence_bias", "sign_bias"):
        if bk in cfg:
            v = float(cfg[bk])
            if not math.isfinite(v):
                raise ValueError(f"Invalid calibration {bucket_label}.{bk}={v!r} (must be finite).")


def _validate_calibration(cal: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(cal, dict):
        raise ValueError("signed_calibration.json must be a JSON object.")
    buckets: dict[str, dict[str, Any]] = {}
    for bucket, cfg in cal.items():
        if not isinstance(cfg, dict):
            continue
        _validate_calibration_bucket(str(bucket), cfg)
        buckets[str(bucket)] = cfg
    known_buckets = {"n2", "graph", "holistic", "default"}
    if set(buckets.keys()) & known_buckets:
        return buckets
    if set(cal.keys()) & _SIGNED_CAL_FLAT_KEYS:
        _validate_calibration_bucket("default", cal)
        return dict(cal)
    raise ValueError(f"signed_calibration.json contains no recognized buckets ({sorted(known_buckets)}).")


def _extract_signed_cal_params(
    cal_cfg: Mapping[str, Any] | None,
    *,
    is_n2: bool = False,
) -> tuple[float, float, float, float]:
    """Return `(pres_scale, pres_bias, sign_scale, sign_bias)` for nested or flat calibration configs."""
    if not isinstance(cal_cfg, Mapping) or not cal_cfg:
        return 1.0, 0.0, 1.0, 0.0
    bucket = "n2" if is_n2 else "graph"
    sub: Mapping[str, Any] | None = None
    for cand_key in (bucket, "graph", "default"):
        cand = cal_cfg.get(cand_key)
        if isinstance(cand, Mapping) and len(cand) > 0:
            sub = cand
            break
    if sub is None and any(k in cal_cfg for k in _SIGNED_CAL_FLAT_KEYS):
        sub = cal_cfg
    if not sub:
        return 1.0, 0.0, 1.0, 0.0

    if "pres_temp" in sub or "presence_temp" in sub:
        pt = float(sub.get("pres_temp", sub.get("presence_temp", 1.0)))
        if not math.isfinite(pt) or pt <= 0.0:
            raise ValueError(f"Invalid signed calibration pres_temp={pt!r} (must be finite and > 0).")
        p_scale = 1.0 / pt
    else:
        p_scale = float(sub.get("presence_scale", 1.0))
        if not math.isfinite(p_scale) or p_scale <= 0.0:
            raise ValueError(f"Invalid signed calibration presence_scale={p_scale!r} (must be finite and > 0).")

    p_bias = float(sub.get("pres_bias", sub.get("presence_bias", 0.0)))
    if not math.isfinite(p_bias):
        raise ValueError(f"Invalid signed calibration pres_bias={p_bias!r} (must be finite).")

    if "sign_temp" in sub:
        st = float(sub["sign_temp"])
        if not math.isfinite(st) or st <= 0.0:
            raise ValueError(f"Invalid signed calibration sign_temp={st!r} (must be finite and > 0).")
        s_scale = 1.0 / st
    else:
        s_scale = float(sub.get("sign_scale", 1.0))
        if not math.isfinite(s_scale) or s_scale <= 0.0:
            raise ValueError(f"Invalid signed calibration sign_scale={s_scale!r} (must be finite and > 0).")

    s_bias = float(sub.get("sign_bias", 0.0))
    if not math.isfinite(s_bias):
        raise ValueError(f"Invalid signed calibration sign_bias={s_bias!r} (must be finite).")

    return p_scale, p_bias, s_scale, s_bias


def _validate_verb_calibration(vc: Any) -> dict[str, dict[str, Any]]:
    """Validate optional per-verb temperature/bias calibration loaded from verb_calibration.json."""
    if not isinstance(vc, dict):
        raise ValueError("verb_calibration.json must be a JSON object.")
    validated: dict[str, dict[str, Any]] = {}
    for verb_key, cfg in vc.items():
        if not isinstance(cfg, dict):
            continue
        label = str(verb_key)
        if "temp" in cfg:
            t_val = float(cfg["temp"])
            if not math.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"Invalid verb_calibration {label}.temp={t_val!r} (must be finite and > 0).")
        if "bias" in cfg:
            b_val = float(cfg["bias"])
            if not math.isfinite(b_val):
                raise ValueError(f"Invalid verb_calibration {label}.bias={b_val!r} (must be finite).")
        if label in ("stance", "signed_edge"):
            _validate_calibration_bucket(label, cfg)
            for bname in ("n2", "graph", "holistic", "default"):
                sub = cfg.get(bname)
                if isinstance(sub, dict):
                    _validate_calibration_bucket(f"{label}.{bname}", sub)
        validated[label] = dict(cfg)
    return validated


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_v02_manifest_relpath(rel_path: Any, *, label: str) -> str:
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError(f"Invalid empty or non-string relative path in {label}")
    if "\\" in rel_path or "\x00" in rel_path:
        raise ValueError(f"Non-canonical relative path in {label}")
    if rel_path.startswith("/") or rel_path.endswith("/") or "//" in rel_path:
        raise ValueError(f"Non-canonical relative path in {label}")
    if Path(rel_path).is_absolute():
        raise ValueError(f"Absolute path forbidden in {label}")
    for seg in rel_path.split("/"):
        if not seg or seg in (".", ".."):
            raise ValueError(f"Non-canonical path segment in {label}")
    if PurePosixPath(rel_path).as_posix() != rel_path:
        raise ValueError(f"Non-canonical POSIX relative path in {label}")
    return rel_path


def _resolve_v02_manifest_file(
    root: Path,
    rel_path: Any,
    *,
    label: str,
    allow_hf_blobs: bool = False,
) -> tuple[str, Path]:
    canon = _validate_v02_manifest_relpath(rel_path, label=label)
    parts = canon.split("/")
    cur = root
    for seg in parts[:-1]:
        cur = cur / seg
        if cur.is_symlink():
            raise ValueError(f"Symlink alias forbidden in {label}: {canon!r}")
    leaf = cur / parts[-1]
    if leaf.is_symlink():
        if not allow_hf_blobs:
            raise ValueError(f"Symlink alias forbidden in {label}: {canon!r}")
        if len(root.parents) < 2:
            raise ValueError(f"Symlink alias forbidden in {label}: {canon!r}")
        allowed_blobs_dirs = [(root.parents[1] / "blobs").resolve()]
        if len(root.parents) >= 3 and root.parents[0].name == "snapshots":
            allowed_blobs_dirs.append((root.parents[2] / "blobs").resolve())
        try:
            fp = leaf.resolve(strict=True)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"File listed in {label} is missing: {canon}") from exc
        if not fp.is_file():
            raise ValueError(f"Symlink target must be a regular file in {label}: {canon!r}")
        if not any(fp.is_relative_to(bd) and fp != bd for bd in allowed_blobs_dirs):
            raise ValueError(f"Symlink alias outside HF blobs cache forbidden in {label}: {canon!r}")
        return canon, fp

    fp = leaf.resolve()
    if not fp.is_relative_to(root):
        raise ValueError(f"Path traversal forbidden in {label}: {canon!r}")
    if fp.relative_to(root).as_posix() != canon:
        raise ValueError(f"Aliased manifest path in {label}: {canon!r}")
    if not fp.is_file():
        raise FileNotFoundError(f"File listed in {label} is missing: {canon}")
    return canon, fp


def _loads_json_strict_no_dupes(raw: bytes | str, *, label: str) -> Any:
    return loads_json_strict_no_dupes(raw, label=label)


def _compute_v02_parent_sha256(manifest: Mapping[str, Any]) -> str:
    return compute_export_parent_sha256(manifest)


def _stat_dir_inode(path: Path) -> tuple[int, int]:
    st = os.stat(path)
    return (int(st.st_dev), int(st.st_ino))


def _resolve_role_binder_load_mode(role_binder: str = "auto", role_binder_mode: str | None = None) -> str:
    rb_norm = str(role_binder).strip().lower().replace("-", "_")
    valid = ("auto", "off", "calibrated", "required")
    if rb_norm not in valid:
        raise ValueError(f"Unsupported role_binder={role_binder!r}; expected one of {valid}.")
    if role_binder_mode is None:
        return rb_norm
    rbm_norm = str(role_binder_mode).strip().lower().replace("-", "_")
    if rbm_norm not in valid:
        raise ValueError(f"Unsupported role_binder_mode={role_binder_mode!r}; expected one of {valid}.")
    if rb_norm != "auto" and rb_norm != rbm_norm:
        if {rb_norm, rbm_norm} == {"calibrated", "required"}:
            return "calibrated"
        raise ValueError(
            f"Conflicting role_binder={role_binder!r} and role_binder_mode={role_binder_mode!r}."
        )
    return rbm_norm


def _load_v02_backbone_from_verified_bytes(
    *,
    bb_rel: str,
    verified_bytes: dict[str, bytes],
    dtype: torch.dtype,
) -> torch.nn.Module:
    """Reconstruct HuggingFace backbone strictly from verified in-memory config & safetensors bytes."""
    cfg_rel = f"{bb_rel}/config.json"
    cfg_raw = verified_bytes.get(cfg_rel)
    if cfg_raw is None:
        raise FileNotFoundError(f"Missing verified backbone config bytes for {cfg_rel!r}")
    cfg_dict = _loads_json_strict_no_dupes(cfg_raw, label=cfg_rel)
    if not isinstance(cfg_dict, dict):
        raise TypeError(f"Invalid backbone config JSON in {cfg_rel!r}")
    model_type = cfg_dict.get("model_type")
    if isinstance(model_type, str) and model_type in CONFIG_MAPPING:
        hf_cfg = CONFIG_MAPPING[model_type].from_dict(cfg_dict)
    elif isinstance(model_type, str) and model_type:
        hf_cfg = AutoConfig.for_model(model_type, **cfg_dict)
    else:
        raise ValueError(f"Unsupported or missing 'model_type' in {cfg_rel!r}: {model_type!r}")

    index_rel = f"{bb_rel}/model.safetensors.index.json"
    expected_index_keys: set[str] | None = None
    if index_rel in verified_bytes:
        idx_obj = _loads_json_strict_no_dupes(verified_bytes[index_rel], label=index_rel)
        wmap = idx_obj.get("weight_map") if isinstance(idx_obj, dict) else None
        if not isinstance(wmap, dict) or not wmap:
            raise ValueError(f"Invalid sharded backbone index in {index_rel!r}")
        expected_index_keys = set(wmap.keys())
        shard_rels = sorted(
            {
                _validate_v02_manifest_relpath(f"{bb_rel}/{shard_name}", label=f"{index_rel}.weight_map")
                for shard_name in wmap.values()
            }
        )
    else:
        shard_rels = sorted(
            rel for rel in verified_bytes if rel.startswith(f"{bb_rel}/") and rel.endswith(".safetensors")
        )
    if not shard_rels:
        raise ValueError(f"No verified backbone safetensors shard bytes available under {bb_rel!r}")

    merged_sd: dict[str, torch.Tensor] = {}
    for srel in shard_rels:
        sbytes = verified_bytes.pop(srel, None)
        if sbytes is None:
            raise ValueError(f"Missing verified backbone shard bytes for {srel!r}")
        shard_sd = safetensors_load_bytes(sbytes)
        for tk, tv in shard_sd.items():
            if tk in merged_sd:
                raise ValueError("Duplicate tensor key across verified backbone shards")
            merged_sd[tk] = tv.to(dtype=dtype) if tv.is_floating_point() else tv

    if expected_index_keys is not None and set(merged_sd.keys()) != expected_index_keys:
        missing_idx = sorted(expected_index_keys - set(merged_sd.keys()))
        extra_idx = sorted(set(merged_sd.keys()) - expected_index_keys)
        raise ValueError(
            f"Verified backbone shard tensor keys disagree with {index_rel}: "
            f"missing_count={len(missing_idx)}, extra_count={len(extra_idx)}"
        )

    with torch.device("meta"):
        backbone = AutoModel.from_config(hf_cfg)

    bb_keys = set(backbone.state_dict().keys())
    if merged_sd and not (set(merged_sd.keys()) & bb_keys):
        if all(k.startswith("model.") for k in merged_sd) and (
            {k.removeprefix("model.") for k in merged_sd} & bb_keys
        ):
            merged_sd = {k.removeprefix("model."): v for k, v in merged_sd.items()}
        elif all(k.startswith("model.") for k in bb_keys) and ({f"model.{k}" for k in merged_sd} & bb_keys):
            merged_sd = {f"model.{k}": v for k, v in merged_sd.items()}

    missing, unexpected = backbone.load_state_dict(merged_sd, strict=False, assign=True)
    for _mname, mod in backbone.named_modules():
        meta_buf_keys = [bk for bk, bv in mod._buffers.items() if bv is not None and bv.device.type == "meta"]
        if not meta_buf_keys:
            continue
        fresh_mod = None
        for ctor_call in (
            lambda m=mod: type(m)(config=hf_cfg),
            lambda m=mod: type(m)(hf_cfg),
        ):
            with contextlib.suppress(TypeError, ValueError):
                fresh_mod = ctor_call()
                break
        if fresh_mod is not None:
            for bk in meta_buf_keys:
                if bk in fresh_mod._buffers and fresh_mod._buffers[bk] is not None:
                    mod._buffers[bk] = fresh_mod._buffers[bk].clone()

    if hasattr(backbone, "tie_weights"):
        with contextlib.suppress(TypeError, AttributeError):
            backbone.tie_weights()

    meta_params = [k for k, p in backbone.named_parameters() if p.device.type == "meta"]
    meta_bufs = [k for k, b in backbone.named_buffers() if b.device.type == "meta"]
    if unexpected or meta_params or meta_bufs:
        raise RuntimeError(
            f"Verified-bytes backbone load incomplete: missing_count={len(missing)}, "
            f"unexpected_count={len(unexpected)}, meta_params_count={len(meta_params)}, "
            f"meta_bufs_count={len(meta_bufs)}"
        )
    if missing:
        still_missing = [
            k for k in missing if k not in backbone.state_dict() or backbone.state_dict()[k].device.type == "meta"
        ]
        if still_missing:
            raise RuntimeError(f"Verified-bytes backbone load missing {len(still_missing)} parameter(s)")
    return backbone


def _validate_and_capture_v02_export_manifest(
    ckpt: Path,
    *,
    verify_checksums: bool,
    allow_hf_blobs: bool = False,
) -> tuple[dict[str, Any], dict[str, bytes], Path]:
    resolved_root = ckpt.resolve(strict=True)
    root_inode = _stat_dir_inode(resolved_root)
    manifest_path = resolved_root / V02_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Incomplete Weave v0.2 checkpoint {ckpt}: missing {V02_MANIFEST_FILENAME}")
    manifest = _loads_json_strict_no_dupes(manifest_path.read_bytes(), label=V02_MANIFEST_FILENAME)
    if not isinstance(manifest, dict):
        raise ValueError(f"{V02_MANIFEST_FILENAME} must be a JSON object.")
    fmt_ver = manifest.get("format_version")
    if fmt_ver not in V02_SUPPORTED_EXPORT_FORMAT_VERSIONS:
        raise ValueError(
            f"Unsupported Weave v0.2 manifest format_version: {fmt_ver!r} "
            f"(expected {V02_EXPORT_FORMAT_VERSION!r})."
        )
    if manifest.get("weave_version") != "0.2":
        raise ValueError(
            f"Invalid Weave v0.2 export manifest header: weave_version={manifest.get('weave_version')!r}."
        )
    if "manifest_version" in manifest:
        mv = manifest["manifest_version"]
        if type(mv) is not int or mv != 2:
            raise ValueError(f"Invalid Weave v0.2 manifest_version: {mv!r} (expected 2).")
    if manifest.get("backbone_merged") is not True:
        raise ValueError(
            f"Invalid Weave v0.2 export manifest header: weave_version={manifest.get('weave_version')!r}, "
            f"backbone_merged={manifest.get('backbone_merged')!r}."
        )
    is_v2 = True

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(f"{V02_MANIFEST_FILENAME} missing valid 'artifacts' object.")
    bb_rel = _validate_v02_manifest_relpath(
        artifacts.get("backbone_dir") or "backbone",
        label=f"{V02_MANIFEST_FILENAME}.artifacts.backbone_dir",
    )
    head_rel = _validate_v02_manifest_relpath(
        artifacts.get("head_safetensors") or V02_HEAD_BUNDLE_FILENAME,
        label=f"{V02_MANIFEST_FILENAME}.artifacts.head_safetensors",
    )
    cal_rel_raw = artifacts.get("signed_calibration")
    cal_rel = (
        _validate_v02_manifest_relpath(
            cal_rel_raw, label=f"{V02_MANIFEST_FILENAME}.artifacts.signed_calibration"
        )
        if cal_rel_raw is not None
        else None
    )
    vcal_rel_raw = artifacts.get("verb_calibration")
    vcal_rel = (
        _validate_v02_manifest_relpath(
            vcal_rel_raw, label=f"{V02_MANIFEST_FILENAME}.artifacts.verb_calibration"
        )
        if vcal_rel_raw is not None
        else None
    )
    lic_rel_raw = artifacts.get("license")
    lic_rel = (
        _validate_v02_manifest_relpath(
            lic_rel_raw, label=f"{V02_MANIFEST_FILENAME}.artifacts.license"
        )
        if lic_rel_raw is not None
        else None
    )

    sha_map = manifest.get("sha256")
    hex64_re = re.compile(r"^[0-9a-f]{64}$")

    # v2 calibration consistency: enforce canonical calibration filenames and reject undeclared sha256 entries!
    if is_v2:
        if cal_rel is not None and cal_rel != "signed_calibration.json":
            raise ValueError(
                f"{V02_MANIFEST_FILENAME} v2 requires canonical artifacts.signed_calibration "
                f"'signed_calibration.json' or null, got {cal_rel!r}."
            )
        if vcal_rel is not None and vcal_rel != "verb_calibration.json":
            raise ValueError(
                f"{V02_MANIFEST_FILENAME} v2 requires canonical artifacts.verb_calibration "
                f"'verb_calibration.json' or null, got {vcal_rel!r}."
            )
    if is_v2 and isinstance(sha_map, dict):
        if cal_rel is None and "signed_calibration.json" in sha_map:
            raise ValueError(
                f"{V02_MANIFEST_FILENAME} includes 'signed_calibration.json' in sha256 "
                "without declaring artifacts.signed_calibration."
            )
        if vcal_rel is None and "verb_calibration.json" in sha_map:
            raise ValueError(
                f"{V02_MANIFEST_FILENAME} includes 'verb_calibration.json' in sha256 "
                "without declaring artifacts.verb_calibration."
            )

    # Enforce strict all-four-or-none invariant for optional role_binder sidecar
    if "role_binder_safetensors" in artifacts and artifacts["role_binder_safetensors"] is None:
        raise ValueError(f"{V02_MANIFEST_FILENAME} forbids null artifacts.role_binder_safetensors")
    if "role_binder" in manifest and manifest["role_binder"] is None:
        raise ValueError(f"{V02_MANIFEST_FILENAME} forbids null 'role_binder' descriptor")

    has_rb_art = "role_binder_safetensors" in artifacts
    has_rb_desc = "role_binder" in manifest
    rb_rel_declared: str | None = None
    if has_rb_art:
        rb_rel_declared = _validate_v02_manifest_relpath(
            artifacts["role_binder_safetensors"],
            label=f"{V02_MANIFEST_FILENAME}.artifacts.role_binder_safetensors",
        )
    has_rb_sha = isinstance(sha_map, dict) and (
        V02_ROLE_BINDER_FILENAME in sha_map
        or (rb_rel_declared is not None and rb_rel_declared in sha_map)
    )
    rb_disk_path = resolved_root / (rb_rel_declared or V02_ROLE_BINDER_FILENAME)
    has_rb_disk = rb_disk_path.exists() or rb_disk_path.is_symlink() or (
        (resolved_root / V02_ROLE_BINDER_FILENAME).exists()
        or (resolved_root / V02_ROLE_BINDER_FILENAME).is_symlink()
    )

    rb_rel: str | None = None
    if has_rb_art or has_rb_desc or has_rb_sha or has_rb_disk:
        if not is_v2:
            raise ValueError(
                f"Role binder sidecar requires format_version={V02_EXPORT_FORMAT_VERSION_V2!r}, got {fmt_ver!r}."
            )
        if not (has_rb_art and has_rb_desc and has_rb_sha and has_rb_disk):
            raise ValueError(
                f"{V02_MANIFEST_FILENAME} partial role_binder declaration "
                f"(artifact={has_rb_art}, descriptor={has_rb_desc}, sha256={has_rb_sha}, file={has_rb_disk}); "
                "all four are required together or none."
            )
        assert rb_rel_declared is not None
        if rb_rel_declared != V02_ROLE_BINDER_FILENAME:
            raise ValueError(
                f"Unexpected role_binder_safetensors filename {rb_rel_declared!r} "
                f"(expected {V02_ROLE_BINDER_FILENAME!r})."
            )
        rb_rel = rb_rel_declared
        assert isinstance(sha_map, dict)
        if rb_rel not in sha_map or not isinstance(sha_map[rb_rel], str) or not hex64_re.match(sha_map[rb_rel]):
            raise ValueError(f"Malformed or missing SHA-256 digest for {rb_rel!r}.")
        expected_parent_sha = _compute_v02_parent_sha256(manifest)
        validate_role_binder_descriptor(
            manifest["role_binder"],
            expected_parent_sha256=expected_parent_sha,
            backbone_config=manifest.get("backbone_config"),
        )

    captured_bytes: dict[str, bytes] = {}
    bb_cfg_rel = f"{bb_rel}/config.json"
    bb_idx_rel = f"{bb_rel}/model.safetensors.index.json"
    capture_rels: set[str] = {head_rel}
    if rb_rel is not None:
        capture_rels.add(rb_rel)
        capture_rels.add(bb_cfg_rel)
        capture_rels.add(bb_idx_rel)
    if cal_rel is not None:
        capture_rels.add(cal_rel)
    if vcal_rel is not None:
        capture_rels.add(vcal_rel)

    # Full parent + artifact verification is MANDATORY whenever a role_binder sidecar is declared,
    # even if verify_checksums=False!
    eff_verify_checksums = bool(verify_checksums or (rb_rel is not None))
    capture_full_parent_bb = bool(rb_rel is not None)

    if eff_verify_checksums:
        if not isinstance(sha_map, dict) or not sha_map:
            raise ValueError(f"{V02_MANIFEST_FILENAME} missing non-empty 'sha256' checksum table.")
        verified_rels: set[str] = set()
        bb_prefix = f"{bb_rel}/"
        for rel_path, expected_sha in sha_map.items():
            canon_rel, fp = _resolve_v02_manifest_file(
                resolved_root,
                rel_path,
                label=V02_MANIFEST_FILENAME,
                allow_hf_blobs=allow_hf_blobs,
            )
            if not isinstance(expected_sha, str) or not hex64_re.match(expected_sha):
                raise ValueError(f"Malformed SHA-256 digest for {canon_rel!r}: {expected_sha!r}")
            should_cap = (canon_rel in capture_rels) or (
                capture_full_parent_bb and canon_rel.startswith(bb_prefix)
            )
            if should_cap:
                data = fp.read_bytes()
                actual_sha = hashlib.sha256(data).hexdigest()
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"SHA-256 checksum mismatch for {canon_rel!r}: expected {expected_sha}, got {actual_sha}"
                    )
                captured_bytes[canon_rel] = data
            else:
                actual_sha = _sha256_file(fp)
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"SHA-256 checksum mismatch for {canon_rel!r}: expected {expected_sha}, got {actual_sha}"
                    )
            verified_rels.add(canon_rel)

        if head_rel not in verified_rels:
            raise ValueError(f"{V02_MANIFEST_FILENAME} omits mandatory head bundle {head_rel!r} from sha256.")
        if bb_cfg_rel not in verified_rels:
            raise ValueError(f"{V02_MANIFEST_FILENAME} omits mandatory backbone config {bb_cfg_rel!r} from sha256.")
        bb_dir = resolved_root / bb_rel
        disk_shards = sorted(
            p.relative_to(resolved_root).as_posix()
            for p in bb_dir.rglob("*.safetensors")
            if p.is_file()
        ) if bb_dir.is_dir() else []
        if not disk_shards:
            raise FileNotFoundError(f"Missing backbone safetensors shard(s) under {bb_dir}")
        for sh_rel in disk_shards:
            if sh_rel not in verified_rels:
                raise ValueError(f"{V02_MANIFEST_FILENAME} omits backbone shard {sh_rel!r} from sha256.")
        if capture_full_parent_bb and bb_dir.is_dir():
            # Reject ANY unlisted extra file under backbone_dir (e.g., rogue tokenizer overrides)
            disk_bb_files = sorted(
                p.relative_to(resolved_root).as_posix()
                for p in bb_dir.rglob("*")
                if p.is_file() or p.is_symlink()
            )
            unlisted_bb = [r for r in disk_bb_files if r not in verified_rels]
            if unlisted_bb:
                raise ValueError(
                    f"{V02_MANIFEST_FILENAME} rejects unlisted file(s) under {bb_rel!r} "
                    f"for sidecar-enabled checkpoint: {unlisted_bb[:5]}"
                )
            tok_markers = (f"{bb_rel}/tokenizer_config.json", f"{bb_rel}/tokenizer.json", f"{bb_rel}/vocab.json")
            if not any(tm in verified_rels for tm in tok_markers):
                raise ValueError(
                    f"{V02_MANIFEST_FILENAME} sidecar-enabled checkpoint requires verified local tokenizer "
                    f"files under {bb_rel!r} (external tokenizer fallback is forbidden)."
                )
        if (resolved_root / bb_idx_rel).is_file():
            if bb_idx_rel not in verified_rels:
                raise ValueError(f"{V02_MANIFEST_FILENAME} omits {bb_idx_rel!r} from sha256.")
            idx_raw = captured_bytes.get(bb_idx_rel) or (resolved_root / bb_idx_rel).read_bytes()
            idx_obj = _loads_json_strict_no_dupes(idx_raw, label=bb_idx_rel)
            wmap = idx_obj.get("weight_map") if isinstance(idx_obj, dict) else None
            if not isinstance(wmap, dict) or not wmap:
                raise ValueError(f"Invalid backbone safetensors index in {bb_idx_rel}")
            for shard_name in sorted(set(wmap.values())):
                shard_canon = _validate_v02_manifest_relpath(
                    f"{bb_rel}/{shard_name}", label=f"{bb_idx_rel}.weight_map"
                )
                if shard_canon not in verified_rels:
                    raise ValueError(f"{V02_MANIFEST_FILENAME} omits sharded backbone file {shard_canon!r}.")
        if cal_rel is not None and cal_rel not in verified_rels:
            raise ValueError(f"{V02_MANIFEST_FILENAME} omits declared signed_calibration {cal_rel!r} from sha256.")
        if vcal_rel is not None and vcal_rel not in verified_rels:
            raise ValueError(f"{V02_MANIFEST_FILENAME} omits declared verb_calibration {vcal_rel!r} from sha256.")
        if lic_rel is not None and lic_rel not in verified_rels:
            raise ValueError(f"{V02_MANIFEST_FILENAME} omits declared license {lic_rel!r} from sha256.")
        if rb_rel is not None and rb_rel not in verified_rels:
            raise ValueError(f"{V02_MANIFEST_FILENAME} omits declared role_binder {rb_rel!r} from sha256.")
        declared_tok_sha = manifest.get("tokenizer_sha256")
        if declared_tok_sha is not None:
            tok_rel = f"{bb_rel}/tokenizer.json" if f"{bb_rel}/tokenizer.json" in verified_rels else None
            if tok_rel is not None and declared_tok_sha != sha_map[tok_rel]:
                raise ValueError(
                    f"Manifest tokenizer_sha256 mismatch for {tok_rel!r}: {declared_tok_sha} != {sha_map[tok_rel]}"
                )
    else:
        # Sidecar is absent here; still fail-closed on declared v2 calibration hashes!
        mandatory_verify_rels: list[str] = []
        if is_v2 and cal_rel is not None:
            mandatory_verify_rels.append(cal_rel)
        if is_v2 and vcal_rel is not None:
            mandatory_verify_rels.append(vcal_rel)
        if mandatory_verify_rels:
            if not isinstance(sha_map, dict) or not sha_map:
                raise ValueError(f"{V02_MANIFEST_FILENAME} missing non-empty 'sha256' checksum table.")
            for m_rel in mandatory_verify_rels:
                if m_rel not in sha_map:
                    raise ValueError(f"{V02_MANIFEST_FILENAME} omits declared {m_rel!r} from sha256.")
                exp_sha = sha_map[m_rel]
                if not isinstance(exp_sha, str) or not hex64_re.match(exp_sha):
                    raise ValueError(f"Malformed SHA-256 digest for {m_rel!r}: {exp_sha!r}")
                canon_m, fp_m = _resolve_v02_manifest_file(
                    resolved_root,
                    m_rel,
                    label=V02_MANIFEST_FILENAME,
                    allow_hf_blobs=allow_hf_blobs,
                )
                raw_m = fp_m.read_bytes()
                act_sha = hashlib.sha256(raw_m).hexdigest()
                if act_sha != exp_sha:
                    raise ValueError(
                        f"SHA-256 checksum mismatch for {canon_m!r}: expected {exp_sha}, got {act_sha}"
                    )
                captured_bytes[canon_m] = raw_m
        if is_v2 and lic_rel is not None:
            if not isinstance(sha_map, dict) or lic_rel not in sha_map:
                raise ValueError(f"{V02_MANIFEST_FILENAME} omits declared license {lic_rel!r} from sha256.")

    # Verify sidecar safetensors header metadata against manifest descriptor spec_sha256
    if rb_rel is not None:
        rb_raw = captured_bytes.get(rb_rel)
        if rb_raw is None:
            raise ValueError(f"Missing verified role_binder sidecar bytes for {rb_rel!r}.")
        st_meta = extract_safetensors_metadata_from_bytes(rb_raw)
        expected_meta_keys = {"format", "schema", "spec_sha256"}
        if set(st_meta.keys()) != expected_meta_keys:
            raise ValueError(
                f"Invalid safetensors metadata keys in {rb_rel!r}: got {sorted(st_meta.keys())}, "
                f"expected {sorted(expected_meta_keys)}"
            )
        if st_meta.get("format") != "pt" or st_meta.get("schema") != str(ROLE_BINDER_SCHEMA_VERSION):
            raise ValueError(
                f"Invalid safetensors metadata header in {rb_rel!r}: "
                f"format={st_meta.get('format')!r}, schema={st_meta.get('schema')!r}"
            )
        expected_spec_sha = compute_role_binder_spec_sha256(manifest["role_binder"])
        if st_meta.get("spec_sha256") != expected_spec_sha:
            raise ValueError(
                f"Role binder spec_sha256 mismatch in {rb_rel!r}: "
                f"header={st_meta.get('spec_sha256')!r} != manifest={expected_spec_sha!r}"
            )

    if _stat_dir_inode(resolved_root) != root_inode:
        raise RuntimeError(
            f"Pinned checkpoint directory inode changed concurrently during manifest verification: {resolved_root}"
        )
    return manifest, captured_bytes, resolved_root


def _validate_v02_export_manifest(
    ckpt: Path,
    *,
    verify_checksums: bool,
    allow_hf_blobs: bool = False,
) -> dict[str, Any]:
    manifest, _, _ = _validate_and_capture_v02_export_manifest(
        ckpt,
        verify_checksums=verify_checksums,
        allow_hf_blobs=allow_hf_blobs,
    )
    return manifest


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
        self.signed_calibration: dict[str, Any] | None = None
        self.verb_calibration: dict[str, dict[str, Any]] | None = None
        self._v02_runtime: WeaveV02Runtime | None = None
        self._v02_manifest: dict[str, Any] | None = None
        self._v02_eval_pair_recycles: int = 1
        self._role_binder_mode: str = "off"
        self._role_binder_policy: dict[str, Any] | None = None
        self._last_role_binder_bypass_reason: str | None = None

    @property
    def is_v02(self) -> bool:
        return self._v02_runtime is not None

    @property
    def has_role_binder(self) -> bool:
        return bool(self._v02_runtime is not None and self._v02_runtime.role_binder is not None)

    @property
    def role_binder_mode(self) -> str:
        return str(self._role_binder_mode)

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
        if not math.isfinite(t) or t <= 0.0:
            raise ValueError(f"Invalid verb_calibration {verb_key}.temp={t!r} (must be finite and > 0).")
        if not math.isfinite(b):
            raise ValueError(f"Invalid verb_calibration {verb_key}.bias={b!r} (must be finite).")
        return logit / t + b

    def _resolve_signed_cal_params(self, *, is_n2: bool = False) -> tuple[float, float, float, float]:
        if self.signed_calibration:
            return _extract_signed_cal_params(self.signed_calibration, is_n2=is_n2)
        if self.verb_calibration:
            sub = self.verb_calibration.get("stance") or self.verb_calibration.get("signed_edge")
            if isinstance(sub, Mapping) and len(sub) > 0:
                if any(k in sub for k in ("n2", "graph", "holistic", "default")) or any(
                    k in sub for k in _SIGNED_CAL_FLAT_KEYS
                ):
                    return _extract_signed_cal_params(sub, is_n2=is_n2)
                if "temp" in sub or "bias" in sub:
                    t = float(sub.get("temp", 1.0))
                    b = float(sub.get("bias", 0.0))
                    if not math.isfinite(t) or t <= 0.0:
                        raise ValueError(f"Invalid stance calibration temp={t!r} (must be finite and > 0).")
                    if not math.isfinite(b):
                        raise ValueError(f"Invalid stance calibration bias={b!r} (must be finite).")
                    return 1.0 / t, b, 1.0 / t, 0.0
        return 1.0, 0.0, 1.0, 0.0

    @classmethod
    def from_pretrained(
        cls,
        ckpt_dir: str | Path,
        *,
        base_model_id: str | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | str = torch.bfloat16,
        max_item_tokens: int = 2048,
        max_header_tokens: int = 512,
        immutable_header: bool | None = None,
        local_files_only: bool = False,
        attention_backend: str = "auto",
        verify_checksums: bool = True,
        role_binder: str = "auto",
        role_binder_mode: str | None = None,
    ) -> "Weave":
        """Load a validated Weave v0.1 or v0.2 checkpoint from a local folder or HuggingFace Hub repo ID.

        Keeps the Qwen3 backbone in `dtype` (BF16 on CUDA/MPS, FP32 on CPU) while preserving FP32
        precision on relational heads, buffers, cross-attention gates, and adapters.
        """
        if isinstance(dtype, str):
            _dtype_aliases = {
                "bf16": torch.bfloat16,
                "bfloat16": torch.bfloat16,
                "fp16": torch.float16,
                "float16": torch.float16,
                "fp32": torch.float32,
                "float32": torch.float32,
            }
            _dt_key = dtype.strip().lower()
            if _dt_key not in _dtype_aliases:
                raise ValueError(f"Unsupported dtype={dtype!r}; expected a torch.dtype or one of {sorted(_dtype_aliases)}.")
            dtype = _dtype_aliases[_dt_key]
        eff_rb_req = _resolve_role_binder_load_mode(role_binder, role_binder_mode)
        ckpt = Path(ckpt_dir)
        from_hf_snapshot = False
        if not ckpt.exists():
            from huggingface_hub import snapshot_download

            ckpt = Path(snapshot_download(repo_id=str(ckpt_dir), local_files_only=local_files_only))
            from_hf_snapshot = True

        if (ckpt / V02_MANIFEST_FILENAME).is_file():
            return cls._from_pretrained_v02(
                ckpt,
                base_model_id=base_model_id,
                device=device,
                dtype=dtype,
                max_item_tokens=max_item_tokens,
                max_header_tokens=max_header_tokens,
                immutable_header=immutable_header,
                local_files_only=local_files_only,
                attention_backend=attention_backend,
                verify_checksums=verify_checksums,
                from_hf_snapshot=from_hf_snapshot,
                role_binder=eff_rb_req,
            )

        if eff_rb_req in ("required", "calibrated"):
            raise FileNotFoundError(
                f"role_binder={eff_rb_req!r} requested, but checkpoint {ckpt} has no v0.2 manifest or role binder sidecar."
            )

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
                eng.verb_calibration = _validate_verb_calibration(vc)
            except ValueError:
                raise
            except Exception as exc:
                raise RuntimeError(f"Failed to parse {vcal_path}: {exc}") from exc
        return eng

    @classmethod
    def _from_pretrained_v02(
        cls,
        ckpt: Path,
        *,
        base_model_id: str | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        max_item_tokens: int = 2048,
        max_header_tokens: int = 512,
        immutable_header: bool | None = None,
        local_files_only: bool = False,
        attention_backend: str = "auto",
        verify_checksums: bool = True,
        from_hf_snapshot: bool = False,
        role_binder: str = "auto",
    ) -> "Weave":
        eff_rb_req = _resolve_role_binder_load_mode(role_binder)
        manifest, captured_bytes, pinned_root = _validate_and_capture_v02_export_manifest(
            ckpt,
            verify_checksums=verify_checksums,
            allow_hf_blobs=from_hf_snapshot,
        )
        pinned_root_inode = _stat_dir_inode(pinned_root)
        is_v2 = manifest.get("format_version") == V02_EXPORT_FORMAT_VERSION_V2
        artifacts = manifest["artifacts"]
        bb_rel = _validate_v02_manifest_relpath(
            artifacts.get("backbone_dir") or "backbone",
            label=f"{V02_MANIFEST_FILENAME}.artifacts.backbone_dir",
        )
        head_rel = _validate_v02_manifest_relpath(
            artifacts.get("head_safetensors") or V02_HEAD_BUNDLE_FILENAME,
            label=f"{V02_MANIFEST_FILENAME}.artifacts.head_safetensors",
        )
        bb_dir = pinned_root / bb_rel
        head_path = pinned_root / head_rel
        if not (bb_dir / "config.json").is_file():
            raise FileNotFoundError(f"Incomplete Weave v0.2 checkpoint {pinned_root}: missing {bb_rel}/config.json")
        if not head_path.is_file():
            raise FileNotFoundError(f"Incomplete Weave v0.2 checkpoint {pinned_root}: missing {head_rel}")

        # Validate & construct optional CPU role binder handle BEFORE allocating GPU backbone weights
        rb_handle: _RoleBinderHandle | None = None
        rb_active_mode = "off"
        rb_policy: dict[str, Any] | None = None
        if "role_binder" in manifest:
            rb_desc = manifest["role_binder"]
            rb_rel = artifacts["role_binder_safetensors"]
            rb_cfg, rb_pol = validate_role_binder_descriptor(
                rb_desc,
                expected_parent_sha256=_compute_v02_parent_sha256(manifest),
                backbone_config=manifest.get("backbone_config"),
            )
            if eff_rb_req != "off":
                if base_model_id is not None:
                    raise ValueError(
                        "Cannot override base_model_id when a parent-bound edge role binder sidecar is active; "
                        "pass role_binder_mode='off' to disable the sidecar."
                    )
                rb_raw = captured_bytes.get(rb_rel)
                if rb_raw is None:
                    raise FileNotFoundError(f"Verified role binder bytes missing for {rb_rel!r}")
                rb_handle = _RoleBinderHandle.from_safetensors_bytes(
                    rb_raw,
                    rb_cfg,
                    gate_threshold=rb_pol["gate_threshold"],
                    require_positive_scale=False,
                )
                if rb_handle.num_tensors != int(rb_desc["num_tensors"]) or rb_handle.num_elements != int(
                    rb_desc["num_elements"]
                ):
                    raise ValueError(
                        f"Role binder sidecar tensor count mismatch: got ({rb_handle.num_tensors}, "
                        f"{rb_handle.num_elements}), manifest declared ({rb_desc['num_tensors']}, "
                        f"{rb_desc['num_elements']})."
                    )
                rb_active_mode = "calibrated"
                rb_policy = rb_pol
        elif eff_rb_req in ("required", "calibrated"):
            raise FileNotFoundError(
                f"role_binder={eff_rb_req!r} requested, but checkpoint {ckpt} does not declare a role binder sidecar."
            )

        cal_rel = artifacts.get("signed_calibration")
        cal_data: dict[str, Any] | None = None
        if cal_rel is not None:
            cal_canon = _validate_v02_manifest_relpath(
                cal_rel, label=f"{V02_MANIFEST_FILENAME}.artifacts.signed_calibration"
            )
            if cal_canon in captured_bytes:
                cal_raw = _loads_json_strict_no_dupes(captured_bytes[cal_canon], label=cal_canon)
            else:
                cal_path = pinned_root / cal_canon
                if not cal_path.is_file():
                    raise FileNotFoundError(f"Declared signed_calibration missing in {pinned_root}: {cal_canon}")
                cal_raw = _loads_json_strict_no_dupes(cal_path.read_bytes(), label=cal_canon)
            cal_data = _validate_calibration(cal_raw)
        elif not is_v2:
            legacy_cal = pinned_root / "signed_calibration.json"
            if legacy_cal.is_file():
                cal_data = _validate_calibration(json.loads(legacy_cal.read_text(encoding="utf-8")))

        vcal_rel = artifacts.get("verb_calibration")
        vcal_data: dict[str, dict[str, Any]] | None = None
        if vcal_rel is not None:
            vcal_canon = _validate_v02_manifest_relpath(
                vcal_rel, label=f"{V02_MANIFEST_FILENAME}.artifacts.verb_calibration"
            )
            if vcal_canon in captured_bytes:
                vcal_raw = _loads_json_strict_no_dupes(captured_bytes[vcal_canon], label=vcal_canon)
            else:
                vcal_path = pinned_root / vcal_canon
                if not vcal_path.is_file():
                    raise FileNotFoundError(f"Declared verb_calibration missing in {pinned_root}: {vcal_canon}")
                vcal_raw = _loads_json_strict_no_dupes(vcal_path.read_bytes(), label=vcal_canon)
            vcal_data = _validate_verb_calibration(vcal_raw)
        elif not is_v2:
            legacy_vcal = pinned_root / "verb_calibration.json"
            if legacy_vcal.exists():
                try:
                    vc = json.loads(legacy_vcal.read_text(encoding="utf-8"))
                    vcal_data = _validate_verb_calibration(vc)
                except ValueError:
                    raise
                except Exception as exc:
                    raise RuntimeError(f"Failed to parse {legacy_vcal}: {exc}") from exc

        dev = torch.device(device) if device is not None else _default_device()
        if dev.type == "cpu" and dtype == torch.bfloat16:
            dtype = torch.float32

        has_declared_sidecar = "role_binder" in manifest
        if has_declared_sidecar and base_model_id is None:
            # Materialize verified tokenizer bytes into an isolated temp dir & load backbone
            # strictly from verified in-memory shard bytes so in-place post-hash mutations are impossible!
            bb_prefix = f"{bb_rel}/"
            with tempfile.TemporaryDirectory(prefix="weave_v02_tok_") as tmp_tok_dir:
                tmp_tok_root = Path(tmp_tok_dir)
                wrote_tok = False
                for rel_k, raw_b in list(captured_bytes.items()):
                    if not rel_k.startswith(bb_prefix) or rel_k.endswith(".safetensors"):
                        continue
                    sub_rel = rel_k[len(bb_prefix) :]
                    dst_p = tmp_tok_root / sub_rel
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    dst_p.write_bytes(raw_b)
                    wrote_tok = True
                if not wrote_tok:
                    raise FileNotFoundError(
                        f"Missing verified tokenizer files under {bb_rel!r} for sidecar-enabled checkpoint."
                    )
                tokenizer = AutoTokenizer.from_pretrained(tmp_tok_root, local_files_only=True)
            base = _load_v02_backbone_from_verified_bytes(
                bb_rel=bb_rel,
                verified_bytes=captured_bytes,
                dtype=dtype,
            )
        else:
            backbone_source: str | Path = base_model_id if base_model_id is not None else bb_dir
            tok_has_local = bb_dir.is_dir() and any(
                (bb_dir / fn).is_file()
                for fn in ("tokenizer_config.json", "tokenizer.json", "vocab.json")
            )
            tokenizer_source: str | Path = (
                base_model_id
                if base_model_id is not None
                else (bb_dir if tok_has_local else "Qwen/Qwen3-Embedding-8B")
            )
            tok_local_only = bool(local_files_only or (base_model_id is None and tok_has_local))
            bb_local_only = bool(local_files_only or (base_model_id is None and bb_dir.is_dir()))
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, local_files_only=tok_local_only)
            base = AutoModel.from_pretrained(backbone_source, dtype=dtype, local_files_only=bb_local_only)
        if _stat_dir_inode(pinned_root) != pinned_root_inode:
            raise RuntimeError(
                f"Pinned checkpoint directory inode changed concurrently during backbone load: {pinned_root}"
            )

        wcfg_raw = dict(manifest.get("weave_config") or {})
        cfg_kwargs = {k: v for k, v in wcfg_raw.items() if k in WeaveConfig.__dataclass_fields__}
        cfg_kwargs.setdefault("hidden_size", int(base.config.hidden_size))
        cfg_kwargs["dropout"] = 0.0
        cfg = WeaveConfig(**cfg_kwargs)
        model = WeaveModel(base, cfg, patch_backbone=True)

        if head_rel in captured_bytes:
            raw_head_state = safetensors_load_bytes(captured_bytes[head_rel])
        else:
            raw_head_state = safetensors_load(str(head_path))
        head_state: dict[str, torch.Tensor] = {}
        for raw_k, raw_v in raw_head_state.items():
            nk = normalize_v02_head_key(raw_k)
            if nk in head_state:
                raise RuntimeError("Duplicate normalized parameter key in v0.2 head bundle.")
            head_state[nk] = raw_v

        arch_flags = resolve_v02_architecture_flags(manifest.get("architecture_flags"), set(head_state.keys()))
        v02_runtime = attach_v02_modules(
            model,
            arch_flags,
            role_binder=rb_handle,
            role_binder_policy=rb_policy,
        )

        own_tensors: dict[str, torch.Tensor] = {}
        for pname, p in model.named_parameters():
            own_tensors[pname] = p
        for bname, buf in model.named_buffers():
            own_tensors[bname] = buf

        expected_head = {
            name
            for name in own_tensors
            if (not name.startswith("backbone.") or is_custom_weave_backbone_param(name))
        }
        missing_head = sorted(expected_head - set(head_state.keys()))
        unexpected_head = sorted(set(head_state.keys()) - expected_head)
        if missing_head or unexpected_head:
            raise RuntimeError(
                f"v0.2 head checkpoint inventory mismatch: "
                f"missing={len(missing_head)}, unexpected={len(unexpected_head)}"
            )
        for k, v in head_state.items():
            dst = own_tensors[k]
            if dst.shape != v.shape:
                raise RuntimeError(
                    f"v0.2 head shape mismatch: checkpoint {tuple(v.shape)} != model {tuple(dst.shape)}"
                )
        with torch.no_grad():
            for k, v in head_state.items():
                dst = own_tensors[k]
                dst.copy_(v.to(dtype=dst.dtype))

        model.to(dev)
        for name, p in model.named_parameters():
            if p.is_floating_point() and (not name.startswith("backbone.") or is_custom_weave_backbone_param(name)):
                p.data = p.data.float()
        for name, buf in model.named_buffers():
            if buf.is_floating_point() and not name.startswith("backbone."):
                buf.data = buf.data.float()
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
            raise ValueError(
                f"Unknown attention_backend {backend!r}; expected 'auto', 'flex', 'fast_dense', or 'reference'."
            )

        eng = cls(
            model=model,
            tokenizer=tokenizer,
            device=dev,
            max_item_tokens=max_item_tokens,
            max_header_tokens=max_header_tokens,
            immutable_header=immutable_header,
        )
        eng._v02_runtime = v02_runtime
        eng._v02_manifest = manifest
        eng._v02_eval_pair_recycles = int(arch_flags["pair_recycles"]) if arch_flags["use_refinement"] else 1
        eng._role_binder_mode = rb_active_mode
        eng._role_binder_policy = rb_policy
        eng.signed_calibration = cal_data
        eng.verb_calibration = vcal_data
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
            with preserve_backend_tokenizer_state(self.tokenizer):
                enc = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=min(512, self.max_item_tokens),
                    return_tensors="pt",
                )
            input_ids = enc["input_ids"].to(self.device)
            attn_mask = enc["attention_mask"].to(self.device)
            lock_ctx = (
                self._v02_runtime._forward_lock
                if self._v02_runtime is not None
                else contextlib.nullcontext()
            )
            with lock_ctx:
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
        pair_recycles: int | None = None,
    ) -> tuple[dict[str, Any], int]:
        if self._v02_runtime is None:
            return self._run_packed_batch(
                [block],
                steps=steps,
                enable_latent_loop=enable_latent_loop,
                enable_matrix_recycle=enable_matrix_recycle,
            )
        return self._run_packed_batch(
            [block],
            steps=steps,
            enable_latent_loop=enable_latent_loop,
            enable_matrix_recycle=enable_matrix_recycle,
            pair_recycles=pair_recycles,
        )

    @torch.no_grad()
    def _run_packed_batch(
        self,
        blocks: list[dict[str, Any]],
        *,
        steps: int,
        enable_latent_loop: bool,
        enable_matrix_recycle: bool,
        pair_recycles: int | None = None,
    ) -> tuple[dict[str, Any], int]:
        if self._v02_runtime is None:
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

        tctx = _WEAVE_V02_RUN_CTX.get()
        ctx_is_dag = bool(tctx.get("is_dag", False)) if tctx else False
        raw_logits_for_tiling = bool(tctx.get("raw_edge_logits_for_tiling", False)) if tctx else False
        eff_steps = int(tctx["k_steps"]) if (tctx and tctx.get("k_steps") is not None) else int(steps)
        requested_pair_recycles = (
            pair_recycles
            if pair_recycles is not None
            else (tctx.get("pair_recycles") if tctx else None)
        )

        eff_blocks: list[dict[str, Any]] = []
        dag_bools: list[bool] = []
        for blk in blocks:
            if "is_dag" in blk:
                blk_dag = verify_and_normalize_dag_flag(blk)
                eff_blocks.append(blk)
            elif str(blk.get("mode", "")) == "edge" and ctx_is_dag:
                blk_dag = True
                eff_blocks.append({**blk, "is_dag": True})
            else:
                blk_dag = False
                eff_blocks.append(blk)
            dag_bools.append(blk_dag)

        eff_blocks, n_ev_compressed = apply_evidence_preservation_to_blocks(
            eff_blocks,
            self.tokenizer,
            self.max_item_tokens,
            prefix_tokens=24,
            separator=" ... ",
            enabled=True,
        )
        packed = pack_relational_blocks(
            self.tokenizer,
            eff_blocks,
            max_header_tokens=getattr(self, "max_header_tokens", 512),
            max_item_tokens=self.max_item_tokens,
            pool_token_id=self.pool_token_id,
        ).to(self.device)
        if getattr(self.model, "_use_flex_attention", False) and self.device.type == "cuda":
            pad_id = getattr(self.tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = self.pool_token_id if self.pool_token_id is not None else 0
            packed = _pad_batch_for_flex(packed, int(pad_id))

        is_dag_flags = torch.tensor(dag_bools, dtype=torch.bool, device=self.device)
        eff_k = max(1, int(eff_steps))
        effective_pair_recycles = (
            max(1, min(8, int(requested_pair_recycles if requested_pair_recycles is not None else self._v02_eval_pair_recycles)))
            if self._v02_runtime.use_refinement
            else 1
        )
        raw_modes = {
            ("signed_edge" if str(blk.get("mode", "")).strip() == "stance" else str(blk.get("mode", "")).strip())
            for blk in eff_blocks
        }
        active_verb: str | None = None
        if len(raw_modes) == 1:
            sole_mode = next(iter(raw_modes))
            if sole_mode in ("same", "link", "order", "edge", "signed_edge"):
                active_verb = sole_mode

        ctx_rb_elig = bool(tctx.get("role_binding_eligible", False)) if tctx else False
        use_rb_for_batch = False
        if (
            ctx_rb_elig
            and self.has_role_binder
            and self._role_binder_mode == "calibrated"
            and active_verb == "edge"
            and eff_k == 1
        ):
            if int(n_ev_compressed) > 0 or int(packed.n_truncated_items) > 0 or int(packed.n_truncated_headers) > 0:
                self._last_role_binder_bypass_reason = "truncated_or_compressed"
            else:
                pol_max_tok = (
                    int(self._role_binder_policy["max_item_tokens"])
                    if isinstance(self._role_binder_policy, Mapping)
                    and self._role_binder_policy.get("max_item_tokens") is not None
                    else None
                )
                if pol_max_tok is None:
                    use_rb_for_batch = True
                else:
                    seg_cpu = packed.segment_ids.detach().cpu()
                    imask_cpu = packed.item_mask.detach().cpu()
                    within_cap = True
                    for b_i in range(int(seg_cpu.shape[0])):
                        sb = seg_cpu[b_i]
                        for it_i in range(int(imask_cpu.shape[1])):
                            if bool(imask_cpu[b_i, it_i].item()):
                                # Subtract 1 for the trailing pool token so exact-cap items are eligible
                                content_len = max(0, int((sb == (it_i + 1)).sum().item()) - 1)
                                if content_len > pol_max_tok:
                                    within_cap = False
                                    break
                        if not within_cap:
                            break
                    if within_cap:
                        use_rb_for_batch = True
                    else:
                        self._last_role_binder_bypass_reason = "item_exceeds_policy_token_cap"

        res = self._v02_runtime.forward_packed_v02(
            packed,
            is_dag_flags=is_dag_flags,
            k_bb=eff_k,
            k_pf=1,
            enable_latent_loop=bool(enable_latent_loop or (eff_k > 1)),
            enable_matrix_recycle=bool(
                enable_matrix_recycle or self._v02_runtime.use_refinement or (eff_k > 1)
            ),
            pair_recycles=effective_pair_recycles,
            active_verb=active_verb,
            compute_cross_verb_heads=False,
            role_binding=use_rb_for_batch,
            role_binder_mode=self._role_binder_mode,
            role_binder_strict_finite=True,
        )
        out = res["final_out"]
        raw_edge_z = out["edge_z_cal"] if out.get("edge_z_cal") is not None else out.get("edge_logits")
        if raw_edge_z is not None:
            edge_dev = raw_edge_z.device
            on_mps = edge_dev.type == "mps"
            z_src = raw_edge_z.cpu() if on_mps else raw_edge_z
            dag_flags_work = is_dag_flags.cpu() if on_mps else is_dag_flags
            z_f = z_src.to(torch.float64)
            z_t = z_f.transpose(-1, -2)
            p_edge_64 = compute_deployed_edge_probs(z_f, dag_flags_work)
            out_dt = raw_edge_z.dtype if raw_edge_z.is_floating_point() else torch.float32
            p_edge_out = p_edge_64.to(dtype=out_dt)
            half_out = torch.tensor(0.5, dtype=out_dt, device=z_f.device)
            zero_out = torch.tensor(0.0, dtype=out_dt, device=z_f.device)
            one_out = torch.tensor(1.0, dtype=out_dt, device=z_f.device)
            sub_half_out = torch.nextafter(half_out, zero_out)
            sup_half_out = torch.nextafter(half_out, one_out)
            dag_mask = dag_flags_work.to(device=z_f.device, dtype=torch.bool).view(-1, 1, 1)
            both_fin = torch.isfinite(z_f) & torch.isfinite(z_t)
            win_dag_64 = (z_f > z_t) & (p_edge_64 > 0.5)
            p_dag_preserved = torch.where(
                both_fin & (~win_dag_64) & (p_edge_out >= half_out),
                sub_half_out,
                torch.where(
                    both_fin & win_dag_64 & (p_edge_out <= half_out),
                    sup_half_out,
                    p_edge_out,
                ),
            )
            fin_z = torch.isfinite(z_f)
            win_sig_64 = p_edge_64 > 0.5
            p_sig_preserved = torch.where(
                fin_z & (~win_sig_64) & (p_edge_out >= half_out),
                sub_half_out,
                torch.where(
                    fin_z & win_sig_64 & (p_edge_out <= half_out),
                    sup_half_out,
                    p_edge_out,
                ),
            )
            p_preserved = torch.where(dag_mask, p_dag_preserved, p_sig_preserved)
            out["edge_probs"] = p_preserved.to(device=edge_dev) if on_mps else p_preserved
            out["edge_probs_fp64"] = p_edge_64
            if raw_logits_for_tiling:
                out["edge_logits"] = raw_edge_z
                out["edge_logits_fp64"] = z_f
            elif bool(dag_flags_work.any().item()):
                ell_dag = z_f - torch.nn.functional.softplus(z_t)
                neg_eps = torch.tensor(float(np.nextafter(0.0, -1.0)), dtype=torch.float64, device=z_f.device)
                ell_dag = torch.where(both_fin & (z_f <= z_t), torch.minimum(ell_dag, neg_eps), ell_dag)
                ell_full64 = torch.where(dag_mask, ell_dag, z_f)
                out["edge_logits_fp64"] = ell_full64
                ell_out = ell_full64.to(dtype=raw_edge_z.dtype)
                out["edge_logits"] = ell_out.to(device=edge_dev) if on_mps else ell_out
            else:
                out["edge_logits"] = raw_edge_z
                out["edge_logits_fp64"] = z_f
        return out, int(packed.n_truncated_items) + int(n_ev_compressed)

    def _apply_signed_calibration(
        self,
        pres_logits: np.ndarray,
        sign_logits: np.ndarray,
        n: int,
        calibrated: bool,
    ) -> np.ndarray:
        pl = pres_logits.astype(np.float64)
        sl = sign_logits.astype(np.float64)
        if calibrated:
            p_scale, p_bias, s_scale, s_bias = self._resolve_signed_cal_params(is_n2=(n == 2))
            if p_scale != 1.0 or p_bias != 0.0:
                pl = pl * p_scale + p_bias
            if s_scale != 1.0 or s_bias != 0.0:
                sl = sl * s_scale + s_bias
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
        is_equivalence: bool | None = None,
    ) -> Relation:
        n = len(items)
        if is_equivalence is None:
            eff_is_equiv = (not _is_non_equivalence_same_criterion(crit)) if self.is_v02 else True
        else:
            eff_is_equiv = bool(verify_and_normalize_dag_flag({"is_dag": is_equivalence}))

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
            np.fill_diagonal(matrix, 1.0 if eff_is_equiv else 0.0)
            for (i, j), p in scores.items():
                matrix[i, j] = p
                matrix[j, i] = p

        model_probs = [p for k, p in scores.items() if k not in forbidden and k not in forced and math.isfinite(p)]
        if precision is not None:
            if eff_is_equiv:
                thr, _ = calibrated_precision_threshold(model_probs, target_precision=precision, min_threshold=threshold)
            else:
                min_thr_strict = math.nextafter(float(threshold), math.inf) if float(threshold) < 1.0 else 1.0
                c_thr, c_exp = calibrated_precision_threshold(
                    model_probs, target_precision=precision, min_threshold=min_thr_strict
                )
                thr = (
                    max(float(threshold), math.nextafter(float(c_thr), -math.inf))
                    if c_exp is not None
                    else float(c_thr)
                )
        else:
            thr = float(threshold)

        if eff_is_equiv:
            candidates = sorted(
                [
                    (i, j, p)
                    for (i, j), p in scores.items()
                    if (i, j) not in forbidden and math.isfinite(p) and (p >= thr or (i, j) in forced)
                ],
                key=lambda x: -x[2],
            )
            kept, raw_clusters = _cluster_from_pairs(n, candidates, forced, forbidden, scores=scores, threshold=thr)
            clusters = [[ids[idx] for idx in grp] for grp in raw_clusters]
        else:
            if forced & forbidden:
                raise ValueError("Contradictory confirmed same/not-same examples.")
            kept = sorted(
                [
                    (i, j, p)
                    for (i, j), p in scores.items()
                    if (i, j) not in forbidden and math.isfinite(p) and (p > thr or (i, j) in forced)
                ],
                key=lambda x: -x[2],
            )
            clusters = []
        exp_prec = float(np.mean([p for _, _, p in kept])) if kept else None

        pairs = [
            {"a": ids[i], "b": ids[j], "p": float(p), "a_text": items[i], "b_text": items[j]}
            for i, j, p in kept
        ]
        review_lo = max(0.15, thr - 0.35)
        review_raw = sorted(
            [
                (i, j, p)
                for (i, j), p in scores.items()
                if math.isfinite(p)
                and (review_lo <= p <= thr if not eff_is_equiv else review_lo <= p < thr)
                and (i, j) not in forced
                and (i, j) not in forbidden
            ],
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
                is_equivalence=eff_is_equiv,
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
        is_equivalence: bool | None = None,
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
        if is_equivalence is None:
            eff_is_equiv = (not _is_non_equivalence_same_criterion(crit)) if self.is_v02 else True
        else:
            eff_is_equiv = bool(verify_and_normalize_dag_flag({"is_dag": is_equivalence}))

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
                calibrated=calibrated,
                block_size=block_size,
                max_native_tokens=max_native_tokens,
                n_passes=n_passes,
                progress=progress,
                is_equivalence=eff_is_equiv,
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
            is_equivalence=eff_is_equiv,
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
        decode: str = "partial",
    ) -> Relation:
        eff_decode = _validate_link_decode(decode)
        if precision is not None and eff_decode == "full":
            raise ValueError("precision target cannot be combined with decode='full'.")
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
            assign_thr = float(threshold)
            min_prob: float | None = thr
        else:
            thr = float(threshold)
            assign_thr = thr
            min_prob = None

        chosen = _solve_link_assignment(
            matrix,
            p_unm_l,
            cardinality,
            assign_thr,
            forced_pairs,
            forbidden,
            decode=eff_decode,
            p_unm_r=p_unm_r,
            min_prob=min_prob,
        )
        exp_prec = float(np.mean([p for _, _, p in chosen])) if chosen else None
        matched_l = {i for i, _, _ in chosen}
        matched_r = {j for _, j, _ in chosen}
        chosen_set = {(i, j) for i, j, _ in chosen}

        pairs = [
            {"a": l_ids[i], "b": r_ids[j], "p": float(p), "a_text": l_items[i], "b_text": r_items[j]}
            for i, j, p in chosen
        ]
        review_lo = max(0.15, thr - 0.35)
        ii, jj = np.where(model_obs_mask & (matrix >= review_lo) & (matrix < thr))
        rev_cands = sorted(
            [(int(i), int(j), float(matrix[i, j])) for i, j in zip(ii, jj) if (int(i), int(j)) not in chosen_set],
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
                decode=eff_decode,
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
        decode: str = "partial",
        block_size: int = 200,
        max_native_tokens: int | None = None,
        n_passes: int = 3,
        progress: ProgressFn | None = None,
    ) -> Relation:
        """Match rows between `left` and `right` (`1:1` Choo-Siow, `n:1`, or `n:m`), leaving non-matches unmatched.

        `decode` controls assignment decoding:
          - `"partial"` (default): open-world decoding with outside-option abstention and thresholding.
          - `"full"`: closed-world maximum-cardinality assignment over observed eligible pairs.
          - `"scores"`: return calibrated matrices and unmatched marginals without hard assignments.

        Use `cardinality="n:1"` when each left item maps to at most one primary right source (preserves
        per-row ranking monotonically with raw scores without penalizing shared hub/parent right nodes).
        """
        t0 = time.perf_counter()
        eff_max_tokens = _default_max_native_tokens(self.device) if max_native_tokens is None else int(max_native_tokens)
        eff_in_strategy = _validate_strategy(strategy)
        eff_decode = _validate_link_decode(decode)
        thr_v = _validate_prob_param("threshold", threshold)
        prec_v = _validate_prob_param("precision", precision, strict_lo=True)
        steps, lat, rec = _resolve_mode(mode, self.model)
        if cardinality not in ("1:1", "n:1", "n:m"):
            raise ValueError(f"Unknown cardinality {cardinality!r}; expected '1:1', 'n:1', or 'n:m'.")
        if eff_decode == "full" and cardinality == "n:m":
            raise ValueError("decode='full' is only supported for cardinality='1:1' or 'n:1'.")
        if prec_v is not None and eff_decode == "full":
            raise ValueError("precision target cannot be combined with decode='full'.")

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
                calibrated=calibrated,
                bidirectional=bidirectional,
                decode=eff_decode,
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
                decode=eff_decode,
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
            decode=eff_decode,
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
        calibrated: bool = True,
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

        vc_ord = self.verb_calibration.get("order") if (calibrated and self.verb_calibration) else None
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
                calibrated=calibrated,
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
        is_dag: bool | None = None,
    ) -> Relation:
        tctx = _WEAVE_V02_RUN_CTX.get()
        if is_dag is None:
            eff_is_dag = bool(tctx.get("is_dag", False)) if tctx else False
        else:
            eff_is_dag = bool(is_dag)
        n = len(items)

        if not eff_is_dag and not self.is_v02:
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
        else:
            confirmed = {}
            if hard_clamp and hints:
                for gi, gj, h in hints:
                    if 0 <= gi < n and 0 <= gj < n and gi != gj:
                        confirmed[(gi, gj)] = h
                if eff_is_dag:
                    for (gi, gj), h in list(confirmed.items()):
                        if h == HINT_YES:
                            if confirmed.get((gj, gi)) == HINT_YES:
                                raise ValueError(
                                    f"Contradictory opposing positive DAG hints on ({gi}, {gj}) and ({gj}, {gi})"
                                )
                            confirmed[(gj, gi)] = HINT_NO

            z_mat = np.full((n, n), -40.0, dtype=np.float64)
            obs_mask = np.zeros((n, n), dtype=bool)
            for (gi, gj), val in logit_means.items():
                if 0 <= gi < n and 0 <= gj < n and gi != gj:
                    z_mat[gi, gj] = float(val)
                    obs_mask[gi, gj] = True

            if eff_is_dag:
                p_full = compute_deployed_edge_probs(
                    torch.as_tensor(z_mat, dtype=torch.float64), is_dag=True
                ).cpu().numpy()
                ell_full = dag_marginal_logits_fp64(z_mat)
            else:
                fin_z = np.isfinite(z_mat)
                safe_z = np.clip(np.where(fin_z, z_mat, 0.0), -40.0, 40.0)
                p_full = np.where(fin_z, 1.0 / (1.0 + np.exp(-safe_z)), np.nan)
                ell_full = z_mat.copy()

            probs_map = {}
            for (gi, gj) in logit_means:
                if 0 <= gi < n and 0 <= gj < n and gi != gj:
                    probs_map[(gi, gj)] = float(p_full[gi, gj])
            for (gi, gj), h in confirmed.items():
                if h == HINT_YES:
                    probs_map[(gi, gj)] = 1.0
                elif h == HINT_NO:
                    probs_map[(gi, gj)] = 0.0

            matrix = np.full((n, n), np.nan, dtype=np.float32) if n <= 1024 else None
            if matrix is not None:
                sub_half_f32 = np.nextafter(np.float32(0.5), np.float32(0.0))
                sup_half_f32 = np.nextafter(np.float32(0.5), np.float32(1.0))
                for (gi, gj), p_val in probs_map.items():
                    if not math.isfinite(p_val):
                        matrix[gi, gj] = np.float32(p_val)
                    else:
                        p32 = np.float32(p_val)
                        if (gi, gj) not in confirmed:
                            if (
                                eff_is_dag
                                and math.isfinite(float(z_mat[gi, gj]))
                                and math.isfinite(float(z_mat[gj, gi]))
                            ):
                                z_ij_v = float(z_mat[gi, gj])
                                z_ji_v = float(z_mat[gj, gi])
                                win_dag = (z_ij_v > z_ji_v) and (p_val > 0.5)
                                if (not win_dag) and p32 >= np.float32(0.5):
                                    p32 = sub_half_f32
                                elif win_dag and p32 <= np.float32(0.5):
                                    p32 = sup_half_f32
                            elif not eff_is_dag:
                                win_sig = p_val > 0.5
                                if win_sig and p32 <= np.float32(0.5):
                                    p32 = sup_half_f32
                                elif (not win_sig) and p32 >= np.float32(0.5):
                                    p32 = sub_half_f32
                        matrix[gi, gj] = p32

            if eff_is_dag:
                model_probs = [
                    p
                    for (gi, gj), p in probs_map.items()
                    if (gi, gj) not in confirmed
                    and math.isfinite(p)
                    and math.isfinite(float(z_mat[gi, gj]))
                    and math.isfinite(float(z_mat[gj, gi]))
                    and (float(z_mat[gi, gj]) > float(z_mat[gj, gi]))
                ]
            else:
                model_probs = [p for k, p in probs_map.items() if k not in confirmed and math.isfinite(p)]
            if precision is not None:
                min_thr_strict = math.nextafter(float(threshold), math.inf) if float(threshold) < 1.0 else 1.0
                c_thr, c_exp = calibrated_precision_threshold(
                    model_probs, target_precision=precision, min_threshold=min_thr_strict
                )
                if c_exp is not None:
                    thr = max(float(threshold), math.nextafter(float(c_thr), -math.inf))
                else:
                    thr = float(c_thr)
            else:
                thr = float(threshold)

            pairs = []
            review = []
            rev_lo = max(0.15, thr - 0.30)
            for (gi, gj), p_val in probs_map.items():
                ch = confirmed.get((gi, gj))
                if ch == HINT_NO:
                    continue
                if ch == HINT_YES:
                    pairs.append({"a": ids[gi], "b": ids[gj], "p": 1.0, "a_text": items[gi], "b_text": items[gj]})
                    continue
                if not math.isfinite(p_val):
                    continue
                if eff_is_dag:
                    z_ij = float(z_mat[gi, gj])
                    z_ji = float(z_mat[gj, gi])
                    if not (math.isfinite(z_ij) and math.isfinite(z_ji)):
                        continue
                    if (z_ij > z_ji) and (p_val > thr):
                        pairs.append({"a": ids[gi], "b": ids[gj], "p": p_val, "a_text": items[gi], "b_text": items[gj]})
                    elif rev_lo <= p_val <= thr:
                        review.append(
                            {"a": ids[gi], "b": ids[gj], "p": p_val, "a_text": items[gi], "b_text": items[gj], "label": ""}
                        )
                else:
                    if p_val > thr:
                        pairs.append({"a": ids[gi], "b": ids[gj], "p": p_val, "a_text": items[gi], "b_text": items[gj]})
                    elif rev_lo <= p_val <= thr:
                        review.append(
                            {"a": ids[gi], "b": ids[gj], "p": p_val, "a_text": items[gi], "b_text": items[gj], "label": ""}
                        )
            pairs.sort(key=lambda e: -e["p"])
            review.sort(key=lambda e: abs(e["p"] - 0.5))
            exp_prec = float(np.mean([e["p"] for e in pairs])) if pairs else None
            total_p = n * (n - 1)
            coverage = (len(logit_means) / total_p) if total_p > 0 else 1.0

            if tctx is not None:
                probs_fp64 = np.where(obs_mask, p_full, 0.0)
                logits_fp64 = np.where(obs_mask, ell_full, 0.0)
                for (gi, gj), h in confirmed.items():
                    if h == HINT_YES:
                        probs_fp64[gi, gj] = 1.0
                    elif h == HINT_NO:
                        probs_fp64[gi, gj] = 0.0
                np.fill_diagonal(probs_fp64, 0.0)
                np.fill_diagonal(logits_fp64, 0.0)
                tctx["last_edge_probs"] = probs_fp64
                tctx["last_edge_logits"] = logits_fp64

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
                is_dag=eff_is_dag,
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
        is_dag: bool = False,
        role_binding: bool | None = None,
    ) -> Relation:
        """Predict an asymmetric directed graph (`A -> B`) under `criterion` (or `examples`)."""
        t0 = time.perf_counter()
        eff_is_dag = verify_and_normalize_dag_flag({"mode": "edge", "is_dag": is_dag})
        thr_v = _validate_prob_param("threshold", threshold)
        prec_v = _validate_prob_param("precision", precision, strict_lo=True)

        if role_binding is True and not self.has_role_binder:
            raise RuntimeError(
                "role_binding=True requested, but no edge role binder sidecar is loaded on this Weave instance."
            )
        if role_binding is not None:
            eff_role_binding = bool(role_binding)
        else:
            eff_role_binding = bool(
                self.has_role_binder
                and self._role_binder_mode == "calibrated"
                and isinstance(self._role_binder_policy, Mapping)
                and self._role_binder_policy.get("activation") == "automatic"
            )

        use_v02_edge_path = bool(self.is_v02 or eff_is_dag)
        prev_ctx = _WEAVE_V02_RUN_CTX.get()
        tok: contextvars.Token[dict[str, Any] | None] | None = None
        next_ctx: dict[str, Any] | None = None
        if use_v02_edge_path:
            next_ctx = dict(prev_ctx) if prev_ctx else {}
            next_ctx["is_dag"] = eff_is_dag
            next_ctx["raw_edge_logits_for_tiling"] = True
            next_ctx["role_binding_eligible"] = False
            tok = _WEAVE_V02_RUN_CTX.set(next_ctx)

        try:
            items, ids, rows, id_col, hints, crit, rooms, eff_strategy, steps, lat, rec = self._prepare_1side(
                "edge", data, criterion,
                on=on, id=id, examples=examples, mode=mode, strategy=strategy,
                block_size=block_size, max_native_tokens=max_native_tokens, n_passes=n_passes,
            )

            is_tiled = (eff_strategy != "native") or (len(rooms) != 1) or (len(rooms[0]) != len(items))
            mode_norm = str(mode).lower().strip()
            bb_param_dt = next(
                (p.dtype for p in self.model.backbone.parameters() if p.is_floating_point()),
                torch.float32,
            )
            precision_ok = True
            if self.device.type == "cuda":
                if bb_param_dt == torch.float16:
                    precision_ok = False
                elif bb_param_dt == torch.bfloat16 and not bool(torch.cuda.is_bf16_supported()):
                    precision_ok = False
            elif self.device.type not in ("cpu", "mps"):
                precision_ok = False

            bypass_reason: str | None = None
            if eff_role_binding and self.has_role_binder and self._role_binder_mode == "calibrated":
                if not eff_is_dag:
                    bypass_reason = "non_dag"
                elif eff_strategy != "native":
                    bypass_reason = f"non_native_strategy:{eff_strategy}"
                elif is_tiled:
                    bypass_reason = "tiled"
                elif len(hints) > 0:
                    bypass_reason = "hints_present"
                elif reverse_ensemble:
                    bypass_reason = "reverse_ensemble"
                elif steps != 1 or mode_norm != "fast":
                    bypass_reason = f"non_single_pass_mode:{mode_norm}"
                elif not precision_ok:
                    bypass_reason = f"unsupported_precision:{self.device.type}:{bb_param_dt}"
            self._last_role_binder_bypass_reason = bypass_reason
            if next_ctx is not None:
                next_ctx["role_binding_eligible"] = bool(
                    eff_role_binding
                    and self.has_role_binder
                    and self._role_binder_mode == "calibrated"
                    and bypass_reason is None
                )

            room_edge_logits: list[tuple[list[int], np.ndarray]] = []
            n_trunc = 0
            for r_idx, room in enumerate(rooms):
                lmap = {g: l for l, g in enumerate(room)}
                l_hints = [(lmap[i], lmap[j], h) for i, j, h in hints if i in lmap and j in lmap and i != j]
                blk: dict[str, Any] = {
                    "mode": "edge",
                    "criterion": crit,
                    "items": [items[g] for g in room],
                    "hints": l_hints,
                }
                if use_v02_edge_path:
                    blk["is_dag"] = eff_is_dag
                out, tr = self._run_packed(
                    blk,
                    steps=steps,
                    enable_latent_loop=lat,
                    enable_matrix_recycle=rec,
                )
                n_trunc += tr
                m = len(room)
                if use_v02_edge_path:
                    if "edge_logits" in out:
                        el = out["edge_logits"][0, :m, :m].detach().cpu().to(dtype=torch.float64).numpy()
                    else:
                        el = _probs_to_logits(out["edge_probs"][0, :m, :m].detach().float().cpu().numpy()).astype(np.float64)
                else:
                    if "edge_logits" in out:
                        el = out["edge_logits"][0, :m, :m].float().cpu().numpy()
                    else:
                        el = _probs_to_logits(out["edge_probs"][0, :m, :m].float().cpu().numpy()).astype(np.float32)
                if (
                    str(mode).lower().strip() == "auto"
                    and 3 <= m <= 200
                    and getattr(self.model, "loop_bridge", None) is not None
                    and np.all(np.isfinite(el))
                ):
                    if _room_edge_open_wedge_gap(el) > 0.08:
                        out_d, _ = self._run_packed(
                            blk,
                            steps=2,
                            enable_latent_loop=False,
                            enable_matrix_recycle=True,
                        )
                        if use_v02_edge_path:
                            el = (
                                out_d["edge_logits"][0, :m, :m].detach().cpu().to(dtype=torch.float64).numpy()
                                if "edge_logits" in out_d
                                else _probs_to_logits(out_d["edge_probs"][0, :m, :m].detach().float().cpu().numpy()).astype(np.float64)
                            )
                        else:
                            el = (
                                out_d["edge_logits"][0, :m, :m].float().cpu().numpy()
                                if "edge_logits" in out_d
                                else _probs_to_logits(out_d["edge_probs"][0, :m, :m].float().cpu().numpy()).astype(np.float32)
                            )
                if reverse_ensemble and m >= 2:
                    rev_hints = [(m - 1 - i, m - 1 - j, h) for i, j, h in l_hints]
                    rev_blk: dict[str, Any] = {
                        "mode": "edge",
                        "criterion": crit,
                        "items": [items[g] for g in reversed(room)],
                        "hints": rev_hints,
                    }
                    if use_v02_edge_path:
                        rev_blk["is_dag"] = eff_is_dag
                    out_r, tr_r = self._run_packed(
                        rev_blk,
                        steps=steps,
                        enable_latent_loop=lat,
                        enable_matrix_recycle=rec,
                    )
                    n_trunc += tr_r
                    if use_v02_edge_path:
                        el_r = (
                            out_r["edge_logits"][0, :m, :m].detach().cpu().to(dtype=torch.float64).numpy()
                            if "edge_logits" in out_r
                            else _probs_to_logits(out_r["edge_probs"][0, :m, :m].detach().float().cpu().numpy()).astype(np.float64)
                        )
                    else:
                        el_r = (
                            out_r["edge_logits"][0, :m, :m].float().cpu().numpy()
                            if "edge_logits" in out_r
                            else _probs_to_logits(out_r["edge_probs"][0, :m, :m].float().cpu().numpy()).astype(np.float32)
                        )
                    el = 0.5 * (el + el_r[::-1, ::-1])
                room_edge_logits.append((room, el))
                if progress:
                    progress(r_idx + 1, len(rooms))

            if use_v02_edge_path:
                z_agg, obs_mask = _aggregate_edge_tiles_preserve_nonfinite(len(items), room_edge_logits)
                obs_i, obs_j = np.nonzero(obs_mask)
                logit_means: dict[tuple[int, int], float] = {}
                for gi_v, gj_v in zip(obs_i.tolist(), obs_j.tolist()):
                    raw_v = float(z_agg[gi_v, gj_v])
                    if math.isfinite(raw_v):
                        logit_means[(gi_v, gj_v)] = self._calibrate_binary_logit(raw_v, "edge", calibrated=calibrated)
                    else:
                        logit_means[(gi_v, gj_v)] = raw_v
            else:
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
                    calibrated=calibrated,
                    reverse_ensemble=reverse_ensemble,
                    block_size=block_size,
                    max_native_tokens=max_native_tokens,
                    n_passes=n_passes,
                    progress=progress,
                    is_dag=eff_is_dag,
                    role_binding=role_binding,
                )

            rel = self._decode_edge(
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
                is_dag=eff_is_dag,
            )
            if prev_ctx is not None and next_ctx is not None:
                if "last_edge_probs" in next_ctx:
                    prev_ctx["last_edge_probs"] = next_ctx["last_edge_probs"]
                if "last_edge_logits" in next_ctx:
                    prev_ctx["last_edge_logits"] = next_ctx["last_edge_logits"]
            return rel
        finally:
            if tok is not None:
                _WEAVE_V02_RUN_CTX.reset(tok)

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
                        sub_ix = np.ix_(idx_c, idx_c)
                        off_diag = ~np.eye(mc, dtype=bool)
                        if mc <= 4:
                            # Prevent small topic clusters from collapsing engaged full-room pairs
                            # to neutral while preserving polarity refinements and neutral rescues.
                            obs_full = obs[sub_ix]
                            pl_full = pl_mat[sub_ix]
                            sl_full = sl_mat[sub_ix]
                            neutral_collapse = (
                                off_diag
                                & obs_full
                                & np.isfinite(pl_full)
                                & (pl_full > 0.0)
                                & ((~np.isfinite(pl_c)) | (pl_c <= 0.0))
                            )
                            pl_c = np.where(neutral_collapse, pl_full, pl_c)
                            sl_c = np.where(neutral_collapse & np.isfinite(sl_full), sl_full, sl_c)
                        pl_mat[sub_ix] = pl_c
                        sl_mat[sub_ix] = sl_c
                        obs[sub_ix] = off_diag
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
                ps2, pb2, ss2, sb2 = (
                    self._resolve_signed_cal_params(is_n2=True)
                    if calibrated
                    else (1.0, 0.0, 1.0, 0.0)
                )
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
                        pp_2 = float(1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, pm_2 * ps2 + pb2)))))
                        ps_2 = float(1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, sm_2 * ss2 + sb2)))))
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
        if self.is_v02:
            cache: dict[str, Any] = {}
        else:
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

        if (not self.is_v02) and n_all > 200:
            fn = getattr(self, idx_obj.verb)
            return (
                fn(all_items, idx_obj.criterion, mode=mode, threshold=threshold)
                if idx_obj.verb != "order"
                else fn(all_items, idx_obj.criterion, mode=mode)
            )

        if self.is_v02:
            fn = getattr(self, idx_obj.verb)
            if idx_obj._id_col is not None or all_ids != list(range(n_all)):
                id_key = idx_obj._id_col or "_weave_id"
                text_key = "_weave_text" if id_key != "_weave_text" else "_weave_item_text"
                data_in: Any = [{id_key: aid, text_key: txt} for aid, txt in zip(all_ids, all_items)]
                kw_in: dict[str, Any] = {"on": text_key, "id": id_key, "mode": mode}
                if idx_obj.verb != "order":
                    kw_in["threshold"] = threshold
                rel = fn(data_in, idx_obj.criterion, **kw_in)
                rel._rows = None
                rel._id_col = idx_obj._id_col
                return rel
            kw_in = {"mode": mode}
            if idx_obj.verb != "order":
                kw_in["threshold"] = threshold
            return fn(all_items, idx_obj.criterion, **kw_in)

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

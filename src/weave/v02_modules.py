"""Inference modules and forward runtime for Weave-8B v0.2 checkpoints.

All parameter and buffer names match the canonical `weave_v02_head.safetensors`
bundle layout so exported v0.2 artifacts load strictly with zero key remapping
ambiguity and exact numerical parity.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
import inspect
import math
import os
import threading
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .edge_role_binder import ROLE_BINDER_FILENAME, _PackedRoleCapture, _RoleBinderHandle
from .model import WeaveModel, choo_siow_log_matching

# ---------------------------------------------------------------------------
# Public Constants & Shared FP32 / DAG Helpers
# ---------------------------------------------------------------------------

V02_EXPORT_FORMAT_VERSION = "weave_v02_hf_export_v2"
V02_EXPORT_FORMAT_VERSION_V2 = V02_EXPORT_FORMAT_VERSION
V02_SUPPORTED_EXPORT_FORMAT_VERSIONS: frozenset[str] = frozenset({V02_EXPORT_FORMAT_VERSION})
V02_MANIFEST_FILENAME = "weave_v02_manifest.json"
V02_HEAD_BUNDLE_FILENAME = "weave_v02_head.safetensors"
V02_ROLE_BINDER_FILENAME = ROLE_BINDER_FILENAME
V02_LICENSE_FILENAME = "LICENSE"
V02_NUM_VERBS = 5

RELATION_BRANCH_NAMES: tuple[str, ...] = ("role", "same", "triangle", "applicability")

CUSTOM_BACKBONE_GATE_TAGS: tuple[str, ...] = (
    "weave_cross_gate",
    "weave_null_key",
    "weave_ssmax_scale",
    "weave_len_bias",
    "weave_null_cnt",
    "weave_null_bias",
)


def is_custom_weave_backbone_param(name: str) -> bool:
    """Return True if `name` is one of Weave's custom backbone gate/sink parameters."""
    return any(tag in name for tag in CUSTOM_BACKBONE_GATE_TAGS)


def normalize_v02_head_key(raw_key: str) -> str:
    """Normalize v0.2 head safetensors tensor keys onto `WeaveModel`'s state_dict namespace."""
    clean = raw_key.removeprefix("weave_model.")
    return clean.replace("backbone.base_model.model.", "backbone.")


def _fp32_autocast(device: torch.device) -> torch.amp.autocast:
    dev_type = device.type if device.type in ("cuda", "cpu", "mps", "xpu", "hpu") else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


class RMSNorm(nn.Module):
    """Float32-safe Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        with _fp32_autocast(x.device):
            xf = x.float()
            rms = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
            out = xf * rms * self.weight.float()
        return out.to(dtype)


def _zero_init_linear(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def _off_diag_mask(n: int, device: torch.device) -> Tensor:
    return ~torch.eye(n, dtype=torch.bool, device=device)


def _validate_hint_values(hints: Tensor, hint_mask: Tensor, name: str = "hints") -> None:
    if hint_mask.dtype != torch.bool:
        raise TypeError(f"{name}_mask must be torch.bool, got {hint_mask.dtype}")
    if hints.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError(f"{name} must be an integer tensor, got {hints.dtype}")
    revealed = hints[hint_mask]
    if revealed.numel() == 0:
        return
    if (revealed == 0).any():
        raise ValueError(f"{name}: HintValue 0 is forbidden. Valid revealed hints are strictly {{1, 2, 3}}.")
    valid = (revealed == 1) | (revealed == 2) | (revealed == 3)
    if not valid.all():
        bad = torch.unique(revealed[~valid]).tolist()
        raise ValueError(f"{name}: invalid HintValue(s) {bad}. Expected strictly {{1, 2, 3}}.")


def _resolve_masks(
    b: int,
    n: int,
    device: torch.device,
    item_mask: Tensor | None = None,
    pair_mask: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor]:
    im: Tensor | None = None
    pm: Tensor | None = None
    if item_mask is not None:
        im = item_mask if item_mask.dtype == torch.bool else (item_mask > 0)
        if im.shape != (b, n):
            raise ValueError(f"item_mask must have shape ({b}, {n}), got {tuple(im.shape)}")
    if pair_mask is not None:
        pm = pair_mask if pair_mask.dtype == torch.bool else (pair_mask > 0)
        if pm.shape != (b, n, n):
            raise ValueError(f"pair_mask must have shape ({b}, {n}, {n}), got {tuple(pm.shape)}")
    if im is not None:
        im_pair = im.unsqueeze(2) & im.unsqueeze(1)
        pm = im_pair if pm is None else (pm & im_pair)
        n_valid = im.sum(dim=1).float()
    elif pm is not None:
        active_nodes = pm.any(dim=-1) | pm.any(dim=-2)
        n_valid = active_nodes.sum(dim=1).float()
    else:
        n_valid = torch.full((b,), float(n), dtype=torch.float32, device=device)
    return im, pm, n_valid


def _log_sinkhorn(
    log_alpha: Tensor,
    col_mask: Tensor | None = None,
    n_iters: int = 3,
) -> Tensor:
    """Balanced log-domain Sinkhorn normalization over last 2 dims [..., K, L] in FP32."""
    with _fp32_autocast(log_alpha.device):
        la = log_alpha.float()
        k_size = la.shape[-2]
        if k_size == 0 or la.shape[-1] == 0:
            return torch.zeros_like(la)
        k = float(k_size)
        if col_mask is not None:
            cm = col_mask if col_mask.dtype == torch.bool else (col_mask > 0)
            has_col = cm.any(dim=-1, keepdim=True)
            valid_l = cm.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            log_row_target = torch.log(valid_l / k)
            la = torch.where(cm, la, torch.zeros_like(la))
            for _ in range(n_iters):
                la_row = torch.where(
                    has_col,
                    la.masked_fill(~cm, float("-inf")),
                    torch.zeros_like(la),
                )
                lse_row = torch.logsumexp(la_row, dim=-1, keepdim=True)
                la = torch.where(cm, la - lse_row + log_row_target, torch.zeros_like(la))
                lse_col = torch.logsumexp(la, dim=-2, keepdim=True)
                la = torch.where(cm, la - lse_col, torch.zeros_like(la))
            la_fin = torch.where(
                has_col,
                la.masked_fill(~cm, float("-inf")),
                torch.zeros_like(la),
            )
            return torch.softmax(la_fin, dim=-1) * cm.float()

        valid_l_f = float(la.shape[-1])
        log_row_target_f = math.log(valid_l_f / k)
        for _ in range(n_iters):
            la = la - torch.logsumexp(la, dim=-1, keepdim=True) + log_row_target_f
            la = la - torch.logsumexp(la, dim=-2, keepdim=True)
        return torch.softmax(la, dim=-1)


def _fn_accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    target = fn.forward if isinstance(fn, nn.Module) else fn
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD or p.name == kwarg:
            return True
    return False


def _is_falsy_flag(val: Any) -> bool:
    if isinstance(val, str):
        return val.strip().lower() in ("", "0", "false", "no", "off", "none", "null")
    return not bool(val)


def verify_and_normalize_dag_flag(rec: Mapping[str, Any]) -> bool:
    """Verify and normalize `is_dag` via exact Kahn topological sort when graph labels/edges exist."""
    raw_flag = rec.get("is_dag")
    if not raw_flag or _is_falsy_flag(raw_flag):
        return False

    mode = rec.get("mode")
    if mode is not None and str(mode).strip() != "edge":
        return False

    positive_edges: set[tuple[int, int]] = set()
    n_nodes = 0

    labels = rec.get("labels")
    if labels is not None:
        try:
            n_nodes = len(labels)
        except TypeError:
            return False
        for i in range(n_nodes):
            row = labels[i]
            if len(row) != n_nodes:
                return False
            for j in range(n_nodes):
                if row[j] == 1:
                    if i == j:
                        return False
                    positive_edges.add((i, j))
    elif rec.get("edges") is not None:
        items = rec.get("items") or ()
        n_nodes = len(items)
        for e in rec.get("edges") or ():
            if not isinstance(e, (list, tuple)) or len(e) < 2:
                continue
            if len(e) >= 3 and int(e[2]) != 1:
                continue
            u, v = int(e[0]), int(e[1])
            if u < 0 or v < 0 or u == v:
                return False
            n_nodes = max(n_nodes, u + 1, v + 1)
            positive_edges.add((u, v))
    else:
        return True

    for u, v in positive_edges:
        if (v, u) in positive_edges:
            return False

    indeg = [0] * n_nodes
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in positive_edges:
        adj[u].append(v)
        indeg[v] += 1

    queue: deque[int] = deque(i for i in range(n_nodes) if indeg[i] == 0)
    visited = 0
    while queue:
        u = queue.popleft()
        visited += 1
        for nxt in adj[u]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)

    return visited == n_nodes


def compute_deployed_edge_probs(
    z_cal: Tensor,
    is_dag: bool | Tensor | None,
    clamp_ties: bool = True,
) -> Tensor:
    """Compute deployed edge probabilities honoring strict 3-way mutual exclusion on DAG rooms.

    - `is_dag=False` (or `None`): FP64-evaluated elementwise `sigmoid(z_cal)`.
    - `is_dag=True`: FP64-stabilized 3-way `{none, i->j, j->i}` softmax:
          p_ij = exp(z_ij) / (1 + exp(z_ij) + exp(z_ji))
    - `clamp_ties=True`: preserves both sides of the strict `0.5` decision boundary when
      casting from FP64 to `out_dtype`, clamping tied/non-winning finite entries below `0.5`
      and nudging winning finite entries above `0.5`.
    """
    if z_cal.ndim < 2 or z_cal.shape[-1] != z_cal.shape[-2]:
        raise ValueError(f"z_cal must have square trailing dims [..., N, N], got shape {tuple(z_cal.shape)}")

    out_dtype = z_cal.dtype if z_cal.is_floating_point() else torch.float32
    orig_device = z_cal.device
    on_mps = orig_device.type == "mps"
    z_work = z_cal.cpu() if on_mps else z_cal
    work_device = z_work.device

    use_dag = False
    dag_mask: Tensor | None = None
    if is_dag is None or isinstance(is_dag, bool):
        use_dag = bool(is_dag)
    else:
        dag_t = torch.as_tensor(is_dag, dtype=torch.bool, device=work_device)
        if dag_t.ndim == 0:
            use_dag = bool(dag_t.item())
        else:
            if dag_t.shape != z_work.shape[: dag_t.ndim]:
                raise ValueError(
                    f"is_dag shape {tuple(dag_t.shape)} incompatible with z_cal shape {tuple(z_cal.shape)}"
                )
            use_dag = bool(dag_t.any().item())
            if use_dag:
                dag_mask = dag_t.view(*dag_t.shape, *([1] * (z_work.ndim - dag_t.ndim)))

    z64 = z_work.to(torch.float64)
    p_sig_64 = torch.sigmoid(z64)
    win_sig_64 = p_sig_64 > 0.5

    if not use_dag:
        p64 = p_sig_64
        win64 = win_sig_64
    else:
        z_t = z64.transpose(-1, -2)
        zeros = torch.zeros_like(z64)
        m = torch.maximum(zeros, torch.maximum(z64, z_t))
        exp_0 = torch.exp(-m)
        exp_ij = torch.exp(z64 - m)
        exp_ji = torch.exp(z_t - m)
        p_dag_64 = exp_ij / ((exp_ij + exp_ji) + exp_0)
        win_dag_64 = (z64 > z_t) & (p_dag_64 > 0.5)
        if dag_mask is None:
            p64 = p_dag_64
            win64 = win_dag_64
        else:
            p64 = torch.where(dag_mask, p_dag_64, p_sig_64)
            win64 = torch.where(dag_mask, win_dag_64, win_sig_64)

    p_out = p64.to(dtype=out_dtype)
    if clamp_ties:
        finite = torch.isfinite(p64)
        half_out = torch.tensor(0.5, dtype=out_dtype, device=work_device)
        strict_sub_half = torch.nextafter(half_out, torch.tensor(0.0, dtype=out_dtype, device=work_device))
        strict_sup_half = torch.nextafter(half_out, torch.tensor(1.0, dtype=out_dtype, device=work_device))
        p_out = torch.where(finite & (~win64) & (p_out >= half_out), strict_sub_half, p_out)
        p_out = torch.where(finite & win64 & (p_out <= half_out), strict_sup_half, p_out)
    return p_out.to(device=orig_device) if on_mps else p_out


def dag_marginal_logits_fp64(z_mat: np.ndarray) -> np.ndarray:
    """Compute canonical FP64 3-way DAG marginal logits `z_ij - softplus(z_ji)` with tie clamp `< 0.0`."""
    z_arr = np.asarray(z_mat, dtype=np.float64)
    z_t = z_arr.T
    fin_t = np.isfinite(z_t)
    safe_zt = np.where(fin_t, z_t, 0.0)
    sp_fin = np.maximum(safe_zt, 0.0) + np.log1p(np.exp(-np.abs(safe_zt)))
    sp_zt = np.where(
        fin_t,
        sp_fin,
        np.where(np.isposinf(z_t), np.inf, np.where(np.isneginf(z_t), 0.0, np.nan)),
    )
    ell = z_arr - sp_zt
    both_fin = np.isfinite(z_arr) & fin_t
    sub_zero = float(np.nextafter(0.0, -1.0))
    ell = np.where(both_fin & (z_arr <= z_t), np.minimum(ell, sub_zero), ell)
    return ell


# ---------------------------------------------------------------------------
# 1. Residual Relational Branch Modules
# ---------------------------------------------------------------------------


class SignedWitnessTriangleUpdate(nn.Module):
    """Excitatory-Inhibitory Signed Witness Gate for defeasible triangle updates."""

    DEFAULT_CPU_CHUNK_SIZE: int = 32
    DEFAULT_CUDA_CHUNK_SIZE: int = 64

    def __init__(
        self,
        d_pair: int = 128,
        d_hidden: int = 64,
        num_heads: int = 8,
        chunk_size: int | None = None,
        include_excitatory: bool = True,
    ) -> None:
        super().__init__()
        if d_hidden % num_heads != 0:
            raise ValueError(f"d_hidden ({d_hidden}) must be divisible by num_heads ({num_heads})")
        self.d_pair = d_pair
        self.d_hidden = d_hidden
        self.num_heads = num_heads
        self.d_head = d_hidden // num_heads
        self._chunk_size_explicit = chunk_size is not None
        self.chunk_size = max(1, int(chunk_size)) if chunk_size is not None else self.DEFAULT_CPU_CHUNK_SIZE
        self.cuda_chunk_size = self.chunk_size if self._chunk_size_explicit else self.DEFAULT_CUDA_CHUNK_SIZE
        self.include_excitatory = include_excitatory

        if include_excitatory:
            self.norm_in = RMSNorm(d_pair)
            self.exc_q_proj = nn.Linear(d_pair, d_hidden, bias=False)
            self.exc_k_left_proj = nn.Linear(d_pair, d_hidden, bias=False)
            self.exc_k_right_proj = nn.Linear(d_pair, d_hidden, bias=False)
            self.exc_u_proj = nn.Linear(d_pair, d_hidden, bias=False)
            self.exc_w_proj = nn.Linear(d_pair, d_hidden, bias=False)
            self.exc_v_left_proj = nn.Linear(d_pair, d_hidden, bias=False)
            self.exc_v_right_proj = nn.Linear(d_pair, d_hidden, bias=False)
            self.exc_q_norm = RMSNorm(self.d_head)
            self.exc_k_left_norm = RMSNorm(self.d_head)
            self.exc_k_right_norm = RMSNorm(self.d_head)
            self.exc_u_norm = RMSNorm(self.d_head)
            self.exc_w_norm = RMSNorm(self.d_head)
            self.exc_ssmax_s = nn.Parameter(torch.full((num_heads,), 0.5))
            self.exc_ssmax_b = nn.Parameter(torch.full((num_heads,), 1.0))
            self.exc_sink_theta = nn.Parameter(torch.zeros(num_heads))
            self.exc_sink_kappa = nn.Parameter(torch.ones(num_heads))
            self.exc_g1_gate = nn.Linear(d_pair, d_hidden, bias=False)
            self.exc_o_proj = nn.Linear(d_hidden, d_pair, bias=False)
            self.exc_scale = nn.Parameter(torch.full((d_pair,), 0.5))

        self.inh_q_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.inh_k_left_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.inh_k_right_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.inh_u_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.inh_w_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.inh_v_left_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.inh_v_right_proj = nn.Linear(d_pair, d_hidden, bias=False)

        self.inh_q_norm = RMSNorm(self.d_head)
        self.inh_k_left_norm = RMSNorm(self.d_head)
        self.inh_k_right_norm = RMSNorm(self.d_head)
        self.inh_u_norm = RMSNorm(self.d_head)
        self.inh_w_norm = RMSNorm(self.d_head)

        self.inh_ssmax_s = nn.Parameter(torch.full((num_heads,), 0.5))
        self.inh_ssmax_b = nn.Parameter(torch.full((num_heads,), 1.0))
        self.inh_sink_theta = nn.Parameter(torch.full((num_heads,), 0.5))
        self.inh_sink_kappa = nn.Parameter(torch.ones(num_heads))

        self.inh_g1_gate = nn.Linear(d_pair, d_hidden, bias=False)
        self.inh_o_proj = nn.Linear(d_hidden, d_pair, bias=False)
        self.veto_head_logits = nn.Parameter(torch.zeros(num_heads))
        self.inh_scale_raw = nn.Parameter(torch.full((d_pair,), -0.5))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        std_out = 0.02 / math.sqrt(self.d_hidden)
        nn.init.normal_(self.inh_o_proj.weight, mean=0.0, std=std_out)
        if self.include_excitatory:
            nn.init.normal_(self.exc_o_proj.weight, mean=0.0, std=std_out)

    def _effective_chunk_size(self, x: Tensor, chunk_size: int | None = None) -> int:
        if chunk_size is not None:
            return max(1, int(chunk_size))
        if self._chunk_size_explicit or self.chunk_size != self.DEFAULT_CPU_CHUNK_SIZE:
            return max(1, int(self.chunk_size))
        env_raw = os.environ.get("WEAVE_PIVOTAL_CHUNK_SIZE", "").strip()
        if env_raw:
            env_val = int(env_raw)
            if env_val < 1:
                raise ValueError(f"WEAVE_PIVOTAL_CHUNK_SIZE must be >= 1, got {env_raw!r}")
            return env_val
        return self.cuda_chunk_size if x.is_cuda else self.chunk_size

    def _run_pivotal_stream(
        self,
        zn: Tensor,
        q_proj: nn.Linear,
        kl_proj: nn.Linear,
        kr_proj: nn.Linear,
        u_proj: nn.Linear,
        w_proj: nn.Linear,
        vl_proj: nn.Linear,
        vr_proj: nn.Linear,
        q_norm: RMSNorm,
        kl_norm: RMSNorm,
        kr_norm: RMSNorm,
        u_norm: RMSNorm,
        w_norm: RMSNorm,
        ssmax_s: Tensor,
        ssmax_b: Tensor,
        sink_theta: Tensor,
        sink_kappa: Tensor,
        g1_gate: nn.Linear,
        o_proj: nn.Linear,
        pair_mask: Tensor | None,
        n_valid: Tensor,
        chunk_size: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        b, n, _, _ = zn.shape
        h, dh = self.num_heads, self.d_head
        dtype = zn.dtype
        inv_sqrt_d = 1.0 / math.sqrt(dh)

        def _split_heads(t: Tensor) -> Tensor:
            return t.view(b, n, n, h, dh).permute(0, 3, 1, 2, 4)

        q_hat_raw = q_norm(_split_heads(q_proj(zn)))
        k_l_raw = kl_norm(_split_heads(kl_proj(zn)))
        k_r_raw = kr_norm(_split_heads(kr_proj(zn)))
        u_raw = u_norm(_split_heads(u_proj(zn)))
        w_raw = w_norm(_split_heads(w_proj(zn)))
        v_l_raw = _split_heads(vl_proj(zn))
        v_r_raw = _split_heads(vr_proj(zn))

        with _fp32_autocast(zn.device):
            q_hat = q_hat_raw.float()
            k_l = k_l_raw.float()
            k_r = k_r_raw.float()
            u = u_raw.float()
            w = w_raw.float()
            v_l = v_l_raw.float()
            v_r = v_r_raw.float()

            log_n = torch.log(n_valid.clamp_min(2.0)).float()
            scale = (
                F.softplus(ssmax_s.float()).view(1, h) * log_n.view(b, 1)
                + ssmax_b.float().view(1, h)
            ).view(b, h, 1, 1, 1)
            sink = (
                sink_theta.float().view(1, h) + sink_kappa.float().view(1, h) * log_n.view(b, 1)
            ).view(b, h, 1, 1)

            k_r_j = k_r.permute(0, 1, 3, 2, 4)
            w_j = w.permute(0, 1, 3, 2, 4)
            v_r_j = v_r.permute(0, 1, 3, 2, 4)

            eff_chunk = self._effective_chunk_size(zn, chunk_size=chunk_size)
            ic = min(eff_chunk, n)
            kc = min(eff_chunk, n)
            out_chunks = []
            act_chunks = []

            for i0 in range(0, n, ic):
                i1 = min(i0 + ic, n)
                q_i = q_hat[:, :, i0:i1]
                q_i_j = q_i.permute(0, 1, 3, 2, 4)

                m_run: Tensor | None = None
                l_run: Tensor | None = None
                acc_run: Tensor | None = None
                has_run: Tensor | None = None

                for k0 in range(0, n, kc):
                    k1 = min(k0 + kc, n)
                    k_l_ik = k_l[:, :, i0:i1, k0:k1]
                    k_r_kj = k_r_j[:, :, :, k0:k1]
                    u_ik = u[:, :, i0:i1, k0:k1]
                    w_kj = w_j[:, :, :, k0:k1]
                    v_l_ik = v_l[:, :, i0:i1, k0:k1]
                    v_r_kj = v_r_j[:, :, :, k0:k1]

                    t1 = torch.matmul(q_i, k_l_ik.transpose(-1, -2))
                    t2 = torch.matmul(q_i_j, k_r_kj.transpose(-1, -2)).permute(0, 1, 3, 2, 4)
                    t3 = torch.matmul(
                        u_ik.permute(0, 1, 3, 2, 4),
                        w_kj.permute(0, 1, 3, 4, 2),
                    ).permute(0, 1, 3, 4, 2)
                    scores = (t1 + t2 + t3) * (inv_sqrt_d * scale)

                    has_blk: Tensor | None = None
                    if pair_mask is not None:
                        mk = (
                            pair_mask[:, i0:i1, k0:k1].unsqueeze(2)
                            & pair_mask[:, k0:k1, :].transpose(1, 2).unsqueeze(1)
                        )
                        valid_blk = mk.unsqueeze(1)
                        has_blk = valid_blk.any(dim=-1)
                        scores_safe = torch.where(
                            has_blk.unsqueeze(-1),
                            scores.masked_fill(~valid_blk, float("-inf")),
                            torch.zeros_like(scores),
                        )
                        m_blk = scores_safe.amax(dim=-1)
                        p_blk = torch.exp(scores_safe - m_blk.unsqueeze(-1)) * valid_blk.float()
                    else:
                        m_blk = scores.amax(dim=-1)
                        p_blk = torch.exp(scores - m_blk.unsqueeze(-1))
                    l_blk = p_blk.sum(dim=-1)

                    val_l = torch.matmul(p_blk, v_l_ik)
                    val_r = torch.matmul(
                        p_blk.permute(0, 1, 3, 2, 4), v_r_kj
                    ).permute(0, 1, 3, 2, 4)
                    val_blk = val_l + val_r

                    if m_run is None:
                        m_run = m_blk
                        l_run = l_blk
                        acc_run = val_blk
                        has_run = has_blk.expand_as(m_blk) if has_blk is not None else None
                    else:
                        assert l_run is not None and acc_run is not None
                        if has_blk is not None:
                            assert has_run is not None
                            has_blk_h = has_blk.expand_as(m_blk)
                            both = has_run & has_blk_h
                            only_new = (~has_run) & has_blk_h
                            m_new = torch.where(
                                both,
                                torch.maximum(m_run, m_blk),
                                torch.where(only_new, m_blk, m_run),
                            )
                            exp_old = torch.where(both, m_run - m_new, torch.zeros_like(m_new))
                            exp_new = torch.where(both, m_blk - m_new, torch.zeros_like(m_new))
                            alpha_old = torch.where(has_run, torch.exp(exp_old), torch.zeros_like(m_new))
                            alpha_new = torch.where(has_blk_h, torch.exp(exp_new), torch.zeros_like(m_new))
                            l_run = l_run * alpha_old + l_blk * alpha_new
                            acc_run = acc_run * alpha_old.unsqueeze(-1) + val_blk * alpha_new.unsqueeze(-1)
                            m_run = m_new
                            has_run = has_run | has_blk_h
                        else:
                            m_new = torch.maximum(m_run, m_blk)
                            alpha_old = torch.exp(m_run - m_new)
                            alpha_new = torch.exp(m_blk - m_new)
                            l_run = l_run * alpha_old + l_blk * alpha_new
                            acc_run = acc_run * alpha_old.unsqueeze(-1) + val_blk * alpha_new.unsqueeze(-1)
                            m_run = m_new

                assert m_run is not None and l_run is not None and acc_run is not None
                has_valid = (has_run & (l_run > 1e-12)) if has_run is not None else (l_run > 1e-12)
                safe_l = torch.where(has_valid, l_run.clamp_min(1e-12), torch.ones_like(l_run))
                lse = torch.where(has_valid, m_run + torch.log(safe_l), torch.zeros_like(m_run))
                p_active = torch.where(has_valid, torch.sigmoid(lse - sink), torch.zeros_like(lse))
                ctx_i = (acc_run / safe_l.unsqueeze(-1)) * p_active.unsqueeze(-1)
                out_chunks.append(ctx_i.permute(0, 2, 3, 1, 4).reshape(b, i1 - i0, n, h * dh))
                act_chunks.append(p_active.permute(0, 2, 3, 1))

            ctx = torch.cat(out_chunks, dim=1).to(dtype)
            p_act = torch.cat(act_chunks, dim=1)

        ctx = ctx * torch.sigmoid(g1_gate(zn))
        out = o_proj(ctx)
        if pair_mask is not None:
            out = out * pair_mask.unsqueeze(-1).to(out.dtype)
            p_act = p_act * pair_mask.unsqueeze(-1).float()
        return out, p_act

    def apply_veto(
        self,
        zn: Tensor,
        exc_delta: Tensor,
        pair_mask: Tensor | None = None,
        n_valid: Tensor | None = None,
        return_stats: bool = False,
        chunk_size: int | None = None,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        b, n, _, _ = zn.shape
        if n_valid is None:
            _, pm, n_valid = _resolve_masks(b, n, zn.device, pair_mask=pair_mask)
        else:
            pm = pair_mask
        inh_out, p_inh_active = self._run_pivotal_stream(
            zn,
            self.inh_q_proj,
            self.inh_k_left_proj,
            self.inh_k_right_proj,
            self.inh_u_proj,
            self.inh_w_proj,
            self.inh_v_left_proj,
            self.inh_v_right_proj,
            self.inh_q_norm,
            self.inh_k_left_norm,
            self.inh_k_right_norm,
            self.inh_u_norm,
            self.inh_w_norm,
            self.inh_ssmax_s,
            self.inh_ssmax_b,
            self.inh_sink_theta,
            self.inh_sink_kappa,
            self.inh_g1_gate,
            self.inh_o_proj,
            pm,
            n_valid,
            chunk_size=chunk_size,
        )
        dtype = zn.dtype
        with _fp32_autocast(zn.device):
            veto_w = torch.sigmoid(self.veto_head_logits.float()).view(1, 1, 1, self.num_heads)
            veto_gate = (p_inh_active * veto_w).mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
            inh_scale = F.softplus(self.inh_scale_raw.float()).view(1, 1, 1, self.d_pair)
            signed = (1.0 - veto_gate) * exc_delta.float() - inh_scale * inh_out.float()
            if pm is not None:
                signed = signed * pm.unsqueeze(-1).float()
        signed_out = signed.to(dtype)
        if return_stats:
            return signed_out, {
                "inh_active": p_inh_active.to(dtype),
                "veto_gate": veto_gate.squeeze(-1).to(dtype),
                "inh_out": inh_out,
            }
        return signed_out


class DualPathTriangleBlock(nn.Module):
    """Dual-path triangle update combining gated-sum multiplication and factored pivotal attention."""

    DEFAULT_CPU_CHUNK_SIZE: int = 32
    DEFAULT_CUDA_CHUNK_SIZE: int = 64

    def __init__(
        self,
        d_pair: int = 128,
        d_hidden: int = 64,
        num_heads: int = 8,
        chunk_size: int | None = None,
        use_tropical_half: bool = False,
        tropical_temp: float = 1.0,
        use_ffn: bool = True,
        ffn_mult: float = 2.0,
        use_signed_inhibitory_witness: bool = False,
    ) -> None:
        super().__init__()
        if d_hidden % num_heads != 0:
            raise ValueError(f"d_hidden ({d_hidden}) must be divisible by num_heads ({num_heads})")
        self.d_pair = d_pair
        self.d_hidden = d_hidden
        self.num_heads = num_heads
        self.d_head = d_hidden // num_heads
        self._chunk_size_explicit = chunk_size is not None
        self.chunk_size = max(1, int(chunk_size)) if chunk_size is not None else self.DEFAULT_CPU_CHUNK_SIZE
        self.cuda_chunk_size = self.chunk_size if self._chunk_size_explicit else self.DEFAULT_CUDA_CHUNK_SIZE
        self.use_tropical_half = use_tropical_half
        self.tropical_temp = tropical_temp

        self.norm_a = RMSNorm(d_pair)
        self.out_a_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.out_a_gate = nn.Linear(d_pair, d_hidden, bias=False)
        self.out_b_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.out_b_gate = nn.Linear(d_pair, d_hidden, bias=False)
        self.out_sum_norm = RMSNorm(d_hidden)
        self.out_o_proj = nn.Linear(d_hidden, d_pair, bias=False)
        self.out_o_gate = nn.Linear(d_pair, d_pair, bias=False)

        self.in_a_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.in_a_gate = nn.Linear(d_pair, d_hidden, bias=False)
        self.in_b_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.in_b_gate = nn.Linear(d_pair, d_hidden, bias=False)
        self.in_sum_norm = RMSNorm(d_hidden)
        self.in_o_proj = nn.Linear(d_hidden, d_pair, bias=False)
        self.in_o_gate = nn.Linear(d_pair, d_pair, bias=False)

        self.norm_b = RMSNorm(d_pair)
        self.q_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.k_left_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.k_right_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.u_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.w_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.v_left_proj = nn.Linear(d_pair, d_hidden, bias=False)
        self.v_right_proj = nn.Linear(d_pair, d_hidden, bias=False)

        self.q_norm = RMSNorm(self.d_head)
        self.k_left_norm = RMSNorm(self.d_head)
        self.k_right_norm = RMSNorm(self.d_head)
        self.u_norm = RMSNorm(self.d_head)
        self.w_norm = RMSNorm(self.d_head)

        self.ssmax_s = nn.Parameter(torch.full((num_heads,), 0.5))
        self.ssmax_b = nn.Parameter(torch.full((num_heads,), 1.0))
        self.sink_theta = nn.Parameter(torch.zeros(num_heads))
        self.sink_kappa = nn.Parameter(torch.ones(num_heads))

        self.g1_gate = nn.Linear(d_pair, d_hidden, bias=False)
        self.piv_o_proj = nn.Linear(d_hidden, d_pair, bias=False)

        self.path_a_scale = nn.Parameter(torch.full((d_pair,), 0.5))
        self.path_b_scale = nn.Parameter(torch.full((d_pair,), 0.5))

        self.use_ffn = use_ffn
        if use_ffn:
            ffn_dim = max(d_pair, round(d_pair * ffn_mult))
            self.ffn_norm = RMSNorm(d_pair)
            self.ffn_w1 = nn.Linear(d_pair, ffn_dim, bias=False)
            self.ffn_wg = nn.Linear(d_pair, ffn_dim, bias=False)
            self.ffn_w2 = nn.Linear(ffn_dim, d_pair, bias=False)

        self.use_signed_inhibitory_witness = use_signed_inhibitory_witness
        if use_signed_inhibitory_witness:
            self.inhibitory_witness = SignedWitnessTriangleUpdate(
                d_pair=d_pair,
                d_hidden=d_hidden,
                num_heads=num_heads,
                chunk_size=chunk_size,
                include_excitatory=False,
            )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        std_out = 0.02 / math.sqrt(self.d_hidden)
        for mod in (self.out_o_proj, self.in_o_proj, self.piv_o_proj):
            nn.init.normal_(mod.weight, mean=0.0, std=std_out)
        if self.use_ffn:
            nn.init.normal_(self.ffn_w2.weight, mean=0.0, std=0.02 / math.sqrt(self.d_pair))

    def _triangle_mul_sum(
        self,
        zn: Tensor,
        a_proj: nn.Linear,
        a_gate: nn.Linear,
        b_proj: nn.Linear,
        b_gate: nn.Linear,
        sum_norm: RMSNorm,
        o_proj: nn.Linear,
        o_gate: nn.Linear,
        pair_mask: Tensor | None,
        incoming: bool,
    ) -> Tensor:
        a = a_proj(zn) * torch.sigmoid(a_gate(zn))
        b = b_proj(zn) * torch.sigmoid(b_gate(zn))
        if pair_mask is not None:
            m = pair_mask.unsqueeze(-1).to(a.dtype)
            a = a * m
            b = b * m

        dtype = a.dtype
        n = zn.shape[1]
        with _fp32_autocast(zn.device):
            af, bf = a.float(), b.float()
            if self.use_tropical_half and self.d_hidden >= 2:
                half = self.d_hidden // 2
                inv_t = 1.0 / self.tropical_temp
                ic = min(self.chunk_size, n)
                kc = min(self.chunk_size, n)
                if not incoming:
                    sum_part = torch.einsum("bikc,bjkc->bijc", af[..., :half], bf[..., :half])
                else:
                    sum_part = torch.einsum("bkic,bkjc->bijc", af[..., :half], bf[..., :half])

                trop_chunks = []
                af_h = af[..., half:]
                bf_h = bf[..., half:]
                if incoming:
                    af_t = af_h.transpose(1, 2)
                    bf_t = bf_h.transpose(1, 2)
                    pm_t = pair_mask.transpose(1, 2) if pair_mask is not None else None
                else:
                    af_t = af_h
                    bf_t = bf_h
                    pm_t = pair_mask

                for i0 in range(0, n, ic):
                    i1 = min(i0 + ic, n)
                    m_run: Tensor | None = None
                    l_run: Tensor | None = None
                    has_run: Tensor | None = None
                    for k0 in range(0, n, kc):
                        k1 = min(k0 + kc, n)
                        s = (af_t[:, i0:i1, None, k0:k1, :] + bf_t[:, None, :, k0:k1, :]) * inv_t
                        if pm_t is not None:
                            mk = pm_t[:, i0:i1, None, k0:k1] & pm_t[:, None, :, k0:k1]
                            has_blk = mk.any(dim=3)
                            mk_e = mk.unsqueeze(-1)
                            has_blk_e = has_blk.unsqueeze(-1)
                            s_safe = torch.where(
                                has_blk_e.unsqueeze(3),
                                s.masked_fill(~mk_e, float("-inf")),
                                torch.zeros_like(s),
                            )
                            m_blk = s_safe.amax(dim=3)
                            p_blk = torch.exp(s_safe - m_blk.unsqueeze(3)) * mk_e.float()
                            l_blk = p_blk.sum(dim=3)
                        else:
                            has_blk = None
                            m_blk = s.amax(dim=3)
                            l_blk = torch.exp(s - m_blk.unsqueeze(3)).sum(dim=3)

                        if m_run is None:
                            m_run = m_blk
                            l_run = l_blk
                            has_run = has_blk
                        else:
                            assert l_run is not None
                            if has_blk is not None:
                                assert has_run is not None
                                both = (has_run & has_blk).unsqueeze(-1)
                                only_new = ((~has_run) & has_blk).unsqueeze(-1)
                                m_new = torch.where(
                                    both,
                                    torch.maximum(m_run, m_blk),
                                    torch.where(only_new, m_blk, m_run),
                                )
                                exp_old = torch.where(both, m_run - m_new, torch.zeros_like(m_new))
                                exp_new = torch.where(both, m_blk - m_new, torch.zeros_like(m_new))
                                a_old = torch.where(has_run.unsqueeze(-1), torch.exp(exp_old), torch.zeros_like(m_new))
                                a_new = torch.where(has_blk.unsqueeze(-1), torch.exp(exp_new), torch.zeros_like(m_new))
                                l_run = l_run * a_old + l_blk * a_new
                                m_run = m_new
                                has_run = has_run | has_blk
                            else:
                                m_new = torch.maximum(m_run, m_blk)
                                l_run = l_run * torch.exp(m_run - m_new) + l_blk * torch.exp(m_blk - m_new)
                                m_run = m_new

                    assert m_run is not None and l_run is not None
                    if has_run is not None:
                        has_valid = has_run.unsqueeze(-1) & (l_run > 1e-12)
                        safe_l = torch.where(has_valid, l_run.clamp_min(1e-12), torch.ones_like(l_run))
                        lse = torch.where(
                            has_valid,
                            (m_run + torch.log(safe_l)) * self.tropical_temp,
                            torch.zeros_like(m_run),
                        )
                    else:
                        lse = (m_run + torch.log(l_run.clamp_min(1e-12))) * self.tropical_temp
                    trop_chunks.append(lse)
                trop_part = torch.cat(trop_chunks, dim=1)
                acc = torch.cat([sum_part, trop_part], dim=-1).to(dtype)
            else:
                if not incoming:
                    acc = torch.einsum("bikc,bjkc->bijc", af, bf).to(dtype)
                else:
                    acc = torch.einsum("bkic,bkjc->bijc", af, bf).to(dtype)

        acc = sum_norm(acc)
        out = o_proj(acc) * torch.sigmoid(o_gate(zn))
        if pair_mask is not None:
            out = out * pair_mask.unsqueeze(-1).to(out.dtype)
        return out

    def _effective_chunk_size(self, x: Tensor, chunk_size: int | None = None) -> int:
        if chunk_size is not None:
            return max(1, int(chunk_size))
        if self._chunk_size_explicit or self.chunk_size != self.DEFAULT_CPU_CHUNK_SIZE:
            return max(1, int(self.chunk_size))
        env_raw = os.environ.get("WEAVE_PIVOTAL_CHUNK_SIZE", "").strip()
        if env_raw:
            env_val = int(env_raw)
            if env_val < 1:
                raise ValueError(f"WEAVE_PIVOTAL_CHUNK_SIZE must be >= 1, got {env_raw!r}")
            return env_val
        return self.cuda_chunk_size if x.is_cuda else self.chunk_size

    def _pivotal_attention(
        self,
        zn: Tensor,
        pair_mask: Tensor | None,
        n_valid: Tensor,
        chunk_size: int | None = None,
    ) -> Tensor:
        b, n, _, _ = zn.shape
        h, dh = self.num_heads, self.d_head
        dtype = zn.dtype
        inv_sqrt_d = 1.0 / math.sqrt(dh)

        def _split_heads(t: Tensor) -> Tensor:
            return t.view(b, n, n, h, dh).permute(0, 3, 1, 2, 4)

        q_hat_raw = self.q_norm(_split_heads(self.q_proj(zn)))
        k_l_raw = self.k_left_norm(_split_heads(self.k_left_proj(zn)))
        k_r_raw = self.k_right_norm(_split_heads(self.k_right_proj(zn)))
        u_raw = self.u_norm(_split_heads(self.u_proj(zn)))
        w_raw = self.w_norm(_split_heads(self.w_proj(zn)))
        v_l_raw = _split_heads(self.v_left_proj(zn))
        v_r_raw = _split_heads(self.v_right_proj(zn))

        with _fp32_autocast(zn.device):
            q_hat = q_hat_raw.float()
            k_l = k_l_raw.float()
            k_r = k_r_raw.float()
            u = u_raw.float()
            w = w_raw.float()
            v_l = v_l_raw.float()
            v_r = v_r_raw.float()

            log_n = torch.log(n_valid.clamp_min(2.0)).float()
            scale = (
                F.softplus(self.ssmax_s.float()).view(1, h) * log_n.view(b, 1)
                + self.ssmax_b.float().view(1, h)
            ).view(b, h, 1, 1, 1)
            sink = (
                self.sink_theta.float().view(1, h)
                + self.sink_kappa.float().view(1, h) * log_n.view(b, 1)
            ).view(b, h, 1, 1)

            k_r_j = k_r.permute(0, 1, 3, 2, 4)
            w_j = w.permute(0, 1, 3, 2, 4)
            v_r_j = v_r.permute(0, 1, 3, 2, 4)

            eff_chunk = self._effective_chunk_size(zn, chunk_size=chunk_size)
            ic = min(eff_chunk, n)
            kc = min(eff_chunk, n)
            out_chunks = []

            for i0 in range(0, n, ic):
                i1 = min(i0 + ic, n)
                q_i_t = q_hat[:, :, i0:i1]
                k_l_i = k_l[:, :, i0:i1]
                u_i = u[:, :, i0:i1]
                v_l_i = v_l[:, :, i0:i1]
                pm_i = pair_mask[:, i0:i1] if pair_mask is not None else None
                q_i_j = q_i_t.permute(0, 1, 3, 2, 4)

                m_run: Tensor | None = None
                l_run: Tensor | None = None
                acc_run: Tensor | None = None
                has_run: Tensor | None = None

                for k0 in range(0, n, kc):
                    k1 = min(k0 + kc, n)
                    k_l_ik = k_l_i[:, :, :, k0:k1]
                    k_r_kj = k_r_j[:, :, :, k0:k1]
                    u_ik = u_i[:, :, :, k0:k1]
                    w_kj = w_j[:, :, :, k0:k1]
                    v_l_ik = v_l_i[:, :, :, k0:k1]
                    v_r_kj = v_r_j[:, :, :, k0:k1]

                    t1 = torch.matmul(q_i_t, k_l_ik.transpose(-1, -2))
                    t2 = torch.matmul(q_i_j, k_r_kj.transpose(-1, -2)).permute(0, 1, 3, 2, 4)
                    t3 = torch.matmul(
                        u_ik.permute(0, 1, 3, 2, 4),
                        w_kj.permute(0, 1, 3, 4, 2),
                    ).permute(0, 1, 3, 4, 2)

                    scores = (t1 + t2 + t3) * (inv_sqrt_d * scale)

                    has_blk: Tensor | None = None
                    if pm_i is not None and pair_mask is not None:
                        mk = (
                            pm_i[:, :, k0:k1].unsqueeze(2)
                            & pair_mask[:, k0:k1, :].transpose(1, 2).unsqueeze(1)
                        )
                        valid_blk = mk.unsqueeze(1)
                        has_blk = valid_blk.any(dim=-1)
                        scores_safe = torch.where(
                            has_blk.unsqueeze(-1),
                            scores.masked_fill(~valid_blk, float("-inf")),
                            torch.zeros_like(scores),
                        )
                        m_blk = scores_safe.amax(dim=-1)
                        p_blk = torch.exp(scores_safe - m_blk.unsqueeze(-1)) * valid_blk.float()
                    else:
                        m_blk = scores.amax(dim=-1)
                        p_blk = torch.exp(scores - m_blk.unsqueeze(-1))
                    l_blk = p_blk.sum(dim=-1)

                    val_l = torch.matmul(p_blk, v_l_ik)
                    val_r = torch.matmul(
                        p_blk.permute(0, 1, 3, 2, 4), v_r_kj
                    ).permute(0, 1, 3, 2, 4)
                    val_blk = val_l + val_r

                    if m_run is None:
                        m_run = m_blk
                        l_run = l_blk
                        acc_run = val_blk
                        has_run = has_blk.expand_as(m_blk) if has_blk is not None else None
                    else:
                        assert l_run is not None and acc_run is not None
                        if has_blk is not None:
                            assert has_run is not None
                            has_blk_h = has_blk.expand_as(m_blk)
                            both = has_run & has_blk_h
                            only_new = (~has_run) & has_blk_h
                            m_new = torch.where(
                                both,
                                torch.maximum(m_run, m_blk),
                                torch.where(only_new, m_blk, m_run),
                            )
                            exp_old = torch.where(both, m_run - m_new, torch.zeros_like(m_new))
                            exp_new = torch.where(both, m_blk - m_new, torch.zeros_like(m_new))
                            alpha_old = torch.where(has_run, torch.exp(exp_old), torch.zeros_like(m_new))
                            alpha_new = torch.where(has_blk_h, torch.exp(exp_new), torch.zeros_like(m_new))
                            l_run = l_run * alpha_old + l_blk * alpha_new
                            acc_run = acc_run * alpha_old.unsqueeze(-1) + val_blk * alpha_new.unsqueeze(-1)
                            m_run = m_new
                            has_run = has_run | has_blk_h
                        else:
                            m_new = torch.maximum(m_run, m_blk)
                            alpha_old = torch.exp(m_run - m_new)
                            alpha_new = torch.exp(m_blk - m_new)
                            l_run = l_run * alpha_old + l_blk * alpha_new
                            acc_run = acc_run * alpha_old.unsqueeze(-1) + val_blk * alpha_new.unsqueeze(-1)
                            m_run = m_new

                assert m_run is not None and l_run is not None and acc_run is not None
                has_valid = (has_run & (l_run > 1e-12)) if has_run is not None else (l_run > 1e-12)
                safe_l = torch.where(has_valid, l_run.clamp_min(1e-12), torch.ones_like(l_run))
                lse = torch.where(has_valid, m_run + torch.log(safe_l), torch.zeros_like(m_run))
                p_active = torch.where(has_valid, torch.sigmoid(lse - sink), torch.zeros_like(lse))
                ctx_i = (acc_run / safe_l.unsqueeze(-1)) * p_active.unsqueeze(-1)
                out_chunks.append(ctx_i.permute(0, 2, 3, 1, 4).reshape(b, i1 - i0, n, h * dh))

            ctx = torch.cat(out_chunks, dim=1).to(dtype)

        ctx = ctx * torch.sigmoid(self.g1_gate(zn))
        out = self.piv_o_proj(ctx)
        if pair_mask is not None:
            out = out * pair_mask.unsqueeze(-1).to(out.dtype)
        return out

    def forward(
        self,
        z: Tensor,
        pair_mask: Tensor | None = None,
        item_mask: Tensor | None = None,
    ) -> Tensor:
        b, n, _, _ = z.shape
        _, pm, n_valid = _resolve_masks(b, n, z.device, item_mask=item_mask, pair_mask=pair_mask)
        if pm is not None:
            z = z * pm.unsqueeze(-1).to(z.dtype)

        zn_a = self.norm_a(z)
        pa_out = self._triangle_mul_sum(
            zn_a,
            self.out_a_proj,
            self.out_a_gate,
            self.out_b_proj,
            self.out_b_gate,
            self.out_sum_norm,
            self.out_o_proj,
            self.out_o_gate,
            pm,
            incoming=False,
        )
        pa_in = self._triangle_mul_sum(
            zn_a,
            self.in_a_proj,
            self.in_a_gate,
            self.in_b_proj,
            self.in_b_gate,
            self.in_sum_norm,
            self.in_o_proj,
            self.in_o_gate,
            pm,
            incoming=True,
        )
        if self.use_signed_inhibitory_witness:
            exc_a = self.path_a_scale.to(z.dtype) * (pa_out + pa_in)
            zn_b = self.norm_b(z + exc_a)
            eff_chunk = self._effective_chunk_size(zn_b)
            pb = self._pivotal_attention(zn_b, pm, n_valid=n_valid, chunk_size=eff_chunk)
            exc_total = exc_a + self.path_b_scale.to(z.dtype) * pb
            delta_signed = self.inhibitory_witness.apply_veto(
                zn_b, exc_total, pair_mask=pm, n_valid=n_valid, chunk_size=eff_chunk
            )
            z = z + delta_signed
        else:
            z = z + self.path_a_scale.to(z.dtype) * (pa_out + pa_in)
            zn_b = self.norm_b(z)
            pb = self._pivotal_attention(zn_b, pm, n_valid=n_valid)
            z = z + self.path_b_scale.to(z.dtype) * pb

        if self.use_ffn:
            zf = self.ffn_norm(z)
            z = z + self.ffn_w2(F.silu(self.ffn_wg(zf)) * self.ffn_w1(zf))

        if pm is not None:
            z = z * pm.unsqueeze(-1).to(z.dtype)
        return z


class _ClusterAttentionLayer(nn.Module):
    """Symmetric pair-biased Set Attention layer for cluster attention refinement."""

    def __init__(self, d_model: int, num_heads: int = 4) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.bias_scale = nn.Parameter(torch.ones(num_heads))
        self.norm2 = RMSNorm(d_model)
        self.ffn1 = nn.Linear(d_model, 2 * d_model, bias=False)
        self.ffn2 = nn.Linear(2 * d_model, d_model, bias=False)

    def forward(self, u: Tensor, pair_bias: Tensor, item_mask: Tensor | None = None) -> Tensor:
        b, n, d = u.shape
        h, dh = self.num_heads, self.d_head
        dtype = u.dtype
        un = self.norm1(u)
        q_raw = self.q_proj(un).view(b, n, h, dh).transpose(1, 2)
        k_raw = self.k_proj(un).view(b, n, h, dh).transpose(1, 2)
        v_raw = self.v_proj(un).view(b, n, h, dh).transpose(1, 2)
        with _fp32_autocast(u.device):
            q, k, v = q_raw.float(), k_raw.float(), v_raw.float()
            logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dh)
            logits = logits + pair_bias.float().unsqueeze(1) * self.bias_scale.float().view(1, h, 1, 1)
            if item_mask is not None:
                key_valid = item_mask.view(b, 1, 1, n)
                has_key = key_valid.any(dim=-1, keepdim=True)
                logits_safe = torch.where(
                    has_key,
                    logits.masked_fill(~key_valid, float("-inf")),
                    torch.zeros_like(logits),
                )
                attn = torch.softmax(logits_safe, dim=-1) * key_valid.float()
            else:
                attn = torch.softmax(logits, dim=-1)
            out = torch.matmul(attn, v).to(dtype).transpose(1, 2).reshape(b, n, d)
        u = u + self.o_proj(out)
        u = u + self.ffn2(F.silu(self.ffn1(self.norm2(u))))
        if item_mask is not None:
            u = u * item_mask.unsqueeze(-1).to(u.dtype)
        return u


def _hint_transitive_closure(
    hints: Tensor,
    hint_mask: Tensor,
    valid_pair: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    b, n, _ = hints.shape
    device = hints.device
    hm = hint_mask & valid_pair if valid_pair is not None else hint_mask
    same_raw = (hints == 1) & hm
    same_raw = same_raw | same_raw.transpose(-1, -2)
    diff_raw = ((hints == 2) | (hints == 3)) & hm
    diff_raw = diff_raw | diff_raw.transpose(-1, -2)

    eye = torch.eye(n, dtype=torch.bool, device=device).unsqueeze(0).expand(b, n, n)
    valid_eye = eye & valid_pair if valid_pair is not None else eye

    with _fp32_autocast(device):
        same_tc = (same_raw | valid_eye).float()
        steps = max(1, math.ceil(math.log2(max(n, 2))))
        for _ in range(steps):
            same_tc = (torch.matmul(same_tc, same_tc) > 0).float()

        diff_tc = torch.matmul(torch.matmul(same_tc, diff_raw.float()), same_tc) > 0
        same_tc_b = same_tc > 0

    both = same_tc_b & diff_tc
    same_tc_b = torch.where(both, same_raw & ~diff_raw, same_tc_b)
    diff_tc = torch.where(both, diff_raw & ~same_raw, diff_tc)
    same_tc_b = same_tc_b | valid_eye
    diff_tc = diff_tc & ~eye
    if valid_pair is not None:
        same_tc_b = same_tc_b & valid_pair
        diff_tc = diff_tc & valid_pair
    return same_tc_b, diff_tc


class SubspaceMetricSameHead(nn.Module):
    """Whitened subspace Mahalanobis Ridge + exact hint closure + 2-layer cluster attention."""

    def __init__(
        self,
        d_model: int,
        num_subspaces: int = 16,
        subspace_dim: int = 32,
        cluster_dim: int = 128,
        cluster_heads: int = 4,
        irls_steps: int = 3,
        num_mixtures: int = 1,
    ) -> None:
        super().__init__()
        if num_mixtures < 1:
            raise ValueError(f"num_mixtures must be >= 1, got {num_mixtures}")
        self.d_model = d_model
        self.num_subspaces = num_subspaces
        self.subspace_dim = subspace_dim
        self.irls_steps = max(1, irls_steps)
        self.num_mixtures = num_mixtures

        self.norm = RMSNorm(d_model)
        self.subspace_proj = nn.Linear(d_model, num_subspaces * subspace_dim, bias=False)
        self.log_cov_reg = nn.Parameter(torch.full((num_subspaces,), -1.0))
        if num_mixtures == 1:
            self.prior_theta_raw = nn.Parameter(torch.zeros(num_subspaces))
            self.prior_bias = nn.Parameter(torch.tensor(0.5))
        else:
            init_mix = torch.full((num_mixtures, num_subspaces), -0.5)
            for h_idx in range(num_subspaces):
                init_mix[h_idx % num_mixtures, h_idx] = 0.5
            self.mix_prior_theta_raw = nn.Parameter(init_mix)
            self.mix_prior_bias = nn.Parameter(torch.full((num_mixtures,), 0.5))
            self.mix_log_temp = nn.Parameter(torch.tensor(0.5))
            self.mix_logits = nn.Parameter(torch.zeros(num_mixtures))
        self.log_ridge_eta = nn.Parameter(torch.tensor(1.0))

        self.closure_same_bias = nn.Parameter(torch.tensor(1.0))
        self.closure_diff_bias = nn.Parameter(torch.tensor(1.0))

        self.cluster_in = nn.Linear(d_model, cluster_dim, bias=False)
        self.cluster_layers = nn.ModuleList(
            [_ClusterAttentionLayer(cluster_dim, num_heads=cluster_heads) for _ in range(2)]
        )
        self.cluster_norm = RMSNorm(cluster_dim)
        self.cluster_pair_head = nn.Sequential(
            nn.Linear(2 * cluster_dim, cluster_dim),
            nn.SiLU(),
            nn.Linear(cluster_dim, 1),
        )
        self.cluster_res_scale = nn.Parameter(torch.tensor(0.25))

    def _whitened_sq_dists(
        self,
        x: Tensor,
        item_mask: Tensor | None = None,
        valid_pair: Tensor | None = None,
        n_valid: Tensor | None = None,
    ) -> Tensor:
        b, n, _ = x.shape
        h, ds = self.num_subspaces, self.subspace_dim
        q_raw = self.subspace_proj(self.norm(x)).view(b, n, h, ds).permute(0, 2, 1, 3)

        with _fp32_autocast(x.device):
            q = q_raw.float()
            if item_mask is not None:
                m_q = item_mask.view(b, 1, n, 1).float()
                denom = (
                    n_valid.clamp_min(1.0).view(b, 1, 1, 1)
                    if n_valid is not None
                    else m_q.sum(dim=2, keepdim=True).clamp_min(1.0)
                )
                q_mean = (q * m_q).sum(dim=2, keepdim=True) / denom
                q = (q - q_mean) * m_q
            else:
                denom = float(max(n, 1))
                q = q - q.mean(dim=2, keepdim=True)

            cov_reg = (F.softplus(self.log_cov_reg.float()) + 1e-3).view(1, h, 1, 1)
            eye = torch.eye(ds, dtype=torch.float32, device=x.device).view(1, 1, ds, ds)
            sigma = torch.matmul(q.transpose(-1, -2), q) / denom + cov_reg * eye
            sigma = 0.5 * (sigma + sigma.transpose(-1, -2))
            _q_t = q.transpose(-1, -2)
            if sigma.device.type == "mps":
                inv_q = torch.linalg.solve(sigma.cpu(), _q_t.cpu()).to(sigma.device).transpose(-1, -2)
            else:
                inv_q = torch.linalg.solve(sigma, _q_t).transpose(-1, -2)
            gram = torch.matmul(q, inv_q.transpose(-1, -2))
            diag = torch.diagonal(gram, dim1=-2, dim2=-1)
            sq_d = (diag.unsqueeze(-1) + diag.unsqueeze(-2) - 2.0 * gram).clamp_min(0.0) / float(ds)
            sq_d = 0.5 * (sq_d + sq_d.transpose(-1, -2))
            off = _off_diag_mask(n, x.device).view(1, 1, n, n).float()
            sq_d = sq_d * off
            psi = sq_d.permute(0, 2, 3, 1)
            if valid_pair is not None:
                psi = psi * valid_pair.unsqueeze(-1).float()
            return psi

    def _solve_nonneg_ridge_irls(
        self,
        psi: Tensor,
        same_tc: Tensor,
        diff_tc: Tensor,
        valid_pair: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        b, n, _, h = psi.shape
        device = psi.device
        with _fp32_autocast(device):
            off = _off_diag_mask(n, device).unsqueeze(0)
            if valid_pair is not None:
                off = off & valid_pair
            eye_h = torch.eye(h + 1, dtype=torch.float32, device=device)
            eta = F.softplus(self.log_ridge_eta.float()) + 0.1
            prior_theta = F.softplus(self.prior_theta_raw.float()) / float(h)
            prior_b = self.prior_bias.float()
            w_prior = torch.cat([prior_theta, prior_b.unsqueeze(0)], dim=0)

            thetas, biases = [], []
            for bi in range(b):
                off_b = off[bi] if off.shape[0] > 1 else off[0]
                pos_m = same_tc[bi] & off_b
                neg_m = diff_tc[bi] & off_b
                valid_m = pos_m | neg_m
                if not valid_m.any():
                    thetas.append(prior_theta + 0.0 * eta)
                    biases.append(prior_b)
                    continue
                dist_feat = -psi[bi][valid_m]
                ones = torch.ones(dist_feat.shape[0], 1, dtype=torch.float32, device=device)
                phi = torch.cat([dist_feat, ones], dim=-1)
                y = pos_m[valid_m].float()
                e_scale = 1.0 / float(max(dist_feat.shape[0], 1))
                w = w_prior.clone()
                for _ in range(self.irls_steps):
                    logits_e = torch.matmul(phi, w)
                    p = torch.sigmoid(logits_e)
                    hess_w = (p * (1.0 - p)).clamp_min(1e-3) * e_scale
                    grad = torch.matmul(phi.T, (p - y) * e_scale) + eta * (w - w_prior)
                    h_mat = torch.matmul(phi.T * hess_w.unsqueeze(0), phi) + eta * eye_h
                    h_mat = 0.5 * (h_mat + h_mat.transpose(-1, -2))
                    if h_mat.device.type == "mps":
                        step = torch.linalg.solve(h_mat.cpu(), grad.cpu()).to(h_mat.device)
                    else:
                        step = torch.linalg.solve(h_mat, grad)
                    w_next = w - 0.5 * step
                    w = torch.cat([F.relu(w_next[:-1]), w_next[-1:]], dim=0)
                thetas.append(w[:-1])
                biases.append(w[-1])
            return torch.stack(thetas, dim=0), torch.stack(biases, dim=0)

    def _solve_mixture_ridge_irls(
        self,
        psi: Tensor,
        same_tc: Tensor,
        diff_tc: Tensor,
        valid_pair: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        b, n, _, h = psi.shape
        m = self.num_mixtures
        device = psi.device
        with _fp32_autocast(device):
            off = _off_diag_mask(n, device).unsqueeze(0)
            if valid_pair is not None:
                off = off & valid_pair
            eye_h = torch.eye(h + 1, dtype=torch.float32, device=device)
            eta = F.softplus(self.log_ridge_eta.float()) + 0.1
            tau = F.softplus(self.mix_log_temp.float()) + 0.5
            log_pi = F.log_softmax(self.mix_logits.float(), dim=0)
            prior_theta = F.softplus(self.mix_prior_theta_raw.float()) / float(h)
            prior_b = self.mix_prior_bias.float()
            w_prior = torch.cat([prior_theta, prior_b.unsqueeze(-1)], dim=-1)

            thetas, biases = [], []
            for bi in range(b):
                off_b = off[bi] if off.shape[0] > 1 else off[0]
                pos_m = same_tc[bi] & off_b
                neg_m = diff_tc[bi] & off_b
                valid_m = pos_m | neg_m
                if not valid_m.any():
                    thetas.append(prior_theta + 0.0 * eta)
                    biases.append(prior_b)
                    continue
                dist_feat = -psi[bi][valid_m]
                ones = torch.ones(dist_feat.shape[0], 1, dtype=torch.float32, device=device)
                phi = torch.cat([dist_feat, ones], dim=-1)
                y = pos_m[valid_m].float()
                e_scale = 1.0 / float(max(dist_feat.shape[0], 1))
                w = w_prior.clone()
                for _ in range(self.irls_steps):
                    s_m = torch.matmul(phi, w.transpose(0, 1))
                    scaled = tau * s_m + log_pi.unsqueeze(0)
                    s_mix = torch.logsumexp(scaled, dim=-1) / tau
                    resp = torch.softmax(scaled, dim=-1)
                    p_mix = torch.sigmoid(s_mix)
                    err = p_mix - y
                    p_var = (p_mix * (1.0 - p_mix)).clamp_min(1e-3)
                    w_new_list = []
                    for mi in range(m):
                        r_mi = resp[:, mi]
                        grad_m = torch.matmul(phi.T, (err * r_mi) * e_scale) + eta * (w[mi] - w_prior[mi])
                        hess_w = (r_mi.pow(2) * p_var).clamp_min(1e-4) * e_scale
                        h_mat = torch.matmul(phi.T * hess_w.unsqueeze(0), phi) + eta * eye_h
                        h_mat = 0.5 * (h_mat + h_mat.transpose(-1, -2))
                        if h_mat.device.type == "mps":
                            step = torch.linalg.solve(h_mat.cpu(), grad_m.cpu()).to(h_mat.device)
                        else:
                            step = torch.linalg.solve(h_mat, grad_m)
                        w_next = w[mi] - 0.5 * step
                        w_new_list.append(torch.cat([F.relu(w_next[:-1]), w_next[-1:]], dim=0))
                    w = torch.stack(w_new_list, dim=0)
                thetas.append(w[:, :-1])
                biases.append(w[:, -1])
            return torch.stack(thetas, dim=0), torch.stack(biases, dim=0)

    def forward(
        self,
        x: Tensor,
        hints: Tensor | None = None,
        hint_mask: Tensor | None = None,
        item_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        b, n, _ = x.shape
        device, dtype = x.device, x.dtype
        im, valid_pair, n_valid = _resolve_masks(b, n, device, item_mask=item_mask)
        psi = self._whitened_sq_dists(x, item_mask=im, valid_pair=valid_pair, n_valid=n_valid)

        if hints is not None:
            hm_in = (hints != -1) if hint_mask is None else hint_mask
            if valid_pair is not None:
                if hm_in.dtype != torch.bool:
                    raise TypeError(f"same_hints_mask must be torch.bool, got {hm_in.dtype}")
                hm_valid = hm_in & valid_pair
            else:
                hm_valid = hm_in
            _validate_hint_values(hints, hm_valid, name="same_hints")
            same_tc, diff_tc = _hint_transitive_closure(hints, hm_valid, valid_pair=valid_pair)
        else:
            eye = torch.eye(n, dtype=torch.bool, device=device).unsqueeze(0).expand(b, n, n)
            same_tc = (eye & valid_pair) if valid_pair is not None else eye
            diff_tc = torch.zeros(b, n, n, dtype=torch.bool, device=device)

        mix_scores: Tensor | None = None
        if self.num_mixtures == 1:
            theta_same, b_star = self._solve_nonneg_ridge_irls(psi, same_tc, diff_tc, valid_pair=valid_pair)
            with _fp32_autocast(device):
                s0 = -(psi * theta_same.view(b, 1, 1, self.num_subspaces)).sum(dim=-1) + b_star.view(b, 1, 1)
                s0 = 0.5 * (s0 + s0.transpose(-1, -2))
        else:
            theta_same, b_star = self._solve_mixture_ridge_irls(psi, same_tc, diff_tc, valid_pair=valid_pair)
            with _fp32_autocast(device):
                ms = -(
                    psi.unsqueeze(-2) * theta_same.view(b, 1, 1, self.num_mixtures, self.num_subspaces)
                ).sum(dim=-1) + b_star.view(b, 1, 1, self.num_mixtures)
                ms = 0.5 * (ms + ms.transpose(1, 2))
                tau = F.softplus(self.mix_log_temp.float()) + 0.5
                log_pi = F.log_softmax(self.mix_logits.float(), dim=0).view(1, 1, 1, self.num_mixtures)
                s0 = torch.logsumexp(tau * ms + log_pi, dim=-1) / tau
                s0 = 0.5 * (s0 + s0.transpose(-1, -2))
                if valid_pair is not None:
                    ms = ms * valid_pair.unsqueeze(-1).float()
                mix_scores = ms

        with _fp32_autocast(device):
            off = _off_diag_mask(n, device).unsqueeze(0)
            closure_bias = (
                F.softplus(self.closure_same_bias.float()) * (same_tc & off).float()
                - F.softplus(self.closure_diff_bias.float()) * diff_tc.float()
            )
            if valid_pair is not None:
                vp_f = valid_pair.float()
                s0 = s0 * vp_f
                closure_bias = closure_bias * vp_f
            cluster_bias = (s0 + closure_bias).to(dtype)

        u = self.cluster_in(x)
        if im is not None:
            u = u * im.unsqueeze(-1).to(u.dtype)
        for layer in self.cluster_layers:
            u = layer(u, cluster_bias, item_mask=im)
        u = self.cluster_norm(u)
        if im is not None:
            u = u * im.unsqueeze(-1).to(u.dtype)

        ui = u.unsqueeze(2).expand(b, n, n, -1)
        uj = u.unsqueeze(1).expand(b, n, n, -1)
        p_feat_sym = torch.cat([0.5 * (ui + uj), (ui - uj).abs()], dim=-1)
        res_raw = self.cluster_pair_head(p_feat_sym).squeeze(-1)

        with _fp32_autocast(device):
            res = 0.5 * (res_raw.float() + res_raw.float().transpose(-1, -2))
            zero_tie = 0.0 * (self.closure_same_bias.float() + self.closure_diff_bias.float())
            logits = s0 + self.cluster_res_scale.float() * res + closure_bias + zero_tie
            logits = 0.5 * (logits + logits.transpose(-1, -2))
            if valid_pair is not None:
                logits = logits * valid_pair.float()

        out_dict: dict[str, Tensor] = {
            "logits": logits.to(dtype),
            "s0": s0.to(dtype),
            "theta_same": theta_same.to(dtype),
            "b_star": b_star.to(dtype),
            "same_tc": same_tc,
            "diff_tc": diff_tc,
            "psi": psi.to(dtype),
        }
        if mix_scores is not None:
            out_dict["mix_scores"] = mix_scores.to(dtype)
        return out_dict


class RoleAwarePhrasePairCrossScorer(nn.Module):
    """Header-FiLM Asymmetric Role-Aware Phrase-Pair Cross-Attention Pointer."""

    def __init__(
        self,
        d_model: int,
        d_pair: int = 128,
        d_hdr: int | None = None,
        phrase_dim: int = 128,
        val_dim: int = 64,
        num_heads: int = 4,
        max_bins: int = 24,
        chunk_size: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if phrase_dim % num_heads != 0 or val_dim % num_heads != 0:
            raise ValueError(
                f"phrase_dim ({phrase_dim}) and val_dim ({val_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.d_model = d_model
        self.d_pair = d_pair
        self.d_hdr = d_model if d_hdr is None else d_hdr
        self.phrase_dim = phrase_dim
        self.val_dim = val_dim
        self.num_heads = num_heads
        self.head_dim = phrase_dim // num_heads
        self.val_head_dim = val_dim // num_heads
        self.max_bins = max(1, max_bins)
        self.chunk_size = max(1, chunk_size)

        self.norm_tok = RMSNorm(d_model)
        self.norm_hdr = RMSNorm(self.d_hdr)

        self.q_src_proj = nn.Linear(d_model, phrase_dim, bias=False)
        self.k_dst_proj = nn.Linear(d_model, phrase_dim, bias=False)
        self.hdr_film = nn.Linear(self.d_hdr, 4 * phrase_dim)
        nn.init.normal_(self.hdr_film.weight, mean=0.0, std=0.02 / math.sqrt(self.d_hdr))
        nn.init.zeros_(self.hdr_film.bias)

        self.v_src_proj = nn.Linear(d_model, val_dim, bias=False)
        self.v_dst_proj = nn.Linear(d_model, val_dim, bias=False)
        self.v_src_norm = RMSNorm(val_dim)
        self.v_dst_norm = RMSNorm(val_dim)

        self.align_log_temp = nn.Parameter(torch.tensor(math.log(8.0), dtype=torch.float32))
        self.pool_log_temp = nn.Parameter(torch.tensor(math.log(6.0), dtype=torch.float32))

        self.cmp_mlp = nn.Sequential(
            RMSNorm(4 * val_dim),
            nn.Linear(4 * val_dim, 96),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        feat_dim = 128
        self.feat_dim = feat_dim
        sim_dim = 2 + num_heads
        rel_in_dim = feat_dim + sim_dim
        dir_in_dim = feat_dim + sim_dim

        self.to_pair_sym = _zero_init_linear(nn.Linear(feat_dim, d_pair, bias=False))
        self.to_pair_anti = _zero_init_linear(nn.Linear(feat_dim, d_pair, bias=False))
        self.rel_head = _zero_init_linear(nn.Linear(rel_in_dim, 1))
        self.dir_head = _zero_init_linear(nn.Linear(dir_in_dim, 1, bias=False))

        self.aux_ptr_rel_head = nn.Linear(rel_in_dim, 1)
        self.aux_ptr_dir_head = nn.Linear(dir_in_dim, 1, bias=False)

    def _bin_packed_tokens(
        self,
        q_all: Tensor,
        k_all: Tensor,
        vs_all: Tensor,
        vd_all: Tensor,
        segment_ids: Tensor,
        item_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        bsz, seq_len, _ = q_all.shape
        n_items = item_mask.shape[1]
        device = q_all.device

        seg_item = segment_ids - 1
        is_item_tok = (seg_item >= 0) & (seg_item < n_items)
        seg_clamped = seg_item.clamp(0, max(0, n_items - 1))
        tok_pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

        big_pos = torch.full((bsz, n_items), seq_len, dtype=torch.long, device=device)
        neg_pos = torch.full((bsz, n_items), -1, dtype=torch.long, device=device)
        s_pos = big_pos.scatter_reduce(
            1, seg_clamped, torch.where(is_item_tok, tok_pos, seq_len), reduce="amin", include_self=True
        )
        e_pos = neg_pos.scatter_reduce(
            1, seg_clamped, torch.where(is_item_tok, tok_pos, -1), reduce="amax", include_self=True
        )
        raw_lens = (e_pos - s_pos + 1).clamp(min=0) * item_mask.long()
        eff_lens = torch.where(raw_lens > 1, raw_lens - 1, raw_lens)
        k_bins = min(self.max_bins, max(1, int(eff_lens.max().item())))

        tok_s = s_pos.gather(1, seg_clamped)
        tok_l = eff_lens.gather(1, seg_clamped).clamp(min=1)
        local_u = tok_pos - tok_s
        valid_content = (
            is_item_tok
            & item_mask.gather(1, seg_clamped)
            & (local_u >= 0)
            & (local_u < eff_lens.gather(1, seg_clamped))
        )
        bin_idx = torch.where(
            tok_l > k_bins,
            (local_u * k_bins) // tok_l,
            local_u.clamp(0, k_bins - 1),
        ).clamp(0, k_bins - 1)

        flat_bin = seg_clamped * k_bins + bin_idx
        vc_f = valid_content.float().unsqueeze(-1)
        nk = n_items * k_bins
        b_cnt = torch.zeros((bsz, nk), dtype=torch.float32, device=device)
        b_cnt.scatter_add_(1, flat_bin, valid_content.float())
        m_tok = (b_cnt > 0.5).view(bsz, n_items, k_bins)
        denom = b_cnt.clamp_min(1.0).unsqueeze(-1)

        def _scatter_avg(x: Tensor) -> Tensor:
            d = x.shape[-1]
            acc = torch.zeros((bsz, nk, d), dtype=torch.float32, device=device)
            acc.scatter_add_(1, flat_bin.unsqueeze(-1).expand(-1, -1, d), x.float() * vc_f)
            return (acc / denom).view(bsz, n_items, k_bins, d)

        return (
            _scatter_avg(q_all),
            _scatter_avg(k_all),
            _scatter_avg(vs_all),
            _scatter_avg(vd_all),
            m_tok,
        )

    def forward(
        self,
        h_tok: Tensor,
        h_hdr: Tensor,
        tok_mask: Tensor | None = None,
        item_mask: Tensor | None = None,
        segment_ids: Tensor | None = None,
    ) -> dict[str, Tensor]:
        dtype = h_tok.dtype
        device = h_tok.device

        hdr_n = self.norm_hdr(h_hdr)
        gq, bq, gk, bk = self.hdr_film(hdr_n).chunk(4, dim=-1)

        h_tn = self.norm_tok(h_tok)
        if h_tok.dim() == 4:
            bsz, n_items, k_bins, _ = h_tok.shape
            im = (
                (item_mask if item_mask.dtype == torch.bool else (item_mask > 0))
                if item_mask is not None
                else torch.ones((bsz, n_items), dtype=torch.bool, device=device)
            )
            q_raw = self.q_src_proj(h_tn)
            k_raw = self.k_dst_proj(h_tn)
            vs_raw = self.v_src_norm(self.v_src_proj(h_tn))
            vd_raw = self.v_dst_norm(self.v_dst_proj(h_tn))

            if tok_mask is not None:
                m_tok = (tok_mask if tok_mask.dtype == torch.bool else (tok_mask > 0)) & im.unsqueeze(-1)
            else:
                m_tok = im.unsqueeze(-1).expand(bsz, n_items, k_bins)

            if k_bins > self.max_bins:
                k_out = self.max_bins
                pos = torch.arange(k_bins, device=device, dtype=torch.long)
                b_idx = ((pos * k_out) // k_bins).clamp(0, k_out - 1)
                b_exp = b_idx.view(1, 1, k_bins).expand(bsz, n_items, k_bins)
                mf = m_tok.float()
                cnt = torch.zeros((bsz, n_items, k_out), dtype=torch.float32, device=device)
                cnt.scatter_add_(2, b_exp, mf)
                denom = cnt.clamp_min(1.0).unsqueeze(-1)

                def _pool_k(t: Tensor) -> Tensor:
                    d = t.shape[-1]
                    acc = torch.zeros((bsz, n_items, k_out, d), dtype=torch.float32, device=device)
                    acc.scatter_add_(2, b_exp.unsqueeze(-1).expand(-1, -1, -1, d), t.float() * mf.unsqueeze(-1))
                    return acc / denom

                q_item = _pool_k(q_raw)
                k_item = _pool_k(k_raw)
                vs_item = _pool_k(vs_raw)
                vd_item = _pool_k(vd_raw)
                m_tok = cnt > 0.5
                k_bins = k_out
            else:
                q_item, k_item = q_raw.float(), k_raw.float()
                vs_item, vd_item = vs_raw.float(), vd_raw.float()
        elif h_tok.dim() == 3:
            if segment_ids is None or item_mask is None:
                raise ValueError("3D packed h_tok requires both segment_ids and item_mask")
            im = item_mask if item_mask.dtype == torch.bool else (item_mask > 0)
            bsz, n_items = im.shape
            q_all = self.q_src_proj(h_tn)
            k_all = self.k_dst_proj(h_tn)
            vs_all = self.v_src_norm(self.v_src_proj(h_tn))
            vd_all = self.v_dst_norm(self.v_dst_proj(h_tn))
            q_item, k_item, vs_item, vd_item, m_tok = self._bin_packed_tokens(
                q_all, k_all, vs_all, vd_all, segment_ids, im
            )
            k_bins = m_tok.shape[-1]
        else:
            raise ValueError(f"h_tok must be 3D or 4D, got {h_tok.dim()}D")

        h_cnt = self.num_heads
        with _fp32_autocast(device):
            q_mod = q_item * (1.0 + gq.float().view(bsz, 1, 1, self.phrase_dim)) + bq.float().view(
                bsz, 1, 1, self.phrase_dim
            )
            k_mod = k_item * (1.0 + gk.float().view(bsz, 1, 1, self.phrase_dim)) + bk.float().view(
                bsz, 1, 1, self.phrase_dim
            )
            m_tok_f = m_tok.float().unsqueeze(-1)
            q_mod = q_mod * m_tok_f
            k_mod = k_mod * m_tok_f
            vs_item = vs_item * m_tok_f
            vd_item = vd_item * m_tok_f

            q_h = F.normalize(
                q_mod.view(bsz, n_items, k_bins, h_cnt, self.head_dim), p=2, dim=-1, eps=1e-6
            ).permute(0, 1, 3, 2, 4)
            k_h = F.normalize(
                k_mod.view(bsz, n_items, k_bins, h_cnt, self.head_dim), p=2, dim=-1, eps=1e-6
            ).permute(0, 1, 3, 2, 4)
            vd_h = vd_item.view(bsz, n_items, k_bins, h_cnt, self.val_head_dim).permute(0, 1, 3, 2, 4)

            align_temp = self.align_log_temp.float().exp().clamp(1.0, 30.0)
            pool_temp = self.pool_log_temp.float().exp().clamp(1.0, 30.0)

            chunk_i = min(self.chunk_size, max(1, n_items))
            f_dir_chunks = []
            sim_chunks = []
            m_k_all = m_tok[:, None, :, None, None, :]
            has_k_all = m_k_all.any(dim=-1, keepdim=True)

            for i0 in range(0, n_items, chunk_i):
                i1 = min(n_items, i0 + chunk_i)
                q_chunk = q_h[:, i0:i1]
                vs_chunk = vs_item[:, i0:i1]
                m_q = m_tok[:, i0:i1, None, :]
                has_q = m_q.any(dim=-1, keepdim=True)
                mq_f = m_q.float()

                sim_uv = torch.einsum("bihkd,bjhld->bijhkl", q_chunk, k_h)
                sim_masked = torch.where(
                    has_k_all,
                    (sim_uv * align_temp).masked_fill(~m_k_all, float("-inf")),
                    torch.zeros_like(sim_uv),
                )
                a_uv = torch.softmax(sim_masked, dim=-1) * m_k_all.float()
                c_h = torch.einsum("bijhkl,bjhld->bijhkd", a_uv, vd_h)
                c_ij = c_h.permute(0, 1, 2, 4, 3, 5).reshape(bsz, i1 - i0, n_items, k_bins, self.val_dim)

                sim_for_max = torch.where(
                    has_k_all,
                    sim_uv.masked_fill(~m_k_all, -1e4),
                    torch.zeros_like(sim_uv),
                )
                max_sim_uh = sim_for_max.amax(dim=-1).clamp(-1.0, 1.0) * has_k_all.squeeze(-1).float()
                max_sim_u = max_sim_uh.mean(dim=3)
                pool_logits = torch.where(
                    has_q,
                    (max_sim_u * pool_temp).masked_fill(~m_q, float("-inf")),
                    torch.zeros_like(max_sim_u),
                )
                w_u = torch.softmax(pool_logits, dim=-1) * mq_f

                top_sim = (w_u * max_sim_u).sum(dim=-1, keepdim=True)
                mean_sim = (max_sim_u * mq_f).sum(dim=-1, keepdim=True) / mq_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                head_sim = (w_u.unsqueeze(-1) * max_sim_uh.permute(0, 1, 2, 4, 3)).sum(dim=-2)
                sim_chunks.append(torch.cat([top_sim, mean_sim, head_sim], dim=-1))

                vs_exp = vs_chunk[:, :, None, :, :].expand(-1, -1, n_items, -1, -1)
                cmp_in = torch.cat([vs_exp, c_ij, vs_exp - c_ij, vs_exp * c_ij], dim=-1).to(dtype)
                f_u = self.cmp_mlp(cmp_in).float()
                f_top = (w_u.unsqueeze(-1) * f_u).sum(dim=3)
                f_mean = (mq_f.unsqueeze(-1) * f_u).sum(dim=3) / mq_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                f_dir_chunks.append(torch.cat([f_top, f_mean], dim=-1))

            pm_f = (im[:, :, None] & im[:, None, :]).float()
            f_dir = torch.cat(f_dir_chunks, dim=1) * pm_f.unsqueeze(-1)
            sim_dir = torch.cat(sim_chunks, dim=1) * pm_f.unsqueeze(-1)

            f_sym = 0.5 * (f_dir + f_dir.transpose(1, 2))
            f_anti = 0.5 * (f_dir - f_dir.transpose(1, 2))
            sim_sym = 0.5 * (sim_dir + sim_dir.transpose(1, 2))
            sim_anti = 0.5 * (sim_dir - sim_dir.transpose(1, 2))

            rel_in = torch.cat([f_sym, sim_sym], dim=-1).to(dtype)
            dir_in = torch.cat([f_anti, sim_anti], dim=-1).to(dtype)

        pair_delta = (self.to_pair_sym(f_sym.to(dtype)) + self.to_pair_anti(f_anti.to(dtype))) * pm_f.unsqueeze(-1).to(
            dtype
        )

        delta_r_raw = self.rel_head(rel_in).squeeze(-1).float()
        delta_d_raw = self.dir_head(dir_in).squeeze(-1).float()
        aux_rel_raw = self.aux_ptr_rel_head(rel_in).squeeze(-1).float()
        aux_dir_raw = self.aux_ptr_dir_head(dir_in).squeeze(-1).float()

        with _fp32_autocast(device):
            delta_r_ptr = 0.5 * (delta_r_raw + delta_r_raw.transpose(-1, -2)) * pm_f
            delta_d_ptr = 0.5 * (delta_d_raw - delta_d_raw.transpose(-1, -2)) * pm_f
            aux_ptr_rel = 0.5 * (aux_rel_raw + aux_rel_raw.transpose(-1, -2)) * pm_f
            aux_ptr_dir = 0.5 * (aux_dir_raw - aux_dir_raw.transpose(-1, -2)) * pm_f

        return {
            "f_dir": f_dir.to(dtype),
            "f_sym": f_sym.to(dtype),
            "f_anti": f_anti.to(dtype),
            "sim_dir": sim_dir.to(dtype),
            "sim_sym": sim_sym.to(dtype),
            "sim_anti": sim_anti.to(dtype),
            "phrase_to_pair": pair_delta,
            "delta_r_ptr": delta_r_ptr.to(dtype),
            "delta_d_ptr": delta_d_ptr.to(dtype),
            "aux_ptr_rel": aux_ptr_rel.to(dtype),
            "aux_ptr_dir": aux_ptr_dir.to(dtype),
        }


class RuleApplicabilityHead(nn.Module):
    """Lightweight room-level rule-applicability & abstention classifier."""

    def __init__(
        self,
        d_hdr: int,
        d_node: int,
        n_logit_stats: int = 6,
        d_hidden: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_hdr = d_hdr
        self.d_node = d_node
        self.n_logit_stats = n_logit_stats
        self.d_hidden = d_hidden
        d_align = min(d_hidden, 64)

        self.hdr_norm = RMSNorm(d_hdr)
        self.item_norm = RMSNorm(d_node)
        self.hdr_align = nn.Linear(d_hdr, d_align, bias=False)
        self.item_align = nn.Linear(d_node, d_align, bias=False)

        in_dim = d_hdr + d_node + n_logit_stats + 1
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.SiLU(),
            nn.Linear(d_hidden // 2, 1),
        )

    @staticmethod
    def _compute_logit_stats(
        pair_logits: Tensor,
        item_mask: Tensor | None,
        pair_mask: Tensor | None,
        n_valid: Tensor,
        n_stats: int,
    ) -> Tensor:
        b, n, _ = pair_logits.shape
        device = pair_logits.device
        with _fp32_autocast(device):
            lf = pair_logits.float().clamp(-50.0, 50.0)
            off = _off_diag_mask(n, device).unsqueeze(0).expand(b, n, n)
            _, pm, _ = _resolve_masks(b, n, device, item_mask=item_mask, pair_mask=pair_mask)
            valid = off & pm if pm is not None else off
            vf = valid.float()
            cnt = vf.sum(dim=(1, 2)).clamp_min(1.0)
            has_any = valid.any(dim=(1, 2))

            lf_max_in = torch.where(
                has_any.view(b, 1, 1),
                lf.masked_fill(~valid, float("-inf")),
                torch.zeros_like(lf),
            )
            max_logit = torch.where(has_any, lf_max_in.amax(dim=(1, 2)), torch.zeros(b, device=device))

            row_has = valid.any(dim=-1)
            row_in = torch.where(
                row_has.unsqueeze(-1),
                lf.masked_fill(~valid, float("-inf")),
                torch.zeros_like(lf),
            )
            row_max = torch.where(row_has, row_in.amax(dim=-1), torch.zeros(b, n, device=device))
            mean_row_max = (row_max * row_has.float()).sum(dim=-1) / row_has.float().sum(dim=-1).clamp_min(1.0)

            mean_logit = (lf * vf).sum(dim=(1, 2)) / cnt
            var_logit = (((lf - mean_logit.view(b, 1, 1)).pow(2)) * vf).sum(dim=(1, 2)) / cnt
            std_logit = torch.sqrt(var_logit.clamp_min(1e-6)) * has_any.float()
            frac_pos = (torch.sigmoid(lf) * vf).sum(dim=(1, 2)) / cnt
            log_n = torch.log(n_valid.clamp_min(2.0)).float()

            base = torch.stack([max_logit, mean_row_max, mean_logit, std_logit, frac_pos, log_n], dim=-1)
            if n_stats == 6:
                return base
            if n_stats < 6:
                return base[:, :n_stats]
            pad = torch.zeros((b, n_stats - 6), dtype=torch.float32, device=device)
            return torch.cat([base, pad], dim=-1)

    def forward(
        self,
        h_hdr: Tensor,
        h_items: Tensor,
        pair_logits: Tensor | None = None,
        max_logit_stats: Tensor | None = None,
        item_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        b, n, _ = h_items.shape
        device, dtype = h_items.device, h_items.dtype
        im, pm, n_valid = _resolve_masks(b, n, device, item_mask=item_mask, pair_mask=pair_mask)

        with _fp32_autocast(device):
            if im is not None:
                im_f = im.unsqueeze(-1).float()
                h_mean = (h_items.float() * im_f).sum(dim=1) / n_valid.clamp_min(1.0).view(b, 1)
            else:
                h_mean = h_items.float().mean(dim=1)

            if max_logit_stats is not None:
                stats = max_logit_stats.float().clamp(-50.0, 50.0)
                if stats.shape != (b, self.n_logit_stats):
                    raise ValueError(
                        f"max_logit_stats must have shape ({b}, {self.n_logit_stats}), got {tuple(stats.shape)}"
                    )
            elif pair_logits is not None:
                stats = self._compute_logit_stats(
                    pair_logits, item_mask=im, pair_mask=pm, n_valid=n_valid, n_stats=self.n_logit_stats
                )
            else:
                stats = torch.zeros((b, self.n_logit_stats), dtype=torch.float32, device=device)

        hdr_n = self.hdr_norm(h_hdr)
        item_n = self.item_norm(h_mean.to(dtype))
        ha = self.hdr_align(hdr_n)
        ia = self.item_align(item_n)

        with _fp32_autocast(device):
            align_cos = F.cosine_similarity(ha.float(), ia.float(), dim=-1, eps=1e-6).unsqueeze(-1)
            feat = torch.cat([hdr_n.float(), item_n.float(), stats, align_cos], dim=-1).to(dtype)

        app_logit_raw = self.mlp(feat).squeeze(-1)
        with _fp32_autocast(device):
            app_logit = app_logit_raw.float()
            p_app = torch.sigmoid(app_logit)
            abstain_prob = 1.0 - p_app

        return {
            "app_logit": app_logit.to(dtype),
            "p_app": p_app.to(dtype),
            "abstain_prob": abstain_prob.to(dtype),
            "logit_stats": stats.to(dtype),
            "align_cos": align_cos.squeeze(-1).to(dtype),
        }


class RelationBranches(nn.Module):
    """Residual v0.2 relational branch suite (role, same, triangle, applicability)."""

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        d, c = int(cfg.hidden_size), int(cfg.pair_dim)
        self.role = RoleAwarePhrasePairCrossScorer(
            d,
            c,
            phrase_dim=int(cfg.phrase_dim),
            num_heads=int(cfg.phrase_heads),
            max_bins=int(cfg.phrase_max_bins),
        )
        self.same = SubspaceMetricSameHead(d, num_mixtures=4)
        self.triangle = DualPathTriangleBlock(c, use_signed_inhibitory_witness=True)
        self.applicability = RuleApplicabilityHead(d, d)
        self.gates = nn.ParameterDict({name: nn.Parameter(torch.zeros(())) for name in RELATION_BRANCH_NAMES})
        for name in RELATION_BRANCH_NAMES:
            getattr(self, name).register_buffer("residual_gain", torch.ones(()))

    def gate(self, name: str) -> Tensor:
        return self.gates[name] * getattr(self, name).residual_gain


# ---------------------------------------------------------------------------
# 2. Factorized Directed Edge Head & Hodge Flow Order Head
# ---------------------------------------------------------------------------


def _stable_product_logit(r: Tensor, d: Tensor) -> Tensor:
    with _fp32_autocast(r.device):
        rf, df = r.float(), d.float()
        log_p = F.logsigmoid(rf) + F.logsigmoid(df)
        log_1mp = torch.logaddexp(F.logsigmoid(-rf), F.logsigmoid(rf) + F.logsigmoid(-df))
        return log_p - log_1mp


def _softplus_zero_init(x: Tensor) -> Tensor:
    zero = torch.zeros((), dtype=x.dtype, device=x.device)
    shifted = F.softplus(x) - F.softplus(zero)
    clamped = shifted.clamp_min(0.0)
    return clamped.detach() + (shifted - shifted.detach())


class FactorizedDirectedEdgeHead(nn.Module):
    """Factorized Directed Edge Head with symmetric relatedness, skew direction, and null threshold."""

    def __init__(
        self,
        d_pair: int = 128,
        d_node: int = 256,
        d_hdr: int = 128,
        d_biaff: int = 128,
        use_bounded_potential: bool = True,
    ) -> None:
        super().__init__()
        self.d_pair = d_pair
        self.d_node = d_node
        self.d_hdr = d_hdr
        self.d_biaff = d_biaff
        self.use_bounded_potential = bool(use_bounded_potential)

        self.norm_h = RMSNorm(d_node)
        self.q_bi = nn.Linear(d_node, d_biaff, bias=False)
        self.k_bi = nn.Linear(d_node, d_biaff, bias=False)
        self.q_bi_norm = RMSNorm(d_biaff)
        self.k_bi_norm = RMSNorm(d_biaff)
        self.hdr_film = nn.Linear(d_hdr, 4 * d_biaff)
        nn.init.normal_(self.hdr_film.weight, mean=0.0, std=0.02 / math.sqrt(d_hdr))
        nn.init.zeros_(self.hdr_film.bias)

        self.w_bi = nn.Parameter(torch.randn(d_biaff, d_biaff) * (1.0 / math.sqrt(d_biaff)))
        self.w_s = nn.Linear(d_biaff, 1, bias=False)
        self.w_t = nn.Linear(d_biaff, 1, bias=False)

        self.norm_z_sym = RMSNorm(d_pair)
        self.head_rel = nn.Sequential(
            nn.Linear(d_pair, d_pair // 2),
            nn.SiLU(),
            nn.Linear(d_pair // 2, 1),
        )
        self.alpha_rel = nn.Parameter(torch.tensor(0.5))

        self.norm_z_anti = RMSNorm(d_pair)
        self.head_dir = nn.Sequential(
            nn.Linear(d_pair, d_pair // 2),
            nn.SiLU(),
            nn.Linear(d_pair // 2, 1, bias=False),
        )
        self.alpha_dir = nn.Parameter(torch.tensor(0.5))
        self.head_pot = nn.Sequential(
            nn.Linear(d_node, d_node // 2),
            nn.SiLU(),
            nn.Linear(d_node // 2, 1, bias=False),
        )
        self.gamma_pot = nn.Parameter(torch.tensor(0.5))
        if self.use_bounded_potential:
            self.kappa_pot = nn.Parameter(torch.tensor(1.0))
            self.beta_prox = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_parameter("kappa_pot", None)
            self.register_parameter("beta_prox", None)

        self.bi_gate_hdr = nn.Linear(d_hdr, 1)
        self.bi_scale = nn.Parameter(torch.tensor(0.0))
        self.head_bi_res = nn.Linear(d_pair, 1)

        self.head_null = nn.Sequential(
            nn.Linear(d_node + d_hdr + 1, d_node // 2),
            nn.SiLU(),
            nn.Linear(d_node // 2, 1),
        )
        self.head_th = nn.Sequential(
            nn.Linear(d_hdr + 1, d_hdr // 2),
            nn.SiLU(),
            nn.Linear(d_hdr // 2, 1),
        )

    def forward(
        self,
        z: Tensor,
        h: Tensor,
        h_hdr: Tensor,
        is_dag_or_tree: Tensor | None = None,
        item_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
        delta_r_ptr: Tensor | None = None,
        delta_d_ptr: Tensor | None = None,
    ) -> dict[str, Tensor]:
        b, n, _, _ = z.shape
        device, dtype = z.device, z.dtype

        im, pm, n_valid = _resolve_masks(b, n, device, item_mask=item_mask, pair_mask=pair_mask)
        if im is None and pm is not None:
            im = pm.any(dim=-1) | pm.any(dim=-2)

        hn = self.norm_h(h)
        gq, bq, gk, bk = self.hdr_film(h_hdr).chunk(4, dim=-1)
        q = self.q_bi_norm(self.q_bi(hn)) * (1.0 + gq.unsqueeze(1)) + bq.unsqueeze(1)
        k = self.k_bi_norm(self.k_bi(hn)) * (1.0 + gk.unsqueeze(1)) + bk.unsqueeze(1)
        ws_q = self.w_s(q)
        wt_k = self.w_t(k).transpose(-1, -2)

        z_sym = self.norm_z_sym(0.5 * (z + z.transpose(1, 2)))
        r_raw = self.head_rel(z_sym).squeeze(-1)

        z_anti = self.norm_z_anti(0.5 * (z - z.transpose(1, 2)))
        d_raw = self.head_dir(z_anti).squeeze(-1)
        phi_raw = self.head_pot(hn).squeeze(-1)

        delta_bi_raw = self.head_bi_res(z_sym).squeeze(-1)
        bi_gate_raw = self.bi_gate_hdr(h_hdr).squeeze(-1)

        with _fp32_autocast(device):
            log_n_b = torch.log(n_valid.clamp_min(2.0)).view(b, 1, 1)
        log_n_node = log_n_b.expand(b, n, 1).to(dtype)
        h_hdr_exp = h_hdr.unsqueeze(1).expand(b, n, -1)
        t_node_raw = self.head_null(torch.cat([h, h_hdr_exp, log_n_node], dim=-1)).squeeze(-1)
        t_th_raw = self.head_th(torch.cat([h_hdr, log_n_node[:, 0, :]], dim=-1)).squeeze(-1)

        with _fp32_autocast(device):
            biaff = (
                torch.matmul(torch.matmul(q.float(), self.w_bi.float()), k.float().transpose(-1, -2))
                / math.sqrt(self.d_biaff)
                + ws_q.float()
                + wt_k.float()
            )
            b_sym = 0.5 * (biaff + biaff.transpose(-1, -2))
            b_anti = 0.5 * (biaff - biaff.transpose(-1, -2))

            r_f = r_raw.float()
            r_ij = 0.5 * (r_f + r_f.transpose(-1, -2)) + self.alpha_rel.float() * b_sym
            if delta_r_ptr is not None:
                drp = delta_r_ptr.float()
                r_ij = r_ij + 0.5 * (drp + drp.transpose(-1, -2))

            d_f = d_raw.float()
            d_pair = 0.5 * (d_f - d_f.transpose(-1, -2))
            phi = phi_raw.float()
            phi_diff = phi.unsqueeze(1) - phi.unsqueeze(2)
            if self.use_bounded_potential:
                assert self.kappa_pot is not None and self.beta_prox is not None
                d_pot = self.gamma_pot.float() * torch.tanh(self.kappa_pot.float() * phi_diff)
                beta_prox_eff = _softplus_zero_init(self.beta_prox.float())
                r_ij = r_ij - beta_prox_eff * phi_diff.abs()
                r_ij = 0.5 * (r_ij + r_ij.transpose(-1, -2))
            else:
                d_pot = self.gamma_pot.float() * phi_diff
            d_ij = d_pair + self.alpha_dir.float() * b_anti + d_pot
            if delta_d_ptr is not None:
                ddp = delta_d_ptr.float()
                d_ij = d_ij + 0.5 * (ddp - ddp.transpose(-1, -2))
            d_ij = 0.5 * (d_ij - d_ij.transpose(-1, -2))

            p_asym = torch.sigmoid(r_ij) * torch.sigmoid(d_ij)
            logit_asym = _stable_product_logit(r_ij, d_ij)

            delta_bi_f = delta_bi_raw.float()
            delta_bi = 0.5 * (delta_bi_f + delta_bi_f.transpose(-1, -2))
            g_bi = torch.sigmoid(bi_gate_raw.float()) * self.bi_scale.float()
            if is_dag_or_tree is not None:
                dag_flag = is_dag_or_tree.to(device=device, dtype=torch.bool).view(-1)
                g_bi = torch.where(dag_flag, torch.zeros_like(g_bi), g_bi)
            logit_raw = logit_asym + g_bi.view(b, 1, 1) * delta_bi

            t_i_raw = t_node_raw.float() + t_th_raw.float().unsqueeze(1)
            if is_dag_or_tree is not None:
                dag_flag_b = is_dag_or_tree.to(device=device, dtype=torch.bool).view(b, 1)
                t_i = torch.where(dag_flag_b, F.softplus(t_i_raw), t_i_raw)
            else:
                t_i = t_i_raw
            z_cal = logit_raw - t_i.unsqueeze(2)

            if im is not None:
                im_f = im.float()
                phi = phi * im_f
                t_i = t_i * im_f
            if pm is not None:
                pm_f = pm.float()
                z_cal = z_cal * pm_f
                logit_raw = logit_raw * pm_f
                p_asym = p_asym * pm_f
                r_ij = r_ij * pm_f
                d_ij = d_ij * pm_f
                b_sym = b_sym * pm_f
                b_anti = b_anti * pm_f
                delta_bi = delta_bi * pm_f

        return {
            "z_cal": z_cal.to(dtype),
            "logit_raw": logit_raw.to(dtype),
            "p_asym": p_asym.to(dtype),
            "r_ij": r_ij.to(dtype),
            "d_ij": d_ij.to(dtype),
            "phi": phi.to(dtype),
            "t_i": t_i.to(dtype),
            "b_sym": b_sym.to(dtype),
            "b_anti": b_anti.to(dtype),
            "delta_bi": delta_bi.to(dtype),
            "g_bi": g_bi.to(dtype),
            "aux_edge_rel": b_sym.to(dtype),
            "aux_edge_dir": b_anti.to(dtype),
        }


class HodgeFlowOrderHead(nn.Module):
    """Hodge-decomposed pairwise order head (potential + skew curl residual + comparability + tie)."""

    def __init__(self, d_pair: int = 128, d_node: int = 256) -> None:
        super().__init__()
        self.norm_h = RMSNorm(d_node)
        self.head_pot = nn.Sequential(
            nn.Linear(d_node, d_node // 2),
            nn.SiLU(),
            nn.Linear(d_node // 2, 1, bias=False),
        )
        self.norm_z_curl = RMSNorm(d_pair)
        self.head_curl = nn.Sequential(
            nn.Linear(d_pair, d_pair // 2),
            nn.SiLU(),
            nn.Linear(d_pair // 2, 1, bias=False),
        )
        self.norm_z_comp = RMSNorm(d_pair)
        self.head_comp = nn.Sequential(
            nn.Linear(d_pair, d_pair // 2),
            nn.SiLU(),
            nn.Linear(d_pair // 2, 1),
        )
        self.head_tie = _zero_init_linear(nn.Linear(d_pair, 1))

    def forward(
        self,
        z: Tensor,
        h: Tensor,
        item_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        b, n, _, _ = z.shape
        dtype = z.dtype
        im, pm, _ = _resolve_masks(b, n, z.device, item_mask=item_mask, pair_mask=pair_mask)
        if im is None and pm is not None:
            im = pm.any(dim=-1) | pm.any(dim=-2)

        s_raw = self.head_pot(self.norm_h(h)).squeeze(-1)
        g_raw = self.head_curl(self.norm_z_curl(z)).squeeze(-1)
        z_sym = self.norm_z_comp(0.5 * (z + z.transpose(1, 2)))
        c_raw = self.head_comp(z_sym).squeeze(-1)
        t_res_raw = self.head_tie(z_sym).squeeze(-1)

        with _fp32_autocast(z.device):
            s = s_raw.float()
            g_ij = g_raw.float()
            r_ij = g_ij - g_ij.transpose(-1, -2)

            c_f = c_raw.float()
            c_logits = 0.5 * (c_f + c_f.transpose(-1, -2))
            comp = torch.sigmoid(c_logits)

            flow = (s.unsqueeze(2) - s.unsqueeze(1)) + r_ij
            flow = 0.5 * (flow - flow.transpose(-1, -2))

            t_res = 0.5 * (t_res_raw.float() + t_res_raw.float().transpose(-1, -2))
            half_f = 0.5 * flow
            tie_base = -torch.logaddexp(half_f, -half_f)
            tie_logits = tie_base + t_res
            tie_logits = 0.5 * (tie_logits + tie_logits.transpose(-1, -2))
            tie_prob = torch.sigmoid(tie_logits)

            if im is not None:
                s = s * im.float()
            if pm is not None:
                pm_f = pm.float()
                flow = flow * pm_f
                r_ij = r_ij * pm_f
                c_logits = c_logits * pm_f
                comp = comp * pm_f
                tie_logits = tie_logits * pm_f
                tie_prob = tie_prob * pm_f

        return {
            "flow": flow.to(dtype),
            "s": s.to(dtype),
            "curl_res": r_ij.to(dtype),
            "comp_logits": c_logits.to(dtype),
            "comp": comp.to(dtype),
            "tie_logits": tie_logits.to(dtype),
            "tie_prob": tie_prob.to(dtype),
        }


# ---------------------------------------------------------------------------
# 3. Iterative Refinement & Routing Modules
# ---------------------------------------------------------------------------


class _PairformerCallbackAdapter(nn.Module):
    """Thread-safe stateless adapter bridging `PairRecycler` to `WeaveModel._run_pairformer`."""

    def __init__(self) -> None:
        super().__init__()
        self._fn: Callable[..., Tensor] | None = None
        self._lock = threading.Lock()

    @contextmanager
    def bind(self, fn: Callable[..., Tensor]) -> Iterator[None]:
        with self._lock:
            prev = self._fn
            self._fn = fn
            try:
                yield
            finally:
                self._fn = prev

    def forward(
        self,
        u: Tensor,
        pair_mask: Tensor | None = None,
        item_mask: Tensor | None = None,
    ) -> Tensor:
        if self._fn is None:
            raise RuntimeError("_PairformerCallbackAdapter called without an active forward binding")
        return self._fn(u, pair_mask=pair_mask, item_mask=item_mask)


class PairRecycler(nn.Module):
    """Multi-timescale EMA Pairformer recycling with slow-only readout and adaptive halting."""

    def __init__(
        self,
        pairformer: nn.Module | None = None,
        d_pair: int = 128,
        c_slow: int = 64,
        alpha_min: float = 0.15,
        alpha_max: float = 1.0,
        jitter_range: float = 0.25,
        halt_hidden: int = 64,
        halt_init_bias: float = -1.0,
        min_recycles: int | None = None,
    ) -> None:
        super().__init__()
        if not (1 <= c_slow <= d_pair):
            raise ValueError(f"c_slow must be in [1, d_pair={d_pair}], got {c_slow}")
        if not (0.0 < alpha_min <= alpha_max <= 1.0):
            raise ValueError(f"Require 0 < alpha_min <= alpha_max <= 1, got ({alpha_min}, {alpha_max})")
        self._min_recycles_explicit = min_recycles is not None
        resolved_min = 2 if min_recycles is None else int(min_recycles)
        if resolved_min < 1:
            raise ValueError(f"min_recycles must be >= 1, got {min_recycles}")

        self.pairformer = pairformer
        self.d_pair = d_pair
        self.c_slow = c_slow
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.jitter_range = jitter_range
        self.min_recycles = resolved_min
        self._accepts_pair_mask = _fn_accepts_kwarg(pairformer, "pair_mask") if pairformer is not None else False
        self._accepts_item_mask = _fn_accepts_kwarg(pairformer, "item_mask") if pairformer is not None else False

        self.rec_norm = RMSNorm(d_pair)
        self.rec_proj = _zero_init_linear(nn.Linear(d_pair, d_pair, bias=False))

        log_rates = torch.linspace(math.log(alpha_min), math.log(alpha_max), d_pair)
        self.register_buffer("base_alpha", log_rates.exp())

        self.slow_norm = RMSNorm(c_slow)
        self.slow_readout = _zero_init_linear(nn.Linear(c_slow, d_pair, bias=False))

        halt_in = d_pair + c_slow + 3
        self.halt_head = nn.Sequential(
            nn.Linear(halt_in, halt_hidden),
            nn.SiLU(),
            nn.Linear(halt_hidden, 1),
        )
        nn.init.constant_(self.halt_head[-1].bias, halt_init_bias)

    def _call_pairformer(
        self,
        u: Tensor,
        pair_mask: Tensor | None = None,
        item_mask: Tensor | None = None,
        pairformer_fn: Callable[..., Tensor] | None = None,
        fn_accepts_pair_mask: bool | None = None,
        fn_accepts_item_mask: bool | None = None,
    ) -> Tensor:
        fn = pairformer_fn if pairformer_fn is not None else self.pairformer
        if fn is None:
            raise ValueError("PairRecycler requires `pairformer` or `pairformer_fn`.")
        acc_pm = self._accepts_pair_mask if fn_accepts_pair_mask is None else fn_accepts_pair_mask
        acc_im = self._accepts_item_mask if fn_accepts_item_mask is None else fn_accepts_item_mask
        kwargs: dict[str, Tensor] = {}
        if pair_mask is not None and acc_pm:
            kwargs["pair_mask"] = pair_mask
        if item_mask is not None and acc_im:
            kwargs["item_mask"] = item_mask
        return fn(u, **kwargs)

    def forward(
        self,
        z0: Tensor,
        max_recycles: int = 3,
        k_bptt: int = 2,
        halt_thresh: float = 0.85,
        early_stop: bool = False,
        use_jitter: bool = True,
        item_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
        min_recycles: int | None = None,
        pairformer_fn: Callable[..., Tensor] | None = None,
        require_halt_grad: bool = False,
        ponder_weight: float = 0.0,
    ) -> dict[str, Any]:
        if z0.ndim != 4 or z0.shape[-1] != self.d_pair:
            raise ValueError(f"Expected z0 shape [B, N, N, {self.d_pair}], got {tuple(z0.shape)}")
        if max_recycles < 1:
            raise ValueError(f"max_recycles must be >= 1, got {max_recycles}")
        explicit_min = (min_recycles is not None) or self._min_recycles_explicit
        need_halt_grad = bool(require_halt_grad) or (float(ponder_weight) > 0.0)
        if min_recycles is not None:
            raw_min_recycles = int(min_recycles)
        elif need_halt_grad and (not explicit_min) and int(max_recycles) >= 2:
            raw_min_recycles = 1
        else:
            raw_min_recycles = self.min_recycles
        if raw_min_recycles < 1:
            raise ValueError(f"min_recycles must be >= 1, got {raw_min_recycles}")
        eff_min_recycles = min(raw_min_recycles, int(max_recycles))
        early_stop_min = eff_min_recycles

        if pairformer_fn is not None:
            fn_accepts_pm = _fn_accepts_kwarg(pairformer_fn, "pair_mask")
            fn_accepts_im = _fn_accepts_kwarg(pairformer_fn, "item_mask")
        else:
            fn_accepts_pm = self._accepts_pair_mask
            fn_accepts_im = self._accepts_item_mask

        b, n, _, _ = z0.shape
        device = z0.device
        dtype = z0.dtype
        im, pm, n_valid = _resolve_masks(b, n, device, item_mask=item_mask, pair_mask=pair_mask)
        pm_f = pm.unsqueeze(-1).float() if pm is not None else None
        pm_denom = pm_f.sum(dim=(1, 2)).clamp_min(1.0) if pm_f is not None else None

        z = z0
        step_outputs: list[Tensor] = []
        q_halts: list[Tensor] = []
        deltas: list[Tensor] = []

        for r in range(1, max_recycles + 1):
            use_grad = (not self.training) or (k_bptt >= max_recycles) or (r > max_recycles - k_bptt)
            grad_ctx = torch.enable_grad() if (use_grad and torch.is_grad_enabled()) else torch.no_grad()
            with grad_ctx:
                if r == 1:
                    u = z0
                else:
                    inj = self.rec_proj(self.rec_norm(z))
                    if pm is not None:
                        inj = inj * pm.unsqueeze(-1).to(inj.dtype)
                    u = z0 + inj

                z_hat = self._call_pairformer(
                    u,
                    pair_mask=pm,
                    item_mask=im,
                    pairformer_fn=pairformer_fn,
                    fn_accepts_pair_mask=fn_accepts_pm,
                    fn_accepts_item_mask=fn_accepts_im,
                )

                if r == 1:
                    z_next = z_hat
                else:
                    alpha = self.base_alpha.to(device=device, dtype=torch.float32)
                    if self.training and use_jitter and self.jitter_range > 0.0:
                        eps = torch.empty_like(alpha).uniform_(-self.jitter_range, self.jitter_range)
                        alpha = (alpha * eps.exp()).clamp(0.05, 1.0)
                    alpha_v = alpha.view(1, 1, 1, self.d_pair)
                    with _fp32_autocast(device):
                        z_next = ((1.0 - alpha_v) * z.float() + alpha_v * z_hat.float()).to(dtype)

                with _fp32_autocast(device):
                    diff_sq = (z_next.float() - z.float()).pow(2)
                    if pm_f is not None and pm_denom is not None:
                        delta = (diff_sq * pm_f).sum(dim=(1, 2, 3)) / (pm_denom.squeeze(-1) * self.d_pair)
                    else:
                        delta = diff_sq.mean(dim=(1, 2, 3))
                    delta = delta.add(1e-12).sqrt()

                z = z_next if use_grad else z_next.detach()
                step_outputs.append(z)
                deltas.append(delta)

            z_det = z.detach()
            z_rec_n = self.rec_norm(z_det)
            z_slow_n = self.slow_norm(z_det[..., : self.c_slow])
            with _fp32_autocast(device):
                if pm_f is not None and pm_denom is not None:
                    z_pool = (z_rec_n.float() * pm_f).sum(dim=(1, 2)) / pm_denom
                    slow_pool = (z_slow_n.float() * pm_f).sum(dim=(1, 2)) / pm_denom
                else:
                    z_pool = z_rec_n.float().mean(dim=(1, 2))
                    slow_pool = z_slow_n.float().mean(dim=(1, 2))
                log_n = torch.log(n_valid.clamp_min(2.0))
                log_r = torch.full((b,), math.log(float(r)), device=device, dtype=torch.float32)
                halt_feat = torch.cat(
                    [z_pool, slow_pool, delta.detach().unsqueeze(-1), log_r.unsqueeze(-1), log_n.unsqueeze(-1)],
                    dim=-1,
                )
            q_h = torch.sigmoid(self.halt_head(halt_feat.to(self.halt_head[0].weight.dtype)).float().squeeze(-1))
            q_halts.append(q_h)

            if (
                (not self.training)
                and early_stop
                and (r >= early_stop_min)
                and (r < max_recycles)
                and bool(torch.all(q_h >= halt_thresh).item())
            ):
                break

        slow_features = self.slow_norm(z[..., : self.c_slow])
        slow_delta = self.slow_readout(slow_features)
        if pm is not None:
            slow_delta = slow_delta * pm.unsqueeze(-1).to(slow_delta.dtype)
        z_out = z + slow_delta

        with _fp32_autocast(device):
            surv = torch.ones(b, device=device, dtype=torch.float32)
            ponder_per_room = torch.ones(b, device=device, dtype=torch.float32)
            exit_probs_list: list[Tensor] = []
            n_q = len(q_halts)
            for idx, q_h in enumerate(q_halts):
                step_r = idx + 1
                if idx < n_q - 1:
                    if eff_min_recycles >= 2 and step_r < eff_min_recycles:
                        exit_probs_list.append(torch.zeros_like(surv))
                        ponder_per_room = ponder_per_room + surv
                    else:
                        exit_probs_list.append(surv * q_h)
                        surv = surv * (1.0 - q_h)
                        ponder_per_room = ponder_per_room + surv
                else:
                    exit_probs_list.append(surv)
            halt_probs = torch.stack(exit_probs_list, dim=1)
            ponder_cost = ponder_per_room.mean()

        return {
            "z_out": z_out,
            "z_raw": z,
            "step_outputs": step_outputs,
            "q_halts": q_halts,
            "halt_probs": halt_probs,
            "ponder_cost": ponder_cost,
            "ponder_per_room": ponder_per_room,
            "deltas": deltas,
            "slow_features": slow_features,
            "num_steps": len(step_outputs),
            "eff_min_recycles": eff_min_recycles,
        }


class TokenPairFeatures(nn.Module):
    """Criterion-gated multi-vector Sinkhorn Chamfer pair initializer."""

    def __init__(
        self,
        d_model: int = 4096,
        d_pair: int = 128,
        d_hdr: int | None = None,
        num_slots: int = 8,
        slot_dim: int = 64,
        num_mv_heads: int = 4,
        num_verbs: int = 5,
        hdr_rank: int = 64,
        sinkhorn_iters: int = 3,
        softmin_temp: float = 8.0,
        chunk_size: int = 32,
    ) -> None:
        super().__init__()
        if slot_dim % num_mv_heads != 0:
            raise ValueError(f"slot_dim ({slot_dim}) must be divisible by num_mv_heads ({num_mv_heads})")

        self.d_model = d_model
        self.d_pair = d_pair
        self.d_hdr = d_model if d_hdr is None else d_hdr
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.num_mv_heads = num_mv_heads
        self.head_dim = slot_dim // num_mv_heads
        self.num_verbs = num_verbs
        self.hdr_rank = hdr_rank
        self.sinkhorn_iters = sinkhorn_iters
        self.softmin_temp = softmin_temp
        self.chunk_size = chunk_size

        self.tok_norm = RMSNorm(d_model)
        self.k_proj = nn.Linear(d_model, slot_dim, bias=False)
        self.v_src_proj = nn.Linear(d_model, slot_dim, bias=False)
        self.v_dst_proj = nn.Linear(d_model, slot_dim, bias=False)

        self.q_base = nn.Parameter(torch.empty(num_slots, slot_dim))
        nn.init.orthogonal_(self.q_base, gain=1.25 * math.sqrt(3.0 * slot_dim))
        self.hdr_norm = RMSNorm(self.d_hdr)
        r_h = min(hdr_rank, self.d_hdr)
        self.hdr_film_down = nn.Linear(self.d_hdr, r_h, bias=False)
        self.hdr_film_up = nn.Linear(r_h, 2 * num_slots * slot_dim)
        nn.init.normal_(self.hdr_film_down.weight, std=0.02 / math.sqrt(max(self.d_hdr, 1)))
        nn.init.normal_(self.hdr_film_up.weight, std=0.02 / math.sqrt(max(r_h, 1)))
        nn.init.zeros_(self.hdr_film_up.bias)

        self.slot_norm_src = RMSNorm(slot_dim)
        self.slot_norm_dst = RMSNorm(slot_dim)

        feat_dim = 4 * num_mv_heads
        self.z0_proj = _zero_init_linear(nn.Linear(feat_dim, d_pair, bias=False))
        self.verb_skip = _zero_init_linear(nn.Linear(feat_dim, num_verbs, bias=False))
        self.aux_probe = nn.Linear(feat_dim, num_verbs)
        nn.init.xavier_uniform_(self.aux_probe.weight)
        nn.init.zeros_(self.aux_probe.bias)

    def extract_slots(
        self,
        tok_states: Tensor,
        h_hdr: Tensor | None = None,
        tok_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        b, n, l_tok, d = tok_states.shape
        if d != self.d_model:
            raise ValueError(f"Expected tok_states last dim {self.d_model}, got {d}")

        x_n = self.tok_norm(tok_states)
        k_tok = self.k_proj(x_n)
        v_src = self.v_src_proj(x_n)
        v_dst = self.v_dst_proj(x_n)

        q_slot = self.q_base.unsqueeze(0).expand(b, -1, -1)
        if h_hdr is not None:
            film = self.hdr_film_up(self.hdr_film_down(self.hdr_norm(h_hdr))).view(
                b, 2, self.num_slots, self.slot_dim
            )
            gamma, beta = film[:, 0], film[:, 1]
            q_slot = q_slot * (1.0 + gamma) + beta

        with _fp32_autocast(tok_states.device):
            logits = torch.einsum("bmd,bnld->bnml", q_slot.float(), k_tok.float()) / math.sqrt(self.slot_dim)
            cm = None
            if tok_mask is not None:
                tm = tok_mask if tok_mask.dtype == torch.bool else (tok_mask > 0)
                cm = tm.unsqueeze(-2).expand(b, n, self.num_slots, l_tok)
            slot_attn = _log_sinkhorn(logits, col_mask=cm, n_iters=self.sinkhorn_iters)

            u_src_raw = torch.einsum("bnml,bnld->bnmd", slot_attn, v_src.float()).to(tok_states.dtype)
            u_dst_raw = torch.einsum("bnml,bnld->bnmd", slot_attn, v_dst.float()).to(tok_states.dtype)

        u_src = self.slot_norm_src(u_src_raw).view(b, n, self.num_slots, self.num_mv_heads, self.head_dim)
        u_dst = self.slot_norm_dst(u_dst_raw).view(b, n, self.num_slots, self.num_mv_heads, self.head_dim)
        u_src = u_src.permute(0, 1, 3, 2, 4)
        u_dst = u_dst.permute(0, 1, 3, 2, 4)

        with _fp32_autocast(tok_states.device):
            u_src_n = F.normalize(u_src.float(), p=2, dim=-1, eps=1e-6)
            u_dst_n = F.normalize(u_dst.float(), p=2, dim=-1, eps=1e-6)

        return u_src_n, u_dst_n, slot_attn

    def compute_chamfer_reductions(
        self,
        u_src: Tensor,
        u_dst: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        b, n, h_mv, m, _ = u_src.shape
        device = u_src.device
        tau = float(self.softmin_temp)
        log_m = math.log(float(m))

        s_or_chunks: list[Tensor] = []
        s_fwd_chunks: list[Tensor] = []
        s_and_chunks: list[Tensor] = []

        with _fp32_autocast(device):
            us, ud = u_src.float(), u_dst.float()
            for i0 in range(0, n, self.chunk_size):
                i1 = min(i0 + self.chunk_size, n)
                sim = torch.einsum("bihmd,bjhnd->bijhmn", us[:, i0:i1], ud)
                max_over_dst = sim.amax(dim=-1)
                s_or_chunks.append(max_over_dst.amax(dim=-1))
                s_fwd_chunks.append(max_over_dst.mean(dim=-1))
                s_and_chunks.append(-(torch.logsumexp(-tau * max_over_dst, dim=-1) - log_m) / tau)

            s_or = torch.cat(s_or_chunks, dim=1)
            s_chf_fwd = torch.cat(s_fwd_chunks, dim=1)
            s_chf_rev = s_chf_fwd.transpose(1, 2)
            s_and = torch.cat(s_and_chunks, dim=1)

        return s_or, s_chf_fwd, s_chf_rev, s_and

    def forward(
        self,
        tok_states: Tensor,
        z0: Tensor,
        h_hdr: Tensor | None = None,
        tok_mask: Tensor | None = None,
        item_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        b, n, _, _ = tok_states.shape
        if z0.shape != (b, n, n, self.d_pair):
            raise ValueError(f"Expected z0 shape ({b}, {n}, {n}, {self.d_pair}), got {tuple(z0.shape)}")
        dtype = z0.dtype
        _, pm, _ = _resolve_masks(b, n, z0.device, item_mask=item_mask, pair_mask=pair_mask)

        u_src, u_dst, slot_attn = self.extract_slots(tok_states, h_hdr=h_hdr, tok_mask=tok_mask)
        s_or, s_chf_fwd, s_chf_rev, s_and = self.compute_chamfer_reductions(u_src, u_dst)

        features = torch.cat([s_or, s_chf_fwd, s_chf_rev, s_and], dim=-1).to(dtype)
        if pm is not None:
            pm_f = pm.unsqueeze(-1).to(dtype)
            features = features * pm_f

        delta_z0 = self.z0_proj(features)
        delta_verb_logits = self.verb_skip(features)
        aux_logits = self.aux_probe(features)
        if pm is not None:
            pm_f = pm.unsqueeze(-1).to(dtype)
            delta_z0 = delta_z0 * pm_f
            delta_verb_logits = delta_verb_logits * pm_f
            aux_logits = aux_logits * pm_f

        return {
            "z_out": z0 + delta_z0,
            "delta_z0": delta_z0,
            "features": features,
            "s_or": s_or.to(dtype),
            "s_chf_fwd": s_chf_fwd.to(dtype),
            "s_chf_rev": s_chf_rev.to(dtype),
            "s_and": s_and.to(dtype),
            "delta_verb_logits": delta_verb_logits,
            "aux_logits": aux_logits,
            "u_src": u_src.to(dtype),
            "u_dst": u_dst.to(dtype),
            "slot_attn": slot_attn.to(dtype),
        }


class DepthRouter(nn.Module):
    """Content-dependent softmax depth router over upper backbone taps."""

    def __init__(
        self,
        d_model: int = 4096,
        num_blocks: int = 5,
        num_verbs: int = 5,
        hdr_rank: int = 64,
        residual_mode: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_blocks = num_blocks
        self.num_verbs = num_verbs
        self.hdr_rank = hdr_rank
        self.residual_mode = residual_mode

        self.key_norm = RMSNorm(d_model)
        self.w_verb = nn.Parameter(torch.zeros(num_verbs, d_model))
        self.hdr_q_down = nn.Linear(d_model, hdr_rank, bias=False)
        self.hdr_q_up = nn.Linear(hdr_rank, d_model, bias=False)
        nn.init.normal_(self.hdr_q_down.weight, std=0.02 / math.sqrt(max(d_model, 1)))
        nn.init.normal_(self.hdr_q_up.weight, std=0.02 / math.sqrt(max(hdr_rank, 1)))

        if num_blocks == 5:
            init_bias = torch.tensor([-3.0, -2.5, -2.0, -1.0, 2.0], dtype=torch.float32)
        else:
            init_bias = torch.linspace(-3.0, 2.0, num_blocks, dtype=torch.float32)
        self.depth_bias = nn.Parameter(init_bias)
        self.mix_gate = nn.Parameter(torch.zeros(num_verbs))

    def _resolve_verb_ids(self, verb_id: int | Tensor, b: int, device: torch.device) -> Tensor:
        if isinstance(verb_id, int):
            if not (0 <= verb_id < self.num_verbs):
                raise ValueError(f"verb_id {verb_id} out of range [0, {self.num_verbs})")
            return torch.full((b,), verb_id, dtype=torch.long, device=device)
        vid = verb_id.to(device=device, dtype=torch.long)
        if vid.ndim == 0:
            vid = vid.view(1).expand(b)
        if vid.shape != (b,):
            raise ValueError(f"verb_id must be scalar or shape ({b},), got {tuple(vid.shape)}")
        return vid

    def forward(
        self,
        h_blocks: Tensor | Sequence[Tensor],
        verb_id: int | Tensor,
        h_hdr: Tensor | None = None,
        residual_mode: bool | None = None,
        return_aux: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        blocks = torch.stack(list(h_blocks), dim=0) if isinstance(h_blocks, (list, tuple)) else h_blocks
        if blocks.ndim != 4:
            raise ValueError(f"Expected h_blocks shape [M, B, N, D], got {tuple(blocks.shape)}")
        m, b, _, d = blocks.shape
        if m != self.num_blocks or d != self.d_model:
            raise ValueError(f"Expected (M={self.num_blocks}, D={self.d_model}), got (M={m}, D={d})")

        device = blocks.device
        dtype = blocks.dtype
        use_residual = self.residual_mode if residual_mode is None else residual_mode
        vid = self._resolve_verb_ids(verb_id, b, device)

        k = self.key_norm(blocks)
        q_verb = self.w_verb[vid].unsqueeze(1)
        if h_hdr is not None:
            q_hdr = self.key_norm(self.hdr_q_up(self.hdr_q_down(h_hdr))).unsqueeze(1)
            q = q_verb + 0.1 * q_hdr
        else:
            q = q_verb

        with _fp32_autocast(device):
            logits = torch.einsum("bnd,mbnd->mbn", q.float(), k.float()) / math.sqrt(float(d))
            logits = logits + self.depth_bias.float().view(m, 1, 1)
            alpha_raw = torch.softmax(logits, dim=0)

            g = torch.tanh(self.mix_gate[vid].float())
            g_b11 = g.view(1, b, 1)
            e_last = torch.zeros(m, 1, 1, device=device, dtype=torch.float32)
            e_last[-1] = 1.0
            alpha_eff = (1.0 - g_b11) * e_last + g_b11 * alpha_raw

            routed_items = torch.einsum("mbn,mbnd->bnd", alpha_raw, blocks.float()).to(dtype)
            if use_residual:
                h_out = blocks[-1] + g.view(b, 1, 1).to(dtype) * (routed_items - blocks[-1])
            else:
                h_out = torch.einsum("mbn,mbnd->bnd", alpha_eff, blocks.float()).to(dtype)

        if not return_aux:
            return h_out
        return {
            "h_out": h_out,
            "aux_routed": routed_items,
            "alpha_eff": alpha_eff,
            "alpha_raw": alpha_raw,
            "gate": g,
        }


class OrderProjection(nn.Module):
    """Differentiable closed-form weighted Hodge Laplacian projector."""

    def __init__(
        self,
        d_hdr: int = 0,
        eps: float = 1e-6,
        curl_weight_init: float = 4.0,
        curl_bias_init: float = -2.0,
    ) -> None:
        super().__init__()
        self.d_hdr = d_hdr
        self.eps = eps

        self.raw_alpha = nn.Parameter(torch.tensor(0.0))
        self.curl_weight = nn.Parameter(torch.tensor(float(curl_weight_init)))
        self.curl_bias = nn.Parameter(torch.tensor(float(curl_bias_init)))
        self.grad_scale = nn.Parameter(torch.tensor(0.0))

        self.hdr_gate: nn.Linear | None = None
        if d_hdr > 0:
            self.hdr_gate = nn.Linear(d_hdr, 1, bias=False)
            nn.init.normal_(self.hdr_gate.weight, std=0.01 / math.sqrt(max(d_hdr, 1)))

    def forward(
        self,
        flow: Tensor,
        weights: Tensor | None = None,
        h_hdr: Tensor | None = None,
        item_mask: Tensor | None = None,
        pair_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if flow.ndim != 3 or flow.shape[1] != flow.shape[2]:
            raise ValueError(f"Expected flow shape [B, N, N], got {tuple(flow.shape)}")
        b, n, _ = flow.shape
        device = flow.device
        dtype = flow.dtype
        im, pm, _ = _resolve_masks(b, n, device, item_mask=item_mask, pair_mask=pair_mask)

        eye = torch.eye(n, dtype=torch.bool, device=device).unsqueeze(0)
        valid_node = im if im is not None else torch.ones(b, n, dtype=torch.bool, device=device)
        raw_pair = pm if pm is not None else torch.ones(b, n, n, dtype=torch.bool, device=device)
        valid_pair = raw_pair & raw_pair.transpose(-1, -2) & (~eye)

        with _fp32_autocast(device):
            if weights is not None and weights.shape != (b, n, n):
                raise ValueError(f"Expected weights shape ({b}, {n}, {n}), got {tuple(weights.shape)}")

            solve_device = torch.device("cpu") if device.type == "mps" else device
            vp64_b = (
                valid_pair.to(device=solve_device, dtype=torch.bool)
                & valid_node.to(device=solve_device, dtype=torch.bool).unsqueeze(2)
                & valid_node.to(device=solve_device, dtype=torch.bool).unsqueeze(1)
            )
            vn64_b = valid_node.to(device=solve_device, dtype=torch.bool)
            vp_f64 = vp64_b.to(torch.float64)
            if weights is None:
                w64 = vp_f64
            else:
                w_src = weights.to(device=solve_device) if solve_device != device else weights
                w_raw64 = w_src.to(dtype=torch.float64)
                w64 = (0.5 * (w_raw64 + w_raw64.transpose(-1, -2))).clamp_min(0.0) * vp_f64
            f_src = flow.to(device=solve_device) if solve_device != device else flow
            f_raw64 = f_src.to(dtype=torch.float64)
            f64 = 0.5 * (f_raw64 - f_raw64.transpose(-1, -2)) * vp_f64

            w_det_np = w64.detach().cpu().numpy()
            vp_np = vp64_b.detach().cpu().numpy()
            vn_np = vn64_b.detach().cpu().numpy()

            pot_rows: list[Tensor] = []
            for bi in range(b):
                wn = w_det_np[bi]
                vpn = vp_np[bi]
                vnn = vn_np[bi]
                w_adj = np.where(vpn & (wn > 0.0), wn, 0.0)

                if n >= 16 and bool(vnn.all()):
                    pos_mask = w_adj > 0.0
                    deg_cnt = pos_mask.sum(axis=1)
                    if int(deg_cnt.min()) >= int(math.ceil(0.6 * n)):
                        pos_vals = w_adj[pos_mask]
                        w_min_v = float(pos_vals.min())
                        w_max_v = float(pos_vals.max())
                        if w_min_v > 0.0 and (w_max_v / w_min_v) <= 100.0:
                            wb = w64[bi]
                            fb = f64[bi]
                            deg_b = wb.sum(dim=-1)
                            lap_b = torch.diag(deg_b) - wb
                            div_b = (wb * fb).sum(dim=-1)
                            phi_red, info = torch.linalg.solve_ex(
                                lap_b[1:, 1:], div_b[1:].unsqueeze(-1), check_errors=False
                            )
                            if int(info.item()) == 0 and bool(torch.isfinite(phi_red).all()):
                                phi_full = torch.cat(
                                    [fb.new_zeros((1,), dtype=torch.float64), phi_red.squeeze(-1)],
                                    dim=0,
                                )
                                pot_rows.append(phi_full - phi_full.mean())
                                continue

                visited = np.zeros(n, dtype=bool)
                phi_b: Tensor | None = None
                for start in range(n):
                    if visited[start] or not vnn[start]:
                        continue
                    row0 = w_adj[start]
                    if not (row0 > 0.0).any():
                        visited[start] = True
                        continue
                    comp_nodes = [start]
                    visited[start] = True
                    best_w = np.where(vnn, row0, 0.0)
                    best_w[start] = 0.0
                    best_p = np.full(n, start, dtype=np.int64)
                    tree_u: list[int] = []
                    tree_v: list[int] = []
                    while True:
                        u = int(best_w.argmax())
                        if best_w[u] <= 0.0:
                            break
                        visited[u] = True
                        comp_nodes.append(u)
                        tree_u.append(int(best_p[u]))
                        tree_v.append(u)
                        best_w[u] = 0.0
                        row = w_adj[u]
                        better = (~visited) & vnn & (row > best_w)
                        if better.any():
                            best_w[better] = row[better]
                            best_p[better] = u
                    c_size = len(comp_nodes)
                    m_tree = c_size - 1
                    if m_tree == 0:
                        continue
                    comp_arr = np.asarray(comp_nodes, dtype=np.int64)
                    tu = torch.tensor(tree_u, dtype=torch.long, device=solve_device)
                    tv_t = torch.tensor(tree_v, dtype=torch.long, device=solve_device)

                    def _solve_weighted_lstsq(c_sub: np.ndarray, eu_idx: np.ndarray, ev_idx: np.ndarray) -> Tensor:
                        c_t = torch.from_numpy(c_sub).to(device=solve_device)
                        eu_t = torch.from_numpy(eu_idx).to(device=solve_device)
                        ev_t = torch.from_numpy(ev_idx).to(device=solve_device)
                        sw = torch.sqrt(w64[bi, eu_t, ev_t])
                        a_mat = sw.unsqueeze(-1) * c_t
                        rhs = sw * f64[bi, eu_t, ev_t]
                        col_scale = a_mat.detach().norm(dim=0).clamp_min(1e-300)
                        a_eq = a_mat / col_scale.unsqueeze(0)
                        try:
                            sol = torch.linalg.lstsq(a_eq, rhs.unsqueeze(-1), driver="gels").solution.squeeze(-1)
                            if not bool(torch.isfinite(sol).all()):
                                sol = torch.linalg.lstsq(a_eq, rhs.unsqueeze(-1)).solution.squeeze(-1)
                        except RuntimeError:
                            sol = (torch.linalg.pinv(a_eq) @ rhs.unsqueeze(-1)).squeeze(-1)
                        return sol / col_scale

                    if c_size == n:
                        eu_g_np, ev_g_np = np.nonzero(np.triu(w_adj > 0.0, k=1))
                        n_edges = int(eu_g_np.shape[0])
                        p_mat = np.zeros((n, m_tree), dtype=np.float64)
                        for k_idx in range(m_tree):
                            tv = tree_v[k_idx]
                            p_mat[tv] = p_mat[tree_u[k_idx]]
                            p_mat[tv, k_idx] = 1.0
                        p_t = torch.from_numpy(p_mat).to(device=solve_device)
                        if n_edges == m_tree:
                            delta = f64[bi, tu, tv_t] + (w64[bi, tu, tv_t] * 0.0)
                        else:
                            c_np = p_mat[ev_g_np] - p_mat[eu_g_np]
                            bridge_col_mask = (np.abs(c_np) > 0.5).sum(axis=0) == 1
                            if bool(bridge_col_mask.all()):
                                delta = f64[bi, tu, tv_t] + (w64[bi, tu, tv_t] * 0.0)
                            elif bool(bridge_col_mask.any()):
                                nb_cols = np.nonzero(~bridge_col_mask)[0]
                                nb_rows = np.nonzero((np.abs(c_np[:, nb_cols]) > 0.5).any(axis=1))[0]
                                delta_nb = _solve_weighted_lstsq(
                                    c_np[np.ix_(nb_rows, nb_cols)], eu_g_np[nb_rows], ev_g_np[nb_rows]
                                )
                                delta = f64[bi, tu, tv_t] + (w64[bi, tu, tv_t] * 0.0)
                                delta = delta.index_put(
                                    (torch.from_numpy(nb_cols).to(device=solve_device),), delta_nb
                                )
                            else:
                                delta = _solve_weighted_lstsq(c_np, eu_g_np, ev_g_np)
                        phi_c = -(p_t @ delta)
                        phi_b = phi_c - phi_c.mean()
                    else:
                        if phi_b is None:
                            phi_b = f64.new_zeros((n,), dtype=torch.float64)
                        local_idx = np.full(n, -1, dtype=np.int64)
                        local_idx[comp_arr] = np.arange(c_size, dtype=np.int64)
                        sub_w = w_adj[np.ix_(comp_arr, comp_arr)]
                        eu_loc, ev_loc = np.nonzero(np.triu(sub_w > 0.0, k=1))
                        n_edges = int(eu_loc.shape[0])
                        p_mat = np.zeros((c_size, m_tree), dtype=np.float64)
                        for k_idx in range(m_tree):
                            pl = local_idx[tree_u[k_idx]]
                            cl = local_idx[tree_v[k_idx]]
                            p_mat[cl] = p_mat[pl]
                            p_mat[cl, k_idx] = 1.0
                        p_t = torch.from_numpy(p_mat).to(device=solve_device)
                        if n_edges == m_tree:
                            delta = f64[bi, tu, tv_t] + (w64[bi, tu, tv_t] * 0.0)
                        else:
                            c_np = p_mat[ev_loc] - p_mat[eu_loc]
                            bridge_col_mask = (np.abs(c_np) > 0.5).sum(axis=0) == 1
                            if bool(bridge_col_mask.all()):
                                delta = f64[bi, tu, tv_t] + (w64[bi, tu, tv_t] * 0.0)
                            elif bool(bridge_col_mask.any()):
                                nb_cols = np.nonzero(~bridge_col_mask)[0]
                                nb_rows = np.nonzero((np.abs(c_np[:, nb_cols]) > 0.5).any(axis=1))[0]
                                delta_nb = _solve_weighted_lstsq(
                                    c_np[np.ix_(nb_rows, nb_cols)],
                                    comp_arr[eu_loc[nb_rows]],
                                    comp_arr[ev_loc[nb_rows]],
                                )
                                delta = f64[bi, tu, tv_t] + (w64[bi, tu, tv_t] * 0.0)
                                delta = delta.index_put(
                                    (torch.from_numpy(nb_cols).to(device=solve_device),), delta_nb
                                )
                            else:
                                delta = _solve_weighted_lstsq(c_np, comp_arr[eu_loc], comp_arr[ev_loc])
                        phi_c = -(p_t @ delta)
                        phi_c = phi_c - phi_c.mean()
                        phi_b = phi_b.index_put((torch.from_numpy(comp_arr).to(device=solve_device),), phi_c)

                if phi_b is None:
                    phi_b = f64.new_zeros((n,), dtype=torch.float64)
                pot_rows.append(phi_b * vn64_b[bi].to(torch.float64))

            potential64 = torch.stack(pot_rows, dim=0)
            flow_grad64 = (potential64.unsqueeze(2) - potential64.unsqueeze(1)) * vp_f64
            curl_res64 = (f64 - flow_grad64) * vp_f64

            eps_e = 1e-12
            sqrt_eps_e = math.sqrt(eps_e)
            curl_energy_sq64 = (w64 * curl_res64.pow(2)).sum(dim=(1, 2)).clamp_min(0.0)
            total_energy_sq64 = (w64 * f64.pow(2)).sum(dim=(1, 2)).clamp_min(0.0)
            curl_energy64 = torch.sqrt(curl_energy_sq64 + eps_e) - sqrt_eps_e
            total_energy64 = torch.sqrt(total_energy_sq64 + eps_e) - sqrt_eps_e
            curl_ratio32 = (curl_energy64 / (total_energy64 + 1e-8)).to(dtype=torch.float32)
            curl_ratio = curl_ratio32.to(device=device) if solve_device != device else curl_ratio32

            out_solve_dtype = torch.float64 if (dtype == torch.float64 and device.type != "mps") else torch.float32
            pot_out = potential64.to(dtype=out_solve_dtype)
            fg_out = flow_grad64.to(dtype=out_solve_dtype)
            cr_out = curl_res64.to(dtype=out_solve_dtype)
            potential = pot_out.to(device=device) if solve_device != device else pot_out
            flow_grad = fg_out.to(device=device) if solve_device != device else fg_out
            curl_res = cr_out.to(device=device) if solve_device != device else cr_out

            gate_logit = self.curl_weight.float() * curl_ratio + self.curl_bias.float()
            if self.hdr_gate is not None and h_hdr is not None:
                gate_logit = gate_logit + self.hdr_gate(h_hdr).float().squeeze(-1)
            curl_gate = torch.sigmoid(gate_logit)

            g_scale = 1.0 + torch.tanh(self.grad_scale.float())
            flow_hodge = (g_scale * flow_grad + curl_gate.view(b, 1, 1) * curl_res) * valid_pair.float()
            alpha = torch.tanh(self.raw_alpha.float())

        flow_hodge_t = flow_hodge.to(dtype)
        flow_out = flow + alpha.to(dtype) * (flow_hodge_t - flow)

        return {
            "flow_out": flow_out,
            "flow_hodge": flow_hodge_t,
            "flow_grad": flow_grad.to(dtype),
            "potential": potential.to(dtype),
            "curl_res": curl_res.to(dtype),
            "curl_ratio": curl_ratio,
            "curl_gate": curl_gate,
            "alpha": alpha,
        }


# ---------------------------------------------------------------------------
# 4. Room-Density Prior & Step-Halting Heads
# ---------------------------------------------------------------------------


class RoomDensityPriorHead(nn.Module):
    """Lightweight room-level log-odds prior estimator `b_prior(X)` (`room_density_prior.*`)."""

    def __init__(
        self,
        d_node: int,
        hidden_dim: int = 64,
        init_prior_logit: float | None = None,
        min_logit: float = -12.0,
        max_logit: float = 6.0,
        use_z_bal_stats: bool = False,
        init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_node = int(d_node)
        self.min_logit = float(min_logit)
        self.max_logit = float(max_logit)
        self.use_z_bal_stats = bool(use_z_bal_stats)
        bias_init_val = float(init_prior_logit) if init_prior_logit is not None else float(init_bias)
        in_dim = 3 * self.d_node + 1 + (4 if self.use_z_bal_stats else 0)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, bias_init_val)

    def forward(
        self,
        node_states: Tensor,
        node_mask: Tensor | None = None,
        z_bal: Tensor | None = None,
    ) -> Tensor:
        squeeze = node_states.ndim == 2
        h = (node_states.unsqueeze(0) if squeeze else node_states).float()
        b, n, _ = h.shape
        device = h.device

        if node_mask is None:
            m = torch.ones((b, n), dtype=torch.bool, device=device)
        else:
            m = (node_mask.unsqueeze(0) if squeeze else node_mask).to(device=device, dtype=torch.bool)

        mf = m.float().unsqueeze(-1)
        cnt = mf.sum(dim=1).clamp_min(1.0)

        mean_h = (h * mf).sum(dim=1) / cnt
        var_h = (((h - mean_h.unsqueeze(1)) ** 2) * mf).sum(dim=1) / cnt
        std_h = torch.sqrt(var_h.clamp_min(1e-6))
        h_masked_max = h.masked_fill(~m.unsqueeze(-1), -1e4)
        max_h = h_masked_max.max(dim=1).values
        max_h = torch.where(m.any(dim=1, keepdim=True), max_h, torch.zeros_like(max_h))

        log_n = torch.log(cnt.clamp_min(1.0))
        feats = [mean_h, max_h, std_h, log_n]

        if self.use_z_bal_stats:
            if z_bal is None:
                feats.append(torch.zeros((b, 4), device=device, dtype=torch.float32))
            else:
                zb = (z_bal.unsqueeze(0) if (squeeze and z_bal.ndim == 2) else z_bal).detach().float()
                off = ~torch.eye(n, dtype=torch.bool, device=device).unsqueeze(0)
                pm = m.unsqueeze(2) & m.unsqueeze(1) & off
                pmf = pm.float()
                pcnt = pmf.sum(dim=(1, 2)).clamp_min(1.0)
                z_mean = (zb * pmf).sum(dim=(1, 2)) / pcnt
                z_var = (((zb - z_mean.view(b, 1, 1)) ** 2) * pmf).sum(dim=(1, 2)) / pcnt
                z_std = torch.sqrt(z_var.clamp_min(1e-6))
                z_max = zb.masked_fill(~pm, -1e4).amax(dim=(1, 2))
                z_max = torch.where(pm.any(dim=(1, 2)), z_max, torch.zeros_like(z_max))
                z_pos_frac = ((zb > 0.0).float() * pmf).sum(dim=(1, 2)) / pcnt
                feats.append(torch.stack([z_mean, z_std, z_max, z_pos_frac], dim=-1))

        x = torch.cat(feats, dim=-1)
        raw = self.net(x).squeeze(-1)
        if self.min_logit < 0.0 < self.max_logit:
            pos_lim = self.max_logit
            neg_lim = -self.min_logit
            out = torch.where(
                raw >= 0.0,
                pos_lim * torch.tanh(raw / pos_lim),
                neg_lim * torch.tanh(raw / neg_lim),
            )
        else:
            mid = 0.5 * (self.min_logit + self.max_logit)
            half = 0.5 * (self.max_logit - self.min_logit)
            out = mid + half * torch.tanh((raw - mid) / max(half, 1e-6))
        return out.squeeze(0) if squeeze else out


class StepHaltHead(nn.Module):
    """Per-step halting logit head (`step_halt.*`)."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1)

    def step_logit(self, h: Tensor, item_mask: Tensor | None = None) -> Tensor:
        if item_mask is not None:
            m = item_mask.to(device=h.device, dtype=h.dtype).unsqueeze(-1)
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        else:
            pooled = h.mean(dim=1)
        return self.proj(pooled).squeeze(-1)

    @staticmethod
    def halt_distribution(halt_logits: list[Tensor]) -> Tensor:
        k = len(halt_logits)
        if k == 1:
            return halt_logits[0].new_ones((halt_logits[0].shape[0], 1))
        probs = []
        rem = torch.ones_like(halt_logits[0])
        for t in range(k - 1):
            p_halt = torch.sigmoid(halt_logits[t])
            probs.append(rem * p_halt)
            rem = rem * (1.0 - p_halt)
        probs.append(rem)
        return torch.stack(probs, dim=-1)


# ---------------------------------------------------------------------------
# 5. Attachment Helper & WeaveV02Runtime
# ---------------------------------------------------------------------------


def _resolve_depth_tap_layers(split_l: int, num_layers: int) -> list[int]:
    """Select upper-backbone layer indices ending at `num_layers - 1` for `DepthRouter`."""
    n_upper = max(1, int(num_layers) - int(split_l))
    last_idx = int(num_layers) - 1
    if num_layers == 36 and split_l == 16:
        return [20, 25, 30, 35]
    if n_upper <= 4:
        return list(range(int(split_l), int(num_layers)))
    return sorted(
        {int(split_l) + int(round((k + 1) * float(n_upper - 1) / 4.0)) for k in range(4)} | {last_idx}
    )


def _extract_item_token_bins(
    hidden: Tensor,
    segment_ids: Tensor,
    item_mask: Tensor,
    max_bins: int = 32,
) -> tuple[Tensor, Tensor]:
    """Vectorized permutation-equivariant extraction of `[B, N, L, D]` item token bins + `[B, N, L]` mask."""
    bsz, seq_len, d_model = hidden.shape
    n_items = int(item_mask.shape[1])
    device = hidden.device
    seg_item = segment_ids - 1
    is_item_tok = (seg_item >= 0) & (seg_item < n_items)
    seg_clamped = seg_item.clamp(0, max(0, n_items - 1))
    tok_pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

    big_pos = torch.full((bsz, n_items), seq_len, dtype=torch.long, device=device)
    neg_pos = torch.full((bsz, n_items), -1, dtype=torch.long, device=device)
    s_pos = big_pos.scatter_reduce(
        1, seg_clamped, torch.where(is_item_tok, tok_pos, seq_len), reduce="amin", include_self=True
    )
    e_pos = neg_pos.scatter_reduce(
        1, seg_clamped, torch.where(is_item_tok, tok_pos, -1), reduce="amax", include_self=True
    )
    raw_lens = (e_pos - s_pos + 1).clamp(min=0) * item_mask.long()
    eff_lens = torch.where(raw_lens > 1, raw_lens - 1, raw_lens)
    k_bins = min(int(max_bins), max(1, int(eff_lens.max().item())))

    tok_s = s_pos.gather(1, seg_clamped)
    tok_l = eff_lens.gather(1, seg_clamped).clamp(min=1)
    local_u = tok_pos - tok_s
    valid_content = (
        is_item_tok
        & item_mask.gather(1, seg_clamped)
        & (local_u >= 0)
        & (local_u < eff_lens.gather(1, seg_clamped))
    )
    bin_idx = torch.where(
        tok_l > k_bins,
        (local_u * k_bins) // tok_l,
        local_u.clamp(0, k_bins - 1),
    ).clamp(0, k_bins - 1)

    flat_bin = seg_clamped * k_bins + bin_idx
    h_f = hidden.float()
    vc_f = valid_content.float().unsqueeze(-1)
    h_sum = torch.zeros((bsz, n_items * k_bins, d_model), dtype=torch.float32, device=device)
    b_cnt = torch.zeros((bsz, n_items * k_bins), dtype=torch.float32, device=device)
    h_sum.scatter_add_(1, flat_bin.unsqueeze(-1).expand(-1, -1, d_model), h_f * vc_f)
    b_cnt.scatter_add_(1, flat_bin, valid_content.float())

    tok_mask = (b_cnt > 0.5).view(bsz, n_items, k_bins)
    tok_states = (h_sum / b_cnt.clamp(min=1.0).unsqueeze(-1)).view(bsz, n_items, k_bins, d_model)
    return tok_states.to(hidden.dtype), tok_mask


def _read_flex_calls(flex_ctx: Any) -> int:
    if flex_ctx is None:
        return 0
    raw = flex_ctx.get("flex_calls", 0) if isinstance(flex_ctx, dict) else getattr(flex_ctx, "flex_calls", 0)
    if isinstance(raw, (list, tuple)):
        return int(raw[0]) if raw else 0
    return int(raw or 0)


def resolve_v02_architecture_flags(
    arch_flags: Mapping[str, Any] | None,
    head_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Resolve v0.2 architecture flags with strict type and manifest/inventory agreement checks."""
    flags = dict(arch_flags or {})
    keys = head_keys or set()

    def _resolve_bool(flag_name: str, prefix: str) -> bool:
        has_keys = any(k.startswith(prefix) for k in keys)
        if flag_name in flags and flags[flag_name] is not None:
            raw = flags[flag_name]
            if not isinstance(raw, bool):
                raise ValueError(f"Manifest architecture_flags.{flag_name} must be a boolean")
            if raw is False and has_keys:
                raise ValueError(f"Manifest architecture_flags.{flag_name}=False contradicts head tensor inventory")
            return raw
        return has_keys

    use_branches = _resolve_bool("use_relation_branches", "relation_branches.")
    use_v02_edge = _resolve_bool("use_v02_edge_head", "v02_edge_head.")
    use_hodge_order = _resolve_bool("use_hodge_order_head", "v02_order_head.")
    refinement_enabled = _resolve_bool("use_refinement", "refinement.")
    density_prior_enabled = _resolve_bool("use_room_density_prior", "room_density_prior.")
    use_v02_stance = _resolve_bool("use_v02_stance_head", "v02_stance_")
    has_step_halt = _resolve_bool("use_step_halt", "step_halt.")

    if "pair_recycles" in flags and flags["pair_recycles"] is not None:
        raw_rec = flags["pair_recycles"]
        if isinstance(raw_rec, bool) or not isinstance(raw_rec, int):
            raise ValueError("Manifest architecture_flags.pair_recycles must be an integer")
        if raw_rec < 1 or raw_rec > 8:
            raise ValueError("Manifest architecture_flags.pair_recycles must be between 1 and 8")
        recycle_count = raw_rec if refinement_enabled else 1
    else:
        recycle_count = 2 if refinement_enabled else 1

    return {
        "use_relation_branches": use_branches,
        "use_v02_edge_head": use_v02_edge,
        "use_hodge_order_head": use_hodge_order,
        "use_refinement": refinement_enabled,
        "use_room_density_prior": density_prior_enabled,
        "use_v02_stance_head": use_v02_stance,
        "use_step_halt": has_step_halt,
        "pair_recycles": recycle_count,
    }


class WeaveV02Runtime:
    """Inference runtime orchestrating Weave v0.2 relational branches, factorized heads, and refinement modules."""

    def __init__(
        self,
        weave_model: WeaveModel,
        *,
        use_relation_branches: bool = True,
        use_v02_edge_head: bool = True,
        use_hodge_order_head: bool = True,
        use_refinement: bool = False,
        pair_recycles: int = 2,
        use_room_density_prior: bool = False,
        depth_tap_layers: Sequence[int] | None = None,
        role_binder: _RoleBinderHandle | None = None,
        role_binder_policy: Mapping[str, Any] | None = None,
    ) -> None:
        self.weave_model = weave_model
        self.role_binder: _RoleBinderHandle | None = role_binder
        self.role_binder_policy: dict[str, Any] | None = (
            dict(role_binder_policy) if isinstance(role_binder_policy, Mapping) else None
        )
        self._forward_lock = threading.RLock()
        self.use_relation_branches = bool(use_relation_branches)
        self.use_v02_edge_head = bool(use_v02_edge_head)
        self.use_hodge_order_head = bool(use_hodge_order_head)
        self.use_refinement = bool(use_refinement)
        self.pair_recycles = max(1, min(8, int(pair_recycles))) if self.use_refinement else 1
        self.use_room_density_prior = bool(use_room_density_prior)
        if depth_tap_layers is not None:
            self._refinement_depth_tap_layers = list(depth_tap_layers)
        elif self.use_refinement:
            core = weave_model._unwrap_qwen3_core()
            split_l = int(weave_model.get_lower_cache_layer())
            self._refinement_depth_tap_layers = _resolve_depth_tap_layers(split_l, len(core.layers))
        else:
            self._refinement_depth_tap_layers = []

    def forward_packed_v02(
        self,
        batch: Any,
        *,
        is_dag_flags: Tensor | None = None,
        k_bb: int = 1,
        k_pf: int = 1,
        enable_latent_loop: bool = True,
        enable_matrix_recycle: bool = True,
        pair_recycles: int | None = None,
        active_verb: str | None = None,
        compute_cross_verb_heads: bool = True,
        role_binding: bool | Sequence[bool] = False,
        role_binder_mode: str = "calibrated",
        role_binder_gate_threshold: float | None = None,
        role_binder_strict_finite: bool = True,
    ) -> dict[str, Any]:
        with self._forward_lock:
            return self._forward_packed_v02_impl(
                batch,
                is_dag_flags=is_dag_flags,
                k_bb=k_bb,
                k_pf=k_pf,
                enable_latent_loop=enable_latent_loop,
                enable_matrix_recycle=enable_matrix_recycle,
                pair_recycles=pair_recycles,
                active_verb=active_verb,
                compute_cross_verb_heads=compute_cross_verb_heads,
                role_binding=role_binding,
                role_binder_mode=role_binder_mode,
                role_binder_gate_threshold=role_binder_gate_threshold,
                role_binder_strict_finite=role_binder_strict_finite,
            )

    def _forward_packed_v02_impl(
        self,
        batch: Any,
        *,
        is_dag_flags: Tensor | None = None,
        k_bb: int = 1,
        k_pf: int = 1,
        enable_latent_loop: bool = True,
        enable_matrix_recycle: bool = True,
        pair_recycles: int | None = None,
        active_verb: str | None = None,
        compute_cross_verb_heads: bool = True,
        role_binding: bool | Sequence[bool] = False,
        role_binder_mode: str = "calibrated",
        role_binder_gate_threshold: float | None = None,
        role_binder_strict_finite: bool = True,
    ) -> dict[str, Any]:
        wm = self.weave_model
        n_steps = max(1, int(k_bb))
        n_pf = max(1, int(k_pf))
        if hasattr(wm, "_last_flex_calls"):
            wm._last_flex_calls = 0

        own_mask, ctx_mask, flex_ctx, scale_stats = wm._attention_inputs(batch)
        split_l = wm.get_lower_cache_layer()

        early_mask = None
        if wm.cfg.dialable_cross_start:
            bsz_b, max_n_b = batch.item_mask.shape
            if max_n_b <= 4:
                eff_cross_start: int | None = 0
            elif batch.n_left and len(batch.n_left) == bsz_b:
                n_rights_b = batch.n_right if (batch.n_right and len(batch.n_right) == bsz_b) else [0] * bsz_b
                small_flags = [(int(nl) + int(nr or 0)) <= 4 for nl, nr in zip(batch.n_left, n_rights_b)]
                if not any(small_flags):
                    eff_cross_start = split_l
                elif all(small_flags):
                    eff_cross_start = 0
                else:
                    eff_cross_start = 0
                    early_mask = torch.tensor(small_flags, dtype=torch.bool, device=batch.item_mask.device)
            else:
                small = batch.item_mask.sum(dim=1) <= 4
                eff_cross_start = 0 if small.any() else split_l
                if eff_cross_start < split_l and not small.all():
                    early_mask = small
        else:
            eff_cross_start = None

        valid_lens: tuple[int, ...] | None = None
        early_flags: tuple[bool, ...] | None = None
        if wm._uses_fast_dense(batch.segment_ids.device, batch.segment_ids.shape[1]):
            seq_t = batch.segment_ids.shape[1]
            pos_idx = torch.arange(seq_t, device=batch.segment_ids.device).unsqueeze(0)
            last_valid = torch.where(batch.segment_ids >= 0, pos_idx, -1).max(dim=1).values + 1
            valid_lens = tuple(int(x) for x in last_valid.tolist())
            if early_mask is not None:
                early_flags = tuple(bool(x) for x in early_mask.tolist())

        rb_handle = self.role_binder
        rb_mode = str(role_binder_mode or "off").strip().lower().replace("-", "_")
        if rb_mode not in ("off", "calibrated"):
            raise ValueError(f"Unsupported role_binder_mode {role_binder_mode!r}; expected 'calibrated' or 'off'")

        # Resolve effective pair recycle count ONCE so eligibility and execution can never diverge!
        has_pair_recycler = (
            self.use_refinement
            and getattr(wm, "refinement", None) is not None
            and "pair_recycler" in wm.refinement
        )
        if has_pair_recycler:
            effective_pair_recycles_exec = (
                int(pair_recycles)
                if pair_recycles is not None
                else (int(self.pair_recycles) if enable_matrix_recycle else 1)
            )
            effective_pair_recycles_exec = max(1, min(8, effective_pair_recycles_exec))
        else:
            effective_pair_recycles_exec = max(1, min(8, int(pair_recycles))) if pair_recycles is not None else 1

        rb_eligible_rows: list[int] = []
        rb_capture: _PackedRoleCapture | None = None
        if (
            active_verb == "edge"
            and rb_handle is not None
            and rb_mode != "off"
            and n_steps == 1
            and not rb_handle.scale_is_zero
        ):
            bsz_rb = int(batch.item_mask.shape[0])
            if isinstance(role_binding, bool):
                req_rows = list(range(bsz_rb)) if role_binding else []
            else:
                rb_seq = [bool(x) for x in role_binding]
                if len(rb_seq) != bsz_rb:
                    raise ValueError(
                        f"role_binding sequence length ({len(rb_seq)}) must match batch size ({bsz_rb})"
                    )
                req_rows = [idx for idx, flag in enumerate(rb_seq) if flag]

            if req_rows:
                if wm.training or torch.is_grad_enabled():
                    raise RuntimeError(
                        "Edge role binder inference hook cannot be used during training or with autograd enabled"
                    )
                mode_ids_cpu = batch.mode_ids.detach().cpu().tolist()
                if any(int(mode_ids_cpu[r_i]) != 3 for r_i in req_rows):
                    raise ValueError("role_binding requested on non-edge packed row")
                # Enforce packed-boundary eligibility: bypass truncated batches, non-certified recycles,
                # hinted rows, over-size (>200) rooms, and items exceeding policy max_item_tokens!
                n_trunc_hdr = int(getattr(batch, "n_truncated_headers", 0) or 0)
                n_trunc_itm = int(getattr(batch, "n_truncated_items", 0) or 0)
                recycle_certified = int(effective_pair_recycles_exec) == int(self.pair_recycles)
                if n_trunc_hdr == 0 and n_trunc_itm == 0 and recycle_certified:
                    dag_cpu = (
                        is_dag_flags.detach().cpu().tolist()
                        if is_dag_flags is not None
                        else [False] * bsz_rb
                    )
                    pair_hints = getattr(batch, "pair_hints", None)
                    has_hints_cpu = (
                        (pair_hints != 0).any(dim=(1, 2)).detach().cpu().tolist()
                        if pair_hints is not None and pair_hints.ndim == 3
                        else [False] * bsz_rb
                    )
                    pol_max_tok = (
                        int(self.role_binder_policy["max_item_tokens"])
                        if isinstance(self.role_binder_policy, Mapping)
                        and self.role_binder_policy.get("max_item_tokens") is not None
                        else None
                    )
                    seg_cpu = batch.segment_ids.detach().cpu()
                    imask_cpu = batch.item_mask.detach().cpu()
                    for r_i in req_rows:
                        if not (bool(dag_cpu[r_i]) and not bool(has_hints_cpu[r_i])):
                            continue
                        n_valid_items = int(imask_cpu[r_i].sum().item())
                        if n_valid_items > 200:
                            continue
                        if pol_max_tok is not None:
                            sb = seg_cpu[r_i]
                            within_cap = True
                            for it_i in range(int(imask_cpu.shape[1])):
                                if bool(imask_cpu[r_i, it_i].item()):
                                    # Subtract 1 for the trailing pool token so exact-cap items stay eligible
                                    content_len = max(0, int((sb == (it_i + 1)).sum().item()) - 1)
                                    if content_len > pol_max_tok:
                                        within_cap = False
                                        break
                            if not within_cap:
                                continue
                        rb_eligible_rows.append(r_i)

        use_roles = len(rb_eligible_rows) > 0
        if use_roles:
            assert rb_handle is not None
            rb_capture = _PackedRoleCapture(
                batch,
                rb_eligible_rows,
                rb_handle.config.layer_indices,
                d_model=rb_handle.config.d_model,
            )

        if use_roles and rb_capture is not None:
            with ExitStack() as rb_lower_stack:
                rb_capture.install_lower(wm._unwrap_qwen3_core().layers, split_l, rb_lower_stack)
                h_split, pos_emb = wm._run_lower_backbone(
                    batch,
                    own_mask,
                    ctx_mask,
                    split_l,
                    flex_ctx=flex_ctx,
                    active_cross_start=eff_cross_start,
                    scale_stats=scale_stats,
                    weave_early_cross_mask=early_mask,
                    valid_lens=valid_lens,
                    early_flags=early_flags,
                )
        else:
            h_split, pos_emb = wm._run_lower_backbone(
                batch,
                own_mask,
                ctx_mask,
                split_l,
                flex_ctx=flex_ctx,
                active_cross_start=eff_cross_start,
                scale_stats=scale_stats,
                weave_early_cross_mask=early_mask,
                valid_lens=valid_lens,
                early_flags=early_flags,
            )

        intrinsic_out: dict[str, Tensor] | None = None
        if wm.intrinsic_branch is not None and not (
            eff_cross_start is not None and eff_cross_start < split_l and early_mask is None
        ):
            rows = torch.arange(h_split.shape[0], device=h_split.device)
            if early_mask is not None:
                rows = rows[~early_mask]
            local = wm.intrinsic_branch.compute_local(
                h_split[rows[:, None], batch.item_positions[rows]],
                h_split[rows, batch.header_pos[rows]],
                batch.item_mask[rows],
            )
            if early_mask is not None:
                local = {
                    k: (
                        v.new_zeros((h_split.shape[0], *v.shape[1:])).index_copy(0, rows, v)
                        if isinstance(v, torch.Tensor)
                        else v
                    )
                    for k, v in local.items()
                }
                local["item_mask"] = batch.item_mask & ~early_mask[:, None]
            intrinsic_out = local

        use_grid = (ctx_mask is None) or wm._uses_fast_dense(h_split.device, batch.segment_ids.shape[1])

        step_outputs: list[dict[str, Any]] = []
        halt_logits: list[Tensor] = []
        item_states: list[Tensor] = []

        h_prev: Tensor | None = None
        z_prev: Tensor | None = None
        latent_loop_used = False

        for k in range(1, n_steps + 1):
            h_cur_in = h_split
            l_bias = None
            z0_rec = None
            if k > 1 and wm.loop_bridge is not None:
                if enable_latent_loop and h_prev is not None:
                    h_cur_in = h_cur_in + wm.loop_bridge.compute_latent_delta(h_prev)
                    latent_loop_used = True
                if enable_matrix_recycle and z_prev is not None:
                    l_bias, z0_rec = wm.loop_bridge.compute_pair_recycle(
                        z_prev,
                        batch,
                        ctx_mask,
                        wm._cross_bias_dtype(h_cur_in.dtype),
                        return_grid=use_grid,
                    )

            refiner = getattr(wm, "refinement", None) if self.use_refinement else None
            depth_taps: list[Tensor] = []
            tap_hooks: list[Any] = []
            bsz_k = h_cur_in.shape[0]
            b_idx_k = torch.arange(bsz_k, device=h_cur_in.device)

            # 1. depth_router tap hooks with guaranteed cleanup in finally:
            if refiner is not None and "depth_router" in refiner:
                core_k = wm._unwrap_qwen3_core()
                depth_taps.append(core_k.norm(h_cur_in[b_idx_k[:, None], batch.item_positions]).float())
                inter_taps = self._refinement_depth_tap_layers[:-1]
                for li in inter_taps:
                    def _make_tap_hook(_core=core_k, _b_idx=b_idx_k, _pos=batch.item_positions):
                        def _hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
                            h_l = output[0] if isinstance(output, tuple) else output
                            depth_taps.append(_core.norm(h_l[_b_idx[:, None], _pos]).float())
                        return _hook
                    tap_hooks.append(core_k.layers[li].register_forward_hook(_make_tap_hook()))

            try:
                with ExitStack() as rb_upper_stack:
                    if use_roles and rb_capture is not None and k == n_steps:
                        rb_capture.install_upper(wm._unwrap_qwen3_core().layers, split_l, rb_upper_stack)
                    hidden_k = wm._run_upper_backbone(
                        h_cur_in,
                        pos_emb,
                        batch,
                        own_mask,
                        ctx_mask,
                        split_l,
                        loop_bias=l_bias,
                        flex_ctx=flex_ctx,
                        active_cross_start=eff_cross_start,
                        scale_stats=scale_stats,
                        valid_lens=valid_lens,
                    )
            finally:
                for hk in tap_hooks:
                    hk.remove()

            h_hdr, h_items_raw, h_norm, cos_mat, phrase_out = wm._encode_pair_init(hidden_k, batch)
            h_items = h_items_raw
            router_out: dict[str, Tensor] | None = None
            if refiner is not None and "depth_router" in refiner:
                depth_taps.append(h_items_raw)
                refinement_verb_ids = batch.mode_ids.clamp(0, V02_NUM_VERBS - 1)
                router_out = refiner["depth_router"](
                    depth_taps, verb_id=refinement_verb_ids, h_hdr=h_hdr, return_aux=True
                )
                h_items = router_out["h_out"]
                with _fp32_autocast(hidden_k.device):
                    h_norm = F.normalize(h_items.float(), p=2, dim=-1)
                    cos_mat = torch.matmul(h_norm, h_norm.transpose(1, 2))

            # 2. token_features Z_0 injection
            mv_out: dict[str, Tensor] | None = None
            z0_for_pf = z0_rec
            if refiner is not None and "token_features" in refiner:
                max_n_k = int(batch.item_mask.shape[1])
                tok_states, tok_mask = _extract_item_token_bins(
                    hidden_k,
                    batch.segment_ids,
                    batch.item_mask,
                    max_bins=32 if max_n_k <= 128 else 16,
                )
                z0_base = (
                    z0_rec.float()
                    if z0_rec is not None
                    else torch.zeros(
                        (bsz_k, max_n_k, max_n_k, int(wm.cfg.pair_dim)),
                        device=hidden_k.device,
                        dtype=torch.float32,
                    )
                )
                mv_out = refiner["token_features"](
                    tok_states.float(),
                    z0_base,
                    h_hdr=h_hdr,
                    tok_mask=tok_mask,
                    item_mask=batch.item_mask,
                )
                z0_for_pf = mv_out["z_out"]

            # 3. Pair recycling (reuses exact `effective_pair_recycles_exec` validated for binder eligibility)
            recycle_output: dict[str, Any] | None = None
            if refiner is not None and "pair_recycler" in refiner:
                effective_pair_recycles = effective_pair_recycles_exec
                pf_aux: dict[str, Any] = {}

                def _recycle_pairs(
                    u_in: Tensor,
                    pair_mask: Tensor | None = None,
                    item_mask: Tensor | None = None,
                ) -> Tensor:
                    z_p, sf, ds, wa, do = wm._run_pairformer(
                        h_hdr,
                        h_items,
                        batch,
                        phrase_out=phrase_out,
                        recycle_z0=u_in,
                        intrinsic_out=intrinsic_out,
                    )
                    pf_aux["vals"] = (sf, ds, wa, do)
                    return z_p

                recycle_input = (
                    z0_for_pf.float()
                    if z0_for_pf is not None
                    else torch.zeros(
                        (bsz_k, int(batch.item_mask.shape[1]), int(batch.item_mask.shape[1]), int(wm.cfg.pair_dim)),
                        device=hidden_k.device,
                        dtype=torch.float32,
                    )
                )
                recycle_output = refiner["pair_recycler"](
                    recycle_input,
                    max_recycles=effective_pair_recycles,
                    k_bptt=min(2, effective_pair_recycles),
                    early_stop=(not wm.training),
                    use_jitter=wm.training,
                    item_mask=batch.item_mask,
                    pairformer_fn=_recycle_pairs,
                )
                z_cur = recycle_output["z_out"]
                sub_feat, direct_sub, w_asym_s, direct_ord = pf_aux["vals"]
            else:
                z_cur, sub_feat, direct_sub, w_asym_s, direct_ord = wm._run_pairformer(
                    h_hdr,
                    h_items,
                    batch,
                    phrase_out=phrase_out,
                    recycle_z0=z0_for_pf,
                    intrinsic_out=intrinsic_out,
                )
                if enable_matrix_recycle and n_pf > 1 and wm.loop_bridge is not None:
                    for _ in range(n_pf - 1):
                        _, z_extra = wm.loop_bridge.compute_pair_recycle(
                            z_cur,
                            batch,
                            ctx_mask,
                            wm._cross_bias_dtype(hidden_k.dtype),
                            return_grid=use_grid,
                        )
                        z_cur, sub_feat, direct_sub, w_asym_s, direct_ord = wm._run_pairformer(
                            h_hdr,
                            h_items,
                            batch,
                            phrase_out=phrase_out,
                            recycle_z0=z_extra if z0_for_pf is None else (0.5 * z0_for_pf + 0.5 * z_extra),
                            intrinsic_out=intrinsic_out,
                        )

            # 4. residual pre-head branches (role + triangle)
            mask = batch.item_mask
            branches = getattr(wm, "relation_branches", None)
            ptr_out: dict[str, Tensor] | None = None
            if branches is not None:
                ptr_out = branches.role(
                    hidden_k.float(), h_hdr, item_mask=mask, segment_ids=batch.segment_ids
                )
                tri_delta = branches.triangle(z_cur, item_mask=mask) - z_cur
                z_for_heads = (
                    z_cur
                    + branches.gate("role") * ptr_out["phrase_to_pair"]
                    + branches.gate("triangle") * tri_delta
                )
            else:
                tri_delta = None
                z_for_heads = z_cur

            eff_active_verb = "signed_edge" if active_verb == "stance" else active_verb
            need_cv_k = bool(compute_cross_verb_heads) and (k == n_steps) and (eff_active_verb != "link")
            want_all_k = (eff_active_verb is None) or need_cv_k
            want_same_k = want_all_k or (eff_active_verb == "same")
            want_link_k = (eff_active_verb is None) or (eff_active_verb == "link") or need_cv_k
            want_order_k = want_all_k or (eff_active_verb == "order")
            want_edge_k = want_all_k or (eff_active_verb == "edge")
            want_signed_k = want_all_k or (eff_active_verb == "signed_edge")
            active_verbs_k: frozenset[str] | None = (
                None
                if want_all_k
                else frozenset(
                    v
                    for v, flag in (
                        ("same", want_same_k),
                        ("link", want_link_k),
                        ("order", want_order_k),
                        ("edge", want_edge_k),
                        ("signed_edge", want_signed_k),
                    )
                    if flag
                )
            )

            out_k = wm._finalize_heads(
                batch,
                hidden_k,
                h_hdr,
                h_items,
                h_norm,
                cos_mat,
                phrase_out,
                z_for_heads,
                sub_feat,
                direct_sub,
                w_asym_s,
                direct_ord,
                intrinsic_out=intrinsic_out,
                active_verbs=active_verbs_k,
            )

            # 4b. residual post-head branches (same + applicability + role pointer residual)
            if branches is not None and ptr_out is not None:
                branch_outputs: dict[str, Any] = {"role": ptr_out, "triangle": tri_delta}
                if want_same_k and out_k.get("same_logits") is not None:
                    hm = (batch.mode_ids == 0)[:, None, None] & (batch.pair_hints != 0)
                    same_d = branches.same(h_items, batch.pair_hints, hint_mask=hm, item_mask=mask)
                    out_k["same_logits"] = out_k["same_logits"] + branches.gate("same") * same_d["logits"]
                    out_k["same_probs"] = out_k["same_logits"].sigmoid()
                    branch_outputs["same"] = same_d
                if want_edge_k and out_k.get("edge_logits") is not None:
                    app_d = branches.applicability(
                        h_hdr, h_items, pair_logits=out_k["edge_logits"].detach(), item_mask=mask
                    )
                    pm = (mask[:, :, None] & mask[:, None, :]).float()
                    out_k["edge_logits"] = (
                        out_k["edge_logits"]
                        + branches.gate("role") * (ptr_out["delta_r_ptr"] + ptr_out["delta_d_ptr"])
                        + branches.gate("applicability") * app_d["app_logit"][:, None, None] * pm
                    )
                    out_k["edge_probs"] = out_k["edge_logits"].sigmoid()
                    branch_outputs["applicability"] = app_d
                out_k["relation_branches"] = branch_outputs

            # 5. v02_edge_head
            if (
                want_edge_k
                and self.use_v02_edge_head
                and hasattr(wm, "v02_edge_head")
                and out_k.get("edge_logits") is not None
            ):
                h_e_node = wm.v02_edge_node_proj(h_items)
                h_e_hdr = wm.v02_edge_hdr_proj(h_hdr)
                edge_v02 = wm.v02_edge_head(
                    z_for_heads.float(),
                    h_e_node.float(),
                    h_e_hdr.float(),
                    is_dag_or_tree=is_dag_flags,
                    item_mask=mask,
                    delta_r_ptr=ptr_out["delta_r_ptr"] if ptr_out is not None else None,
                    delta_d_ptr=ptr_out["delta_d_ptr"] if ptr_out is not None else None,
                )
                out_k["edge_logits"] = out_k["edge_logits"] + wm.v02_edge_gate * edge_v02["z_cal"]
                out_k["edge_probs"] = out_k["edge_logits"].sigmoid()
                out_k["v02_edge"] = edge_v02

            # 6. v02_order_head
            if (
                want_order_k
                and self.use_hodge_order_head
                and hasattr(wm, "v02_order_head")
                and out_k.get("order_logits") is not None
            ):
                h_o_node = wm.v02_order_node_proj(h_items)
                ord_v02 = wm.v02_order_head(z_for_heads.float(), h_o_node.float(), item_mask=mask)
                out_k["order_logits"] = out_k["order_logits"] + wm.v02_order_gate * ord_v02["flow"]
                out_k["order_comparable_logits"] = (
                    out_k["order_comparable_logits"] + wm.v02_order_gate * ord_v02["comp_logits"]
                )
                out_k["order_probs"] = out_k["order_logits"].sigmoid()
                out_k["order_comparable_probs"] = out_k["order_comparable_logits"].sigmoid()
                out_k["v02_order"] = ord_v02

            # 7. token_features.delta_verb_logits + link n:m logsigmoid(-net_nm) refresh
            if mv_out is not None:
                d_vl = mv_out["delta_verb_logits"].float()
                if out_k.get("same_logits") is not None:
                    out_k["same_logits"] = out_k["same_logits"] + 0.5 * (d_vl[..., 0] + d_vl[..., 0].transpose(1, 2))
                    out_k["same_probs"] = out_k["same_logits"].sigmoid()
                if out_k.get("link_raw_logits") is not None:
                    out_k["link_raw_logits"] = out_k["link_raw_logits"] + d_vl[..., 1]
                    u_l_all = out_k.get("link_unmatched_left")
                    u_r_all = out_k.get("link_unmatched_right")
                    if out_k.get("link_outputs") is not None and u_l_all is not None and u_r_all is not None:
                        for bi, lo in enumerate(out_k["link_outputs"]):
                            if lo is None:
                                continue
                            nl_b, nr_b = batch.n_left[bi], batch.n_right[bi]
                            scores_lr = out_k["link_raw_logits"][bi, :nl_b, nl_b : nl_b + nr_b]
                            ul_b = u_l_all[bi, :nl_b]
                            ur_b = u_r_all[bi, nl_b : nl_b + nr_b]
                            card_b = str(lo["cardinality"])
                            if card_b == "1:1":
                                logw = scores_lr - ul_b[:, None] - ur_b[None, :]
                                lp_ij, lp_i0, lp_0j, m_res = choo_siow_log_matching(
                                    logw, n_iters=wm.cfg.choo_siow_iters
                                )
                                lo.update(
                                    {
                                        "raw_scores": scores_lr,
                                        "raw_net_logits": logw,
                                        "nm_net_logits": wm.calibrate_link_nm_logits(logw, detach_bias=True),
                                        "log_p_ij": lp_ij,
                                        "log_p_unmatched_left": lp_i0,
                                        "log_p_unmatched_right": lp_0j,
                                        "p_ij": lp_ij.exp(),
                                        "p_unmatched_left": lp_i0.exp(),
                                        "p_unmatched_right": lp_0j.exp(),
                                        "max_row_residual": m_res,
                                    }
                                )
                            elif card_b == "n:1":
                                l_null = torch.cat([scores_lr, ul_b[:, None]], dim=1)
                                lp_n1 = F.log_softmax(l_null, dim=1)
                                lo.update(
                                    {
                                        "raw_scores": scores_lr,
                                        "raw_net_logits": scores_lr - ul_b[:, None],
                                        "nm_net_logits": wm.calibrate_link_nm_logits(
                                            scores_lr - ul_b[:, None] - ur_b[None, :], detach_bias=True
                                        ),
                                        "log_p_ij": lp_n1[:, :nr_b],
                                        "log_p_unmatched_left": lp_n1[:, nr_b],
                                        "p_ij": lp_n1[:, :nr_b].exp(),
                                        "p_unmatched_left": lp_n1[:, nr_b].exp(),
                                    }
                                )
                            elif card_b == "n:m":
                                raw_net = scores_lr - ul_b[:, None] - ur_b[None, :]
                                net_nm = wm.calibrate_link_nm_logits(raw_net)
                                p_nm = torch.sigmoid(net_nm)
                                log_unm_l = F.logsigmoid(-net_nm).sum(dim=1)
                                log_unm_r = F.logsigmoid(-net_nm).sum(dim=0)
                                lo.update(
                                    {
                                        "raw_scores": scores_lr,
                                        "raw_net_logits": raw_net,
                                        "net_logits": net_nm,
                                        "log_p_ij": F.logsigmoid(net_nm),
                                        "log_p_unmatched_left": log_unm_l,
                                        "log_p_unmatched_right": log_unm_r,
                                        "p_ij": p_nm,
                                        "p_unmatched_left": torch.exp(log_unm_l),
                                        "p_unmatched_right": torch.exp(log_unm_r),
                                    }
                                )
                if out_k.get("order_logits") is not None:
                    out_k["order_logits"] = out_k["order_logits"] + 0.5 * (d_vl[..., 2] - d_vl[..., 2].transpose(1, 2))
                    out_k["order_probs"] = out_k["order_logits"].sigmoid()
                if out_k.get("edge_logits") is not None:
                    out_k["edge_logits"] = out_k["edge_logits"] + d_vl[..., 3]
                    out_k["edge_probs"] = out_k["edge_logits"].sigmoid()
                if out_k.get("edge_presence_logits") is not None:
                    out_k["edge_presence_logits"] = out_k["edge_presence_logits"] + d_vl[..., 4]
                out_k["token_feature_logits"] = mv_out["aux_logits"]
            elif out_k.get("link_outputs") is not None:
                for lo in out_k["link_outputs"]:
                    if lo is not None and str(lo.get("cardinality")) == "n:m" and "net_logits" in lo:
                        net_nm = lo["net_logits"].float()
                        log_unm_l = F.logsigmoid(-net_nm).sum(dim=1)
                        log_unm_r = F.logsigmoid(-net_nm).sum(dim=0)
                        lo["log_p_unmatched_left"] = log_unm_l
                        lo["log_p_unmatched_right"] = log_unm_r
                        lo["p_unmatched_left"] = torch.exp(log_unm_l)
                        lo["p_unmatched_right"] = torch.exp(log_unm_r)

            # 8. order_projection
            if want_order_k and refiner is not None and "order_projection" in refiner and out_k.get("order_logits") is not None:
                comp_w = torch.sigmoid(out_k["order_comparable_logits"].float()).detach()
                order_update = refiner["order_projection"](
                    out_k["order_logits"].float(),
                    weights=comp_w,
                    h_hdr=h_hdr,
                    item_mask=mask,
                )
                out_k["order_logits"] = order_update["flow_out"]
                out_k["order_probs"] = out_k["order_logits"].sigmoid()
                out_k["order_projection"] = order_update

            if recycle_output is not None:
                out_k["pair_ponder_cost"] = recycle_output["ponder_cost"]
                out_k["pair_recycle_steps"] = recycle_output["num_steps"]
            if router_out is not None:
                out_k["depth_routing"] = router_out

            # 9. room_density_prior
            if (
                want_edge_k
                and self.use_room_density_prior
                and hasattr(wm, "room_density_prior")
                and out_k.get("edge_logits") is not None
            ):
                b_prior = wm.room_density_prior(
                    h_items.float(),
                    node_mask=mask,
                    z_bal=out_k["edge_logits"].detach().float(),
                )
                out_k["edge_z_bal"] = out_k["edge_logits"]
                out_k["edge_b_prior"] = b_prior
                out_k["edge_z_cal"] = out_k["edge_logits"] + b_prior[:, None, None]

            if (
                use_roles
                and rb_handle is not None
                and rb_capture is not None
                and k == n_steps
                and want_edge_k
                and out_k.get("edge_logits") is not None
            ):
                try:
                    hdr_l, hdr_m, item_l, tok_m, item_m_el = rb_capture.finalize()
                    edge_key = "edge_z_cal" if out_k.get("edge_z_cal") is not None else "edge_logits"
                    z_base_full = out_k[edge_key]
                    elig_idx_t = torch.tensor(rb_eligible_rows, dtype=torch.long, device=z_base_full.device)
                    z_base_elig = z_base_full.index_select(0, elig_idx_t)
                    with rb_handle.borrow_device_module(z_base_full.device) as rb_mod:
                        rb_res = rb_handle.apply_to_edge_logits(
                            rb_mod,
                            hdr_l,
                            hdr_m,
                            item_l,
                            tok_m,
                            item_m_el,
                            z_base_elig,
                            mode=rb_mode,
                            gate_threshold=role_binder_gate_threshold,
                            strict_finite=role_binder_strict_finite,
                        )
                    applied_mask = rb_res["applied"]
                    if bool(applied_mask.any().item()):
                        z_new_full = z_base_full.clone()
                        applied_rel = torch.nonzero(applied_mask, as_tuple=False).squeeze(-1)
                        applied_batch = elig_idx_t.index_select(0, applied_rel)
                        z_sel = rb_res["z_out"].index_select(0, applied_rel).to(dtype=z_base_full.dtype)
                        pv_sel = rb_res["pair_valid"].index_select(0, applied_rel)
                        if role_binder_strict_finite and not bool(torch.isfinite(z_sel[pv_sel]).all().item()):
                            raise FloatingPointError("Non-finite blended edge logits produced after cast")
                        z_new_full.index_copy_(0, applied_batch, z_sel)
                        out_k[edge_key] = z_new_full
                finally:
                    rb_capture.clear()

            if want_edge_k and out_k.get("edge_logits") is not None:
                cal_e_lg = out_k.get("edge_z_cal")
                eff_e_lg = cal_e_lg if cal_e_lg is not None else out_k["edge_logits"]
                out_k["edge_probs"] = compute_deployed_edge_probs(eff_e_lg, is_dag_flags)

            # 10. signed_edge_probs refresh
            if (
                want_signed_k
                and out_k.get("edge_presence_logits") is not None
                and out_k.get("edge_sign_logits") is not None
            ):
                p_pres_f = torch.sigmoid(out_k["edge_presence_logits"].float())
                p_sup_f = torch.sigmoid(out_k["edge_sign_logits"].float())
                out_k["signed_edge_probs"] = torch.stack(
                    [p_pres_f * p_sup_f, p_pres_f * (1.0 - p_sup_f), 1.0 - p_pres_f],
                    dim=-1,
                )

            # 11. order antisymmetrization + tie rebasing
            if want_order_k and out_k.get("order_logits") is not None:
                pair_mask_f = (mask[:, :, None] & mask[:, None, :]).float()
                ord_f = 0.5 * (out_k["order_logits"].float() - out_k["order_logits"].float().transpose(1, 2))
                ord_masked = ord_f * pair_mask_f
                n_valid_ord = mask.sum(dim=1).clamp(min=1).float()
                ord_scores_f = ord_masked.sum(dim=2) / n_valid_ord[:, None]
                ord_grad_f = (ord_scores_f[:, :, None] - ord_scores_f[:, None, :]) * pair_mask_f
                ord_curl_f = ord_masked - ord_grad_f
                out_k["order_probs"] = torch.sigmoid(ord_f)
                out_k["order_scores"] = ord_scores_f
                out_k["order_curl_ratio"] = ord_curl_f.flatten(1).norm(dim=1) / (
                    ord_masked.flatten(1).norm(dim=1) + 1e-6
                )
                v02_ord_d = out_k.get("v02_order")
                if isinstance(v02_ord_d, dict):
                    t_res: Tensor | None = None
                    if v02_ord_d.get("tie_res") is not None:
                        t_res = v02_ord_d["tie_res"].float()
                    elif v02_ord_d.get("tie_logits") is not None and v02_ord_d.get("flow") is not None:
                        half_f_loc = 0.5 * v02_ord_d["flow"].float()
                        tie_base_loc = -torch.logaddexp(half_f_loc, -half_f_loc)
                        t_res = (v02_ord_d["tie_logits"].float() - tie_base_loc) * pair_mask_f
                    if t_res is not None:
                        t_res = 0.5 * (t_res + t_res.transpose(1, 2)) * pair_mask_f
                        half_f_fin = 0.5 * ord_f
                        tie_base_fin = -torch.logaddexp(half_f_fin, -half_f_fin)
                        rebased_tie = tie_base_fin + t_res
                        rebased_tie = 0.5 * (rebased_tie + rebased_tie.transpose(1, 2)) * pair_mask_f
                        out_k["order_tie_logits"] = rebased_tie
                        out_k["order_tie_probs"] = torch.sigmoid(rebased_tie) * pair_mask_f

            if want_signed_k and hasattr(wm, "v02_stance_topic_proj"):
                s_normed = wm.stance_norm(h_items.float())
                out_k["v02_stance_z_pol"] = wm.stance_proj(s_normed)
                out_k["v02_stance_z_top"] = wm.v02_stance_topic_proj(s_normed)
            out_k["h_items_raw"] = h_items_raw

            if hasattr(wm, "step_halt"):
                halt_logits.append(wm.step_halt.step_logit(h_items, item_mask=mask))
            item_states.append(h_items_raw)
            step_outputs.append(out_k)

            h_prev = hidden_k
            z_prev = z_for_heads

        if flex_ctx is None:
            if hasattr(wm, "_last_flex_calls"):
                wm._last_flex_calls = 0
            flex_calls_cnt = 0
        else:
            flex_calls_cnt = _read_flex_calls(flex_ctx)
            if flex_calls_cnt == 0:
                raw_last = getattr(wm, "_last_flex_calls", 0)
                if isinstance(raw_last, (list, tuple)):
                    flex_calls_cnt = int(raw_last[0]) if raw_last else 0
                else:
                    flex_calls_cnt = int(raw_last or 0)
            else:
                wm._last_flex_calls = flex_calls_cnt

        return {
            "step_outputs": step_outputs,
            "final_out": step_outputs[-1],
            "halt_logits": halt_logits,
            "item_states": item_states,
            "h35_items": item_states[-1],
            "latent_loop_used": latent_loop_used,
            "flex_calls": flex_calls_cnt,
        }


def attach_v02_modules(
    weave_model: WeaveModel,
    arch_flags: Mapping[str, Any],
    *,
    role_binder: _RoleBinderHandle | None = None,
    role_binder_policy: Mapping[str, Any] | None = None,
) -> WeaveV02Runtime:
    """Attach v0.2 inference modules onto `weave_model` with exact canonical parameter/buffer names."""
    flags = resolve_v02_architecture_flags(arch_flags)
    d = int(weave_model.cfg.hidden_size)
    c = int(weave_model.cfg.pair_dim)

    if flags["use_relation_branches"] and not hasattr(weave_model, "relation_branches"):
        weave_model.relation_branches = RelationBranches(weave_model.cfg)

    if flags["use_v02_edge_head"] and not hasattr(weave_model, "v02_edge_head"):
        d_node = min(256, d)
        d_hdr = min(128, d)
        d_bi = min(128, c)
        weave_model.v02_edge_node_proj = nn.Linear(d, d_node, bias=False)
        weave_model.v02_edge_hdr_proj = nn.Linear(d, d_hdr, bias=False)
        weave_model.v02_edge_head = FactorizedDirectedEdgeHead(
            d_pair=c, d_node=d_node, d_hdr=d_hdr, d_biaff=d_bi
        )
        weave_model.v02_edge_gate = nn.Parameter(torch.zeros(()))

    if flags["use_hodge_order_head"] and not hasattr(weave_model, "v02_order_head"):
        d_ord = min(256, d)
        weave_model.v02_order_node_proj = nn.Linear(d, d_ord, bias=False)
        weave_model.v02_order_head = HodgeFlowOrderHead(d_pair=c, d_node=d_ord)
        weave_model.v02_order_gate = nn.Parameter(torch.zeros(()))

    if flags["use_v02_stance_head"] and not hasattr(weave_model, "v02_stance_topic_proj"):
        stance_dim = int(weave_model.stance_proj.out_features)
        weave_model.v02_stance_topic_proj = nn.Linear(d, stance_dim, bias=False)

    if flags["use_step_halt"] and not hasattr(weave_model, "step_halt"):
        weave_model.step_halt = StepHaltHead(d)

    depth_tap_layers: list[int] = []
    if flags["use_refinement"]:
        core = weave_model._unwrap_qwen3_core()
        split_l = int(weave_model.get_lower_cache_layer())
        depth_tap_layers = _resolve_depth_tap_layers(split_l, len(core.layers))
        num_depth_blocks = 1 + len(depth_tap_layers)
        if not hasattr(weave_model, "refinement"):
            weave_model.refinement = nn.ModuleDict(
                {
                    "pair_recycler": PairRecycler(
                        pairformer=_PairformerCallbackAdapter(),
                        d_pair=c,
                        c_slow=max(1, c // 2),
                        halt_hidden=min(64, max(16, c)),
                    ),
                    "token_features": TokenPairFeatures(
                        d_model=d,
                        d_pair=c,
                        d_hdr=d,
                        num_slots=8,
                        slot_dim=64,
                        num_mv_heads=4,
                        num_verbs=V02_NUM_VERBS,
                        hdr_rank=min(64, d),
                    ),
                    "depth_router": DepthRouter(
                        d_model=d,
                        num_blocks=num_depth_blocks,
                        num_verbs=V02_NUM_VERBS,
                        hdr_rank=min(64, d),
                        residual_mode=True,
                    ),
                    "order_projection": OrderProjection(d_hdr=d),
                }
            )

    if flags["use_room_density_prior"] and not hasattr(weave_model, "room_density_prior"):
        weave_model.room_density_prior = RoomDensityPriorHead(
            d_node=d,
            hidden_dim=min(64, max(16, d // 4)),
            use_z_bal_stats=True,
            init_bias=0.0,
            init_prior_logit=0.0,
        )

    return WeaveV02Runtime(
        weave_model,
        use_relation_branches=flags["use_relation_branches"],
        use_v02_edge_head=flags["use_v02_edge_head"],
        use_hodge_order_head=flags["use_hodge_order_head"],
        use_refinement=flags["use_refinement"],
        pair_recycles=flags["pair_recycles"],
        use_room_density_prior=flags["use_room_density_prior"],
        depth_tap_layers=depth_tap_layers,
        role_binder=role_binder,
        role_binder_policy=role_binder_policy,
    )

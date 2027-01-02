"""Inference module for directed edge role binding on frozen multi-layer hidden states."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROLE_OTHER = 0
ROLE_ENT_SRC = 1
ROLE_ENT_DST = 2
ROLE_REF_SRC = 3
ROLE_REF_DST = 4
NUM_ROLES = 5

DEFAULT_LAYER_INDICES: tuple[int, ...] = (8, 16, 24, 36)
ROLE_BINDER_FILENAME: str = "weave_v02_role_binder.safetensors"
ROLE_BINDER_SCHEMA_VERSION: int = 1
ROLE_BINDER_WIRE_CONFIG_KEYS: tuple[str, ...] = (
    "d_model",
    "layer_indices",
    "low_layer_count",
    "d_bind",
    "d_id",
    "n_binder_layers",
    "n_heads",
    "d_ff",
    "dropout",
    "top_k_span",
    "combiner_hidden",
    "gate_hidden",
    "gate_bias_init",
)
CERTIFIED_EXECUTION_PROFILES: frozenset[str] = frozenset({"native_dag_v1"})
PRODUCTION_D_MODEL: int = 4096
PRODUCTION_NUM_HIDDEN_LAYERS: int = 36
PRODUCTION_LOW_LAYER_COUNT: int = 2
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Pure Inference Building Blocks
# ---------------------------------------------------------------------------


def _rms_norm_no_weight(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def _build_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos().to(dtype).unsqueeze(0).unsqueeze(0)
    sin = emb.sin().to(dtype).unsqueeze(0).unsqueeze(0)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return (x * cos) + (rot * sin)


def _sdpa_masked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_mask: torch.Tensor,
    query_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Safe batched SDPA with boolean key_mask [M, L_k] (True=valid) and all-masked row protection."""
    has_any_k = key_mask.any(dim=-1, keepdim=True)
    safe_km = key_mask.clone()
    safe_km[:, 0] = safe_km[:, 0] | (~has_any_k.squeeze(-1))
    attn_mask = safe_km[:, None, None, :]
    out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=False,
    )
    out = out * has_any_k[:, None, :, None].to(out.dtype)
    if query_mask is not None:
        out = out * query_mask[:, None, :, None].to(out.dtype)
    return out


class _SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class _RoleAttentionLayer(nn.Module):
    """Bidirectional header/item attention layer with item-to-header cross-attention and zero item-to-item attention."""

    def __init__(
        self,
        d_bind: int = 512,
        n_heads: int = 8,
        d_ff: int = 768,
    ) -> None:
        super().__init__()
        if d_bind % n_heads != 0:
            raise ValueError(f"d_bind ({d_bind}) must be divisible by n_heads ({n_heads})")
        self.d_bind = int(d_bind)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_bind // self.n_heads

        self.norm_self = _RMSNorm(self.d_bind)
        self.self_qkv = nn.Linear(self.d_bind, 3 * self.d_bind, bias=False)
        self.self_o = nn.Linear(self.d_bind, self.d_bind, bias=False)
        self.self_q_norm = _RMSNorm(self.head_dim)
        self.self_k_norm = _RMSNorm(self.head_dim)

        self.norm_cross_q = _RMSNorm(self.d_bind)
        self.norm_cross_kv = _RMSNorm(self.d_bind)
        self.cross_q = nn.Linear(self.d_bind, self.d_bind, bias=False)
        self.cross_kv = nn.Linear(self.d_bind, 2 * self.d_bind, bias=False)
        self.cross_o = nn.Linear(self.d_bind, self.d_bind, bias=False)
        self.cross_q_norm = _RMSNorm(self.head_dim)
        self.cross_k_norm = _RMSNorm(self.head_dim)

        self.norm_ffn = _RMSNorm(self.d_bind)
        self.ffn = _SwiGLUFFN(self.d_bind, d_ff)

    def _run_self_attn(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        m, l_seq, _ = x.shape
        h_in = self.norm_self(x)
        qkv = self.self_qkv(h_in).view(m, l_seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = self.self_q_norm(q).transpose(1, 2)
        k = self.self_k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        out = _sdpa_masked(q, k, v, key_mask=mask, query_mask=mask)
        out = out.transpose(1, 2).contiguous().view(m, l_seq, self.d_bind)
        return self.self_o(out)

    def forward(
        self,
        h_hdr: torch.Tensor,
        hdr_mask: torch.Tensor,
        h_item: torch.Tensor,
        tok_mask: torch.Tensor,
        hdr_rope: tuple[torch.Tensor, torch.Tensor],
        item_rope: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_items, l_item, d_b = h_item.shape
        l_hdr = h_hdr.shape[1]

        # 1. Header bidirectional self-attention + FFN
        h_hdr = h_hdr + self._run_self_attn(h_hdr, hdr_mask, hdr_rope[0], hdr_rope[1])
        h_hdr = h_hdr + self.ffn(self.norm_ffn(h_hdr))
        h_hdr = h_hdr * hdr_mask.unsqueeze(-1).to(h_hdr.dtype)

        # 2. Item bidirectional intra-item self-attention (zero item-to-item attention)
        item_flat = h_item.reshape(bsz * n_items, l_item, d_b)
        tok_flat = tok_mask.reshape(bsz * n_items, l_item)
        item_flat = item_flat + self._run_self_attn(item_flat, tok_flat, item_rope[0], item_rope[1])

        # 3. Item -> Header content-addressed cross-attention (NoPE)
        q_in = self.norm_cross_q(item_flat)
        q_c = self.cross_q(q_in).view(bsz * n_items, l_item, self.n_heads, self.head_dim)
        q_c = self.cross_q_norm(q_c).transpose(1, 2)

        kv_in = self.norm_cross_kv(h_hdr)
        kv_c = self.cross_kv(kv_in).view(bsz, l_hdr, 2, self.n_heads, self.head_dim)
        k_c = self.cross_k_norm(kv_c[:, :, 0]).transpose(1, 2)
        v_c = kv_c[:, :, 1].transpose(1, 2)

        k_exp = k_c.unsqueeze(1).expand(bsz, n_items, self.n_heads, l_hdr, self.head_dim).reshape(
            bsz * n_items, self.n_heads, l_hdr, self.head_dim
        )
        v_exp = v_c.unsqueeze(1).expand(bsz, n_items, self.n_heads, l_hdr, self.head_dim).reshape(
            bsz * n_items, self.n_heads, l_hdr, self.head_dim
        )
        hdr_mask_exp = hdr_mask.unsqueeze(1).expand(bsz, n_items, l_hdr).reshape(bsz * n_items, l_hdr)

        cross_out = _sdpa_masked(q_c, k_exp, v_exp, key_mask=hdr_mask_exp, query_mask=tok_flat)
        cross_out = cross_out.transpose(1, 2).contiguous().view(bsz * n_items, l_item, d_b)
        item_flat = item_flat + self.cross_o(cross_out)

        # 4. Item FFN
        item_flat = item_flat + self.ffn(self.norm_ffn(item_flat))
        item_flat = item_flat * tok_flat.unsqueeze(-1).to(item_flat.dtype)

        return h_hdr, item_flat.view(bsz, n_items, l_item, d_b)


# ---------------------------------------------------------------------------
# Configuration, Hard-Gate Logit Blending, and Main Inference Module
# ---------------------------------------------------------------------------


@dataclass
class EdgeRoleBinderConfig:
    d_model: int = 4096
    layer_indices: tuple[int, ...] = DEFAULT_LAYER_INDICES
    low_layer_count: int = 2
    d_bind: int = 512
    d_id: int = 256
    n_binder_layers: int = 4
    n_heads: int = 8
    d_ff: int = 768
    dropout: float = 0.05
    top_k_span: int = 16
    combiner_hidden: int = 64
    gate_hidden: int = 64
    gate_bias_init: float = 0.0
    gate_threshold: float = 0.0

    def validate(self) -> None:
        if int(self.d_model) <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model!r}")
        layers = tuple(int(x) for x in self.layer_indices)
        if not layers:
            raise ValueError("layer_indices must be non-empty")
        if any(li < 1 for li in layers):
            raise ValueError(f"layer_indices must be 1-based positive integers, got {layers!r}")
        if list(layers) != sorted(set(layers)):
            raise ValueError(f"layer_indices must be strictly increasing and distinct, got {layers!r}")
        if not (1 <= int(self.low_layer_count) <= len(layers)):
            raise ValueError(
                f"low_layer_count ({self.low_layer_count}) must be in [1, {len(layers)}]"
            )
        if int(self.d_bind) <= 0 or int(self.n_heads) <= 0 or int(self.d_bind) % int(self.n_heads) != 0:
            raise ValueError(f"Invalid d_bind={self.d_bind} / n_heads={self.n_heads}")
        head_dim = int(self.d_bind) // int(self.n_heads)
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if int(self.d_id) <= 0 or int(self.n_binder_layers) <= 0 or int(self.d_ff) <= 0:
            raise ValueError("d_id, n_binder_layers, and d_ff must be positive")
        if int(self.top_k_span) <= 0 or int(self.combiner_hidden) <= 0 or int(self.gate_hidden) <= 0:
            raise ValueError("top_k_span, combiner_hidden, and gate_hidden must be positive")
        if not math.isfinite(float(self.gate_bias_init)):
            raise ValueError(f"gate_bias_init must be finite, got {self.gate_bias_init!r}")
        thr = float(self.gate_threshold)
        if not math.isfinite(thr) or thr < 0.0 or thr > 1.0:
            raise ValueError(f"gate_threshold must be finite and in [0.0, 1.0], got {self.gate_threshold!r}")

    def to_wire_config(self) -> dict[str, Any]:
        return {
            "d_model": int(self.d_model),
            "layer_indices": [int(x) for x in self.layer_indices],
            "low_layer_count": int(self.low_layer_count),
            "d_bind": int(self.d_bind),
            "d_id": int(self.d_id),
            "n_binder_layers": int(self.n_binder_layers),
            "n_heads": int(self.n_heads),
            "d_ff": int(self.d_ff),
            "dropout": float(self.dropout),
            "top_k_span": int(self.top_k_span),
            "combiner_hidden": int(self.combiner_hidden),
            "gate_hidden": int(self.gate_hidden),
            "gate_bias_init": float(self.gate_bias_init),
        }

    def to_dict(self) -> dict[str, Any]:
        out = self.to_wire_config()
        out["gate_threshold"] = float(self.gate_threshold)
        return out

    @classmethod
    def from_dict(
        cls,
        d: Mapping[str, Any],
        *,
        strict_required: bool = False,
        strict_types: bool = False,
    ) -> EdgeRoleBinderConfig:
        required = (
            "d_model",
            "layer_indices",
            "low_layer_count",
            "d_bind",
            "d_id",
            "n_binder_layers",
            "n_heads",
            "d_ff",
            "dropout",
            "top_k_span",
            "combiner_hidden",
            "gate_hidden",
            "gate_bias_init",
        )
        if strict_required:
            missing = [k for k in required if k not in d]
            if missing:
                raise ValueError(f"Missing required EdgeRoleBinderConfig keys: {missing}")

        def _req_int(key: str, default: int) -> int:
            raw = d.get(key, default)
            if strict_types:
                if type(raw) is not int:
                    raise ValueError(f"EdgeRoleBinderConfig.{key} must be an int, got {type(raw).__name__} ({raw!r})")
                return raw
            if isinstance(raw, bool):
                raise ValueError(f"EdgeRoleBinderConfig.{key} cannot be bool ({raw!r})")
            return int(raw)

        def _req_float(key: str, default: float) -> float:
            raw = d.get(key, default)
            if strict_types:
                if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                    raise ValueError(f"EdgeRoleBinderConfig.{key} must be a number, got {type(raw).__name__} ({raw!r})")
                return float(raw)
            if isinstance(raw, bool):
                raise ValueError(f"EdgeRoleBinderConfig.{key} cannot be bool ({raw!r})")
            return float(raw)

        raw_layers = d.get("layer_indices", DEFAULT_LAYER_INDICES)
        if strict_types:
            if not isinstance(raw_layers, (list, tuple)) or any(type(x) is not int for x in raw_layers):
                raise ValueError(f"EdgeRoleBinderConfig.layer_indices must be a list of ints, got {raw_layers!r}")
            layers = tuple(raw_layers)
        else:
            if isinstance(raw_layers, (str, bytes)) or not isinstance(raw_layers, Sequence):
                raise ValueError(f"EdgeRoleBinderConfig.layer_indices must be a sequence of ints, got {raw_layers!r}")
            if any(isinstance(x, bool) for x in raw_layers):
                raise ValueError(f"EdgeRoleBinderConfig.layer_indices cannot contain bools: {raw_layers!r}")
            layers = tuple(int(x) for x in raw_layers)

        cfg = cls(
            d_model=_req_int("d_model", 4096),
            layer_indices=layers,
            low_layer_count=_req_int("low_layer_count", 2),
            d_bind=_req_int("d_bind", 512),
            d_id=_req_int("d_id", 256),
            n_binder_layers=_req_int("n_binder_layers", 4),
            n_heads=_req_int("n_heads", 8),
            d_ff=_req_int("d_ff", 768),
            dropout=_req_float("dropout", 0.05),
            top_k_span=_req_int("top_k_span", 16),
            combiner_hidden=_req_int("combiner_hidden", 64),
            gate_hidden=_req_int("gate_hidden", 64),
            gate_bias_init=_req_float("gate_bias_init", 0.0),
            gate_threshold=_req_float("gate_threshold", 0.0),
        )
        cfg.validate()
        return cfg


def blend_edge_logits(
    z_base: torch.Tensor,
    z_bind: torch.Tensor,
    gate: torch.Tensor,
    pair_valid: torch.Tensor | None = None,
    *,
    gate_threshold: float = 0.0,
    strict_finite: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend directed edge logits with strict FP32 hard-gate cutoff and bit-identical gated-off pass-through.

    Rows where `gate <= gate_threshold` (or `gate <= 0.0` when `gate_threshold == 0.0`) return exact
    `z_base` without touching `z_bind` (preventing `0 * nonfinite` hazards). On active rows, only
    `pair_valid` entries are blended; invalid/diagonal entries preserve `z_base`.
    """
    zb = z_base.float()
    g = gate.float()
    thr = float(gate_threshold)
    if not math.isfinite(thr) or thr < 0.0:
        raise ValueError(f"gate_threshold must be finite and >= 0.0, got {gate_threshold!r}")
    if strict_finite and not bool(torch.isfinite(g).all().item()):
        raise FloatingPointError("Non-finite gate value encountered in blend_edge_logits")

    thr_f32 = torch.tensor(thr, dtype=torch.float32, device=g.device)
    active = g > thr_f32
    eff_g = torch.where(active, g, torch.zeros_like(g))
    if not bool(active.any().item()):
        return zb.clone(), eff_g

    z_final = zb.clone()
    active_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
    zb_act = zb[active_idx]
    zbind_act = z_bind[active_idx].float()
    pv_act = pair_valid[active_idx] if pair_valid is not None else None
    if strict_finite:
        if pv_act is not None:
            if not bool(torch.isfinite(zb_act[pv_act]).all().item()):
                raise FloatingPointError("Non-finite base edge logits on active valid pairs")
            if not bool(torch.isfinite(zbind_act[pv_act]).all().item()):
                raise FloatingPointError("Non-finite role binder logits on active valid pairs")
        else:
            if not bool(torch.isfinite(zb_act).all().item()):
                raise FloatingPointError("Non-finite base edge logits on active rows")
            if not bool(torch.isfinite(zbind_act).all().item()):
                raise FloatingPointError("Non-finite role binder logits on active rows")

    blended = zb_act + eff_g[active_idx].view(-1, 1, 1) * (zbind_act - zb_act)
    if pv_act is not None:
        blended = torch.where(pv_act, blended, zb_act)
        if strict_finite and not bool(torch.isfinite(blended[pv_act]).all().item()):
            raise FloatingPointError("Non-finite blended edge logits on active valid pairs")
    elif strict_finite and not bool(torch.isfinite(blended).all().item()):
        raise FloatingPointError("Non-finite blended edge logits on active rows")
    z_final[active_idx] = blended
    return z_final, eff_g


class EdgeRoleBinder(nn.Module):
    """Inference-only edge role binder operating on multi-layer frozen backbone hidden states."""

    def __init__(self, cfg: EdgeRoleBinderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else EdgeRoleBinderConfig()
        self.cfg.validate()
        c = self.cfg
        n_layers_in = len(c.layer_indices)
        low_k = max(1, min(int(c.low_layer_count), n_layers_in))
        self.n_layers_in = n_layers_in
        self.low_layer_count = low_k

        # 1. Multi-layer input projection and low-layer identity projection
        self.mix_logits = nn.Parameter(torch.zeros(n_layers_in, dtype=torch.float32))
        self.in_norm = _RMSNorm(c.d_model)
        self.in_proj = nn.Linear(c.d_model, c.d_bind, bias=False)
        self.type_emb = nn.Embedding(2, c.d_bind)

        self.id_mix_logits = nn.Parameter(torch.zeros(low_k, dtype=torch.float32))
        self.id_norm = _RMSNorm(c.d_model)
        self.id_proj = nn.Linear(c.d_model, c.d_id, bias=False)

        # 2. Bidirectional header/item binder layers
        self.layers = nn.ModuleList(
            [
                _RoleAttentionLayer(
                    d_bind=c.d_bind,
                    n_heads=c.n_heads,
                    d_ff=c.d_ff,
                )
                for _ in range(c.n_binder_layers)
            ]
        )
        self.out_norm_hdr = _RMSNorm(c.d_bind)
        self.out_norm_item = _RMSNorm(c.d_bind)

        # 3. Token role classifier and dual-endpoint listed detector
        self.role_head = nn.Sequential(
            nn.Linear(c.d_bind, c.d_bind // 2),
            nn.GELU(),
            nn.Linear(c.d_bind // 2, NUM_ROLES),
        )
        self.listed_head = nn.Sequential(
            nn.Linear(c.d_bind + 1, c.d_bind // 4),
            nn.GELU(),
            nn.Linear(c.d_bind // 4, 1),
        )

        # 4. Dual-constraint token-span matcher parameters
        self.log_beta_max = nn.Parameter(torch.tensor(math.log(12.0), dtype=torch.float32))
        self.log_beta_min = nn.Parameter(torch.tensor(math.log(8.0), dtype=torch.float32))
        self.ent_match_weight = nn.Parameter(torch.tensor([4.0, 6.0], dtype=torch.float32))
        self.ent_match_bias = nn.Parameter(torch.tensor(-6.0, dtype=torch.float32))
        self.ref_match_weight = nn.Parameter(torch.tensor([4.0, 6.0], dtype=torch.float32))
        self.ref_match_bias = nn.Parameter(torch.tensor(-6.0, dtype=torch.float32))

        # 5. Pairwise combiner MLP
        self.combiner_mlp = nn.Sequential(
            nn.Linear(8, c.combiner_hidden),
            nn.GELU(),
            nn.Linear(c.combiner_hidden, c.combiner_hidden),
            nn.GELU(),
            nn.Linear(c.combiner_hidden, 1),
        )

        # 6. Room-level applicability gate
        self.gate_mlp = nn.Sequential(
            nn.Linear(c.d_bind + 8, c.gate_hidden),
            nn.GELU(),
            nn.Linear(c.gate_hidden, 1),
        )
        self.gate_bias = nn.Parameter(torch.tensor(float(c.gate_bias_init), dtype=torch.float32))
        self.gate_scale = nn.Parameter(torch.zeros((), dtype=torch.float32))

        self.eval()

    def _mix_layers(
        self,
        x_layers: torch.Tensor,
        mix_logits: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        k_l = int(x_layers.shape[1])
        w = F.softmax(mix_logits.float(), dim=0)
        target_dtype = out_dtype if out_dtype is not None else x_layers.dtype
        acc: torch.Tensor | None = None
        for idx in range(k_l):
            sl = x_layers[:, idx]
            sl_norm = _rms_norm_no_weight(sl).to(target_dtype)
            term = sl_norm * w[idx].to(target_dtype)
            acc = term if acc is None else (acc + term)
        assert acc is not None
        return acc

    def _mix_item_full_and_low(
        self,
        item_layers: torch.Tensor,
        *,
        full_dtype: torch.dtype,
        id_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_l = int(item_layers.shape[1])
        w_full = F.softmax(self.mix_logits.float(), dim=0)
        w_low = F.softmax(self.id_mix_logits.float(), dim=0)
        acc_full: torch.Tensor | None = None
        acc_low: torch.Tensor | None = None
        for idx in range(k_l):
            sl_norm = _rms_norm_no_weight(item_layers[:, idx])
            t_full = sl_norm.to(full_dtype) * w_full[idx].to(full_dtype)
            acc_full = t_full if acc_full is None else (acc_full + t_full)
            if idx < self.low_layer_count:
                t_low = sl_norm.to(id_dtype) * w_low[idx].to(id_dtype)
                acc_low = t_low if acc_low is None else (acc_low + t_low)
        assert acc_full is not None and acc_low is not None
        return acc_full, acc_low

    @staticmethod
    def _role_weights_and_presence(
        role_logits: torch.Tensor,
        tok_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits_f = role_logits.float()
        margins_list: list[torch.Tensor] = []
        for r in range(1, NUM_ROLES):
            other_idx = [c for c in range(NUM_ROLES) if c != r]
            lse_other = torch.logsumexp(logits_f[..., other_idx], dim=-1)
            margins_list.append(logits_f[..., r] - lse_other)
        log_odds = torch.stack(margins_list, dim=2)

        tm_exp = tok_mask.unsqueeze(2)
        has_tok = tok_mask.any(dim=-1, keepdim=True).unsqueeze(2)
        masked_lo = log_odds.masked_fill(~tm_exp, -1e9)
        safe_lo = torch.where(has_tok, masked_lo, torch.zeros_like(masked_lo))
        w_role = F.softmax(safe_lo, dim=-1) * tm_exp.float()

        p_act = torch.sigmoid(log_odds).masked_fill(~tm_exp, 0.0)
        p_role = p_act.max(dim=-1).values
        return w_role, p_role

    def _match_role_pair(
        self,
        x_id: torch.Tensor,
        w_src: torch.Tensor,
        w_dst: torch.Tensor,
        match_weight: torch.Tensor,
        match_bias: torch.Tensor,
        tok_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev_type = "cuda" if x_id.is_cuda else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            x_id_f = x_id.float()
            ws = w_src.float()
            wd = w_dst.float()
            bsz, n_items, l_seq, d_id = x_id_f.shape

            if tok_mask is None:
                valid_tok = torch.ones((bsz, n_items, l_seq), dtype=torch.bool, device=x_id_f.device)
            else:
                valid_tok = tok_mask.to(device=x_id_f.device, dtype=torch.bool)

            u_src = F.normalize(torch.einsum("bnl,bnld->bnd", ws, x_id_f), p=2, dim=-1, eps=1e-6)
            u_dst = F.normalize(torch.einsum("bnl,bnld->bnd", wd, x_id_f), p=2, dim=-1, eps=1e-6)
            cos_pool = torch.einsum("bid,bjd->bij", u_src, u_dst)

            # Padding-invariant top-K selection: rank valid tokens strictly ahead of padded slots.
            k_top = min(int(self.cfg.top_k_span), l_seq)
            ws_sel = ws.masked_fill(~valid_tok, -1.0)
            wd_sel = wd.masked_fill(~valid_tok, -1.0)
            src_vals, src_idx = torch.topk(ws_sel, k=k_top, dim=-1, sorted=True)
            dst_vals, dst_idx = torch.topk(wd_sel, k=k_top, dim=-1, sorted=True)

            src_valid = torch.gather(valid_tok, 2, src_idx)
            dst_valid = torch.gather(valid_tok, 2, dst_idx)
            src_vals = torch.where(src_valid, src_vals.clamp_min(0.0), torch.zeros_like(src_vals))
            dst_vals = torch.where(dst_valid, dst_vals.clamp_min(0.0), torch.zeros_like(dst_vals))

            has_src = src_valid.any(dim=-1, keepdim=True)
            has_dst = dst_valid.any(dim=-1, keepdim=True)
            src_cnt = src_valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            dst_cnt = dst_valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)

            src_sum = src_vals.sum(dim=-1, keepdim=True)
            dst_sum = dst_vals.sum(dim=-1, keepdim=True)
            src_unif = src_valid.float() / src_cnt
            dst_unif = dst_valid.float() / dst_cnt
            p_src = torch.where(src_sum > 1e-8, src_vals / src_sum.clamp_min(1e-8), src_unif) * has_src.float()
            p_dst = torch.where(dst_sum > 1e-8, dst_vals / dst_sum.clamp_min(1e-8), dst_unif) * has_dst.float()

            neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=x_id_f.device)
            slot0 = torch.zeros((1, 1, k_top), dtype=torch.bool, device=x_id_f.device)
            slot0[:, :, 0] = True
            safe_src_valid = src_valid | ((~has_src) & slot0)
            safe_dst_valid = dst_valid | ((~has_dst) & slot0)

            rel_src = (p_src / p_src.max(dim=-1, keepdim=True).values.clamp_min(1e-6)).clamp_min(1e-6)
            rel_dst = (p_dst / p_dst.max(dim=-1, keepdim=True).values.clamp_min(1e-6)).clamp_min(1e-6)
            log_rel_src = torch.where(src_valid, torch.log(rel_src), torch.where(safe_src_valid, torch.zeros_like(rel_src), neg_inf))
            log_rel_dst = torch.where(dst_valid, torch.log(rel_dst), torch.where(safe_dst_valid, torch.zeros_like(rel_dst), neg_inf))

            v_src = torch.gather(x_id_f, 2, src_idx.unsqueeze(-1).expand(bsz, n_items, k_top, d_id))
            v_dst = torch.gather(x_id_f, 2, dst_idx.unsqueeze(-1).expand(bsz, n_items, k_top, d_id))

            sim = torch.einsum("bikd,bjmd->bijkm", v_src, v_dst)

            beta_max = self.log_beta_max.float().clamp(-2.0, 4.0).exp()
            beta_min = self.log_beta_min.float().clamp(-2.0, 4.0).exp()

            s_fwd = torch.logsumexp(beta_max * sim + log_rel_dst[:, None, :, None, :], dim=-1) / beta_max
            log_p_src = torch.where(
                src_valid,
                torch.log(p_src.clamp_min(1e-6)),
                torch.where(safe_src_valid, torch.zeros_like(p_src), neg_inf),
            )[:, :, None, :]
            softmin_fwd = -torch.logsumexp(-beta_min * s_fwd + log_p_src, dim=-1) / beta_min

            s_bwd = torch.logsumexp(beta_max * sim + log_rel_src[:, :, None, :, None], dim=-2) / beta_max
            log_p_dst = torch.where(
                dst_valid,
                torch.log(p_dst.clamp_min(1e-6)),
                torch.where(safe_dst_valid, torch.zeros_like(p_dst), neg_inf),
            )[:, None, :, :]
            softmin_bwd = -torch.logsumexp(-beta_min * s_bwd + log_p_dst, dim=-1) / beta_min

            pair_has_tok = has_src.squeeze(-1).unsqueeze(2) & has_dst.squeeze(-1).unsqueeze(1)
            tok_align = torch.where(pair_has_tok, 0.5 * (softmin_fwd + softmin_bwd), torch.zeros_like(softmin_fwd))

            w = match_weight.float()
            m_logit = w[0] * cos_pool + w[1] * tok_align + match_bias.float()
            return m_logit, cos_pool, tok_align

    def score_from_role_logits(
        self,
        x_id: torch.Tensor,
        h_item: torch.Tensor,
        role_logits: torch.Tensor,
        tok_mask: torch.Tensor,
        item_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        dev = x_id.device
        dev_type = "cuda" if x_id.is_cuda else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            bsz, n_items, _, _ = x_id.shape
            if item_mask is None:
                item_mask = torch.ones((bsz, n_items), dtype=torch.bool, device=dev)

            w_role, p_role = self._role_weights_and_presence(role_logits.float(), tok_mask)
            w_es, w_ed, w_rs, w_rd = w_role[:, :, 0], w_role[:, :, 1], w_role[:, :, 2], w_role[:, :, 3]
            p_es, p_ed, p_rs, p_rd = p_role[:, :, 0], p_role[:, :, 1], p_role[:, :, 2], p_role[:, :, 3]

            h_item_f = h_item.float()
            h_ref_src = torch.einsum("bnl,bnld->bnd", w_rs, h_item_f)
            h_ref_dst = torch.einsum("bnl,bnld->bnd", w_rd, h_item_f)
            listed_in_src = torch.cat([h_ref_src, p_rs.unsqueeze(-1)], dim=-1)
            listed_in_dst = torch.cat([h_ref_dst, p_rd.unsqueeze(-1)], dim=-1)
            lh_dtype = self.listed_head[0].weight.dtype
            listed_logits = self.listed_head(listed_in_src.to(lh_dtype)).squeeze(-1).float()
            listed_dst_logits = self.listed_head(listed_in_dst.to(lh_dtype)).squeeze(-1).float()
            listed_src = torch.sigmoid(listed_logits)
            listed_dst = torch.sigmoid(listed_dst_logits)
            listed_pair = listed_src.unsqueeze(2) * listed_dst.unsqueeze(1)

            x_id_f = x_id.float()
            m_ent, _, _ = self._match_role_pair(
                x_id_f, w_es, w_ed, self.ent_match_weight, self.ent_match_bias, tok_mask=tok_mask
            )
            m_ref, _, _ = self._match_role_pair(
                x_id_f, w_rs, w_rd, self.ref_match_weight, self.ref_match_bias, tok_mask=tok_mask
            )

            p_ent_pair = p_es.unsqueeze(2) * p_ed.unsqueeze(1)
            p_ref_pair = p_rs.unsqueeze(2) * p_rd.unsqueeze(1)

            comb_feat = torch.stack(
                [
                    m_ent,
                    m_ref,
                    listed_pair,
                    m_ent.transpose(1, 2),
                    m_ref.transpose(1, 2),
                    listed_pair.transpose(1, 2),
                    p_ent_pair,
                    p_ref_pair,
                ],
                dim=-1,
            )

            comb_dtype = self.combiner_mlp[0].weight.dtype
            z_bind = self.combiner_mlp(comb_feat.to(comb_dtype)).squeeze(-1).float()

            eye = torch.eye(n_items, dtype=torch.bool, device=dev).unsqueeze(0)
            pair_valid = (item_mask.unsqueeze(2) & item_mask.unsqueeze(1)) & (~eye)
            z_bind = z_bind.masked_fill(~pair_valid, 0.0)
            m_ent = m_ent.masked_fill(~pair_valid, 0.0)
            m_ref = m_ref.masked_fill(~pair_valid, 0.0)

            return {
                "z_bind": z_bind,
                "p_role": p_role,
                "listed_prob": listed_src,
                "m_ent": m_ent,
                "m_ref": m_ref,
                "pair_valid": pair_valid,
            }

    def forward(
        self,
        hdr_layers: torch.Tensor,
        hdr_mask: torch.Tensor,
        item_layers: torch.Tensor,
        tok_mask: torch.Tensor,
        item_mask: torch.Tensor | None = None,
        z_base: torch.Tensor | None = None,
        *,
        gate_threshold: float | None = None,
        strict_finite: bool = True,
    ) -> dict[str, torch.Tensor]:
        bsz, k_layers, n_items, l_item, _ = item_layers.shape
        l_hdr = hdr_layers.shape[2]
        dev = item_layers.device
        if k_layers != self.n_layers_in:
            raise ValueError(f"Expected {self.n_layers_in} backbone layers, got {k_layers}")
        if item_mask is None:
            item_mask = torch.ones((bsz, n_items), dtype=torch.bool, device=dev)
        tok_mask = tok_mask & item_mask.unsqueeze(-1)

        proj_dtype = self.in_proj.weight.dtype
        id_dtype = self.id_proj.weight.dtype

        hdr_mixed = self._mix_layers(hdr_layers, self.mix_logits, out_dtype=proj_dtype)
        item_mixed, item_low = self._mix_item_full_and_low(
            item_layers, full_dtype=proj_dtype, id_dtype=id_dtype
        )

        h_hdr = self.in_proj(self.in_norm(hdr_mixed))
        h_item = self.in_proj(self.in_norm(item_mixed))

        h_hdr = (h_hdr + self.type_emb.weight[0].view(1, 1, -1)) * hdr_mask.unsqueeze(-1).to(h_hdr.dtype)
        h_item = (h_item + self.type_emb.weight[1].view(1, 1, 1, -1)) * tok_mask.unsqueeze(-1).to(h_item.dtype)

        x_id = self.id_proj(self.id_norm(item_low)).float()
        x_id = F.normalize(x_id, p=2, dim=-1, eps=1e-6) * tok_mask.unsqueeze(-1).float()

        head_dim = self.cfg.d_bind // self.cfg.n_heads
        hdr_rope = _build_rope_cos_sin(l_hdr, head_dim, device=dev, dtype=h_hdr.dtype)
        item_rope = _build_rope_cos_sin(l_item, head_dim, device=dev, dtype=h_item.dtype)

        for layer in self.layers:
            h_hdr, h_item = layer(h_hdr, hdr_mask, h_item, tok_mask, hdr_rope, item_rope)

        h_hdr = self.out_norm_hdr(h_hdr) * hdr_mask.unsqueeze(-1).to(h_hdr.dtype)
        h_item = self.out_norm_item(h_item) * tok_mask.unsqueeze(-1).to(h_item.dtype)

        role_logits = self.role_head(h_item).float()
        scored = self.score_from_role_logits(x_id, h_item, role_logits, tok_mask, item_mask=item_mask)
        z_bind = scored["z_bind"]
        pair_valid = scored["pair_valid"]

        dev_type = "cuda" if dev.type == "cuda" else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            hdr_denom = hdr_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            hdr_summary = (h_hdr.float() * hdr_mask.unsqueeze(-1).float()).sum(dim=1) / hdr_denom

            im_f = item_mask.float()
            im_denom = im_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            p_role_mean = (scored["p_role"] * im_f.unsqueeze(-1)).sum(dim=1) / im_denom
            listed_mean = (scored["listed_prob"] * im_f).sum(dim=1, keepdim=True) / im_denom
            active_frac = (
                (scored["p_role"].max(dim=-1).values > 0.5).float() * im_f
            ).sum(dim=1, keepdim=True) / im_denom

            pv_f = pair_valid.float()
            m_ent_max = (torch.sigmoid(scored["m_ent"]) * pv_f).amax(dim=(1, 2), keepdim=False).unsqueeze(-1)
            m_ref_max = (torch.sigmoid(scored["m_ref"]) * pv_f).amax(dim=(1, 2), keepdim=False).unsqueeze(-1)

            binder_conf = torch.cat([p_role_mean, m_ent_max, m_ref_max, listed_mean, active_frac], dim=-1)
            gate_in = torch.cat([hdr_summary, binder_conf], dim=-1).to(self.gate_mlp[0].weight.dtype)
            gate_logit = self.gate_mlp(gate_in).squeeze(-1).float() + self.gate_bias.float()

            scale_eff = torch.tanh(self.gate_scale.float()).clamp_min(0.0)
            gate = scale_eff * torch.sigmoid(gate_logit)

            thr = float(self.cfg.gate_threshold if gate_threshold is None else gate_threshold)
            result: dict[str, torch.Tensor] = {
                "z_bind": z_bind,
                "gate": gate,
                "pair_valid": pair_valid,
            }
            if z_base is not None:
                z_final, gate_eff = blend_edge_logits(
                    z_base,
                    z_bind,
                    gate,
                    pair_valid=pair_valid,
                    gate_threshold=thr,
                    strict_finite=strict_finite,
                )
                result["z_final"] = z_final
                result["gate_eff"] = gate_eff
                result["gate_applied"] = gate_eff > 0.0
            else:
                thr_f32 = torch.tensor(thr, dtype=torch.float32, device=gate.device)
                gate_eff = torch.where(gate > thr_f32, gate, torch.zeros_like(gate))
                result["gate_eff"] = gate_eff
                result["gate_applied"] = gate_eff > 0.0
        return result


# ---------------------------------------------------------------------------
# Packed Multi-Layer Decoder Capture & Immutable CPU Handle
# ---------------------------------------------------------------------------


class _PackedRoleCapture:
    """Zero-leakage per-row decoder tap capture for eligible rows in a packed batch."""

    def __init__(
        self,
        batch: Any,
        eligible_rows: Sequence[int],
        layer_indices: Sequence[int] = DEFAULT_LAYER_INDICES,
        *,
        d_model: int = 4096,
        capture_dtype: torch.dtype | None = None,
    ) -> None:
        self.layer_indices = tuple(int(li) for li in layer_indices)
        if not self.layer_indices or list(self.layer_indices) != sorted(set(self.layer_indices)):
            raise ValueError(f"Invalid layer_indices: {self.layer_indices!r}")
        self.zero_based_indices = tuple(li - 1 for li in self.layer_indices)
        self.d_model = int(d_model)
        self.capture_dtype = capture_dtype

        seg_ids = batch.segment_ids
        item_pos = batch.item_positions
        item_mask = batch.item_mask
        if seg_ids.ndim != 2 or item_pos.ndim != 2 or item_mask.ndim != 2:
            raise ValueError("Packed batch segment_ids/item_positions/item_mask must be 2D tensors")

        self.batch_size = int(seg_ids.shape[0])
        self.seq_len = int(seg_ids.shape[1])
        self.max_items = int(item_mask.shape[1])
        self.device = seg_ids.device

        rows = [int(r) for r in eligible_rows]
        if not rows or any(r < 0 or r >= self.batch_size for r in rows) or len(set(rows)) != len(rows):
            raise ValueError(f"Invalid eligible_rows {rows!r} for batch_size={self.batch_size}")
        self.eligible_rows = tuple(rows)
        self.n_elig = len(self.eligible_rows)

        # Precompute header & item content positions ONCE on CPU from actual packed segment_ids.
        seg_cpu = seg_ids.detach().cpu()
        ipos_cpu = item_pos.detach().cpu()
        imask_cpu = item_mask.detach().cpu()

        hdr_pos_rows: list[list[int]] = []
        item_pos_rows: list[list[list[int]]] = []
        max_h = 0
        max_l = 1
        for b in self.eligible_rows:
            sb = seg_cpu[b]
            h_pos = torch.nonzero(sb == 0, as_tuple=False).squeeze(-1).tolist()
            if not h_pos:
                raise ValueError(f"Missing header segment (seg == 0) in packed row {b}")
            hdr_pos_rows.append(h_pos)
            if len(h_pos) > max_h:
                max_h = len(h_pos)

            row_items: list[list[int]] = []
            for i in range(self.max_items):
                if not bool(imask_cpu[b, i].item()):
                    row_items.append([])
                    continue
                pos = torch.nonzero(sb == (i + 1), as_tuple=False).squeeze(-1).tolist()
                if not pos:
                    raise ValueError(f"Missing packed segment for item {i} in row {b}")
                exp_pool = int(ipos_cpu[b, i].item())
                if int(pos[-1]) != exp_pool:
                    raise ValueError(
                        f"Packed item {i} in row {b} ends at {pos[-1]}, expected item_positions={exp_pool}"
                    )
                content = pos[:-1]
                row_items.append(content)
                if len(content) > max_l:
                    max_l = len(content)
            item_pos_rows.append(row_items)

        self.max_h = max_h
        self.max_l = max_l

        # Build compact flat gather/scatter index vectors for O(1) vectorized hook copies.
        hdr_src_b: list[int] = []
        hdr_src_t: list[int] = []
        hdr_dst_r: list[int] = []
        hdr_dst_t: list[int] = []
        hdr_mask_cpu = torch.zeros((self.n_elig, max_h), dtype=torch.bool)

        it_src_b: list[int] = []
        it_src_t: list[int] = []
        it_dst_r: list[int] = []
        it_dst_i: list[int] = []
        it_dst_t: list[int] = []
        tok_mask_cpu = torch.zeros((self.n_elig, self.max_items, max_l), dtype=torch.bool)

        for r_idx, b in enumerate(self.eligible_rows):
            hp = hdr_pos_rows[r_idx]
            hl = len(hp)
            hdr_mask_cpu[r_idx, :hl] = True
            hdr_src_b.extend([b] * hl)
            hdr_src_t.extend(hp)
            hdr_dst_r.extend([r_idx] * hl)
            hdr_dst_t.extend(range(hl))

            for i, cpos in enumerate(item_pos_rows[r_idx]):
                cl = len(cpos)
                if cl > 0:
                    tok_mask_cpu[r_idx, i, :cl] = True
                    it_src_b.extend([b] * cl)
                    it_src_t.extend(cpos)
                    it_dst_r.extend([r_idx] * cl)
                    it_dst_i.extend([i] * cl)
                    it_dst_t.extend(range(cl))

        self._hdr_mask: torch.Tensor | None = hdr_mask_cpu.to(device=self.device)
        self._tok_mask: torch.Tensor | None = tok_mask_cpu.to(device=self.device)
        self._item_mask: torch.Tensor | None = item_mask[
            torch.tensor(self.eligible_rows, dtype=torch.long, device=self.device)
        ].clone()

        self._hdr_src_b = torch.tensor(hdr_src_b, dtype=torch.long, device=self.device)
        self._hdr_src_t = torch.tensor(hdr_src_t, dtype=torch.long, device=self.device)
        self._hdr_dst_r = torch.tensor(hdr_dst_r, dtype=torch.long, device=self.device)
        self._hdr_dst_t = torch.tensor(hdr_dst_t, dtype=torch.long, device=self.device)

        self._it_src_b = torch.tensor(it_src_b, dtype=torch.long, device=self.device)
        self._it_src_t = torch.tensor(it_src_t, dtype=torch.long, device=self.device)
        self._it_dst_r = torch.tensor(it_dst_r, dtype=torch.long, device=self.device)
        self._it_dst_i = torch.tensor(it_dst_i, dtype=torch.long, device=self.device)
        self._it_dst_t = torch.tensor(it_dst_t, dtype=torch.long, device=self.device)

        self._captured_slots: set[int] = set()
        self._hdr_layers: torch.Tensor | None = None
        self._item_layers: torch.Tensor | None = None

    def _validate_backbone_layers(self, core_layers: Sequence[nn.Module]) -> None:
        n_total = len(core_layers)
        if any(z < 0 or z >= n_total for z in self.zero_based_indices):
            raise ValueError(
                f"Requested layer_indices {self.layer_indices} out of range for {n_total}-layer backbone"
            )

    def _make_slot_hook(self, slot_i: int):
        def _hook(_mod: nn.Module, _inp: tuple[Any, ...], output: Any) -> None:
            if slot_i in self._captured_slots:
                raise RuntimeError(
                    f"Decoder layer slot {slot_i} (layer {self.layer_indices[slot_i]}) captured more than once"
                )
            h = output[0] if isinstance(output, tuple) else output
            if not isinstance(h, torch.Tensor):
                raise RuntimeError(f"Expected Tensor from decoder layer {self.layer_indices[slot_i]}, got {type(h)}")
            h = h.detach()
            if h.ndim != 3 or h.shape[0] != self.batch_size or h.shape[1] != self.seq_len or h.shape[2] != self.d_model:
                raise RuntimeError(
                    f"Unexpected decoder hidden shape {tuple(h.shape)} at layer {self.layer_indices[slot_i]}; "
                    f"expected ({self.batch_size}, {self.seq_len}, {self.d_model})"
                )
            if h.device != self.device:
                raise RuntimeError(
                    f"Decoder hidden device mismatch at layer {self.layer_indices[slot_i]}: "
                    f"got {h.device}, expected {self.device}"
                )
            eff_dtype = self.capture_dtype if self.capture_dtype is not None else h.dtype
            if self._hdr_layers is None or self._item_layers is None:
                k_l = len(self.zero_based_indices)
                self._hdr_layers = torch.zeros(
                    (self.n_elig, k_l, self.max_h, self.d_model),
                    dtype=eff_dtype,
                    device=self.device,
                )
                self._item_layers = torch.zeros(
                    (self.n_elig, k_l, self.max_items, self.max_l, self.d_model),
                    dtype=eff_dtype,
                    device=self.device,
                )
            h_cast = h if h.dtype == eff_dtype else h.to(dtype=eff_dtype)
            if self._hdr_src_b.numel() > 0:
                self._hdr_layers[self._hdr_dst_r, slot_i, self._hdr_dst_t, :] = h_cast[
                    self._hdr_src_b, self._hdr_src_t, :
                ]
            if self._it_src_b.numel() > 0:
                self._item_layers[self._it_dst_r, slot_i, self._it_dst_i, self._it_dst_t, :] = h_cast[
                    self._it_src_b, self._it_src_t, :
                ]
            self._captured_slots.add(slot_i)

        return _hook

    def install_lower(
        self,
        core_layers: Sequence[nn.Module],
        split_l: int,
        exit_stack: contextlib.ExitStack,
    ) -> int:
        """Install lower-backbone hooks (`zero_idx < split_l`) on `exit_stack`."""
        self._validate_backbone_layers(core_layers)
        count = 0
        for slot_i, z_idx in enumerate(self.zero_based_indices):
            if z_idx < int(split_l):
                handle = core_layers[z_idx].register_forward_hook(self._make_slot_hook(slot_i))
                exit_stack.callback(handle.remove)
                count += 1
        return count

    def install_upper(
        self,
        core_layers: Sequence[nn.Module],
        split_l: int,
        exit_stack: contextlib.ExitStack,
    ) -> int:
        """Install upper-backbone hooks (`zero_idx >= split_l`) on `exit_stack`."""
        self._validate_backbone_layers(core_layers)
        count = 0
        for slot_i, z_idx in enumerate(self.zero_based_indices):
            if z_idx >= int(split_l):
                handle = core_layers[z_idx].register_forward_hook(self._make_slot_hook(slot_i))
                exit_stack.callback(handle.remove)
                count += 1
        return count

    def finalize(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Validate all requested layers were captured once, return gathered tensors, and drop internal buffers."""
        n_expected = len(self.zero_based_indices)
        if len(self._captured_slots) != n_expected or self._hdr_layers is None or self._item_layers is None:
            missing = [self.layer_indices[i] for i in range(n_expected) if i not in self._captured_slots]
            raise RuntimeError(f"Incomplete decoder layer capture; missing layers={missing}")
        assert self._hdr_mask is not None and self._tok_mask is not None and self._item_mask is not None
        out = (
            self._hdr_layers,
            self._hdr_mask,
            self._item_layers,
            self._tok_mask,
            self._item_mask,
        )
        self.clear()
        return out

    def clear(self) -> None:
        self._captured_slots.clear()
        self._hdr_layers = None
        self._item_layers = None
        self._hdr_mask = None
        self._tok_mask = None
        self._item_mask = None


class _RoleBinderHandle:
    """Validated immutable CPU handle for on-demand device borrowing without persistent GPU weights."""

    def __init__(
        self,
        *,
        config: EdgeRoleBinderConfig,
        state_dict_cpu: dict[str, torch.Tensor],
        gate_threshold: float,
    ) -> None:
        config.validate()
        thr = float(gate_threshold)
        if not math.isfinite(thr) or thr < 0.0 or thr > 1.0:
            raise ValueError(f"gate_threshold must be finite and in [0.0, 1.0], got {gate_threshold!r}")
        self.config = config
        self.state_dict_cpu = state_dict_cpu
        self.gate_threshold = thr
        self.scale_is_zero: bool = float(state_dict_cpu["gate_scale"].item()) <= 0.0
        self.num_tensors: int = len(state_dict_cpu)
        self.num_elements: int = sum(int(t.numel()) for t in state_dict_cpu.values())

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, Any],
        config: EdgeRoleBinderConfig | Mapping[str, Any],
        *,
        gate_threshold: float | None = None,
        require_positive_scale: bool = False,
    ) -> _RoleBinderHandle:
        cfg = config if isinstance(config, EdgeRoleBinderConfig) else EdgeRoleBinderConfig.from_dict(config)
        cfg.validate()

        with torch.device("meta"):
            ref = EdgeRoleBinder(cfg)
        expected = {k: tuple(v.shape) for k, v in ref.state_dict().items()}
        del ref

        actual_keys = set(state_dict.keys())
        expected_keys = set(expected.keys())
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        if missing or unexpected:
            raise ValueError(
                f"Role binder state_dict key mismatch (missing={missing[:8]}, unexpected={unexpected[:8]})"
            )

        validated: dict[str, torch.Tensor] = {}
        for k in sorted(expected.keys()):
            val = state_dict[k]
            if not isinstance(val, torch.Tensor):
                raise TypeError(f"Role binder entry {k!r} must be a torch.Tensor, got {type(val)}")
            if val.dtype != torch.float32:
                raise ValueError(f"Role binder tensor {k!r} must be float32, got {val.dtype}")
            if tuple(val.shape) != expected[k]:
                raise ValueError(
                    f"Role binder tensor {k!r} shape mismatch: got {tuple(val.shape)}, expected {expected[k]}"
                )
            t_cpu = val.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
            if not bool(torch.isfinite(t_cpu).all().item()):
                raise ValueError(f"Role binder tensor {k!r} contains non-finite values")
            validated[k] = t_cpu

        gate_scale_val = float(validated["gate_scale"].item())
        if gate_scale_val < 0.0:
            raise ValueError(f"Role binder gate_scale must be non-negative, got {gate_scale_val}")
        if require_positive_scale and gate_scale_val <= 0.0:
            raise ValueError(f"Role binder requires positive gate_scale, got {gate_scale_val}")

        eff_thr = float(cfg.gate_threshold if gate_threshold is None else gate_threshold)
        return cls(config=cfg, state_dict_cpu=validated, gate_threshold=eff_thr)

    @classmethod
    def from_safetensors_bytes(
        cls,
        raw_bytes: bytes,
        config: EdgeRoleBinderConfig | Mapping[str, Any],
        *,
        gate_threshold: float | None = None,
        require_positive_scale: bool = False,
    ) -> _RoleBinderHandle:
        from safetensors.torch import load as safetensors_load_bytes

        sd = safetensors_load_bytes(raw_bytes)
        return cls.from_state_dict(
            sd,
            config,
            gate_threshold=gate_threshold,
            require_positive_scale=require_positive_scale,
        )

    @contextlib.contextmanager
    def borrow_device_module(self, device: torch.device | str) -> Iterator[EdgeRoleBinder]:
        """Instantiate an inference module on `device` from CPU state without RNG use or persistent GPU state."""
        dev = torch.device(device)
        mod: EdgeRoleBinder | None = None
        try:
            with torch.device("meta"):
                mod = EdgeRoleBinder(self.config)
            device_sd = {
                k: v.to(device=dev, dtype=torch.float32, copy=True)
                for k, v in self.state_dict_cpu.items()
            }
            mod.load_state_dict(device_sd, strict=True, assign=True)
            mod.eval()
            yield mod
        finally:
            if mod is not None:
                del mod

    def apply_to_edge_logits(
        self,
        mod: EdgeRoleBinder,
        hdr_layers: torch.Tensor,
        hdr_mask: torch.Tensor,
        item_layers: torch.Tensor,
        tok_mask: torch.Tensor,
        item_mask: torch.Tensor,
        z_base: torch.Tensor,
        *,
        mode: str = "calibrated",
        gate_threshold: float | None = None,
        strict_finite: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Execute role binder on captured layers and apply the requested edge logit blend policy."""
        m_norm = str(mode).strip().lower().replace("-", "_")
        if m_norm not in ("calibrated", "soft", "binder_only"):
            raise ValueError(f"Unsupported role binder inference mode: {mode!r}")

        dev = z_base.device
        use_cuda_bf16 = (
            dev.type == "cuda"
            and hdr_layers.dtype == torch.bfloat16
            and bool(torch.cuda.is_bf16_supported())
        )
        ac_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if use_cuda_bf16
            else contextlib.nullcontext()
        )
        with torch.no_grad():
            with ac_ctx:
                out = mod(
                    hdr_layers,
                    hdr_mask,
                    item_layers,
                    tok_mask,
                    item_mask=item_mask,
                    z_base=None,
                    strict_finite=strict_finite,
                )
            z_bind = out["z_bind"].float()
            gate = out["gate"].float()
            pair_valid = out["pair_valid"]

            if strict_finite and not bool(torch.isfinite(gate).all().item()):
                raise FloatingPointError("Non-finite role binder gate encountered during inference")

            if m_norm == "binder_only":
                zb = z_base.float()
                if strict_finite and not bool(torch.isfinite(z_bind[pair_valid]).all().item()):
                    raise FloatingPointError("Non-finite role binder logits in binder_only mode")
                z_out = torch.where(pair_valid, z_bind, zb)
                gate_eff = torch.ones_like(gate)
                applied = torch.ones_like(gate, dtype=torch.bool)
            elif m_norm == "soft":
                z_out, gate_eff = blend_edge_logits(
                    z_base,
                    z_bind,
                    gate,
                    pair_valid=pair_valid,
                    gate_threshold=0.0,
                    strict_finite=strict_finite,
                )
                applied = gate_eff > 0.0
            else:
                eff_thr = float(self.gate_threshold if gate_threshold is None else gate_threshold)
                z_out, gate_eff = blend_edge_logits(
                    z_base,
                    z_bind,
                    gate,
                    pair_valid=pair_valid,
                    gate_threshold=eff_thr,
                    strict_finite=strict_finite,
                )
                applied = gate_eff > 0.0

        return {
            "z_out": z_out,
            "z_bind": z_bind,
            "gate": gate,
            "gate_eff": gate_eff,
            "applied": applied,
            "pair_valid": pair_valid,
        }


def loads_json_strict_no_dupes(raw: bytes | str, *, label: str) -> Any:
    """Parse JSON while strictly rejecting duplicate object keys."""

    def _reject_dupes(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} in {label}")
            out[k] = v
        return out

    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
    return json.loads(text, object_pairs_hook=_reject_dupes)


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize `obj` to canonical UTF-8 JSON (sorted keys, compact separators, no NaN/Inf, no trailing newline)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def compute_export_parent_sha256(manifest: Mapping[str, Any]) -> str:
    """Compute canonical `parent_sha256` over the base export manifest subset (excluding role binder sidecar)."""
    raw_sha = manifest.get("sha256")
    if not isinstance(raw_sha, Mapping) or not raw_sha:
        raise ValueError("Manifest missing non-empty 'sha256' table for parent_sha256 computation")
    artifacts = manifest.get("artifacts") if isinstance(manifest.get("artifacts"), Mapping) else {}
    sidecar_rel = artifacts.get("role_binder_safetensors")
    base_sha = {
        str(k): str(v)
        for k, v in raw_sha.items()
        if str(k) != ROLE_BINDER_FILENAME and (sidecar_rel is None or str(k) != str(sidecar_rel))
    }
    base_artifacts = {
        str(k): v
        for k, v in artifacts.items()
        if str(k) != "role_binder_safetensors"
    }
    backbone_merged = bool(manifest.get("backbone_merged", False))
    payload = {
        "format_version": manifest.get("format_version"),
        "weave_version": manifest.get("weave_version"),
        "backbone_merged": backbone_merged,
        "backbone_dtype": manifest.get("backbone_dtype"),
        "head_dtype": manifest.get("head_dtype"),
        "architecture_flags": manifest.get("architecture_flags"),
        "weave_config": manifest.get("weave_config"),
        "backbone_config": manifest.get("backbone_config"),
        "artifacts": base_artifacts,
        "sha256": base_sha,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def compute_role_binder_spec_sha256(role_binder_desc: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a manifest `role_binder` descriptor."""
    return hashlib.sha256(canonical_json_bytes(role_binder_desc)).hexdigest()


def extract_safetensors_metadata_from_bytes(raw: bytes) -> dict[str, str]:
    """Parse `__metadata__` directly from in-memory safetensors bytes without re-opening any file."""
    if len(raw) < 8:
        raise ValueError("Truncated safetensors payload (< 8 bytes)")
    hdr_len = int.from_bytes(raw[:8], "little")
    if hdr_len <= 0 or (8 + hdr_len) > len(raw):
        raise ValueError(f"Invalid safetensors header length {hdr_len} for {len(raw)}-byte payload")
    hdr = loads_json_strict_no_dupes(raw[8 : 8 + hdr_len], label="safetensors header")
    if not isinstance(hdr, dict):
        return {}
    meta_raw = hdr.get("__metadata__")
    if not isinstance(meta_raw, dict):
        return {}
    return {str(k): str(v) for k, v in meta_raw.items()}


PRODUCTION_NUM_TENSORS: int = 95
PRODUCTION_NUM_ELEMENTS: int = 16_509_144


def _is_production_role_binder_target(
    cfg: EdgeRoleBinderConfig,
    *,
    backbone_config: Mapping[str, Any] | None = None,
) -> bool:
    bb_layers = None
    bb_hidden = None
    if isinstance(backbone_config, Mapping):
        if backbone_config.get("num_hidden_layers") is not None:
            bb_layers = int(backbone_config["num_hidden_layers"])
        if backbone_config.get("hidden_size") is not None:
            bb_hidden = int(backbone_config["hidden_size"])
    return bool(
        int(cfg.d_model) == PRODUCTION_D_MODEL
        or bb_hidden == PRODUCTION_D_MODEL
        or bb_layers == PRODUCTION_NUM_HIDDEN_LAYERS
    )


def validate_production_role_binder_config(
    cfg: EdgeRoleBinderConfig,
    *,
    backbone_config: Mapping[str, Any] | None = None,
) -> None:
    """Enforce exact certified production role binder architecture on 36-layer / 4096-dim models."""
    if not _is_production_role_binder_target(cfg, backbone_config=backbone_config):
        return
    ref = EdgeRoleBinderConfig()
    if int(cfg.d_model) != PRODUCTION_D_MODEL:
        raise ValueError(
            f"Production role binder must use d_model={PRODUCTION_D_MODEL}, got {cfg.d_model}"
        )
    if tuple(cfg.layer_indices) != DEFAULT_LAYER_INDICES:
        raise ValueError(
            f"Production role binder must use certified 1-based layer_indices {DEFAULT_LAYER_INDICES}, "
            f"got {tuple(cfg.layer_indices)}"
        )
    if int(cfg.low_layer_count) != PRODUCTION_LOW_LAYER_COUNT:
        raise ValueError(
            f"Production role binder must use low_layer_count={PRODUCTION_LOW_LAYER_COUNT}, "
            f"got {cfg.low_layer_count}"
        )
    certified_arch = (
        ("d_bind", ref.d_bind),
        ("d_id", ref.d_id),
        ("n_binder_layers", ref.n_binder_layers),
        ("n_heads", ref.n_heads),
        ("d_ff", ref.d_ff),
        ("top_k_span", ref.top_k_span),
        ("combiner_hidden", ref.combiner_hidden),
        ("gate_hidden", ref.gate_hidden),
    )
    for field_name, expected_val in certified_arch:
        actual_val = int(getattr(cfg, field_name))
        if actual_val != int(expected_val):
            raise ValueError(
                f"Production role binder must use certified {field_name}={expected_val}, got {actual_val}"
            )


def validate_role_binder_descriptor(
    desc: Any,
    *,
    expected_parent_sha256: str,
    backbone_config: Mapping[str, Any] | None = None,
) -> tuple[EdgeRoleBinderConfig, dict[str, Any]]:
    """Strictly validate a manifest `role_binder` descriptor and return `(config, policy)`."""
    if not isinstance(desc, Mapping):
        raise ValueError("Manifest 'role_binder' descriptor must be a JSON object")

    allowed_top = {"schema", "dtype", "num_tensors", "num_elements", "config", "policy", "parent_sha256"}
    actual_top = set(desc.keys())
    missing_top = sorted(allowed_top - actual_top)
    extra_top = sorted(actual_top - allowed_top)
    if missing_top or extra_top:
        raise ValueError(
            f"Invalid 'role_binder' descriptor keys (missing={missing_top}, unexpected={extra_top})"
        )

    schema_v = desc["schema"]
    if type(schema_v) is not int or schema_v != ROLE_BINDER_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported role_binder schema {schema_v!r} (expected {ROLE_BINDER_SCHEMA_VERSION})"
        )
    if desc["dtype"] != "float32":
        raise ValueError(f"Unsupported role_binder dtype {desc['dtype']!r} (expected 'float32')")

    num_tensors = desc["num_tensors"]
    num_elements = desc["num_elements"]
    if type(num_tensors) is not int or num_tensors <= 0:
        raise ValueError(f"Invalid role_binder num_tensors: {num_tensors!r}")
    if type(num_elements) is not int or num_elements <= 0:
        raise ValueError(f"Invalid role_binder num_elements: {num_elements!r}")

    parent_sha = desc["parent_sha256"]
    if not isinstance(parent_sha, str) or not _HEX64_RE.match(parent_sha):
        raise ValueError(f"Malformed role_binder.parent_sha256: {parent_sha!r}")
    if parent_sha != expected_parent_sha256:
        raise ValueError(
            f"role_binder.parent_sha256 mismatch: manifest declares {parent_sha}, "
            f"computed base export digest is {expected_parent_sha256}"
        )

    raw_cfg = desc["config"]
    if not isinstance(raw_cfg, Mapping):
        raise ValueError("role_binder.config must be a JSON object")
    expected_cfg_keys = set(ROLE_BINDER_WIRE_CONFIG_KEYS)
    actual_cfg_keys = set(raw_cfg.keys())
    if actual_cfg_keys != expected_cfg_keys:
        raise ValueError(
            f"Invalid role_binder.config keys "
            f"(missing={sorted(expected_cfg_keys - actual_cfg_keys)}, "
            f"unexpected={sorted(actual_cfg_keys - expected_cfg_keys)})"
        )
    cfg = EdgeRoleBinderConfig.from_dict(raw_cfg, strict_required=True, strict_types=True)

    if isinstance(backbone_config, Mapping):
        bb_hidden = backbone_config.get("hidden_size")
        if bb_hidden is not None and int(bb_hidden) != int(cfg.d_model):
            raise ValueError(
                f"role_binder.config.d_model ({cfg.d_model}) != backbone hidden_size ({bb_hidden})"
            )
        bb_layers = backbone_config.get("num_hidden_layers")
        if bb_layers is not None and max(cfg.layer_indices) > int(bb_layers):
            raise ValueError(
                f"role_binder.config.layer_indices {cfg.layer_indices} exceeds "
                f"backbone num_hidden_layers ({bb_layers})"
            )
    validate_production_role_binder_config(cfg, backbone_config=backbone_config)
    if _is_production_role_binder_target(cfg, backbone_config=backbone_config):
        if int(num_tensors) != PRODUCTION_NUM_TENSORS or int(num_elements) != PRODUCTION_NUM_ELEMENTS:
            raise ValueError(
                f"Production role binder descriptor tensor inventory mismatch: got "
                f"({num_tensors}, {num_elements}), expected ({PRODUCTION_NUM_TENSORS}, {PRODUCTION_NUM_ELEMENTS})"
            )

    raw_pol = desc["policy"]
    if not isinstance(raw_pol, Mapping):
        raise ValueError("role_binder.policy must be a JSON object")
    allowed_pol = {"activation", "profile", "max_item_tokens", "gate_threshold"}
    actual_pol = set(raw_pol.keys())
    if actual_pol != allowed_pol:
        raise ValueError(
            f"Invalid role_binder.policy keys "
            f"(missing={sorted(allowed_pol - actual_pol)}, "
            f"unexpected={sorted(actual_pol - allowed_pol)})"
        )
    activation = raw_pol["activation"]
    if activation not in ("explicit", "automatic"):
        raise ValueError(f"Unsupported role_binder.policy.activation: {activation!r}")
    profile = raw_pol["profile"]
    if not isinstance(profile, str) or profile not in CERTIFIED_EXECUTION_PROFILES:
        raise ValueError(
            f"Unsupported role_binder.policy.profile: {profile!r} "
            f"(certified: {sorted(CERTIFIED_EXECUTION_PROFILES)})"
        )
    max_item_tokens = raw_pol["max_item_tokens"]
    if type(max_item_tokens) is not int or max_item_tokens <= 0:
        raise ValueError(f"Invalid role_binder.policy.max_item_tokens: {max_item_tokens!r}")
    raw_thr = raw_pol["gate_threshold"]
    if isinstance(raw_thr, bool) or not isinstance(raw_thr, (int, float)):
        raise ValueError(f"Invalid role_binder.policy.gate_threshold: {raw_thr!r}")
    gate_thr = float(raw_thr)
    if not math.isfinite(gate_thr) or gate_thr < 0.0 or gate_thr > 1.0:
        raise ValueError(f"role_binder.policy.gate_threshold must be finite and in [0, 1], got {raw_thr!r}")

    cfg = EdgeRoleBinderConfig.from_dict(
        {**cfg.to_wire_config(), "gate_threshold": gate_thr}, strict_required=True, strict_types=True
    )
    policy_clean = {
        "activation": str(activation),
        "profile": str(profile),
        "max_item_tokens": int(max_item_tokens),
        "gate_threshold": gate_thr,
    }
    return cfg, policy_clean


__all__ = [
    "CERTIFIED_EXECUTION_PROFILES",
    "DEFAULT_LAYER_INDICES",
    "NUM_ROLES",
    "PRODUCTION_D_MODEL",
    "PRODUCTION_LOW_LAYER_COUNT",
    "PRODUCTION_NUM_HIDDEN_LAYERS",
    "ROLE_BINDER_FILENAME",
    "ROLE_BINDER_SCHEMA_VERSION",
    "ROLE_BINDER_WIRE_CONFIG_KEYS",
    "ROLE_ENT_DST",
    "ROLE_ENT_SRC",
    "ROLE_OTHER",
    "ROLE_REF_DST",
    "ROLE_REF_SRC",
    "EdgeRoleBinder",
    "EdgeRoleBinderConfig",
    "_PackedRoleCapture",
    "_RoleAttentionLayer",
    "_RoleBinderHandle",
    "blend_edge_logits",
    "canonical_json_bytes",
    "compute_export_parent_sha256",
    "compute_role_binder_spec_sha256",
    "extract_safetensors_metadata_from_bytes",
    "loads_json_strict_no_dupes",
    "validate_production_role_binder_config",
    "validate_role_binder_descriptor",
]

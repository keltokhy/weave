from __future__ import annotations

import contextlib
import math
import types
import warnings
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    apply_rotary_pos_emb,
    repeat_kv,
)

from .packing import (
    HINT_NO,
    HINT_OPPOSE,
    HINT_UNKNOWN,
    HINT_YES,
    MODE_TO_ID,
    PackedRelationalBatch,
    _warn_header_truncation,
    detect_pool_token_id,
    format_shared_prefix,
    sanitize_item_delimiters,
)

try:
    from torch.nn.attention.flex_attention import (
        create_block_mask as _flex_create_block_mask,
        flex_attention as _flex_attention_eager,
    )
    try:
        from torch.nn.attention.flex_attention import (
            _DEFAULT_SPARSE_BLOCK_SIZE as _FLEX_DEFAULT_SPARSE_BLOCK_SIZE,
            _create_sparse_block_from_block_mask as _flex_sparse_from_dense_blocks,
        )
    except Exception:
        _FLEX_DEFAULT_SPARSE_BLOCK_SIZE = 128
        _flex_sparse_from_dense_blocks = None
    _HAS_FLEX_ATTN = True
except Exception:
    _flex_create_block_mask = None
    _flex_attention_eager = None
    _FLEX_DEFAULT_SPARSE_BLOCK_SIZE = 128
    _flex_sparse_from_dense_blocks = None
    _HAS_FLEX_ATTN = False

_COMPILED_FLEX_OWN = None
_COMPILED_FLEX_CTX_GQA_LSE = None
_COMPILED_FLEX_CTX_GQA_LSE_SSMAX = None
_COMPILED_FLEX_CTX_GQA_LSE_BIAS = None

_PAIR_GRID_N_BUCKETS: tuple[int, ...] = (32, 64, 128, 208, 264, 384, 512)


def _pad_pair_grid_bucket(pair_grid: torch.Tensor) -> torch.Tensor:
    bsz, n1, _ = pair_grid.shape
    target = n1
    for bkt in _PAIR_GRID_N_BUCKETS:
        if n1 <= bkt:
            target = bkt
            break
    if target == n1:
        return pair_grid.contiguous()
    out = torch.zeros((bsz, target, target), dtype=pair_grid.dtype, device=pair_grid.device)
    out[:, :n1, :n1] = pair_grid
    return out


def _get_flex_attn(kind: str = "own"):
    global _COMPILED_FLEX_OWN, _COMPILED_FLEX_CTX_GQA_LSE, _COMPILED_FLEX_CTX_GQA_LSE_SSMAX, _COMPILED_FLEX_CTX_GQA_LSE_BIAS
    if not _HAS_FLEX_ATTN:
        return None
    if _COMPILED_FLEX_OWN is None:
        try:
            import torch._dynamo as _dyn
            _dyn.config.cache_size_limit = max(int(getattr(_dyn.config, "cache_size_limit", 8)), 64)
            if hasattr(_dyn.config, "accumulated_cache_size_limit"):
                _dyn.config.accumulated_cache_size_limit = max(
                    int(getattr(_dyn.config, "accumulated_cache_size_limit", 256)), 512
                )
        except Exception:
            pass
        _COMPILED_FLEX_OWN = torch.compile(_flex_attention_eager, dynamic=True)
        _COMPILED_FLEX_CTX_GQA_LSE = torch.compile(_flex_attention_eager, dynamic=True)
        _COMPILED_FLEX_CTX_GQA_LSE_SSMAX = torch.compile(_flex_attention_eager, dynamic=True)
        _COMPILED_FLEX_CTX_GQA_LSE_BIAS = torch.compile(_flex_attention_eager, dynamic=True)
    return {
        "own": _COMPILED_FLEX_OWN,
        "ctx_gqa_lse": _COMPILED_FLEX_CTX_GQA_LSE,
        "ctx_gqa_lse_ssmax": _COMPILED_FLEX_CTX_GQA_LSE_SSMAX,
        "ctx_gqa_lse_bias": _COMPILED_FLEX_CTX_GQA_LSE_BIAS,
    }[kind]


def _compute_token_scale_stats(
    segment_ids: torch.LongTensor,
    cross_key_valid: torch.BoolTensor,
    immutable_header: bool = False,
    max_seg: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.BoolTensor]:
    bsz, seq_len = segment_ids.shape
    device = segment_ids.device
    seg_safe = segment_ids.clamp(min=0)
    n_segs = int(max_seg) if max_seg is not None else (int(seg_safe.max().item()) + 1 if seq_len > 0 else 1)

    seg_counts = torch.zeros((bsz, max(1, n_segs)), dtype=torch.float32, device=device)
    seg_counts.scatter_add_(1, seg_safe, cross_key_valid.float())
    total_valid = seg_counts.sum(dim=1, keepdim=True)

    own_seg_count = seg_counts.gather(1, seg_safe)
    valid_q = (segment_ids > 0) if immutable_header else (segment_ids >= 0)
    foreign_cnt = torch.where(valid_q, (total_valid - own_seg_count).clamp(min=0.0), torch.zeros_like(own_seg_count))
    has_foreign = foreign_cnt > 0.5
    log_t_foreign = torch.log(foreign_cnt.clamp(min=1.0))

    log_key_len = torch.where(
        cross_key_valid,
        torch.log(own_seg_count.clamp(min=1.0) / 64.0),
        torch.zeros_like(own_seg_count),
    )
    return log_t_foreign, log_key_len, has_foreign


def _build_chunked_flex_block_mask(
    row_mask_fn,
    mask_mod,
    bsz: int,
    q_len: int,
    kv_len: int,
    device: torch.device,
):
    blk_sz = int(_FLEX_DEFAULT_SPARSE_BLOCK_SIZE)
    if _flex_sparse_from_dense_blocks is None or max(q_len, kv_len) <= 2048:
        return _flex_create_block_mask(mask_mod, B=bsz, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=device)

    n_qb = (q_len + blk_sz - 1) // blk_sz
    n_kvb = (kv_len + blk_sz - 1) // blk_sz
    q_pad = n_qb * blk_sz
    kv_pad = n_kvb * blk_sz
    full_sum = blk_sz * blk_sz
    q_blocks_per_step = 8

    partial_chunks: list[torch.Tensor] = []
    full_chunks: list[torch.Tensor] = []
    for qb0 in range(0, n_qb, q_blocks_per_step):
        qb1 = min(n_qb, qb0 + q_blocks_per_step)
        q0 = qb0 * blk_sz
        q1_valid = min(q_len, qb1 * blk_sz)
        q1_padded = min(q_pad, qb1 * blk_sz)
        m_c = row_mask_fn(q0, q1_valid)
        if q1_padded > q1_valid or kv_pad > kv_len:
            m_c = F.pad(m_c, (0, kv_pad - kv_len, 0, q1_padded - q1_valid), value=False)
        m_view = m_c.view(bsz, 1, qb1 - qb0, blk_sz, n_kvb, blk_sz)
        blk_sum = m_view.sum(dim=(3, 5))
        full_chunks.append((blk_sum == full_sum).to(torch.int8))
        partial_chunks.append(((blk_sum > 0) & (blk_sum < full_sum)).to(torch.int8))

    partial_blocks = torch.cat(partial_chunks, dim=2)
    full_blocks = torch.cat(full_chunks, dim=2)
    return _flex_sparse_from_dense_blocks(
        (partial_blocks, full_blocks),
        mask_mod,
        (q_len, kv_len),
        blk_sz,
        blk_sz,
    )


def _build_fast_block_masks_dense_flags(
    segment_ids: torch.LongTensor,
    cross_key_valid: torch.BoolTensor,
    has_foreign: torch.BoolTensor,
    *,
    immutable_header: bool = False,
    blk_sz: int = 128,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    bsz, seq_len = segment_ids.shape
    device = segment_ids.device
    n_blks = (seq_len + blk_sz - 1) // blk_sz
    t_pad = n_blks * blk_sz
    pad_len = t_pad - seq_len
    full_sum = blk_sz * blk_sz
    min_q_seg = 1 if immutable_header else 0

    if pad_len > 0:
        seg_p = F.pad(segment_ids, (0, pad_len), value=-2)
        ckv_p = F.pad(cross_key_valid, (0, pad_len), value=False)
        hf_p = F.pad(has_foreign, (0, pad_len), value=True)
        inb_p = F.pad(torch.ones((bsz, seq_len), dtype=torch.bool, device=device), (0, pad_len), value=False)
    else:
        seg_p = segment_ids
        ckv_p = cross_key_valid
        hf_p = has_foreign
        inb_p = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)

    seg_b = seg_p.view(bsz, n_blks, blk_sz)
    ckv_b = ckv_p.view(bsz, n_blks, blk_sz)
    hf_b = hf_p.view(bsz, n_blks, blk_sz)
    inb_b = inb_p.view(bsz, n_blks, blk_sz)

    q_ctx_ok = inb_b & (seg_b >= min_q_seg)
    k_ctx_ok = inb_b & ckv_b
    q_ctx_all = q_ctx_ok.all(dim=-1)
    q_ctx_any = q_ctx_ok.any(dim=-1)
    k_ctx_all = k_ctx_ok.all(dim=-1)
    k_ctx_any = k_ctx_ok.any(dim=-1)

    big = 1 << 29
    q_c_min = torch.where(q_ctx_ok, seg_b, big).amin(dim=-1)
    q_c_max = torch.where(q_ctx_ok, seg_b, -big).amax(dim=-1)
    k_c_min = torch.where(k_ctx_ok, seg_b, big).amin(dim=-1)
    k_c_max = torch.where(k_ctx_ok, seg_b, -big).amax(dim=-1)

    disjoint_ctx = (q_c_max[:, :, None] < k_c_min[:, None, :]) | (q_c_min[:, :, None] > k_c_max[:, None, :])
    diag_blk = torch.eye(n_blks, dtype=torch.bool, device=device).unsqueeze(0)

    ctx_known_full = (~diag_blk) & q_ctx_all[:, :, None] & k_ctx_all[:, None, :] & disjoint_ctx
    same_single_ctx = (
        q_ctx_any[:, :, None]
        & k_ctx_any[:, None, :]
        & (q_c_min[:, :, None] == q_c_max[:, :, None])
        & (k_c_min[:, None, :] == k_c_max[:, None, :])
        & (q_c_min[:, :, None] == k_c_min[:, None, :])
    )
    ctx_known_empty = (~diag_blk) & ((~q_ctx_any[:, :, None]) | (~k_ctx_any[:, None, :]) | same_single_ctx)
    ctx_ambig = ~(ctx_known_full | ctx_known_empty)

    ctx_full = ctx_known_full.to(torch.int8)
    ctx_part = torch.zeros_like(ctx_full)
    ab, aqb, akb = torch.nonzero(ctx_ambig, as_tuple=True)
    if ab.numel() > 0:
        sq_a = seg_b[ab, aqb]
        sk_a = seg_b[ab, akb]
        inb_q = inb_b[ab, aqb]
        inb_k = inb_b[ab, akb]
        ckv_a = k_ctx_ok[ab, akb]
        hf_a = hf_b[ab, aqb]
        is_for_a = (
            (inb_q & (sq_a >= min_q_seg))[:, :, None]
            & (sq_a[:, :, None] != sk_a[:, None, :])
            & ckv_a[:, None, :]
        )
        same_pos = (aqb == akb)[:, None, None] & torch.eye(blk_sz, dtype=torch.bool, device=device).unsqueeze(0)
        diag_fb = (inb_q[:, :, None] & inb_k[:, None, :]) & (~hf_a[:, :, None]) & same_pos
        m_a = is_for_a | diag_fb
        s_a = m_a.sum(dim=(1, 2))
        ctx_full[ab, aqb, akb] = (s_a == full_sum).to(torch.int8)
        ctx_part[ab, aqb, akb] = ((s_a > 0) & (s_a < full_sum)).to(torch.int8)

    qb_ix = torch.arange(n_blks, device=device)[:, None]
    kb_ix = torch.arange(n_blks, device=device)[None, :]
    upper_blk = (kb_ix > qb_ix).unsqueeze(0).expand(bsz, -1, -1)
    lower_blk = (kb_ix < qb_ix).unsqueeze(0).expand(bsz, -1, -1)

    k_own_ok = inb_b & (seg_b >= 0)
    k_own_any = k_own_ok.any(dim=-1)
    k_own_all = k_own_ok.all(dim=-1)
    k_all_hdr = (inb_b & (seg_b == 0)).all(dim=-1)
    k_any_hdr = (inb_b & (seg_b == 0)).any(dim=-1)
    q_all_inb = inb_b.all(dim=-1)
    q_any_inb = inb_b.any(dim=-1)

    k_pos_ok = inb_b & (seg_b > 0)
    k_pos_any = k_pos_ok.any(dim=-1)
    q_pos_ok = inb_b & (seg_b >= 0)
    q_pos_any = q_pos_ok.any(dim=-1)

    q_o_min = torch.where(q_pos_ok, seg_b, big).amin(dim=-1)
    q_o_max = torch.where(q_pos_ok, seg_b, -big).amax(dim=-1)
    k_o_min = torch.where(k_pos_ok, seg_b, big).amin(dim=-1)
    k_o_max = torch.where(k_pos_ok, seg_b, -big).amax(dim=-1)

    disjoint_pos = (~q_pos_any[:, :, None]) | (~k_pos_any[:, None, :]) | (
        (q_o_max[:, :, None] < k_o_min[:, None, :]) | (q_o_min[:, :, None] > k_o_max[:, None, :])
    )
    own_known_empty = upper_blk | (
        lower_blk & ((~q_any_inb[:, :, None]) | (~k_own_any[:, None, :]) | ((~k_any_hdr[:, None, :]) & disjoint_pos))
    )
    same_single_own = (
        q_all_inb[:, :, None]
        & k_own_all[:, None, :]
        & (seg_b.amin(dim=-1)[:, :, None] >= 0)
        & (q_o_min[:, :, None] == q_o_max[:, :, None])
        & (~k_any_hdr[:, None, :])
        & (k_o_min[:, None, :] == k_o_max[:, None, :])
        & (q_o_min[:, :, None] == k_o_min[:, None, :])
    )
    own_known_full = lower_blk & q_all_inb[:, :, None] & (k_all_hdr[:, None, :] | same_single_own)
    own_ambig = ~(own_known_empty | own_known_full)

    own_full = own_known_full.to(torch.int8)
    own_part = torch.zeros_like(own_full)
    ab_o, aqb_o, akb_o = torch.nonzero(own_ambig, as_tuple=True)
    if ab_o.numel() > 0:
        sq_a = seg_b[ab_o, aqb_o]
        sk_a = seg_b[ab_o, akb_o]
        inb_q = inb_b[ab_o, aqb_o]
        inb_k = inb_b[ab_o, akb_o]
        blk_off = torch.arange(blk_sz, device=device)[None, :]
        q_abs = aqb_o[:, None] * blk_sz + blk_off
        k_abs = akb_o[:, None] * blk_sz + blk_off
        valid_cell = inb_q[:, :, None] & inb_k[:, None, :]
        m_a = valid_cell & (
            (
                ((sk_a[:, None, :] >= 0) & ((sq_a[:, :, None] == sk_a[:, None, :]) | (sk_a[:, None, :] == 0)))
                & (k_abs[:, None, :] <= q_abs[:, :, None])
            )
            | (k_abs[:, None, :] == q_abs[:, :, None])
        )
        s_a = m_a.sum(dim=(1, 2))
        own_full[ab_o, aqb_o, akb_o] = (s_a == full_sum).to(torch.int8)
        own_part[ab_o, aqb_o, akb_o] = ((s_a > 0) & (s_a < full_sum)).to(torch.int8)

    return (own_part.unsqueeze(1), own_full.unsqueeze(1)), (ctx_part.unsqueeze(1), ctx_full.unsqueeze(1))


def _build_weave_flex_ctx(
    segment_ids: torch.LongTensor,
    cross_key_valid: torch.BoolTensor,
    immutable_header: bool = False,
    analytic_gqa_sink: bool = False,
    max_seg: int | None = None,
) -> dict[str, Any]:
    bsz, seq_len = segment_ids.shape
    device = segment_ids.device
    seg_ids = segment_ids.contiguous()
    cross_valid = cross_key_valid.contiguous()
    log_t_foreign, log_key_len, has_foreign = _compute_token_scale_stats(
        seg_ids, cross_valid, immutable_header=immutable_header, max_seg=max_seg
    )
    has_foreign_c = has_foreign.contiguous()
    min_q_seg = 1 if immutable_header else 0

    def own_mask_mod(b, h, q_idx, kv_idx):
        sq = seg_ids[b, q_idx]
        sk = seg_ids[b, kv_idx]
        return ((sk >= 0) & ((sq == sk) | (sk == 0)) & (kv_idx <= q_idx)) | (q_idx == kv_idx)

    def ctx_gqa_mask_mod(b, h, q_idx, kv_idx):
        sq = seg_ids[b, q_idx]
        sk = seg_ids[b, kv_idx]
        is_for = (sq >= min_q_seg) & (sk != sq) & cross_valid[b, kv_idx]
        return is_for | ((~has_foreign_c[b, q_idx]) & (q_idx == kv_idx))

    blk_sz = int(_FLEX_DEFAULT_SPARSE_BLOCK_SIZE)
    if _flex_sparse_from_dense_blocks is not None and seq_len > 0:
        own_flags, ctx_flags = _build_fast_block_masks_dense_flags(
            seg_ids,
            cross_valid,
            has_foreign_c,
            immutable_header=immutable_header,
            blk_sz=blk_sz,
        )
        own_bm = _flex_sparse_from_dense_blocks(
            own_flags, own_mask_mod, (seq_len, seq_len), blk_sz, blk_sz
        )
        ctx_bm = _flex_sparse_from_dense_blocks(
            ctx_flags, ctx_gqa_mask_mod, (seq_len, seq_len), blk_sz, blk_sz
        )
    else:
        own_bm = _flex_create_block_mask(own_mask_mod, B=bsz, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)
        ctx_bm = _flex_create_block_mask(ctx_gqa_mask_mod, B=bsz, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)

    return {
        "own_block_mask": own_bm,
        "ctx_block_mask": ctx_bm,
        "seg_safe": seg_ids.clamp(min=0),
        "seq_len": seq_len,
        "immutable_header": bool(immutable_header),
        "log_t_foreign": log_t_foreign,
        "log_key_len": log_key_len,
        "has_foreign": has_foreign_c,
        "flex_calls": [0],
    }


def _make_fast_flex_score_mod(
    seg_safe: torch.LongTensor,
    pair_grid: torch.Tensor | None,
    lb_kv: torch.Tensor | None,
):
    if pair_grid is None and lb_kv is None:
        return None
    pgrid = _pad_pair_grid_bucket(pair_grid).contiguous() if pair_grid is not None else None
    seg_idx = seg_safe.clamp(max=pgrid.shape[1] - 1) if pgrid is not None else seg_safe

    def score_mod_gqa(score, b, h, q_idx, kv_idx):
        out = score
        if lb_kv is not None:
            out = out - lb_kv[b, h, kv_idx].to(out.dtype)
        if pgrid is not None:
            sq = seg_idx[b, q_idx]
            sk = seg_idx[b, kv_idx]
            out = out + pgrid[b, sq, sk].to(out.dtype)
        return out

    return score_mod_gqa


def _make_pair_bias_score_mod(
    seg_safe: torch.LongTensor,
    pair_grid: torch.Tensor | None,
    ssmax_scale: torch.Tensor | None = None,
    len_bias: torch.Tensor | None = None,
    log_t_foreign: torch.Tensor | None = None,
    log_key_len: torch.Tensor | None = None,
):
    pgrid = _pad_pair_grid_bucket(pair_grid) if pair_grid is not None else None
    seg_idx = seg_safe.clamp(max=pgrid.shape[1] - 1) if pgrid is not None else seg_safe
    use_ssmax = ssmax_scale is not None and len_bias is not None and log_t_foreign is not None and log_key_len is not None

    def score_mod_gqa(score, b, h, q_idx, kv_idx):
        out = score
        if use_ssmax:
            mult = torch.exp(1.5 * torch.tanh(ssmax_scale[h] * log_t_foreign[b, q_idx] / 1.5)).to(out.dtype)
            lb = (len_bias[h] * log_key_len[b, kv_idx]).to(out.dtype)
            out = out * mult - lb
        if pgrid is not None:
            sq = seg_idx[b, q_idx]
            sk = seg_idx[b, kv_idx]
            out = out + pgrid[b, sq, sk].to(out.dtype)
        return out
    return score_mod_gqa


@dataclass
class _AttnDispatch:
    backend: str = "fast_dense"
    forward_calls: int = 0
    fp32_cross: bool = False

    @property
    def is_fast_dense(self) -> bool:
        return self.backend == "fast_dense"


@dataclass
class WeaveConfig:
    hidden_size: int
    pair_dim: int = 64
    num_pairformer_layers: int = 2
    pairformer_heads: int = 4
    dropout: float = 0.1
    choo_siow_iters: int = 30
    cross_start_layer: int | None = None
    init_cosine_scale: float = 10.0
    stance_block_center: bool = True
    exclude_diag_in_triangles: bool = False
    use_phrase_cross_scorer: bool = False
    phrase_max_bins: int = 24
    phrase_dim: int = 128
    phrase_heads: int = 4
    use_evoformer_feedback: bool = False
    evoformer_layer: int = 20
    evoformer_dim: int = 64
    use_recurrent_loops: bool = False
    loop_start_layer: int = 16
    loop_latent_dim: int = 512
    use_analytic_gqa_sink: bool = False
    immutable_header: bool = False
    use_scalable_softmax: bool = False
    dialable_cross_start: bool = False
    lower_cache_layer: int | None = None
    use_selective_witness: bool = False
    use_intrinsic_pair_residual: bool = False
    vectorized_phrase_pooling: bool = True
    order_block_center: bool = True


def _build_weave_masks(
    segment_ids: torch.LongTensor,
    cross_key_valid: torch.BoolTensor,
    immutable_header: bool = False,
    *,
    need_cross_mask: bool = True,
) -> tuple[torch.BoolTensor, torch.BoolTensor | None]:
    bsz, seq_len = segment_ids.shape
    device = segment_ids.device

    tril = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    seg_q = segment_ids[:, :, None]
    seg_k = segment_ids[:, None, :]

    valid_k = seg_k >= 0
    is_hdr_k = seg_k == 0
    same_seg = (seg_q == seg_k) & valid_k

    own = ((same_seg | is_hdr_k) & tril.unsqueeze(0)) & valid_k

    eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    own = own | eye

    if not need_cross_mask:
        return own.unsqueeze(1), None

    valid_q = (seg_q > 0) if immutable_header else (seg_q >= 0)
    foreign = valid_q & (seg_k != seg_q) & cross_key_valid[:, None, :]
    null_col = torch.ones((bsz, seq_len, 1), dtype=torch.bool, device=device)
    ctx = torch.cat([foreign, null_col], dim=-1)

    return own.unsqueeze(1), ctx.unsqueeze(1)


def _run_own_sdpa_chunked(
    q_rot: torch.Tensor,
    k_rot_exp: torch.Tensor,
    v_exp: torch.Tensor,
    segment_ids: torch.LongTensor,
    scale: float,
    drop_p: float = 0.0,
    q_chunk: int = 1024,
) -> torch.Tensor:
    bsz, n_heads, seq_len, d_h = q_rot.shape
    device = q_rot.device
    chunks_out: list[torch.Tensor] = []

    for q0 in range(0, seq_len, q_chunk):
        q1 = min(seq_len, q0 + q_chunk)
        k1_pad = ((q1 + 15) // 16) * 16
        if k1_pad <= seq_len:
            k_c = k_rot_exp[:, :, :k1_pad, :]
            v_c = v_exp[:, :, :k1_pad, :]
            sk_c = segment_ids[:, :k1_pad]
        else:
            pad_tail = k1_pad - seq_len
            z_tail = q_rot.new_zeros((bsz, n_heads, pad_tail, d_h))
            k_c = torch.cat([k_rot_exp, z_tail], dim=2)
            v_c = torch.cat([v_exp, z_tail], dim=2)
            sk_c = F.pad(segment_ids, (0, pad_tail), value=-1)

        sq_c = segment_ids[:, q0:q1]
        q_idx = torch.arange(q0, q1, device=device)[None, :, None]
        k_idx = torch.arange(k1_pad, device=device)[None, None, :]
        sq_3 = sq_c[:, :, None]
        sk_3 = sk_c[:, None, :]
        own_c = ((((sk_3 >= 0) & ((sq_3 == sk_3) | (sk_3 == 0))) & (k_idx <= q_idx)) | (k_idx == q_idx)).unsqueeze(1)
        q_slice = q_rot[:, :, q0:q1, :]
        if q_slice.is_cuda:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                chunks_out.append(
                    F.scaled_dot_product_attention(
                        q_slice, k_c, v_c, attn_mask=own_c, dropout_p=drop_p, scale=scale,
                    )
                )
        else:
            chunks_out.append(
                F.scaled_dot_product_attention(
                    q_slice, k_c, v_c, attn_mask=own_c, dropout_p=drop_p, scale=scale,
                )
            )

    return chunks_out[0] if len(chunks_out) == 1 else torch.cat(chunks_out, dim=2)


def _sdpa_efficient_with_bool_mask(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor,
    scale: float,
    drop_p: float = 0.0,
) -> torch.Tensor:
    if (
        q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and q.shape[-1] <= 128
        and (q.shape[-1] % 8 == 0)
    ):
        kv_len = k.shape[2]
        pad_k = (16 - (kv_len % 16)) % 16
        if attn_mask.ndim == 2:
            m_4d = attn_mask.unsqueeze(0).unsqueeze(0)
        elif attn_mask.ndim == 3:
            m_4d = attn_mask.unsqueeze(1)
        else:
            m_4d = attn_mask
        if pad_k > 0:
            z_k = q.new_zeros((k.shape[0], k.shape[1], pad_k, q.shape[-1]))
            k_eff = torch.cat([k, z_k], dim=2)
            v_eff = torch.cat([v, z_k], dim=2)
            m_eff = F.pad(m_4d, (0, pad_k), value=False)
        else:
            k_eff, v_eff, m_eff = k, v, m_4d
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return F.scaled_dot_product_attention(
                q, k_eff, v_eff, attn_mask=m_eff, dropout_p=drop_p, scale=scale,
            )
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=drop_p, scale=scale,
    )


def _make_weave_qwen3_attn_forward(orig_forward, enable_cross: bool):

    def weave_forward(
        self: Qwen3Attention,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache=None,
        **kwargs,
    ):
        weave_pure_causal: bool = bool(kwargs.get("weave_pure_causal", False))
        weave_flex_ctx: dict[str, Any] | None = kwargs.get("weave_flex_ctx", None)
        weave_own_mask: torch.BoolTensor | None = kwargs.get("weave_own_mask", None)
        if not weave_pure_causal and weave_flex_ctx is None and weave_own_mask is None:
            return orig_forward(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        bsz = input_shape[0]
        hidden_shape = (*input_shape, -1, self.head_dim)

        q_raw = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k_raw = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)

        drop_p = self.attention_dropout if self.training else 0.0

        if weave_pure_causal:
            weave_capture_kv = kwargs.get("weave_capture_kv", None)
            if weave_capture_kv is not None:
                weave_capture_kv.append((k_rot.detach(), v_states.detach()))
            weave_prefix_kv = kwargs.get("weave_prefix_kv", None)
            if weave_prefix_kv is not None:
                k_pref, v_pref = weave_prefix_kv
                k_cat = torch.cat([k_pref.expand(bsz, -1, -1, -1), k_rot], dim=2)
                v_cat = torch.cat([v_pref.expand(bsz, -1, -1, -1), v_states], dim=2)
                k_cat_exp = repeat_kv(k_cat, self.num_key_value_groups)
                v_cat_exp = repeat_kv(v_cat, self.num_key_value_groups)
                pref_mask = kwargs.get("weave_prefix_causal_mask", None)
                if pref_mask is None:
                    h_pref = k_pref.shape[2]
                    q_len = q_rot.shape[2]
                    q_idx = torch.arange(q_len, device=q_rot.device)[:, None]
                    k_idx = torch.arange(h_pref + q_len, device=q_rot.device)[None, :]
                    pref_mask = (k_idx < h_pref) | ((k_idx - h_pref) <= q_idx)
                own_out = _sdpa_efficient_with_bool_mask(
                    q_rot,
                    k_cat_exp,
                    v_cat_exp,
                    pref_mask,
                    self.scaling,
                    drop_p=0.0,
                )
            else:
                k_rot_exp = repeat_kv(k_rot, self.num_key_value_groups)
                v_exp = repeat_kv(v_states, self.num_key_value_groups)
                own_out = F.scaled_dot_product_attention(
                    q_rot,
                    k_rot_exp,
                    v_exp,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=True,
                    scale=self.scaling,
                )
            attn_output = own_out.transpose(1, 2).contiguous().reshape(*input_shape, -1)
            return self.o_proj(attn_output), None

        if weave_flex_ctx is not None:
            flex_fn = _get_flex_attn("own")
            own_out = flex_fn(
                q_rot,
                k_rot,
                v_states,
                block_mask=weave_flex_ctx["own_block_mask"],
                scale=self.scaling,
                enable_gqa=True,
            )
            weave_flex_ctx["flex_calls"][0] += 1
            v_exp = None
        else:
            k_rot_exp = repeat_kv(k_rot, self.num_key_value_groups)
            v_exp = repeat_kv(v_states, self.num_key_value_groups)
            if weave_own_mask == "chunked":
                own_out = _run_own_sdpa_chunked(
                    q_rot,
                    k_rot_exp,
                    v_exp,
                    kwargs["weave_segment_ids"],
                    self.scaling,
                    drop_p=drop_p,
                )
            else:
                seq_t_own = q_rot.shape[2]
                pad_own = (16 - (seq_t_own % 16)) % 16 if (q_rot.is_cuda and isinstance(weave_own_mask, torch.Tensor)) else 0
                if pad_own > 0:
                    z_own = q_rot.new_zeros((bsz, k_rot_exp.shape[1], pad_own, self.head_dim))
                    k_own_p = torch.cat([k_rot_exp, z_own], dim=2)
                    v_own_p = torch.cat([v_exp, z_own], dim=2)
                    m_own_p = F.pad(weave_own_mask, (0, pad_own), value=False)
                    from torch.nn.attention import SDPBackend, sdpa_kernel
                    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                        own_out = F.scaled_dot_product_attention(
                            q_rot, k_own_p, v_own_p, attn_mask=m_own_p, dropout_p=drop_p, scale=self.scaling,
                        )
                else:
                    own_out = F.scaled_dot_product_attention(
                        q_rot,
                        k_rot_exp,
                        v_exp,
                        attn_mask=weave_own_mask,
                        dropout_p=drop_p,
                        scale=self.scaling,
                    )

        layer_idx_cur = getattr(self, "layer_idx", -1)
        active_cross_start: int | None = kwargs.get("weave_active_cross_start", None)
        cross_allowed = enable_cross and (active_cross_start is None or layer_idx_cur >= int(active_cross_start))
        if cross_allowed:
            evo_ctx: dict[str, Any] | None = kwargs.get("weave_evo_ctx", None)
            loop_bias: torch.Tensor | None = kwargs.get("weave_loop_bias", None)
            evo_bias: torch.Tensor | None = kwargs.get("weave_evo_bias", None)
            if evo_bias is None and evo_ctx is not None and layer_idx_cur >= evo_ctx["evoformer_layer"]:
                if not evo_ctx.get("computed", False):
                    evo_ctx["ctx_bias"] = evo_ctx["fn"](
                        hidden_states,
                        kwargs.get("weave_ctx_mask", None),
                        q_raw.dtype,
                    )
                    evo_ctx["computed"] = True
                evo_bias = evo_ctx["ctx_bias"]

            gate = torch.tanh(self.weave_cross_gate.float()).to(own_out.dtype).view(1, -1, 1, 1)

            if self.training or getattr(self, "_weave_gate_nonzero", True):
                use_ssmax = hasattr(self, "weave_ssmax_scale") and hasattr(self, "weave_len_bias")
                ssmax_s = self.weave_ssmax_scale if use_ssmax else None
                len_b = self.weave_len_bias if use_ssmax else None
                null_cnt_p = getattr(self, "weave_null_cnt", None)
                null_bias_p = getattr(self, "weave_null_bias", None)
                use_analytic_sink = bool(kwargs.get("weave_analytic_gqa_sink", False))

                dispatch = kwargs.get("weave_attn_dispatch")
                use_fast_d = weave_flex_ctx is None and (
                    (dispatch is not None and dispatch.is_fast_dense)
                    or (dispatch is None and q_raw.is_cuda)
                )
                if use_fast_d:
                    weave_ctx_mask_opt: torch.BoolTensor | None = kwargs.get("weave_ctx_mask")
                    weave_scale_stats: tuple[torch.Tensor, torch.Tensor, torch.BoolTensor] | None = kwargs.get(
                        "weave_scale_stats", None
                    )
                    if v_exp is None:
                        v_exp = repeat_kv(v_states, self.num_key_value_groups)
                    k_raw_exp = repeat_kv(k_raw, self.num_key_value_groups)
                    foreign_mask = weave_ctx_mask_opt[..., :-1] if weave_ctx_mask_opt is not None else None
                    raw_seg_all: torch.LongTensor | None = kwargs.get("weave_segment_ids")
                    ckv_all: torch.BoolTensor | None = kwargs.get("weave_cross_key_valid")
                    imm_hdr_flag: bool = bool(kwargs.get("weave_immutable_header", False))
                    seq_q = q_raw.shape[2]
                    n_heads_q = q_raw.shape[1]
                    k_null_h = self.weave_null_key.float().unsqueeze(0)
                    log_tf_all = weave_scale_stats[0] if weave_scale_stats is not None else None
                    log_kl_all = weave_scale_stats[1] if weave_scale_stats is not None else None
                    pair_grid_3d: torch.Tensor | None = None
                    pair_bias_all: torch.Tensor | None = None
                    for _bpart in (loop_bias, evo_bias):
                        if _bpart is None:
                            continue
                        if _bpart.ndim == 3:
                            _gval = _bpart.to(q_raw.dtype).float()
                            pair_grid_3d = _gval if pair_grid_3d is None else (pair_grid_3d + _gval)
                        else:
                            _pval = _bpart[..., :-1].float()
                            pair_bias_all = _pval if pair_bias_all is None else (pair_bias_all + _pval)

                    def _run_fast_slice(
                        q_s: torch.Tensor,
                        k_s: torch.Tensor,
                        v_s: torch.Tensor,
                        fm_s: torch.Tensor | None,
                        ltf_s: torch.Tensor | None,
                        lkl_s: torch.Tensor | None,
                        pb_s: torch.Tensor | None,
                        pgrid_s: torch.Tensor | None = None,
                        seg_s: torch.LongTensor | None = None,
                        ckv_s: torch.BoolTensor | None = None,
                    ) -> torch.Tensor:
                        b_s, _, t_s, _ = q_s.shape
                        if (
                            self.training
                            and torch.is_grad_enabled()
                            and t_s >= 4096
                            and not getattr(self, "_warned_fast_dense_train", False)
                        ):
                            self._warned_fast_dense_train = True
                            warnings.warn(
                                f"Weave attention backend 'fast_dense' is running with gradients enabled at T={t_s} tokens. "
                                "Because query chunks are not checkpointed inside attention, training long rooms with 'fast_dense' "
                                "can consume excessive VRAM. On CUDA, prefer model.set_flex_attention(True) with bucketed padding.",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                        if use_ssmax and ltf_s is not None and lkl_s is not None:
                            lt_s = ltf_s[:, None, :, None]
                            mult_q = torch.exp(1.5 * torch.tanh(ssmax_s.float().view(1, -1, 1, 1) * lt_s / 1.5))
                            q_sc = (q_s.float() * mult_q).to(q_s.dtype)
                            key_b = -(len_b.float().view(1, -1, 1, 1) * lkl_s[:, None, None, :])
                        else:
                            lt_s = None
                            mult_q = None
                            q_sc = q_s
                            key_b = None

                        s0_s = (q_s.float() * k_null_h).sum(dim=-1, keepdim=True) * self.scaling
                        if mult_q is not None:
                            s0_s = s0_s * mult_q
                        if use_ssmax and lt_s is not None and null_cnt_p is not None and null_bias_p is not None:
                            s0_s = (
                                s0_s
                                + null_cnt_p.float().view(1, -1, 1, 1) * lt_s
                                - null_bias_p.float().view(1, -1, 1, 1)
                            )

                        target_elems = 134_217_728
                        dyn_c = max(128, min(1024, target_elems // max(1, b_s * n_heads_q * t_s)))
                        q_c_sz = dyn_c if t_s > dyn_c else t_s
                        seg_idx_s = (
                            seg_s.clamp(0, pgrid_s.shape[1] - 1)
                            if (pgrid_s is not None and seg_s is not None)
                            else None
                        )
                        b_ix_s = (
                            torch.arange(b_s, device=q_s.device)[:, None, None]
                            if seg_idx_s is not None
                            else None
                        )

                        k_t = k_s.transpose(-2, -1)
                        neg_inf = float("-inf")
                        chunks_out: list[torch.Tensor] = []
                        for q0 in range(0, t_s, q_c_sz):
                            q1 = min(t_s, q0 + q_c_sz)
                            q_c = q_sc[:, :, q0:q1, :]
                            s0_c = s0_s[:, :, q0:q1, :]
                            if fm_s is not None:
                                fm_arg = fm_s[:, :, q0:q1, :]
                            else:
                                assert seg_s is not None and ckv_s is not None
                                sq_r = seg_s[:, q0:q1, None]
                                sk_r = seg_s[:, None, :]
                                vq_r = (sq_r > 0) if imm_hdr_flag else (sq_r >= 0)
                                fm_arg = (vq_r & (sk_r != sq_r) & ckv_s[:, None, :]).unsqueeze(1)
                            pb_arg = pb_s[:, :, q0:q1, :] if pb_s is not None else None
                            sc_c = torch.matmul(q_c, k_t).float() * self.scaling
                            if key_b is not None:
                                sc_c = sc_c + key_b
                            if pb_arg is not None:
                                sc_c = sc_c + pb_arg.float()
                            if pgrid_s is not None and seg_idx_s is not None and b_ix_s is not None:
                                sc_c = sc_c + pgrid_s[b_ix_s, seg_idx_s[:, q0:q1, None], seg_idx_s[:, None, :]].unsqueeze(1)
                            sc_c = sc_c.masked_fill(~fm_arg, neg_inf)
                            probs_c = F.softmax(torch.cat([sc_c, s0_c], dim=-1), dim=-1)[..., :-1]
                            if drop_p > 0.0:
                                probs_c = F.dropout(probs_c, p=drop_p, training=self.training)
                            chunks_out.append(torch.matmul(probs_c.to(v_s.dtype), v_s))
                        return chunks_out[0] if len(chunks_out) == 1 else torch.cat(chunks_out, dim=2)

                    early_mask_in = kwargs.get("weave_early_cross_mask")
                    early_flags = kwargs.get("weave_early_flags")
                    valid_lens = kwargs.get("weave_valid_lens")
                    if valid_lens is None:
                        valid_lens = (seq_q,) * bsz
                    if early_mask_in is not None and early_flags is None:
                        early_flags = tuple(bool(x) for x in early_mask_in.tolist())

                    has_early_skip = early_flags is not None and not all(early_flags)
                    sum_sq = sum(l_i * l_i for l_i in valid_lens)
                    do_per_row = has_early_skip or (bsz > 1 and sum_sq < 0.80 * bsz * seq_q * seq_q)

                    if not do_per_row:
                        t_eff = max(valid_lens)
                        if t_eff == 0:
                            ctx_out = q_raw.new_zeros(q_raw.shape)
                        elif t_eff < seq_q:
                            out_eff = _run_fast_slice(
                                q_raw[:, :, :t_eff, :],
                                k_raw_exp[:, :, :t_eff, :],
                                v_exp[:, :, :t_eff, :],
                                foreign_mask[:, :, :t_eff, :t_eff] if foreign_mask is not None else None,
                                log_tf_all[:, :t_eff] if log_tf_all is not None else None,
                                log_kl_all[:, :t_eff] if log_kl_all is not None else None,
                                pair_bias_all[:, :, :t_eff, :t_eff] if pair_bias_all is not None else None,
                                pgrid_s=pair_grid_3d,
                                seg_s=raw_seg_all[:, :t_eff] if raw_seg_all is not None else None,
                                ckv_s=ckv_all[:, :t_eff] if ckv_all is not None else None,
                            )
                            ctx_out = F.pad(out_eff, (0, 0, 0, seq_q - t_eff))
                        else:
                            ctx_out = _run_fast_slice(
                                q_raw, k_raw_exp, v_exp, foreign_mask,
                                log_tf_all, log_kl_all, pair_bias_all,
                                pgrid_s=pair_grid_3d, seg_s=raw_seg_all, ckv_s=ckv_all,
                            )
                    else:
                        row_outs: list[torch.Tensor] = []
                        for b_i in range(bsz):
                            if has_early_skip and not early_flags[b_i]:
                                row_outs.append(q_raw.new_zeros((1, n_heads_q, seq_q, q_raw.shape[-1])))
                                continue
                            l_b = valid_lens[b_i]
                            if l_b == 0:
                                row_outs.append(q_raw.new_zeros((1, n_heads_q, seq_q, q_raw.shape[-1])))
                                continue
                            out_b = _run_fast_slice(
                                q_raw[b_i : b_i + 1, :, :l_b, :],
                                k_raw_exp[b_i : b_i + 1, :, :l_b, :],
                                v_exp[b_i : b_i + 1, :, :l_b, :],
                                foreign_mask[b_i : b_i + 1, :, :l_b, :l_b] if foreign_mask is not None else None,
                                log_tf_all[b_i : b_i + 1, :l_b] if log_tf_all is not None else None,
                                log_kl_all[b_i : b_i + 1, :l_b] if log_kl_all is not None else None,
                                pair_bias_all[b_i : b_i + 1, :, :l_b, :l_b] if pair_bias_all is not None else None,
                                pgrid_s=pair_grid_3d[b_i : b_i + 1] if pair_grid_3d is not None else None,
                                seg_s=raw_seg_all[b_i : b_i + 1, :l_b] if raw_seg_all is not None else None,
                                ckv_s=ckv_all[b_i : b_i + 1, :l_b] if ckv_all is not None else None,
                            )
                            if l_b < seq_q:
                                out_b = F.pad(out_b, (0, 0, 0, seq_q - l_b))
                            row_outs.append(out_b)
                        ctx_out = row_outs[0] if len(row_outs) == 1 else torch.cat(row_outs, dim=0)
                elif weave_flex_ctx is not None:
                    log_tf = weave_flex_ctx["log_t_foreign"][:, None, :]
                    log_kl = weave_flex_ctx["log_key_len"][:, None, :]
                    k_null_h = self.weave_null_key.float().unsqueeze(0)
                    s_0 = (q_raw.float() * k_null_h).sum(dim=-1) * self.scaling
                    if use_ssmax and ssmax_s is not None and len_b is not None:
                        mult_q = torch.exp(1.5 * torch.tanh(ssmax_s.float().view(1, -1, 1) * log_tf / 1.5))
                        q_ctx = (q_raw.float() * mult_q.unsqueeze(-1)).to(q_raw.dtype)
                        s_0 = s_0 * mult_q
                        lb_kv: torch.Tensor | None = (
                            (len_b.float().view(1, -1, 1) * log_kl).to(q_raw.dtype).contiguous()
                        )
                    else:
                        q_ctx = q_raw
                        lb_kv = None
                    if null_cnt_p is not None and null_bias_p is not None:
                        s_0 = s_0 + null_cnt_p.float().view(1, -1, 1) * log_tf - null_bias_p.float().view(1, -1, 1)

                    pair_grid: torch.Tensor | None = None
                    for _pg in (loop_bias, evo_bias):
                        if _pg is not None:
                            _pg_c = _pg.to(q_raw.dtype)
                            pair_grid = _pg_c if pair_grid is None else (pair_grid + _pg_c)
                    smod = _make_fast_flex_score_mod(weave_flex_ctx["seg_safe"], pair_grid, lb_kv)
                    ctx_kind = (
                        "ctx_gqa_lse_bias"
                        if pair_grid is not None
                        else ("ctx_gqa_lse_ssmax" if smod is not None else "ctx_gqa_lse")
                    )
                    ctx_fn = _get_flex_attn(ctx_kind)
                    o_f, lse_f = ctx_fn(
                        q_ctx,
                        k_raw,
                        v_states,
                        score_mod=smod,
                        block_mask=weave_flex_ctx["ctx_block_mask"],
                        scale=self.scaling,
                        enable_gqa=True,
                        return_lse=True,
                    )
                    weave_flex_ctx["flex_calls"][0] += 1
                    has_f = weave_flex_ctx["has_foreign"][:, None, :].float()
                    alpha_f = (torch.sigmoid(lse_f.float() - s_0) * has_f).unsqueeze(-1).to(o_f.dtype)
                    ctx_out = o_f * alpha_f
                else:
                    weave_ctx_mask: torch.BoolTensor = kwargs["weave_ctx_mask"]
                    weave_scale_stats: tuple[torch.Tensor, torch.Tensor, torch.BoolTensor] | None = kwargs.get(
                        "weave_scale_stats", None
                    )
                    wide = dispatch is not None and dispatch.fp32_cross
                    if wide:
                        v_exp = repeat_kv(v_states.float(), self.num_key_value_groups)
                    elif v_exp is None:
                        v_exp = repeat_kv(v_states, self.num_key_value_groups)
                    k_raw_exp = repeat_kv(k_raw.float() if wide else k_raw, self.num_key_value_groups)
                    foreign_mask = weave_ctx_mask[..., :-1]
                    seq_q = q_raw.shape[2]
                    n_heads_q = q_raw.shape[1]
                    target_elems = 16_000_000
                    dyn_chunk = max(32, min(256, target_elems // max(1, bsz * n_heads_q * seq_q)))
                    q_chunk = dyn_chunk if seq_q > dyn_chunk else seq_q
                    neg_inf = torch.finfo(torch.float32).min
                    k_null_h = self.weave_null_key.float().unsqueeze(0)
                    kf_t = k_raw_exp.float().transpose(-2, -1)
                    log_tf_all = weave_scale_stats[0] if weave_scale_stats is not None else None
                    log_kl_all = weave_scale_stats[1] if weave_scale_stats is not None else None
                    out_chunks: list[torch.Tensor] = []

                    def _run_dense_chunk(
                        qf_c: torch.Tensor,
                        kf_t_arg: torch.Tensor,
                        v_arg: torch.Tensor,
                        k_null_arg: torch.Tensor,
                        q0_i: int,
                        q1_i: int,
                    ) -> torch.Tensor:
                        with torch.amp.autocast(device_type=q_raw.device.type, enabled=False):
                            sc_c = torch.matmul(qf_c, kf_t_arg) * self.scaling
                            s0_c = (qf_c * k_null_arg).sum(dim=-1, keepdim=True) * self.scaling
                            if use_ssmax and log_tf_all is not None and log_kl_all is not None:
                                lt_c = log_tf_all[:, None, q0_i:q1_i, None]
                                mult_c = torch.exp(1.5 * torch.tanh(ssmax_s.float().view(1, -1, 1, 1) * lt_c / 1.5))
                                lb_c = len_b.float().view(1, -1, 1, 1) * log_kl_all[:, None, None, :]
                                sc_c = sc_c * mult_c - lb_c
                                s0_c = s0_c * mult_c
                                if null_cnt_p is not None and null_bias_p is not None:
                                    s0_c = s0_c + null_cnt_p.float().view(1, -1, 1, 1) * lt_c - null_bias_p.float().view(1, -1, 1, 1)
                            if loop_bias is not None:
                                sc_c = sc_c + loop_bias[:, :, q0_i:q1_i, :-1].float()
                            if evo_bias is not None:
                                sc_c = sc_c + evo_bias[:, :, q0_i:q1_i, :-1].float()

                            fm_c = foreign_mask[:, :, q0_i:q1_i, :]
                            has_f_c = fm_c.any(dim=-1, keepdim=True)
                            if use_analytic_sink:
                                diag_idx = torch.arange(q0_i, q1_i, device=q_raw.device)
                                safe_diag = torch.zeros((1, 1, q1_i - q0_i, seq_q), dtype=torch.bool, device=q_raw.device)
                                safe_diag[0, 0, torch.arange(q1_i - q0_i, device=q_raw.device), diag_idx] = True
                                safe_m = fm_c | ((~has_f_c) & safe_diag)
                                sc_safe = sc_c.masked_fill(~safe_m, neg_inf)
                                lse_c = torch.logsumexp(sc_safe, dim=-1, keepdim=True)
                                probs_f = F.softmax(sc_safe, dim=-1)
                                if drop_p > 0.0:
                                    probs_f = F.dropout(probs_f, p=drop_p, training=self.training)
                                o_f_c = torch.matmul(probs_f.to(v_arg.dtype), v_arg)
                                alpha_c = (torch.sigmoid(lse_c - s0_c) * has_f_c.float()).to(o_f_c.dtype)
                                return o_f_c * alpha_c
                            sc_m = sc_c.masked_fill(~fm_c, neg_inf)
                            probs_cat = F.softmax(torch.cat([sc_m, s0_c], dim=-1), dim=-1)[..., :-1]
                            if drop_p > 0.0:
                                probs_cat = F.dropout(probs_cat, p=drop_p, training=self.training)
                            return torch.matmul(probs_cat.to(v_arg.dtype), v_arg)

                    for q0 in range(0, seq_q, q_chunk):
                        q1 = min(seq_q, q0 + q_chunk)
                        qf_c = q_raw[:, :, q0:q1, :].float()
                        out_chunks.append(_run_dense_chunk(qf_c, kf_t, v_exp, k_null_h, q0, q1))
                    ctx_out = out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=2)
                    if wide:
                        ctx_out = ctx_out.to(v_states.dtype)
                if dispatch is not None:
                    dispatch.forward_calls += 1
                early_mask = kwargs.get("weave_early_cross_mask")
                if early_mask is not None:
                    gate = gate * early_mask[:, None, None, None]
                own_out = own_out + gate * ctx_out

        attn_output = own_out.transpose(1, 2).contiguous().reshape(*input_shape, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    return weave_forward


def patch_qwen3_for_weave(
    backbone: nn.Module,
    cross_start_layer: int | None = None,
    use_scalable_softmax: bool = False,
) -> tuple[nn.Module, list[nn.Parameter]]:
    attn_layers: list[Qwen3Attention] = [
        m for m in backbone.modules() if isinstance(m, Qwen3Attention)
    ]
    if not attn_layers:
        raise ValueError("No Qwen3Attention layers found to patch in backbone.")

    num_layers = len(attn_layers)
    if cross_start_layer is None:
        cross_start_layer = num_layers // 2

    weave_params: list[nn.Parameter] = []
    for idx, module in enumerate(attn_layers):
        layer_idx = getattr(module, "layer_idx", idx)
        enable_cross = layer_idx >= cross_start_layer

        if enable_cross:
            num_heads = module.config.num_attention_heads
            head_dim = module.head_dim
            device = next(module.parameters()).device
            if not hasattr(module, "weave_cross_gate"):
                module.weave_cross_gate = nn.Parameter(
                    torch.zeros(num_heads, dtype=torch.float32, device=device)
                )
            if not hasattr(module, "weave_null_key"):
                module.weave_null_key = nn.Parameter(
                    torch.zeros((num_heads, 1, head_dim), dtype=torch.float32, device=device)
                )
            weave_params.extend([module.weave_cross_gate, module.weave_null_key])
            if use_scalable_softmax:
                if not hasattr(module, "weave_ssmax_scale"):
                    module.weave_ssmax_scale = nn.Parameter(
                        torch.zeros(num_heads, dtype=torch.float32, device=device)
                    )
                if not hasattr(module, "weave_len_bias"):
                    module.weave_len_bias = nn.Parameter(
                        torch.zeros(num_heads, dtype=torch.float32, device=device)
                    )
                if not hasattr(module, "weave_null_cnt"):
                    module.weave_null_cnt = nn.Parameter(
                        torch.zeros(num_heads, dtype=torch.float32, device=device)
                    )
                if not hasattr(module, "weave_null_bias"):
                    module.weave_null_bias = nn.Parameter(
                        torch.zeros(num_heads, dtype=torch.float32, device=device)
                    )
                weave_params.extend([
                    module.weave_ssmax_scale,
                    module.weave_len_bias,
                    module.weave_null_cnt,
                    module.weave_null_bias,
                ])

        if not getattr(module, "_weave_v2_patched", False):
            orig_forward = module.forward
            module.forward = types.MethodType(
                _make_weave_qwen3_attn_forward(orig_forward, enable_cross=enable_cross),
                module,
            )
            module._weave_v2_patched = True
            module._weave_enable_cross = enable_cross

    return backbone, weave_params


def _zero_init_linear(layer: nn.Linear) -> None:
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class TriangleUpdate(nn.Module):

    def __init__(
        self,
        pair_dim: int,
        mode: str = "path",
        dropout: float = 0.1,
        exclude_diag: bool = False,
        use_selective_witness: bool = False,
    ):
        super().__init__()
        if mode not in ("path", "outgoing", "incoming"):
            raise ValueError(f"Invalid triangle mode: {mode}")
        self.mode = mode
        self.exclude_diag = exclude_diag
        self.use_selective_witness = use_selective_witness
        self.norm_in = nn.LayerNorm(pair_dim)
        self.proj_a = nn.Linear(pair_dim, pair_dim)
        self.gate_a = nn.Linear(pair_dim, pair_dim)
        self.proj_b = nn.Linear(pair_dim, pair_dim)
        self.gate_b = nn.Linear(pair_dim, pair_dim)
        self.proj_out = nn.Linear(pair_dim, pair_dim)
        self.gate_out = nn.Linear(pair_dim, pair_dim)
        self.dropout = nn.Dropout(dropout)

        nn.init.constant_(self.gate_a.bias, 1.0)
        nn.init.constant_(self.gate_b.bias, 1.0)
        nn.init.constant_(self.gate_out.bias, 1.0)
        _zero_init_linear(self.proj_out)

        if use_selective_witness:
            self.num_witness_heads = 4 if (pair_dim % 4 == 0) else 1
            self.witness_head_dim = pair_dim // self.num_witness_heads
            self.witness_score_a = nn.Linear(pair_dim, self.num_witness_heads)
            self.witness_score_b = nn.Linear(pair_dim, self.num_witness_heads)
            self.proj_sel_out = nn.Linear(pair_dim + self.num_witness_heads, pair_dim)
            _zero_init_linear(self.proj_sel_out)

    def forward(
        self,
        z: torch.Tensor,
        pair_mask: torch.BoolTensor,
        inv_n: torch.Tensor,
    ) -> torch.Tensor:
        m = pair_mask.unsqueeze(-1).to(z.dtype)
        if self.exclude_diag:
            n_items = z.shape[1]
            off_diag = (~torch.eye(n_items, dtype=torch.bool, device=z.device)).unsqueeze(0)
            m_src_bool = pair_mask & off_diag
            m_src = m_src_bool.unsqueeze(-1).to(z.dtype)
        else:
            m_src_bool = pair_mask
            m_src = m
        x = self.norm_in(z)
        a = self.proj_a(x) * torch.sigmoid(self.gate_a(x)) * m_src
        b = self.proj_b(x) * torch.sigmoid(self.gate_b(x)) * m_src

        if self.mode == "path":
            tri = torch.einsum("bikc,bkjc->bijc", a, b)
        elif self.mode == "outgoing":
            tri = torch.einsum("bikc,bjkc->bijc", a, b)
        else:
            tri = torch.einsum("bkic,bkjc->bijc", a, b)

        tri = tri * inv_n
        g_out = torch.sigmoid(self.gate_out(x))
        out = self.proj_out(tri) * g_out

        if self.use_selective_witness:
            bsz, n_items, _, c = z.shape
            h_w = self.num_witness_heads
            dh_w = self.witness_head_dim
            with torch.amp.autocast(device_type=z.device.type, enabled=False):
                sa = 4.0 * torch.tanh(self.witness_score_a(x.float()) / 4.0)
                sb = 4.0 * torch.tanh(self.witness_score_b(x.float()) / 4.0)
                m_w = m_src_bool.unsqueeze(-1)
                m_wf = m_w.float()
                a_h = a.float().view(bsz, n_items, n_items, h_w, dh_w)
                b_h = b.float().view(bsz, n_items, n_items, h_w, dh_w)

                def _safe_softmax(scores: torch.Tensor, dim: int) -> torch.Tensor:
                    s_masked = scores.masked_fill(~m_w, -1e9)
                    s_max = s_masked.amax(dim=dim, keepdim=True)
                    ex = torch.exp((s_masked - s_max).clamp(min=-80.0)) * m_wf
                    return ex / ex.sum(dim=dim, keepdim=True).clamp(min=1e-30)

                if self.mode == "path":
                    wa = _safe_softmax(sa, dim=2)
                    wb = _safe_softmax(sb, dim=1)
                    denom = torch.einsum("bikh,bkjh->bijh", wa, wb)
                    tri_sel_h = torch.einsum("bikhd,bkjhd->bijhd", a_h * wa.unsqueeze(-1), b_h * wb.unsqueeze(-1))
                elif self.mode == "outgoing":
                    wa = _safe_softmax(sa, dim=2)
                    wb = _safe_softmax(sb, dim=2)
                    denom = torch.einsum("bikh,bjkh->bijh", wa, wb)
                    tri_sel_h = torch.einsum("bikhd,bjkhd->bijhd", a_h * wa.unsqueeze(-1), b_h * wb.unsqueeze(-1))
                else:
                    wa = _safe_softmax(sa, dim=1)
                    wb = _safe_softmax(sb, dim=1)
                    denom = torch.einsum("bkih,bkjh->bijh", wa, wb)
                    tri_sel_h = torch.einsum("bkihd,bkjhd->bijhd", a_h * wa.unsqueeze(-1), b_h * wb.unsqueeze(-1))

                denom_safe = denom.clamp(min=1e-30)
                tri_sel = (tri_sel_h / denom_safe.unsqueeze(-1)).reshape(bsz, n_items, n_items, c)
                inv_n_f = inv_n.float()
                valid_tri = inv_n_f > 0.0
                n_eff = torch.where(valid_tri, 1.0 / inv_n_f.clamp(min=1e-6), torch.ones_like(inv_n_f))
                if self.exclude_diag:
                    n_valid = pair_mask.any(dim=-1).sum(dim=1).float()[:, None, None, None]
                    support = (n_valid - 1).clamp_min(1)
                    n_eff = torch.where(off_diag.unsqueeze(-1), support.square() / (n_valid - 2).clamp_min(1), support)
                r_ij = torch.where(
                    valid_tri & (denom > 1e-25),
                    torch.log((denom_safe * n_eff).clamp(min=1e-30)),
                    torch.zeros_like(denom),
                ).clamp(-6.0, 6.0)
                sel_in = torch.cat([tri_sel, r_ij], dim=-1).to(z.dtype)
            out = out + self.proj_sel_out(sel_in) * g_out

        if self.exclude_diag:
            out = out * (inv_n > 0).to(z.dtype)
        return self.dropout(out) * m


class AxialAttention2D(nn.Module):

    def __init__(self, pair_dim: int, num_heads: int = 4, axis: str = "row", dropout: float = 0.1):
        super().__init__()
        assert pair_dim % num_heads == 0
        self.axis = axis
        self.num_heads = num_heads
        self.head_dim = pair_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm = nn.LayerNorm(pair_dim)
        self.qkv = nn.Linear(pair_dim, 3 * pair_dim, bias=False)
        self.gate = nn.Linear(pair_dim, pair_dim)
        self.out_proj = nn.Linear(pair_dim, pair_dim)
        self.dropout = nn.Dropout(dropout)

        nn.init.constant_(self.gate.bias, 1.0)
        _zero_init_linear(self.out_proj)

    def forward(self, z: torch.Tensor, item_mask: torch.BoolTensor) -> torch.Tensor:
        bsz, n_items, _, c = z.shape
        x = self.norm(z)
        if self.axis == "col":
            x = x.transpose(1, 2)

        flat = x.reshape(bsz * n_items, n_items, c)
        qkv = self.qkv(flat).reshape(bsz * n_items, n_items, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
            key_valid = (
                item_mask.unsqueeze(1)
                .expand(bsz, n_items, n_items)
                .reshape(bsz * n_items, 1, 1, n_items)
            )
            all_masked = ~key_valid.any(dim=-1, keepdim=True)
            safe_key_valid = key_valid | all_masked
            logits = logits.masked_fill(~safe_key_valid, torch.finfo(logits.dtype).min)
            attn = F.softmax(logits, dim=-1).to(v.dtype)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, n_items, n_items, c)
        out = self.out_proj(out) * torch.sigmoid(self.gate(x))

        if self.axis == "col":
            out = out.transpose(1, 2)

        pair_mask = (item_mask[:, :, None] & item_mask[:, None, :]).unsqueeze(-1).to(z.dtype)
        return self.dropout(out) * pair_mask


class MiniPairformerLayer(nn.Module):

    def __init__(
        self,
        pair_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        exclude_diag_in_triangles: bool = False,
        use_selective_witness: bool = False,
    ):
        super().__init__()
        self.tri_path = TriangleUpdate(
            pair_dim, mode="path", dropout=dropout,
            exclude_diag=exclude_diag_in_triangles, use_selective_witness=use_selective_witness,
        )
        self.tri_out = TriangleUpdate(
            pair_dim, mode="outgoing", dropout=dropout,
            exclude_diag=exclude_diag_in_triangles, use_selective_witness=use_selective_witness,
        )
        self.tri_in = TriangleUpdate(
            pair_dim, mode="incoming", dropout=dropout,
            exclude_diag=exclude_diag_in_triangles, use_selective_witness=use_selective_witness,
        )
        self.row_attn = AxialAttention2D(pair_dim, num_heads=num_heads, axis="row", dropout=dropout)
        self.col_attn = AxialAttention2D(pair_dim, num_heads=num_heads, axis="col", dropout=dropout)
        self.ffn_norm = nn.LayerNorm(pair_dim)
        self.ffn_up = nn.Linear(pair_dim, pair_dim * 2)
        self.ffn_down = nn.Linear(pair_dim * 2, pair_dim)
        self.ffn_drop = nn.Dropout(dropout)
        _zero_init_linear(self.ffn_down)

    def forward(
        self,
        z: torch.Tensor,
        item_mask: torch.BoolTensor,
        pair_mask: torch.BoolTensor,
        inv_n: torch.Tensor,
    ) -> torch.Tensor:
        m = pair_mask.unsqueeze(-1).to(z.dtype)
        z = z + self.tri_path(z, pair_mask, inv_n)
        z = z + self.tri_out(z, pair_mask, inv_n)
        z = z + self.tri_in(z, pair_mask, inv_n)
        z = z + self.row_attn(z, item_mask)
        z = z + self.col_attn(z, item_mask)
        ffn_out = self.ffn_drop(self.ffn_down(self.ffn_drop(F.gelu(self.ffn_up(self.ffn_norm(z))))))
        z = z + ffn_out * m
        return z


class MiniPairformer(nn.Module):

    def __init__(self, cfg: WeaveConfig):
        super().__init__()
        d, c = cfg.hidden_size, cfg.pair_dim
        self.norm_item = nn.LayerNorm(d)
        self.norm_hdr = nn.LayerNorm(d)

        self.proj_i = nn.Linear(d, c, bias=False)
        self.proj_j = nn.Linear(d, c, bias=False)

        self.bilin_a = nn.Linear(d, c, bias=False)
        self.bilin_b = nn.Linear(d, c, bias=False)

        self.film_scale = nn.Linear(d, c)
        self.film_shift = nn.Linear(d, c)
        _zero_init_linear(self.film_scale)
        _zero_init_linear(self.film_shift)

        self.mode_embed = nn.Embedding(len(MODE_TO_ID), c)
        self.side_pair_embed = nn.Embedding(4, c)
        self.hint_embed = nn.Embedding(4, c)
        nn.init.zeros_(self.hint_embed.weight[0])
        self.diag_embed = nn.Parameter(torch.zeros(c))

        self.hint_rule_mlp = nn.Sequential(
            nn.LayerNorm(3 * c),
            nn.Linear(3 * c, 2 * c),
            nn.GELU(),
            nn.Linear(2 * c, 2 * c),
        )
        _zero_init_linear(self.hint_rule_mlp[3])

        hint_sym_dim = 256
        hint_asym_dim = 128
        self.hint_sym_proj = nn.Linear(d, hint_sym_dim, bias=False)
        self.hint_sym_norm = nn.LayerNorm(hint_sym_dim)
        self.hint_sym_out = nn.Linear(hint_sym_dim, c, bias=False)
        _zero_init_linear(self.hint_sym_out)

        self.hint_asym_proj = nn.Linear(d, hint_asym_dim, bias=False)
        self.hint_asym_norm = nn.LayerNorm(hint_asym_dim)
        self.hint_asym_out = nn.Linear(hint_asym_dim, c, bias=False)
        _zero_init_linear(self.hint_asym_out)

        self.hint_num_subspaces = 32
        self.hint_subspace_dim = 16
        self.hint_subspace_proj = nn.Linear(d, self.hint_num_subspaces * self.hint_subspace_dim, bias=False)
        self.hint_subspace_out = nn.Linear(self.hint_num_subspaces * 2, c, bias=False)
        _zero_init_linear(self.hint_subspace_out)
        self.hint_subspace_log_temp = nn.Parameter(torch.tensor(math.log(6.0), dtype=torch.float32))

        self.exclude_diag_in_triangles = cfg.exclude_diag_in_triangles
        self.layers = nn.ModuleList(
            [
                MiniPairformerLayer(
                    c,
                    num_heads=cfg.pairformer_heads,
                    dropout=cfg.dropout,
                    exclude_diag_in_triangles=cfg.exclude_diag_in_triangles,
                    use_selective_witness=cfg.use_selective_witness,
                )
                for _ in range(cfg.num_pairformer_layers)
            ]
        )
        self.norm_final = nn.LayerNorm(c)

    def forward(
        self,
        h_items: torch.Tensor,
        h_hdr: torch.Tensor,
        item_mask: torch.BoolTensor,
        item_sides: torch.LongTensor,
        pair_hints: torch.LongTensor,
        mode_ids: torch.LongTensor,
        return_subspace_hints: bool = False,
        extra_z0: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_items, _ = h_items.shape
        hi = self.norm_item(h_items)
        hh = self.norm_hdr(h_hdr)

        a = self.bilin_a(hi).unsqueeze(2)
        b = self.bilin_b(hi).unsqueeze(1)
        gamma = (1.0 + self.film_scale(hh)).view(bsz, 1, 1, -1)
        beta = self.film_shift(hh).view(bsz, 1, 1, -1)
        inter = (a * b) * gamma + beta

        z_base = self.proj_i(hi).unsqueeze(2) + self.proj_j(hi).unsqueeze(1) + inter

        pair_mask = item_mask[:, :, None] & item_mask[:, None, :]
        off_diag = ~torch.eye(n_items, dtype=torch.bool, device=z_base.device).unsqueeze(0)
        valid_off = pair_mask & off_diag

        yes_m = (valid_off & (pair_hints == HINT_YES)).unsqueeze(-1).to(z_base.dtype)
        no_m = (valid_off & ((pair_hints == HINT_NO) | (pair_hints == HINT_OPPOSE))).unsqueeze(-1).to(z_base.dtype)
        cnt_yes = yes_m.sum(dim=(1, 2))
        cnt_no = no_m.sum(dim=(1, 2))
        has_yes = (cnt_yes > 0).to(z_base.dtype)
        has_no = (cnt_no > 0).to(z_base.dtype)
        has_hints = ((cnt_yes + cnt_no) > 0).to(z_base.dtype).view(bsz, 1, 1, 1)

        g_yes = (z_base * yes_m).sum(dim=(1, 2)) / cnt_yes.clamp(min=1.0)
        g_no = (z_base * no_m).sum(dim=(1, 2)) / cnt_no.clamp(min=1.0)
        hint_feat = torch.cat([g_yes, g_no, g_yes - g_no], dim=-1)
        rule_film = self.hint_rule_mlp(hint_feat).view(bsz, 1, 1, -1)
        h_scale, h_shift = rule_film.chunk(2, dim=-1)
        z = z_base * (1.0 + has_hints * h_scale) + has_hints * h_shift

        u_sym = self.hint_sym_norm(self.hint_sym_proj(hi))
        r_sym = u_sym[:, :, None, :] * u_sym[:, None, :, :]
        mu_yes = (r_sym * yes_m).sum(dim=(1, 2)) / cnt_yes.clamp(min=1.0)
        mu_no = (r_sym * no_m).sum(dim=(1, 2)) / cnt_no.clamp(min=1.0)
        w_sym = has_yes * mu_yes - has_no * mu_no
        w_sym_n = w_sym.norm(dim=-1, keepdim=True)
        w_sym_s = (w_sym / (w_sym_n + 1e-4)) * torch.tanh(w_sym_n)
        z = z + self.hint_sym_out(r_sym * w_sym_s[:, None, None, :])

        v_asym = self.hint_asym_norm(self.hint_asym_proj(hi))
        r_asym = v_asym[:, :, None, :] - v_asym[:, None, :, :]
        d_yes = (r_asym * yes_m).sum(dim=(1, 2)) / cnt_yes.clamp(min=1.0)
        d_no = (r_asym * no_m).sum(dim=(1, 2)) / cnt_no.clamp(min=1.0)
        w_asym = has_yes * d_yes - has_no * d_no
        w_asym_n = w_asym.norm(dim=-1, keepdim=True)
        w_asym_s = (w_asym / (w_asym_n + 1e-4)) * torch.tanh(w_asym_n)
        z = z + self.hint_asym_out(r_asym * w_asym_s[:, None, None, :])

        u_sub = self.hint_subspace_proj(hi).view(
            bsz, n_items, self.hint_num_subspaces, self.hint_subspace_dim
        )
        u_sub = F.normalize(u_sub, p=2, dim=-1)
        sim_h = torch.einsum("bihd,bjhd->bijh", u_sub, u_sub)
        mu_yes_h = (sim_h * yes_m).sum(dim=(1, 2)) / cnt_yes.clamp(min=1.0)
        mu_no_h = (sim_h * no_m).sum(dim=(1, 2)) / cnt_no.clamp(min=1.0)
        delta_h = has_yes * mu_yes_h - has_no * mu_no_h
        mid_h = (has_yes * has_no) * 0.5 * (mu_yes_h + mu_no_h)
        centered_h = sim_h - mid_h[:, None, None, :]
        sub_feat = torch.cat(
            [centered_h * delta_h[:, None, None, :], sim_h * delta_h[:, None, None, :]],
            dim=-1,
        )
        z = z + self.hint_subspace_out(sub_feat)

        temp = self.hint_subspace_log_temp.exp().clamp(1.0, 25.0)
        w_h = F.softmax(temp * delta_h, dim=-1) * torch.tanh(4.0 * torch.relu(delta_h))
        direct_sub_score = (centered_h * w_h[:, None, None, :]).sum(dim=-1) * pair_mask.to(z.dtype)

        direct_order_hint_score = (
            (r_asym * w_asym_s[:, None, None, :]).sum(dim=-1) / math.sqrt(128.0)
        ) * pair_mask.to(z.dtype)

        side_pair_idx = item_sides[:, :, None] * 2 + item_sides[:, None, :]
        z = (
            z
            + self.mode_embed(mode_ids).view(bsz, 1, 1, -1)
            + self.side_pair_embed(side_pair_idx)
            + self.hint_embed(pair_hints)
        )

        diag_idx = torch.arange(n_items, device=z.device)
        z[:, diag_idx, diag_idx, :] = z[:, diag_idx, diag_idx, :] + self.diag_embed

        if extra_z0 is not None:
            z = z + extra_z0.to(z.dtype)

        z = z * pair_mask.unsqueeze(-1).to(z.dtype)

        if self.exclude_diag_in_triangles:
            n_valid = item_mask.sum(dim=1)
            n_tri = (n_valid - 2).clamp(min=1).to(z.dtype)
            inv_n = torch.where(n_valid > 2, 1.0 / n_tri, torch.zeros_like(n_tri)).view(bsz, 1, 1, 1)
        else:
            n_valid = item_mask.sum(dim=1).clamp(min=1).to(z.dtype)
            inv_n = (1.0 / n_valid).view(bsz, 1, 1, 1)

        for layer in self.layers:
            z = layer(z, item_mask, pair_mask, inv_n)

        z_out = self.norm_final(z) * pair_mask.unsqueeze(-1).to(z.dtype)
        if return_subspace_hints:
            return (
                z_out,
                sub_feat * pair_mask.unsqueeze(-1).to(z.dtype),
                direct_sub_score,
                w_asym_s,
                direct_order_hint_score,
            )
        return z_out


def choo_siow_log_matching(
    logw: torch.Tensor,
    n_iters: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type=logw.device.type, enabled=False):
        lw = logw.float()
        nl, nr = lw.shape
        device = lw.device

        def _upd(ls: torch.Tensor) -> torch.Tensor:
            return -torch.where(ls > 20.0, ls, torch.asinh(0.5 * ls.clamp(max=20.0).exp()))

        with torch.no_grad():
            lw_d = lw.detach()
            lb = lw_d.new_zeros(nr)
            la = lw_d.new_zeros(nl)
            for _ in range(4):
                la = _upd(torch.logsumexp(lw_d + lb[None, :], dim=1))
                lb = _upd(torch.logsumexp(lw_d + la[:, None], dim=0))

            eye = torch.eye(nl + nr, dtype=torch.float32, device=device)
            for it in range(n_iters):
                p = (lw_d + la[:, None] + lb[None, :]).exp()
                p_i0 = (2.0 * la).exp()
                p_0j = (2.0 * lb).exp()
                ga = p.sum(dim=1) + p_i0 - 1.0
                gb = p.sum(dim=0) + p_0j - 1.0
                if it >= 2 and (it & 1) == 0:
                    if max(ga.abs().max().item(), gb.abs().max().item()) < 1e-6:
                        break

                h_aa = torch.diag(p.sum(dim=1) + 2.0 * p_i0)
                h_bb = torch.diag(p.sum(dim=0) + 2.0 * p_0j)
                hess = torch.empty((nl + nr, nl + nr), dtype=torch.float32, device=device)
                hess[:nl, :nl] = h_aa
                hess[nl:, nl:] = h_bb
                hess[:nl, nl:] = p
                hess[nl:, :nl] = p.T
                g = torch.cat([ga, gb], dim=0)
                _lhs = hess + 1e-6 * eye
                if _lhs.device.type == "mps":
                    step = torch.linalg.solve(_lhs.cpu(), (-g).cpu()).to(_lhs.device)
                else:
                    step = torch.linalg.solve(_lhs, -g)

                step = step * (2.0 / step.abs().max().clamp(min=2.0))
                la = la + step[:nl]
                lb = lb + step[nl:]

        if lw.requires_grad:
            with torch.no_grad():
                p_star = (lw_d + la[:, None] + lb[None, :]).exp()
                p_i0_star = (2.0 * la).exp()
                p_0j_star = (2.0 * lb).exp()
                hess_star = torch.empty((nl + nr, nl + nr), dtype=torch.float32, device=device)
                hess_star[:nl, :nl] = torch.diag(p_star.sum(dim=1) + 2.0 * p_i0_star)
                hess_star[nl:, nl:] = torch.diag(p_star.sum(dim=0) + 2.0 * p_0j_star)
                hess_star[:nl, nl:] = p_star
                hess_star[nl:, :nl] = p_star.T
                hess_star = hess_star + 1e-6 * eye
            p_diff = (lw + la[:, None] + lb[None, :]).exp()
            ga_diff = p_diff.sum(dim=1) + (2.0 * la).exp() - 1.0
            gb_diff = p_diff.sum(dim=0) + (2.0 * lb).exp() - 1.0
            _rhs = -torch.cat([ga_diff, gb_diff], dim=0)
            if hess_star.device.type == "mps":
                delta = torch.linalg.solve(hess_star.cpu(), _rhs.cpu()).to(hess_star.device)
            else:
                delta = torch.linalg.solve(hess_star, _rhs)
            la_out = la + delta[:nl]
            lb_out = lb + delta[nl:]
        else:
            la_out, lb_out = la, lb

        log_p_ij = lw + la_out[:, None] + lb_out[None, :]
        log_p_i0 = 2.0 * la_out
        log_p_0j = 2.0 * lb_out

        row_sums = log_p_ij.exp().sum(dim=1) + log_p_i0.exp()
        col_sums = log_p_ij.exp().sum(dim=0) + log_p_0j.exp()
        max_residual = torch.maximum((row_sums - 1.0).abs().max(), (col_sums - 1.0).abs().max())

    return log_p_ij, log_p_i0, log_p_0j, max_residual


def _last_non_pad_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    if attention_mask[:, -1].all():
        return hidden[:, -1]
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device).unsqueeze(0)
    last_idx = (positions * (attention_mask > 0).long()).amax(dim=1)
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last_idx]


class PhrasePairCrossScorer(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        pair_dim: int,
        phrase_dim: int = 128,
        num_heads: int = 4,
        max_bins: int = 24,
        val_dim: int = 64,
        dropout: float = 0.1,
        vectorized_pooling: bool = False,
    ):
        super().__init__()
        assert phrase_dim % num_heads == 0 and val_dim % num_heads == 0
        self.max_bins = max_bins
        self.num_heads = num_heads
        self.head_dim = phrase_dim // num_heads
        self.val_dim = val_dim
        self.val_head_dim = val_dim // num_heads
        self.vectorized_pooling = vectorized_pooling

        self.norm = nn.LayerNorm(hidden_size)
        self.topic_proj = nn.Linear(hidden_size, phrase_dim, bias=False)
        self.val_proj = nn.Linear(hidden_size, val_dim, bias=False)
        self.val_norm = nn.LayerNorm(val_dim)
        self.align_log_temp = nn.Parameter(torch.tensor(math.log(8.0), dtype=torch.float32))
        self.pool_log_temp = nn.Parameter(torch.tensor(math.log(6.0), dtype=torch.float32))

        self.cmp_mlp = nn.Sequential(
            nn.LayerNorm(4 * val_dim),
            nn.Linear(4 * val_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 64),
            nn.GELU(),
        )
        sym_dim = 128
        pres_in_dim = sym_dim + 2 + num_heads

        self.to_pair = nn.Linear(sym_dim, pair_dim, bias=False)
        self.sign_head = nn.Linear(sym_dim, 1)
        self.pres_head = nn.Linear(pres_in_dim, 1)
        _zero_init_linear(self.to_pair)
        _zero_init_linear(self.sign_head)
        _zero_init_linear(self.pres_head)

        self.aux_sign_head = nn.Linear(sym_dim, 1)
        self.aux_pres_head = nn.Linear(pres_in_dim, 1)

    def forward(
        self,
        hidden: torch.Tensor,
        segment_ids: torch.LongTensor,
        item_mask: torch.BoolTensor,
    ) -> dict[str, torch.Tensor]:
        bsz, n_items = item_mask.shape
        device = hidden.device
        if n_items == 0:
            z_pair = hidden.new_zeros((bsz, 0, 0, self.to_pair.out_features), dtype=torch.float32)
            z_mat = hidden.new_zeros((bsz, 0, 0), dtype=torch.float32)
            return {
                "phrase_to_pair": z_pair,
                "phrase_sign_logit": z_mat,
                "phrase_pres_logit": z_mat,
                "phrase_aux_sign": z_mat,
                "phrase_aux_pres": z_mat,
                "tok_sim_top": z_mat,
            }
        h_tn = self.norm(hidden.float())
        t_all = self.topic_proj(h_tn)
        v_all = self.val_norm(self.val_proj(h_tn))

        seq_len = segment_ids.shape[1]
        seg_item = segment_ids - 1
        is_item_tok = (seg_item >= 0) & (seg_item < n_items)
        seg_clamped = seg_item.clamp(0, max(0, n_items - 1))
        tok_pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

        big_pos = torch.full((bsz, n_items), seq_len, dtype=torch.long, device=device)
        neg_pos = torch.full((bsz, n_items), -1, dtype=torch.long, device=device)
        s_pos = big_pos.scatter_reduce(1, seg_clamped, torch.where(is_item_tok, tok_pos, seq_len), reduce="amin", include_self=True)
        e_pos = neg_pos.scatter_reduce(1, seg_clamped, torch.where(is_item_tok, tok_pos, -1), reduce="amax", include_self=True)
        raw_lens = (e_pos - s_pos + 1).clamp(min=0) * item_mask.long()
        eff_lens = torch.where(raw_lens > 1, raw_lens - 1, raw_lens)
        if self.training or torch.compiler.is_compiling():
            k_bins = min(self.max_bins, max(1, seq_len))
        else:
            k_bins = min(self.max_bins, max(1, int(eff_lens.max().item())))

        tok_s = s_pos.gather(1, seg_clamped)
        tok_l = eff_lens.gather(1, seg_clamped).clamp(min=1)
        local_u = tok_pos - tok_s
        valid_content = is_item_tok & item_mask.gather(1, seg_clamped) & (local_u >= 0) & (local_u < eff_lens.gather(1, seg_clamped))
        bin_idx = torch.where(
            tok_l > k_bins,
            (local_u * k_bins) // tok_l,
            local_u.clamp(0, k_bins - 1),
        ).clamp(0, k_bins - 1)

        flat_bin = seg_clamped * k_bins + bin_idx
        vc_f = valid_content.float().unsqueeze(-1)
        t_sum = torch.zeros((bsz, n_items * k_bins, t_all.shape[-1]), dtype=torch.float32, device=device)
        v_sum = torch.zeros((bsz, n_items * k_bins, self.val_dim), dtype=torch.float32, device=device)
        b_cnt = torch.zeros((bsz, n_items * k_bins), dtype=torch.float32, device=device)
        t_sum.scatter_add_(1, flat_bin.unsqueeze(-1).expand(-1, -1, t_all.shape[-1]), t_all * vc_f)
        v_sum.scatter_add_(1, flat_bin.unsqueeze(-1).expand(-1, -1, self.val_dim), v_all * vc_f)
        b_cnt.scatter_add_(1, flat_bin, valid_content.float())

        m_tok = (b_cnt > 0.5).view(bsz, n_items, k_bins)
        denom = b_cnt.clamp(min=1.0).unsqueeze(-1)
        t_item = (t_sum / denom).view(bsz, n_items, k_bins, t_all.shape[-1])
        v_item = (v_sum / denom).view(bsz, n_items, k_bins, self.val_dim)

        h_cnt = self.num_heads
        t_h = F.normalize(t_item.view(bsz, n_items, k_bins, h_cnt, self.head_dim), p=2, dim=-1).permute(0, 1, 3, 2, 4)
        v_h = v_item.view(bsz, n_items, k_bins, h_cnt, self.val_head_dim).permute(0, 1, 3, 2, 4)

        align_temp = self.align_log_temp.exp().clamp(1.0, 30.0)
        pool_temp = self.pool_log_temp.exp().clamp(1.0, 30.0)

        chunk_i = 8 if n_items > 64 else (16 if n_items > 16 else n_items)
        f_dir_chunks = []
        sim_chunks = []
        m_k_all = m_tok[:, None, :, None, None, :]

        for i0 in range(0, n_items, chunk_i):
            i1 = min(n_items, i0 + chunk_i)
            t_q = t_h[:, i0:i1]
            v_q = v_item[:, i0:i1]
            m_q = m_tok[:, i0:i1, None, :]
            mq_f = m_q.float()

            sim_uv = torch.einsum("bihkd,bjhld->bijhkl", t_q, t_h)
            a_uv = F.softmax((sim_uv * align_temp).masked_fill(~m_k_all, -1e4), dim=-1) * m_k_all.float()
            c_h = torch.einsum("bijhkl,bjhld->bijhkd", a_uv, v_h)
            c_ij = c_h.permute(0, 1, 2, 4, 3, 5).reshape(bsz, i1 - i0, n_items, k_bins, self.val_dim)

            max_sim_uh = sim_uv.masked_fill(~m_k_all, -1e4).max(dim=-1).values.clamp(-1.0, 1.0)
            max_sim_u = max_sim_uh.mean(dim=3)
            w_u = F.softmax((max_sim_u * pool_temp).masked_fill(~m_q, -1e4), dim=-1) * mq_f

            top_sim = (w_u * max_sim_u).sum(dim=-1, keepdim=True)
            mean_sim = ((max_sim_u * mq_f).sum(dim=-1, keepdim=True) / mq_f.sum(dim=-1, keepdim=True).clamp(min=1.0))
            head_sim = (w_u.unsqueeze(-1) * max_sim_uh.permute(0, 1, 2, 4, 3)).sum(dim=-2)
            sim_chunks.append(torch.cat([top_sim, mean_sim, head_sim], dim=-1))

            v_q_exp = v_q[:, :, None, :, :].expand(-1, -1, n_items, -1, -1)
            cmp_in = torch.cat([v_q_exp, c_ij, v_q_exp - c_ij, v_q_exp * c_ij], dim=-1)
            f_u = self.cmp_mlp(cmp_in)
            f_top = (w_u.unsqueeze(-1) * f_u).sum(dim=3)
            f_mean = (mq_f.unsqueeze(-1) * f_u).sum(dim=3) / mq_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            f_dir_chunks.append(torch.cat([f_top, f_mean], dim=-1))

        f_dir = torch.cat(f_dir_chunks, dim=1)
        sim_dir = torch.cat(sim_chunks, dim=1)

        pm_f = (item_mask[:, :, None] & item_mask[:, None, :]).float()
        f_sym = 0.5 * (f_dir + f_dir.transpose(1, 2)) * pm_f.unsqueeze(-1)
        sim_sym = 0.5 * (sim_dir + sim_dir.transpose(1, 2)) * pm_f.unsqueeze(-1)
        pres_in = torch.cat([f_sym, sim_sym], dim=-1)

        return {
            "phrase_to_pair": self.to_pair(f_sym) * pm_f.unsqueeze(-1),
            "phrase_sign_logit": self.sign_head(f_sym).squeeze(-1) * pm_f,
            "phrase_pres_logit": self.pres_head(pres_in).squeeze(-1) * pm_f,
            "phrase_aux_sign": self.aux_sign_head(f_sym).squeeze(-1) * pm_f if self.training else None,
            "phrase_aux_pres": self.aux_pres_head(pres_in).squeeze(-1) * pm_f if self.training else None,
            "tok_sim_top": sim_sym[:, :, :, 0],
        }


class EvoformerPairFeedback(nn.Module):

    def __init__(self, hidden_size: int, evo_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.norm_item = nn.LayerNorm(hidden_size)
        self.norm_hdr = nn.LayerNorm(hidden_size)
        self.proj_i = nn.Linear(hidden_size, evo_dim, bias=False)
        self.proj_j = nn.Linear(hidden_size, evo_dim, bias=False)
        self.bilin_a = nn.Linear(hidden_size, evo_dim, bias=False)
        self.bilin_b = nn.Linear(hidden_size, evo_dim, bias=False)
        self.film_scale = nn.Linear(hidden_size, evo_dim)
        self.film_shift = nn.Linear(hidden_size, evo_dim)
        _zero_init_linear(self.film_scale)
        _zero_init_linear(self.film_shift)
        self.cos_proj = nn.Linear(1, evo_dim)
        self.mode_embed = nn.Embedding(len(MODE_TO_ID), evo_dim)
        self.tri = TriangleUpdate(evo_dim, mode="path", dropout=dropout, exclude_diag=True)
        self.norm_out = nn.LayerNorm(evo_dim)
        self.bias_head = nn.Linear(evo_dim, 1)
        _zero_init_linear(self.bias_head)

    def forward(
        self,
        hidden_mid: torch.Tensor,
        batch: PackedRelationalBatch,
        weave_ctx_mask: torch.BoolTensor | None,
        out_dtype: torch.dtype,
        return_grid: bool = False,
    ) -> torch.Tensor | None:
        bsz, seq_len, _ = hidden_mid.shape
        device = hidden_mid.device
        b_idx = torch.arange(bsz, device=device)

        h_hdr = hidden_mid[b_idx, batch.header_pos].float()
        h_items = hidden_mid[b_idx[:, None], batch.item_positions].float()
        n_items = h_items.shape[1]

        with torch.amp.autocast(device_type=device.type, enabled=False):
            h_norm = F.normalize(h_items, p=2, dim=-1)
            cos_mid = torch.matmul(h_norm, h_norm.transpose(1, 2)).unsqueeze(-1)

        hi = self.norm_item(h_items)
        hh = self.norm_hdr(h_hdr)
        gamma = (1.0 + self.film_scale(hh)).view(bsz, 1, 1, -1)
        beta = self.film_shift(hh).view(bsz, 1, 1, -1)
        inter = (self.bilin_a(hi).unsqueeze(2) * self.bilin_b(hi).unsqueeze(1)) * gamma + beta

        z_mid = (
            self.proj_i(hi).unsqueeze(2)
            + self.proj_j(hi).unsqueeze(1)
            + inter
            + self.cos_proj(cos_mid)
            + self.mode_embed(batch.mode_ids).view(bsz, 1, 1, -1)
        )
        pair_mask = batch.item_mask[:, :, None] & batch.item_mask[:, None, :]
        z_mid = z_mid * pair_mask.unsqueeze(-1).float()

        n_valid = batch.item_mask.sum(dim=1)
        n_tri = (n_valid - 2).clamp(min=1).float()
        inv_n = torch.where(n_valid > 2, 1.0 / n_tri, torch.zeros_like(n_tri)).view(bsz, 1, 1, 1)
        z_mid = z_mid + self.tri(z_mid, pair_mask, inv_n)

        pair_bias = 6.0 * torch.tanh(self.bias_head(self.norm_out(z_mid)).squeeze(-1) / 6.0)
        pair_bias = pair_bias * pair_mask.float()

        grid = torch.zeros((bsz, n_items + 1, n_items + 1), dtype=pair_bias.dtype, device=device)
        grid[:, 1:, 1:] = pair_bias
        if return_grid or weave_ctx_mask is None:
            return grid
        seg_safe = batch.segment_ids.clamp(min=0)
        tok_bias = grid[b_idx[:, None, None], seg_safe[:, :, None], seg_safe[:, None, :]]
        null_zero = torch.zeros((bsz, seq_len, 1), dtype=tok_bias.dtype, device=device)
        full_bias = torch.cat([tok_bias, null_zero], dim=-1).unsqueeze(1).to(out_dtype)
        return full_bias.masked_fill(~weave_ctx_mask, torch.finfo(out_dtype).min)


class RecurrentLoopBridge(nn.Module):

    def __init__(self, hidden_size: int, pair_dim: int, latent_dim: int = 512) -> None:
        super().__init__()
        self.latent_norm_in = nn.LayerNorm(hidden_size)
        self.latent_down = nn.Linear(hidden_size, latent_dim, bias=False)
        self.latent_up = nn.Linear(latent_dim, hidden_size, bias=False)
        self.latent_norm_out = nn.LayerNorm(hidden_size)
        self.latent_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        self.pair_norm = nn.LayerNorm(pair_dim)
        self.pair_bias_head = nn.Linear(pair_dim, 1)
        self.pair_z_proj = nn.Linear(pair_dim, pair_dim, bias=False)
        _zero_init_linear(self.pair_bias_head)
        _zero_init_linear(self.pair_z_proj)
        self._last_loop_stats: dict[str, float] = {}

    def compute_latent_delta(self, h_prev: torch.Tensor) -> torch.Tensor:
        if not self.training and not getattr(self, "_latent_gate_nonzero", True):
            return torch.zeros_like(h_prev)
        x = self.latent_norm_in(h_prev.float())
        x = self.latent_up(F.gelu(self.latent_down(x)))
        x = self.latent_norm_out(x)
        g = torch.tanh(self.latent_gate.float())
        return (g * x).to(h_prev.dtype)

    def compute_pair_recycle(
        self,
        z_prev: torch.Tensor,
        batch: PackedRelationalBatch,
        weave_ctx_mask: torch.BoolTensor | None,
        out_dtype: torch.dtype,
        return_grid: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        bsz, n_items, _, _ = z_prev.shape
        seq_len = batch.input_ids.shape[1]
        device = z_prev.device
        b_idx = torch.arange(bsz, device=device)

        zn = self.pair_norm(z_prev.float())
        pair_mask = batch.item_mask[:, :, None] & batch.item_mask[:, None, :]
        z0_rec = self.pair_z_proj(zn) * pair_mask.unsqueeze(-1).float()

        pair_bias = 6.0 * torch.tanh(self.pair_bias_head(zn).squeeze(-1) / 6.0)
        pair_bias = pair_bias * pair_mask.float()

        grid = torch.zeros((bsz, n_items + 1, n_items + 1), dtype=pair_bias.dtype, device=device)
        grid[:, 1:, 1:] = pair_bias
        if return_grid or weave_ctx_mask is None:
            return grid, z0_rec
        seg_safe = batch.segment_ids.clamp(min=0)
        tok_bias = grid[b_idx[:, None, None], seg_safe[:, :, None], seg_safe[:, None, :]]
        null_zero = torch.zeros((bsz, seq_len, 1), dtype=tok_bias.dtype, device=device)
        full_bias = torch.cat([tok_bias, null_zero], dim=-1).unsqueeze(1).to(out_dtype)
        return full_bias.masked_fill(~weave_ctx_mask, torch.finfo(out_dtype).min), z0_rec


class IntrinsicPairBranch(nn.Module):

    def __init__(self, hidden_size: int, pair_dim: int, proj_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_item = nn.LayerNorm(hidden_size)
        self.norm_hdr = nn.LayerNorm(hidden_size)
        self.proj_a = nn.Linear(hidden_size, proj_dim, bias=False)
        self.proj_b = nn.Linear(hidden_size, proj_dim, bias=False)
        self.film_scale = nn.Linear(hidden_size, proj_dim)
        self.film_shift = nn.Linear(hidden_size, proj_dim)
        _zero_init_linear(self.film_scale)
        _zero_init_linear(self.film_shift)
        self.local_mlp = nn.Sequential(
            nn.LayerNorm(3 * proj_dim + 1),
            nn.Linear(3 * proj_dim + 1, pair_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pair_dim * 2, pair_dim),
        )
        self.norm_local = nn.LayerNorm(pair_dim)
        self.to_z0 = nn.Linear(pair_dim, pair_dim, bias=False)
        _zero_init_linear(self.to_z0)
        self.fuse_out = nn.Sequential(
            nn.LayerNorm(3 * pair_dim),
            nn.Linear(3 * pair_dim, pair_dim),
            nn.GELU(),
            nn.Linear(pair_dim, pair_dim),
        )
        _zero_init_linear(self.fuse_out[3])
        self.pres_res_head = nn.Linear(2 * pair_dim, 1)
        self.sign_res_head = nn.Linear(2 * pair_dim, 1)
        _zero_init_linear(self.pres_res_head)
        _zero_init_linear(self.sign_res_head)

        self.aux_same = nn.Linear(pair_dim, 1)
        self.aux_order = nn.Linear(pair_dim, 1)
        self.aux_pres = nn.Linear(pair_dim, 1)
        self.aux_sign = nn.Linear(pair_dim, 1)

    def compute_local(
        self,
        h_items_pre: torch.Tensor,
        h_hdr_pre: torch.Tensor,
        item_mask: torch.BoolTensor,
    ) -> dict[str, torch.Tensor]:
        bsz, n_items, _ = h_items_pre.shape
        hi = self.norm_item(h_items_pre.float())
        hh = self.norm_hdr(h_hdr_pre.float())
        with torch.amp.autocast(device_type=hi.device.type, enabled=False):
            hn = F.normalize(hi, p=2, dim=-1)
            cos_pre = torch.matmul(hn, hn.transpose(1, 2)).unsqueeze(-1)

        gamma = (1.0 + self.film_scale(hh)).view(bsz, 1, -1)
        beta = self.film_shift(hh).view(bsz, 1, -1)
        ua = self.proj_a(hi) * gamma + beta
        ub = self.proj_b(hi) * gamma + beta

        chunk_i = 16 if n_items > 32 else n_items
        z_chunks: list[torch.Tensor] = []
        for i0 in range(0, n_items, chunk_i):
            i1 = min(n_items, i0 + chunk_i)
            ua_c = ua[:, i0:i1, None, :]
            ub_c = ub[:, None, :, :]
            feat = torch.cat(
                [
                    ua_c.expand(-1, -1, n_items, -1),
                    ub_c.expand(-1, i1 - i0, -1, -1),
                    ua_c * ub_c,
                    cos_pre[:, i0:i1],
                ],
                dim=-1,
            )
            z_chunks.append(self.local_mlp(feat))
        z_local = self.norm_local(torch.cat(z_chunks, dim=1))
        pm = (item_mask[:, :, None] & item_mask[:, None, :]).float()
        z_local = z_local * pm.unsqueeze(-1)

        if not self.training:
            return {
                "z_local": z_local,
                "aux_same": None,
                "aux_order": None,
                "aux_pres": None,
                "aux_sign": None,
            }
        raw_same = self.aux_same(z_local).squeeze(-1)
        raw_ord = self.aux_order(z_local).squeeze(-1)
        return {
            "z_local": z_local,
            "aux_same": 0.5 * (raw_same + raw_same.transpose(1, 2)) * pm,
            "aux_order": 0.5 * (raw_ord - raw_ord.transpose(1, 2)) * pm,
            "aux_pres": self.aux_pres(z_local).squeeze(-1) * pm,
            "aux_sign": self.aux_sign(z_local).squeeze(-1) * pm,
        }

    def project_z0(self, z_local: torch.Tensor, item_mask: torch.BoolTensor) -> torch.Tensor:
        pm = (item_mask[:, :, None] & item_mask[:, None, :]).unsqueeze(-1).to(z_local.dtype)
        return self.to_z0(z_local) * pm

    def fuse(self, z_ctx: torch.Tensor, z_local: torch.Tensor, item_mask: torch.BoolTensor) -> torch.Tensor:
        pm = (item_mask[:, :, None] & item_mask[:, None, :]).unsqueeze(-1).to(z_ctx.dtype)
        zl = z_local.to(z_ctx.dtype)
        delta = self.fuse_out(torch.cat([zl, z_ctx, zl * z_ctx], dim=-1))
        return z_ctx + delta * pm

    def compute_signed_deltas(
        self, z_ctx: torch.Tensor, z_local: torch.Tensor, item_mask: torch.BoolTensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pm = (item_mask[:, :, None] & item_mask[:, None, :]).float()
        feat = torch.cat([z_local.float(), z_ctx.float()], dim=-1)
        d_pres = self.pres_res_head(feat).squeeze(-1) * pm
        d_sign = self.sign_res_head(feat).squeeze(-1) * pm
        return d_pres, d_sign


def _resolve_dialable_cross_start(
    batch: PackedRelationalBatch,
    split_l: int,
) -> tuple[int, torch.BoolTensor | None]:
    bsz, max_n = batch.item_mask.shape
    if max_n <= 4:
        return 0, None
    if batch.n_left and len(batch.n_left) == bsz:
        n_rights = batch.n_right if (batch.n_right and len(batch.n_right) == bsz) else [0] * bsz
        small_flags = [(int(nl) + int(nr or 0)) <= 4 for nl, nr in zip(batch.n_left, n_rights)]
        if not any(small_flags):
            return split_l, None
        if all(small_flags):
            return 0, None
        return 0, torch.tensor(small_flags, dtype=torch.bool, device=batch.item_mask.device)
    small = batch.item_mask.sum(dim=1) <= 4
    eff_cross_start = 0 if bool(small.any()) else split_l
    early_mask = small if (eff_cross_start < split_l and not bool(small.all())) else None
    return eff_cross_start, early_mask


class WeaveModel(nn.Module):

    def __init__(
        self,
        backbone: nn.Module,
        cfg: WeaveConfig,
        patch_backbone: bool = True,
        *,
        immutable_header: bool | None = None,
    ):
        super().__init__()
        if immutable_header is not None:
            cfg.immutable_header = bool(immutable_header)
        self.cfg = cfg
        if patch_backbone:
            self.backbone, self.weave_attn_params = patch_qwen3_for_weave(
                backbone,
                cross_start_layer=0 if cfg.dialable_cross_start else cfg.cross_start_layer,
                use_scalable_softmax=cfg.use_scalable_softmax,
            )
        else:
            self.backbone = backbone
            self.weave_attn_params = []

        self.pairformer = MiniPairformer(cfg)

        c = cfg.pair_dim
        d = cfg.hidden_size

        self.head_same = nn.Linear(c, 1)
        self.head_order = nn.Linear(c, 1)
        self.head_comparable = nn.Linear(c, 1)
        self.head_edge = nn.Linear(c, 1)
        self.head_edge_presence = nn.Linear(c, 1)
        self.head_edge_sign = nn.Linear(c, 1)
        self.head_link = nn.Linear(c, 1)

        for head in (
            self.head_same,
            self.head_order,
            self.head_comparable,
            self.head_edge,
            self.head_edge_presence,
            self.head_edge_sign,
            self.head_link,
        ):
            _zero_init_linear(head)

        self.same_cos_scale = nn.Parameter(torch.tensor(cfg.init_cosine_scale, dtype=torch.float32))
        self.same_cos_bias = nn.Parameter(torch.tensor(-0.5 * cfg.init_cosine_scale, dtype=torch.float32))
        self.link_cos_scale = nn.Parameter(torch.tensor(cfg.init_cosine_scale, dtype=torch.float32))
        self.link_cos_bias = nn.Parameter(torch.tensor(-0.5 * cfg.init_cosine_scale, dtype=torch.float32))
        self.link_nm_log_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.link_nm_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.hint_cos_mod = nn.Sequential(
            nn.Linear(5, 32),
            nn.GELU(),
            nn.Linear(32, 4),
        )
        _zero_init_linear(self.hint_cos_mod[2])

        self.hint_subspace_direct_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.hint_subspace_link_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.hint_subspace_direct_lin = nn.Linear(64, 1, bias=False)
        _zero_init_linear(self.hint_subspace_direct_lin)

        self.edge_cos_film = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        self.edge_pres_cos_film = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        _zero_init_linear(self.edge_cos_film[1])
        _zero_init_linear(self.edge_pres_cos_film[1])

        self.stance_norm = nn.LayerNorm(d)
        self.stance_proj = nn.Linear(d, 512, bias=False)
        self.stance_film = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 512))
        _zero_init_linear(self.stance_film[1])
        self.stance_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.stance_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.order_norm = nn.LayerNorm(d)
        self.order_hdr_proj = nn.Linear(d, 256, bias=False)
        self.order_item_proj = nn.Linear(d, 256, bias=False)
        self.order_hint_to_dir = nn.Linear(128, 256, bias=False)
        _zero_init_linear(self.order_hint_to_dir)
        self.order_direct_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.order_hint_direct_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.phrase_scorer: PhrasePairCrossScorer | None = (
            PhrasePairCrossScorer(
                hidden_size=d,
                pair_dim=c,
                phrase_dim=cfg.phrase_dim,
                num_heads=cfg.phrase_heads,
                max_bins=cfg.phrase_max_bins,
                dropout=cfg.dropout,
                vectorized_pooling=cfg.vectorized_phrase_pooling,
            )
            if cfg.use_phrase_cross_scorer
            else None
        )

        self.evo_feedback: EvoformerPairFeedback | None = (
            EvoformerPairFeedback(
                hidden_size=d,
                evo_dim=cfg.evoformer_dim,
                dropout=cfg.dropout,
            )
            if cfg.use_evoformer_feedback
            else None
        )
        self.loop_bridge: RecurrentLoopBridge | None = (
            RecurrentLoopBridge(
                hidden_size=d,
                pair_dim=c,
                latent_dim=cfg.loop_latent_dim,
            )
            if cfg.use_recurrent_loops
            else None
        )
        self.intrinsic_branch: IntrinsicPairBranch | None = (
            IntrinsicPairBranch(
                hidden_size=d,
                pair_dim=c,
                dropout=cfg.dropout,
            )
            if cfg.use_intrinsic_pair_residual
            else None
        )
        self._attn_dispatch: _AttnDispatch | None = None
        self._use_flex_attention: bool = False
        self._flex_min_seq_len: int = 512
        self._last_flex_calls: int = 0

        self.head_unmatched_left = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.head_unmatched_right = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        _zero_init_linear(self.head_unmatched_left[1])
        _zero_init_linear(self.head_unmatched_right[1])

    @property
    def immutable_header(self) -> bool:
        return bool(self.cfg.immutable_header)

    def set_immutable_header(self, enabled: bool) -> None:
        self.cfg.immutable_header = bool(enabled)

    def train(self, mode: bool = True):
        super().train(mode)
        if not mode:
            for layer in self._unwrap_qwen3_core().layers:
                attn = getattr(layer, "self_attn", None)
                gate = getattr(attn, "weave_cross_gate", None)
                if gate is not None and not gate.is_meta:
                    attn._weave_gate_nonzero = bool(gate.detach().abs().max().item() > 0.0)
            if self.loop_bridge is not None and not self.loop_bridge.latent_gate.is_meta:
                self.loop_bridge._latent_gate_nonzero = bool(
                    self.loop_bridge.latent_gate.detach().abs().max().item() > 0.0
                )
        return self

    def calibrate_link_nm_logits(self, raw_net: torch.Tensor, *, detach_bias: bool = False) -> torch.Tensor:
        log_scale = self.link_nm_log_scale.detach() if detach_bias else self.link_nm_log_scale
        scale = log_scale.float().clamp(-2.5, 2.5).exp()
        bias = self.link_nm_bias.detach().float() if detach_bias else self.link_nm_bias.float()
        return scale * raw_net.float() + bias

    def set_attention_backend(self, backend: str, *, fp32_cross: bool = False):
        if backend not in ("reference", "fast_dense") or self._use_flex_attention:
            raise ValueError("Attention backend must be reference or fast_dense without FlexAttention")
        if backend == "fast_dense" and fp32_cross:
            raise ValueError("fast_dense uses BF16 Tensor Core matmuls and does not accept fp32_cross=True")
        if fp32_cross and not (
            self.cfg.immutable_header
            and self.cfg.use_scalable_softmax
            and self.cfg.use_analytic_gqa_sink
        ):
            raise ValueError("FP32 cross-attention requires immutable headers and the scalable analytic sink")
        if type(fp32_cross) is not bool:
            raise TypeError("fp32_cross must be boolean")
        self._attn_dispatch = _AttnDispatch(backend, fp32_cross=fp32_cross)
        return self._attn_dispatch

    def _cross_bias_dtype(self, activation_dtype):
        if self._attn_dispatch is not None and self._attn_dispatch.fp32_cross:
            return torch.float32
        return activation_dtype

    def _attention_inputs(self, batch):
        ids, keys = batch.segment_ids, batch.cross_key_valid
        immutable = bool(self.cfg.immutable_header)
        slots = batch.item_mask.shape[1] + 1
        if self._should_use_flex(ids.device, ids.shape[1]):
            ctx = _build_weave_flex_ctx(
                ids, keys, immutable_header=immutable,
                analytic_gqa_sink=bool(self.cfg.use_analytic_gqa_sink), max_seg=slots,
            )
            return None, None, ctx, None
        is_fast_d = self._uses_fast_dense(ids.device, ids.shape[1])
        if is_fast_d and ids.shape[1] > 8192:
            stats = (
                _compute_token_scale_stats(ids, keys, immutable_header=immutable, max_seg=slots)
                if self.cfg.use_scalable_softmax
                else None
            )
            return "chunked", None, None, stats
        own, foreign = _build_weave_masks(
            ids, keys, immutable_header=immutable, need_cross_mask=not is_fast_d,
        )
        stats = None
        if self.cfg.use_scalable_softmax:
            stats = _compute_token_scale_stats(ids, keys, immutable_header=immutable, max_seg=slots)
        return own, foreign, None, stats

    def set_flex_attention(self, enabled: bool = True, min_seq_len: int = 512, strict: bool = False) -> bool:
        if enabled and self._attn_dispatch is not None:
            raise ValueError("explicit attention backend excludes FlexAttention")
        if bool(enabled) and not _HAS_FLEX_ATTN:
            if strict:
                raise RuntimeError("FlexAttention requested with strict=True, but torch.nn.attention.flex_attention is unavailable.")
            self._use_flex_attention = False
            self._flex_min_seq_len = int(min_seq_len)
            return False
        self._use_flex_attention = bool(enabled) and _HAS_FLEX_ATTN
        self._flex_min_seq_len = int(min_seq_len)
        return self._use_flex_attention

    def _should_use_flex(self, device: torch.device, seq_len: int) -> bool:
        return bool(self._use_flex_attention and _HAS_FLEX_ATTN and device.type == "cuda" and seq_len >= self._flex_min_seq_len)

    def _uses_fast_dense(self, device: torch.device, seq_len: int) -> bool:
        if self._should_use_flex(device, seq_len):
            return False
        if self._attn_dispatch is not None:
            return bool(self._attn_dispatch.is_fast_dense)
        return device.type == "cuda"

    def get_lower_cache_layer(self) -> int:
        core = self._unwrap_qwen3_core()
        n_layers = len(core.layers)
        cross_start = int(self.cfg.cross_start_layer) if self.cfg.cross_start_layer is not None else (n_layers // 2)
        if self.cfg.lower_cache_layer is not None:
            split_l = int(self.cfg.lower_cache_layer)
            if split_l < 0 or split_l > n_layers:
                raise ValueError(f"lower_cache_layer={split_l} out of bounds [0, {n_layers}].")
            if (not self.cfg.dialable_cross_start) and split_l > cross_start:
                raise ValueError(
                    f"lower_cache_layer={split_l} exceeds effective cross_start_layer={cross_start} "
                    "with dialable_cross_start=False (would contaminate H_split)."
                )
            return split_l
        if self.cfg.dialable_cross_start:
            return min(16, n_layers // 2) if n_layers >= 4 else max(1, n_layers // 2)
        if self.loop_bridge is not None:
            return min(cross_start, int(self.cfg.loop_start_layer))
        return cross_start

    def encode_for_blocking(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
    ) -> torch.Tensor:
        has_dis = hasattr(self.backbone, "disable_adapter")
        saved_rg = [(p, p.requires_grad) for p in self.backbone.parameters()] if has_dis else []
        disable_ctx = self.backbone.disable_adapter() if has_dis else contextlib.nullcontext()
        try:
            with disable_ctx:
                out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for p, rg in saved_rg:
                p.requires_grad_(rg)
        pooled = _last_non_pad_pool(out.last_hidden_state, attention_mask)
        return F.normalize(pooled.float(), p=2, dim=-1)

    def _unwrap_qwen3_core(self) -> nn.Module:
        m = self.backbone
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            return m.base_model.model
        if hasattr(m, "model") and hasattr(m.model, "layers"):
            return m.model
        return m

    def _run_lower_backbone(
        self,
        batch: PackedRelationalBatch,
        own_mask: torch.BoolTensor | None,
        ctx_mask: torch.BoolTensor | None,
        split_layer: int,
        flex_ctx: dict[str, Any] | None = None,
        active_cross_start: int | None = None,
        weave_early_cross_mask: torch.Tensor | None = None,
        scale_stats: tuple[torch.Tensor, torch.Tensor, torch.BoolTensor] | None = None,
        valid_lens: tuple[int, ...] | None = None,
        early_flags: tuple[bool, ...] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        core = self._unwrap_qwen3_core()
        imm_hdr = bool(self.cfg.immutable_header)
        h = core.embed_tokens(batch.input_ids)
        pos_emb = core.rotary_emb(h, batch.position_ids)
        use_agqa = bool(self.cfg.use_analytic_gqa_sink)
        for layer in core.layers[:split_layer]:
            h = layer(
                h,
                attention_mask=None,
                position_embeddings=pos_emb,
                position_ids=batch.position_ids,
                cache=None,
                use_cache=False,
                weave_own_mask=own_mask,
                weave_ctx_mask=ctx_mask,
                weave_flex_ctx=flex_ctx,
                weave_evo_ctx=None,
                weave_loop_bias=None,
                weave_early_cross_mask=weave_early_cross_mask,
                weave_early_flags=early_flags,
                weave_valid_lens=valid_lens,
                weave_active_cross_start=active_cross_start,
                weave_analytic_gqa_sink=use_agqa,
                weave_scale_stats=scale_stats,
                weave_attn_dispatch=self._attn_dispatch,
                weave_segment_ids=batch.segment_ids,
                weave_cross_key_valid=batch.cross_key_valid,
                weave_immutable_header=imm_hdr,
                weave_grid_width=batch.item_mask.shape[1] + 1,
            )
            if isinstance(h, tuple):
                h = h[0]
        return h, pos_emb

    def _run_upper_backbone(
        self,
        h_in: torch.Tensor,
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        batch: PackedRelationalBatch,
        own_mask: torch.BoolTensor | None,
        ctx_mask: torch.BoolTensor | None,
        split_layer: int,
        loop_bias: torch.Tensor | None = None,
        flex_ctx: dict[str, Any] | None = None,
        active_cross_start: int | None = None,
        scale_stats: tuple[torch.Tensor, torch.Tensor, torch.BoolTensor] | None = None,
        valid_lens: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        core = self._unwrap_qwen3_core()
        is_fast_d = self._uses_fast_dense(h_in.device, batch.segment_ids.shape[1])
        use_grid = (ctx_mask is None) or is_fast_d
        want_evo = self.evo_feedback is not None
        evo_layer = int(self.cfg.evoformer_layer)
        evo_bias_tensor: torch.Tensor | None = None
        h = h_in
        use_agqa = bool(self.cfg.use_analytic_gqa_sink)
        imm_hdr = bool(self.cfg.immutable_header)

        for idx_offset, layer in enumerate(core.layers[split_layer:]):
            layer_i = split_layer + idx_offset
            if want_evo and layer_i == evo_layer and evo_bias_tensor is None:
                h_ln = layer.input_layernorm(h) if hasattr(layer, "input_layernorm") else h
                evo_bias_tensor = self.evo_feedback(h_ln, batch, ctx_mask, self._cross_bias_dtype(h.dtype), return_grid=use_grid)
            cur_evo = evo_bias_tensor if (want_evo and layer_i >= evo_layer) else None

            h = layer(
                h,
                attention_mask=None,
                position_embeddings=pos_emb,
                position_ids=batch.position_ids,
                cache=None,
                use_cache=False,
                weave_own_mask=own_mask,
                weave_ctx_mask=ctx_mask,
                weave_flex_ctx=flex_ctx,
                weave_evo_ctx=None,
                weave_evo_bias=cur_evo,
                weave_loop_bias=loop_bias,
                weave_valid_lens=valid_lens,
                weave_active_cross_start=active_cross_start,
                weave_analytic_gqa_sink=use_agqa,
                weave_scale_stats=scale_stats,
                weave_attn_dispatch=self._attn_dispatch,
                weave_segment_ids=batch.segment_ids,
                weave_cross_key_valid=batch.cross_key_valid,
                weave_immutable_header=imm_hdr,
                weave_grid_width=batch.item_mask.shape[1] + 1,
            )
            if isinstance(h, tuple):
                h = h[0]
        return core.norm(h)

    def _run_upper_with_loops(
        self,
        h_split: torch.Tensor,
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        batch: PackedRelationalBatch,
        own_mask: torch.BoolTensor | None,
        ctx_mask: torch.BoolTensor | None,
        split_l: int,
        n_steps: int,
        enable_latent_loop: bool,
        enable_matrix_recycle: bool,
        flex_ctx: dict[str, Any] | None = None,
        active_cross_start: int | None = None,
        scale_stats: tuple[torch.Tensor, torch.Tensor, torch.BoolTensor] | None = None,
        intrinsic_out: dict[str, torch.Tensor] | None = None,
        valid_lens: tuple[int, ...] | None = None,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        dict[str, torch.Tensor] | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        use_grid = (ctx_mask is None) or self._uses_fast_dense(h_split.device, batch.segment_ids.shape[1])
        if n_steps == 1 or self.loop_bridge is None:
            hidden = self._run_upper_backbone(
                h_split, pos_emb, batch, own_mask, ctx_mask, split_l,
                loop_bias=None, flex_ctx=flex_ctx,
                active_cross_start=active_cross_start, scale_stats=scale_stats,
                valid_lens=valid_lens,
            )
            p_init = self._encode_pair_init(hidden, batch)
            pf_out = self._run_pairformer(
                p_init[0], p_init[1], batch,
                phrase_out=p_init[4], recycle_z0=None, intrinsic_out=intrinsic_out,
            )
            return (hidden, *p_init, *pf_out)

        h_prev: torch.Tensor | None = None
        z_prev: torch.Tensor | None = None
        with torch.no_grad():
            for step_i in range(n_steps - 1):
                h_cur_in = h_split.detach()
                l_bias = None
                z0_rec = None
                if step_i > 0:
                    if enable_latent_loop and h_prev is not None:
                        h_cur_in = h_cur_in + self.loop_bridge.compute_latent_delta(h_prev)
                    if enable_matrix_recycle and z_prev is not None:
                        l_bias, z0_rec = self.loop_bridge.compute_pair_recycle(
                            z_prev, batch, ctx_mask, self._cross_bias_dtype(h_cur_in.dtype), return_grid=use_grid
                        )
                h_out_i = self._run_upper_backbone(
                    h_cur_in, pos_emb, batch, own_mask, ctx_mask, split_l,
                    loop_bias=l_bias, flex_ctx=flex_ctx,
                    active_cross_start=active_cross_start, scale_stats=scale_stats,
                    valid_lens=valid_lens,
                )
                p_init_i = self._encode_pair_init(h_out_i, batch)
                pf_out_i = self._run_pairformer(
                    p_init_i[0], p_init_i[1], batch,
                    phrase_out=p_init_i[4], recycle_z0=z0_rec, intrinsic_out=intrinsic_out,
                )
                h_prev = h_out_i.detach()
                z_prev = pf_out_i[0].detach()

        h_final_in = h_split
        final_loop_bias = None
        final_z0_rec = None
        if enable_latent_loop and h_prev is not None:
            h_final_in = h_final_in + self.loop_bridge.compute_latent_delta(h_prev)
        if enable_matrix_recycle and z_prev is not None:
            final_loop_bias, final_z0_rec = self.loop_bridge.compute_pair_recycle(
                z_prev, batch, ctx_mask, self._cross_bias_dtype(h_final_in.dtype), return_grid=use_grid
            )
        hidden = self._run_upper_backbone(
            h_final_in, pos_emb, batch, own_mask, ctx_mask, split_l,
            loop_bias=final_loop_bias, flex_ctx=flex_ctx,
            active_cross_start=active_cross_start, scale_stats=scale_stats,
            valid_lens=valid_lens,
        )
        p_init = self._encode_pair_init(hidden, batch)
        pf_out = self._run_pairformer(
            p_init[0], p_init[1], batch,
            phrase_out=p_init[4], recycle_z0=final_z0_rec, intrinsic_out=intrinsic_out,
        )
        return (hidden, *p_init, *pf_out)

    @torch.no_grad()
    def precompute_lower_item_cache(
        self,
        tokenizer: Any,
        mode: str,
        criterion: str,
        items: list[str],
        max_header_tokens: int = 512,
        max_item_tokens: int = 384,
        pool_token_id: int | None = None,
        batch_size: int = 16,
        use_qwen_instruct_format: bool = True,
        offload_cpu: bool = True,
        symmetric_signed: bool | None = None,
        sanitize_delimiters: bool = True,
    ) -> dict[str, Any]:
        if self.training:
            raise RuntimeError("precompute_lower_item_cache must be called with model.eval().")
        if pool_token_id is None:
            pool_token_id = detect_pool_token_id(tokenizer)
        pad_id = (
            int(tokenizer.pad_token_id)
            if getattr(tokenizer, "pad_token_id", None) is not None
            else pool_token_id
        )
        device = next(self.parameters()).device
        split_l = self.get_lower_cache_layer()
        core = self._unwrap_qwen3_core()

        prefix_str = format_shared_prefix(mode, criterion, use_qwen_instruct_format=use_qwen_instruct_format)
        hdr_ids = list(tokenizer.encode(prefix_str, add_special_tokens=False))
        n_trunc_hdr = 0
        if len(hdr_ids) > max_header_tokens:
            _warn_header_truncation(max_header_tokens, len(hdr_ids), prefix_str)
            hdr_ids = hdr_ids[:max_header_tokens]
            n_trunc_hdr = 1
        if not hdr_ids:
            hdr_ids = [pool_token_id]
        h_len = len(hdr_ids)

        item_tok_lists: list[list[int]] = []
        n_trunc_items = 0
        for txt in items:
            clean_txt = sanitize_item_delimiters(txt) if sanitize_delimiters else txt
            toks = list(tokenizer.encode(clean_txt, add_special_tokens=False))
            if sanitize_delimiters and pool_token_id in toks:
                toks = [t for t in toks if t != pool_token_id]
            if len(toks) > max_item_tokens - 1:
                toks = toks[: max_item_tokens - 1]
                n_trunc_items += 1
            toks.append(pool_token_id)
            item_tok_lists.append(toks)

        hdr_t = torch.tensor([hdr_ids], dtype=torch.long, device=device)
        hdr_pos_t = torch.arange(h_len, dtype=torch.long, device=device).unsqueeze(0)
        h_pref = core.embed_tokens(hdr_t)
        hdr_pos_emb = core.rotary_emb(h_pref, hdr_pos_t)
        prefix_kv_layers: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in core.layers[:split_l]:
            h_pref = layer(
                h_pref,
                attention_mask=None,
                position_embeddings=hdr_pos_emb,
                position_ids=hdr_pos_t,
                cache=None,
                use_cache=False,
                weave_pure_causal=True,
                weave_capture_kv=prefix_kv_layers,
            )
        p_slice = h_pref[0, :h_len].detach()
        prefix_h: torch.Tensor | None = p_slice.cpu() if offload_cpu else p_slice.clone()

        item_h_list: list[torch.Tensor] = []
        for s0 in range(0, len(item_tok_lists), batch_size):
            ch = item_tok_lists[s0 : s0 + batch_size]
            max_i_len = max(len(x) for x in ch)
            ids_t = torch.full((len(ch), max_i_len), pad_id, dtype=torch.long, device=device)
            pos_t = (
                torch.arange(h_len, h_len + max_i_len, dtype=torch.long, device=device)
                .unsqueeze(0)
                .expand(len(ch), -1)
            )
            for bi, sq in enumerate(ch):
                ids_t[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)

            q_idx = torch.arange(max_i_len, device=device)[:, None]
            k_idx = torch.arange(h_len + max_i_len, device=device)[None, :]
            pref_causal_mask = (k_idx < h_len) | ((k_idx - h_len) <= q_idx)

            h = core.embed_tokens(ids_t)
            pos_emb = core.rotary_emb(h, pos_t)
            for li, layer in enumerate(core.layers[:split_l]):
                h = layer(
                    h,
                    attention_mask=None,
                    position_embeddings=pos_emb,
                    position_ids=pos_t,
                    cache=None,
                    use_cache=False,
                    weave_pure_causal=True,
                    weave_prefix_kv=prefix_kv_layers[li],
                    weave_prefix_causal_mask=pref_causal_mask,
                )
            for bi, toks in enumerate(ch):
                l_i = len(toks)
                i_slice = h[bi, :l_i].detach()
                item_h_list.append(i_slice.cpu() if offload_cpu else i_slice.clone())

        return {
            "mode": mode,
            "criterion": criterion,
            "split_layer": split_l,
            "model_instance_id": id(self),
            "n_items": len(items),
            "max_item_tokens": int(max_item_tokens),
            "prefix_len": h_len,
            "prefix_h": prefix_h,
            "item_h_list": item_h_list,
            "item_lens": [len(t) for t in item_tok_lists],
            "pad_id": pad_id,
            "n_truncated_headers": n_trunc_hdr,
            "n_truncated_items": n_trunc_items,
            "symmetric_signed": symmetric_signed,
        }

    @torch.no_grad()
    def forward_from_lower_cache(
        self,
        cache: dict[str, Any],
        blocks_item_indices: list[list[int]] | None = None,
        hints_list: list[list[tuple[int, int, int]]] | None = None,
        loop_steps: int = 1,
        enable_latent_loop: bool = True,
        enable_matrix_recycle: bool = True,
        blocks_link_specs: list[tuple[list[int], list[int], str]] | None = None,
        *,
        symmetric_signed: bool | list[bool] | tuple[bool, ...] | None = None,
    ) -> dict[str, Any]:
        if self.training:
            raise RuntimeError("forward_from_lower_cache must be called with model.eval().")
        n_steps = max(1, int(loop_steps))
        mode = cache["mode"]
        if mode == "link":
            if not blocks_link_specs:
                raise ValueError("forward_from_lower_cache in 'link' mode requires non-empty blocks_link_specs.")
            blocks_item_indices = [list(l_ix) + list(r_ix) for l_ix, r_ix, _ in blocks_link_specs]
            n_left_list = [len(l_ix) for l_ix, _, _ in blocks_link_specs]
            n_right_list = [len(r_ix) for _, r_ix, _ in blocks_link_specs]
            card_list = [str(card) for _, _, card in blocks_link_specs]
        else:
            if not blocks_item_indices:
                raise ValueError("blocks_item_indices must be non-empty.")
            n_left_list = [len(ix) for ix in blocks_item_indices]
            n_right_list = [0] * len(blocks_item_indices)
            card_list = ["1:1"] * len(blocks_item_indices)
        if "model_instance_id" not in cache or cache["model_instance_id"] != id(self):
            raise ValueError("Lower cache provenance mismatch: cache missing or built by a different WeaveModel instance.")
        split_l = int(cache["split_layer"])
        expected_split = self.get_lower_cache_layer()
        if split_l != expected_split:
            raise ValueError(f"Lower cache split_layer={split_l} != model split_layer={expected_split}.")
        n_cached = int(cache.get("n_items", len(cache["item_h_list"])))
        for b_ix in blocks_item_indices:
            if not b_ix:
                raise ValueError("Empty block in blocks_item_indices.")
            for g in b_ix:
                if g < 0 or g >= n_cached:
                    raise IndexError(f"Cached item index {g} out of bounds [0, {n_cached}).")

        device = next(self.parameters()).device
        mode_id = MODE_TO_ID[mode]
        h_len = int(cache["prefix_len"])
        prefix_h_dev = cache["prefix_h"].to(device)
        d_model = prefix_h_dev.shape[-1]
        h_dtype = prefix_h_dev.dtype

        bsz = len(blocks_item_indices)
        max_n = max(len(ix) for ix in blocks_item_indices)
        seq_lens = [h_len + sum(cache["item_lens"][g] for g in ix) for ix in blocks_item_indices]
        max_t = max(seq_lens)

        h_split = torch.zeros((bsz, max_t, d_model), dtype=h_dtype, device=device)
        input_ids = torch.full((bsz, max_t), int(cache["pad_id"]), dtype=torch.long, device=device)
        seg_ids = torch.full((bsz, max_t), -1, dtype=torch.long, device=device)
        pos_ids = torch.zeros((bsz, max_t), dtype=torch.long, device=device)
        cross_valid = torch.zeros((bsz, max_t), dtype=torch.bool, device=device)
        hdr_pos = torch.full((bsz,), h_len - 1, dtype=torch.long, device=device)
        item_pos = torch.zeros((bsz, max_n), dtype=torch.long, device=device)
        item_mask = torch.zeros((bsz, max_n), dtype=torch.bool, device=device)
        item_sides = torch.zeros((bsz, max_n), dtype=torch.long, device=device)
        pair_hints = torch.full((bsz, max_n, max_n), HINT_UNKNOWN, dtype=torch.long, device=device)
        mode_ids = torch.full((bsz,), mode_id, dtype=torch.long, device=device)

        for b, idxs in enumerate(blocks_item_indices):
            h_split[b, :h_len] = prefix_h_dev
            seg_ids[b, :h_len] = 0
            pos_ids[b, :h_len] = torch.arange(h_len, dtype=torch.long, device=device)
            nl_b = n_left_list[b]
            nr_b = n_right_list[b]
            cur = h_len
            for local_i, g_idx in enumerate(idxs):
                ih = cache["item_h_list"][g_idx].to(device, non_blocking=True)
                l_i = ih.shape[0]
                h_split[b, cur : cur + l_i] = ih
                seg_ids[b, cur : cur + l_i] = local_i + 1
                pos_ids[b, cur : cur + l_i] = torch.arange(h_len, h_len + l_i, dtype=torch.long, device=device)
                cross_valid[b, cur : cur + l_i] = True
                item_pos[b, local_i] = cur + l_i - 1
                item_mask[b, local_i] = True
                if mode == "link" and local_i >= nl_b:
                    item_sides[b, local_i] = 1
                cur += l_i
            if hints_list and b < len(hints_list) and hints_list[b]:
                is_sym_signed_cache = True
                if mode == "signed_edge":
                    if isinstance(symmetric_signed, (list, tuple)):
                        sym_override_b = symmetric_signed[b] if b < len(symmetric_signed) else cache.get("symmetric_signed", None)
                    elif symmetric_signed is not None:
                        sym_override_b = bool(symmetric_signed)
                    else:
                        sym_override_b = cache.get("symmetric_signed", None)

                    if sym_override_b is False:
                        is_sym_signed_cache = False
                    else:
                        seen_c_hints: dict[tuple[int, int], int] = {}
                        for hi_c, hj_c, hv_c in hints_list[b]:
                            if (int(hj_c), int(hi_c)) in seen_c_hints and seen_c_hints[(int(hj_c), int(hi_c))] != int(hv_c):
                                is_sym_signed_cache = False
                                break
                            seen_c_hints[(int(hi_c), int(hj_c))] = int(hv_c)
                for hi, hj, hv in hints_list[b]:
                    if mode == "link":
                        if 0 <= hi < nl_b and 0 <= hj < nr_b:
                            jj = nl_b + hj
                            pair_hints[b, hi, jj] = int(hv)
                            pair_hints[b, jj, hi] = int(hv)
                    elif 0 <= hi < len(idxs) and 0 <= hj < len(idxs) and hi != hj:
                        pair_hints[b, hi, hj] = int(hv)
                        if mode == "same" or (mode == "signed_edge" and is_sym_signed_cache):
                            pair_hints[b, hj, hi] = int(hv)
                        elif mode == "order":
                            if hv == HINT_YES:
                                pair_hints[b, hj, hi] = HINT_NO
                            elif hv == HINT_NO:
                                pair_hints[b, hj, hi] = HINT_YES

        batch = PackedRelationalBatch(
            input_ids=input_ids,
            segment_ids=seg_ids,
            position_ids=pos_ids,
            cross_key_valid=cross_valid,
            header_pos=hdr_pos,
            item_positions=item_pos,
            item_mask=item_mask,
            item_sides=item_sides,
            pair_hints=pair_hints,
            mode_ids=mode_ids,
            n_left=n_left_list,
            n_right=n_right_list,
            link_cardinalities=card_list,
            n_truncated_headers=int(cache["n_truncated_headers"]),
            n_truncated_items=int(cache["n_truncated_items"]),
        )

        own_mask, ctx_mask, flex_ctx, scale_stats = self._attention_inputs(batch)
        eff_cross_start = split_l if self.cfg.dialable_cross_start else None

        intrinsic_out: dict[str, torch.Tensor] | None = None
        if self.intrinsic_branch is not None:
            b_idx_i = torch.arange(bsz, device=device)
            h_hdr_pre = h_split[b_idx_i, batch.header_pos]
            h_items_pre = h_split[b_idx_i[:, None], batch.item_positions]
            intrinsic_out = self.intrinsic_branch.compute_local(h_items_pre, h_hdr_pre, batch.item_mask)

        core = self._unwrap_qwen3_core()
        pos_emb = core.rotary_emb(h_split, batch.position_ids)
        (
            hidden, h_hdr, h_items, h_norm, cos_mat, phrase_out,
            z, sub_feat, direct_sub_score, w_asym_s, direct_order_hint_score,
        ) = self._run_upper_with_loops(
            h_split, pos_emb, batch, own_mask, ctx_mask, split_l,
            n_steps=n_steps,
            enable_latent_loop=enable_latent_loop,
            enable_matrix_recycle=enable_matrix_recycle,
            flex_ctx=flex_ctx,
            active_cross_start=eff_cross_start,
            scale_stats=scale_stats,
            intrinsic_out=intrinsic_out,
        )
        self._last_flex_calls = int(flex_ctx["flex_calls"][0]) if flex_ctx is not None else 0
        return self._finalize_heads(
            batch, hidden, h_hdr, h_items, h_norm, cos_mat, phrase_out,
            z, sub_feat, direct_sub_score, w_asym_s, direct_order_hint_score,
            intrinsic_out=intrinsic_out,
        )

    def _encode_pair_init(
        self,
        hidden: torch.Tensor,
        batch: PackedRelationalBatch,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor] | None,
    ]:
        bsz = hidden.shape[0]
        batch_idx = torch.arange(bsz, device=hidden.device)
        h_hdr = hidden[batch_idx, batch.header_pos].float()
        h_items = hidden[batch_idx[:, None], batch.item_positions].float()
        with torch.amp.autocast(device_type=hidden.device.type, enabled=False):
            h_norm = F.normalize(h_items, p=2, dim=-1)
            cos_mat = torch.matmul(h_norm, h_norm.transpose(1, 2))

        phrase_out: dict[str, torch.Tensor] | None = None
        if self.phrase_scorer is not None:
            phrase_out = self.phrase_scorer(hidden, batch.segment_ids, batch.item_mask)
        return h_hdr, h_items, h_norm, cos_mat, phrase_out

    def _run_pairformer(
        self,
        h_hdr: torch.Tensor,
        h_items: torch.Tensor,
        batch: PackedRelationalBatch,
        phrase_out: dict[str, torch.Tensor] | None = None,
        recycle_z0: torch.Tensor | None = None,
        intrinsic_out: dict[str, torch.Tensor] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        extra_z0 = phrase_out["phrase_to_pair"] if phrase_out is not None else None
        if recycle_z0 is not None:
            extra_z0 = recycle_z0 if extra_z0 is None else (extra_z0 + recycle_z0)
        if intrinsic_out is not None and self.intrinsic_branch is not None:
            int_z0 = self.intrinsic_branch.project_z0(intrinsic_out["z_local"], intrinsic_out.get("item_mask", batch.item_mask))
            extra_z0 = int_z0 if extra_z0 is None else (extra_z0 + int_z0)

        z, sub_feat, direct_sub_score, w_asym_s, direct_order_hint_score = self.pairformer(
            h_items=h_items,
            h_hdr=h_hdr,
            item_mask=batch.item_mask,
            item_sides=batch.item_sides,
            pair_hints=batch.pair_hints,
            mode_ids=batch.mode_ids,
            return_subspace_hints=True,
            extra_z0=extra_z0,
        )
        if intrinsic_out is not None and self.intrinsic_branch is not None:
            z = self.intrinsic_branch.fuse(z, intrinsic_out["z_local"], intrinsic_out.get("item_mask", batch.item_mask))
        return z, sub_feat, direct_sub_score, w_asym_s, direct_order_hint_score

    def forward(
        self,
        batch: PackedRelationalBatch,
        loop_steps: int = 1,
        enable_latent_loop: bool = True,
        enable_matrix_recycle: bool = True,
        active_cross_start: int | None = None,
        *,
        active_verbs: frozenset[str] | set[str] | None = None,
    ) -> dict[str, Any]:
        n_steps = max(1, int(loop_steps))
        own_mask, ctx_mask, flex_ctx, scale_stats = self._attention_inputs(batch)
        split_l = self.get_lower_cache_layer()
        early_mask = None
        if self.cfg.dialable_cross_start:
            if active_cross_start is not None:
                eff_cross_start: int | None = int(active_cross_start)
            else:
                eff_cross_start, early_mask = _resolve_dialable_cross_start(batch, split_l)
        else:
            eff_cross_start = None

        valid_lens: tuple[int, ...] | None = None
        early_flags: tuple[bool, ...] | None = None
        if self._uses_fast_dense(batch.segment_ids.device, batch.segment_ids.shape[1]):
            seq_t = batch.segment_ids.shape[1]
            pos_idx = torch.arange(seq_t, device=batch.segment_ids.device).unsqueeze(0)
            last_valid = torch.where(batch.segment_ids >= 0, pos_idx, -1).max(dim=1).values + 1
            valid_lens = tuple(int(x) for x in last_valid.tolist())
            if early_mask is not None:
                early_flags = tuple(bool(x) for x in early_mask.tolist())

        def intrinsic_from_split(h_split: torch.Tensor) -> dict[str, torch.Tensor] | None:
            if self.intrinsic_branch is None:
                return None
            if eff_cross_start is not None and eff_cross_start < split_l and early_mask is None:
                return None
            rows = torch.arange(h_split.shape[0], device=h_split.device)
            if early_mask is not None:
                rows = rows[~early_mask]
            local = self.intrinsic_branch.compute_local(
                h_split[rows[:, None], batch.item_positions[rows]],
                h_split[rows, batch.header_pos[rows]],
                batch.item_mask[rows],
            )
            if early_mask is not None:
                local = {k: v.new_zeros((h_split.shape[0], *v.shape[1:])).index_copy(0, rows, v)
                         for k, v in local.items()}
                local["item_mask"] = batch.item_mask & ~early_mask[:, None]
            return local

        h_split, pos_emb = self._run_lower_backbone(
            batch, own_mask, ctx_mask, split_l,
            flex_ctx=flex_ctx, active_cross_start=eff_cross_start, scale_stats=scale_stats,
            weave_early_cross_mask=early_mask,
            valid_lens=valid_lens, early_flags=early_flags,
        )
        intrinsic_out = intrinsic_from_split(h_split)
        (
            hidden, h_hdr, h_items, h_norm, cos_mat, phrase_out,
            z, sub_feat, direct_sub_score, w_asym_s, direct_order_hint_score,
        ) = self._run_upper_with_loops(
            h_split, pos_emb, batch, own_mask, ctx_mask, split_l,
            n_steps=n_steps,
            enable_latent_loop=enable_latent_loop,
            enable_matrix_recycle=enable_matrix_recycle,
            flex_ctx=flex_ctx,
            active_cross_start=eff_cross_start,
            scale_stats=scale_stats,
            intrinsic_out=intrinsic_out,
            valid_lens=valid_lens,
        )

        self._last_flex_calls = int(flex_ctx["flex_calls"][0]) if flex_ctx is not None else 0
        if active_verbs is None:
            return self._finalize_heads(
                batch, hidden, h_hdr, h_items, h_norm, cos_mat, phrase_out,
                z, sub_feat, direct_sub_score, w_asym_s, direct_order_hint_score,
                intrinsic_out=intrinsic_out,
            )
        return self._finalize_heads(
            batch, hidden, h_hdr, h_items, h_norm, cos_mat, phrase_out,
            z, sub_feat, direct_sub_score, w_asym_s, direct_order_hint_score,
            intrinsic_out=intrinsic_out,
            active_verbs=active_verbs,
        )

    def _finalize_heads(
        self,
        batch: PackedRelationalBatch,
        hidden: torch.Tensor,
        h_hdr: torch.Tensor,
        h_items: torch.Tensor,
        h_norm: torch.Tensor,
        cos_mat: torch.Tensor,
        phrase_out: dict[str, torch.Tensor] | None,
        z: torch.Tensor,
        sub_feat: torch.Tensor,
        direct_sub_score: torch.Tensor,
        w_asym_s: torch.Tensor,
        direct_order_hint_score: torch.Tensor,
        intrinsic_out: dict[str, torch.Tensor] | None = None,
        *,
        active_verbs: frozenset[str] | set[str] | None = None,
    ) -> dict[str, Any]:
        bsz = hidden.shape[0]
        want_all = active_verbs is None
        want_same = want_all or ("same" in active_verbs)
        want_order = want_all or ("order" in active_verbs)
        want_edge = want_all or ("edge" in active_verbs)
        want_signed = want_all or ("signed_edge" in active_verbs) or ("stance" in active_verbs)
        want_link = want_all or ("link" in active_verbs)

        n_items = cos_mat.shape[1]
        if want_same or want_link:
            pair_valid_off = (batch.item_mask[:, :, None] & batch.item_mask[:, None, :]) & (
                ~torch.eye(n_items, dtype=torch.bool, device=cos_mat.device).unsqueeze(0)
            )
            yes_m_b = pair_valid_off & (batch.pair_hints == HINT_YES)
            no_m_b = pair_valid_off & ((batch.pair_hints == HINT_NO) | (batch.pair_hints == HINT_OPPOSE))
            yes_m_c = yes_m_b.float()
            no_m_c = no_m_b.float()
            cnt_yes_c = yes_m_c.sum(dim=(1, 2))
            cnt_no_c = no_m_c.sum(dim=(1, 2))
            has_yes_c = (cnt_yes_c > 0).float()
            has_no_c = (cnt_no_c > 0).float()
            has_hints_c = ((cnt_yes_c + cnt_no_c) > 0).float()

            mu_yes_cos = (cos_mat * yes_m_c).sum(dim=(1, 2)) / cnt_yes_c.clamp(min=1.0)
            mu_no_cos = (cos_mat * no_m_c).sum(dim=(1, 2)) / cnt_no_c.clamp(min=1.0)
            delta_cos = has_yes_c * mu_yes_cos - has_no_c * mu_no_cos
            cos_hint_feats = torch.stack(
                [mu_yes_cos * has_yes_c, mu_no_cos * has_no_c, delta_cos, has_yes_c, has_no_c],
                dim=-1,
            )
            c_mod = self.hint_cos_mod(cos_hint_feats)
            same_scale_eff = self.same_cos_scale * (1.0 + has_hints_c * torch.tanh(c_mod[:, 0])).view(bsz, 1, 1)
            same_bias_eff = self.same_cos_bias + (has_hints_c * c_mod[:, 1]).view(bsz, 1, 1)
            link_scale_eff = self.link_cos_scale * (1.0 + has_hints_c * torch.tanh(c_mod[:, 2])).view(bsz, 1, 1)
            link_bias_eff = self.link_cos_bias + (has_hints_c * c_mod[:, 3]).view(bsz, 1, 1)
        else:
            same_scale_eff = same_bias_eff = link_scale_eff = link_bias_eff = None

        if want_same:
            assert same_scale_eff is not None and same_bias_eff is not None
            raw_same = self.head_same(z).squeeze(-1).float()
            sub_direct_delta = (
                self.hint_subspace_direct_scale * direct_sub_score
                + self.hint_subspace_direct_lin(sub_feat).squeeze(-1)
            ).float()
            sub_direct_delta = 0.5 * (sub_direct_delta + sub_direct_delta.transpose(1, 2))
            same_logits = (
                0.5 * (raw_same + raw_same.transpose(1, 2))
                + same_scale_eff * cos_mat
                + same_bias_eff
                + sub_direct_delta
            )
            same_probs: torch.Tensor | None = torch.sigmoid(same_logits)
        else:
            same_logits = None
            same_probs = None

        im_f = batch.item_mask.unsqueeze(-1).float()
        im_cnt = im_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        if want_order:
            raw_order = self.head_order(z).squeeze(-1).float()
            o_dir = F.normalize(
                self.order_hdr_proj(self.order_norm(h_hdr)).float()
                + self.order_hint_to_dir(w_asym_s).float(),
                p=2,
                dim=-1,
            )
            ok_raw = self.order_item_proj(self.order_norm(h_items)).float()
            if self.cfg.order_block_center:
                ok_mean = (ok_raw * im_f).sum(dim=1, keepdim=True) / im_cnt
                ok = F.normalize(ok_raw - ok_mean, p=2, dim=-1)
            else:
                ok = F.normalize(ok_raw, p=2, dim=-1)
            o_pot = torch.einsum("bd,bnd->bn", o_dir, ok)
            order_pot_diff: torch.Tensor | None = o_pot[:, :, None] - o_pot[:, None, :]
            order_logits: torch.Tensor | None = (
                0.5 * (raw_order - raw_order.transpose(1, 2))
                + self.order_direct_scale * order_pot_diff
                + self.order_hint_direct_scale * direct_order_hint_score
            )
            order_probs: torch.Tensor | None = torch.sigmoid(order_logits)

            raw_comp = self.head_comparable(z).squeeze(-1).float()
            order_comparable_logits: torch.Tensor | None = 0.5 * (raw_comp + raw_comp.transpose(1, 2))
            order_comparable_probs: torch.Tensor | None = torch.sigmoid(order_comparable_logits)

            pair_mask_f = (batch.item_mask[:, :, None] & batch.item_mask[:, None, :]).float()
            order_masked = order_logits * pair_mask_f
            n_valid = batch.item_mask.sum(dim=1).clamp(min=1).float()
            order_scores: torch.Tensor | None = order_masked.sum(dim=2) / n_valid[:, None]
            order_grad = (order_scores[:, :, None] - order_scores[:, None, :]) * pair_mask_f
            order_curl = order_masked - order_grad
            curl_ratio: torch.Tensor | None = order_curl.flatten(1).norm(dim=1) / (
                order_masked.flatten(1).norm(dim=1) + 1e-6
            )
        else:
            order_logits = order_probs = order_pot_diff = None
            order_comparable_logits = order_comparable_probs = None
            order_scores = curl_ratio = None

        if phrase_out is not None:
            tok_sim_top = phrase_out["tok_sim_top"]
            phrase_pres_delta = phrase_out["phrase_pres_logit"]
            phrase_sign_delta = phrase_out["phrase_sign_logit"]
        else:
            tok_sim_top = torch.zeros_like(cos_mat)
            phrase_pres_delta = torch.zeros_like(cos_mat)
            phrase_sign_delta = torch.zeros_like(cos_mat)

        if want_edge:
            e_cos_s, e_cos_b = self.edge_cos_film(h_hdr).float().chunk(2, dim=-1)
            edge_logits: torch.Tensor | None = (
                self.head_edge(z).squeeze(-1).float()
                + e_cos_s.view(bsz, 1, 1) * cos_mat
                + e_cos_b.view(bsz, 1, 1)
            )
            edge_probs: torch.Tensor | None = torch.sigmoid(edge_logits)
        else:
            edge_logits = edge_probs = None

        if want_signed:
            ep_cos_s, ep_cos_b = self.edge_pres_cos_film(h_hdr).float().chunk(2, dim=-1)
            edge_pres_logits: torch.Tensor | None = (
                self.head_edge_presence(z).squeeze(-1).float()
                + ep_cos_s.view(bsz, 1, 1) * cos_mat
                + ep_cos_b.view(bsz, 1, 1)
                + phrase_pres_delta
            )
            s_raw = self.stance_proj(self.stance_norm(h_items)).float()
            if self.cfg.stance_block_center:
                s_mean = (s_raw * im_f).sum(dim=1, keepdim=True) / im_cnt
                s_vec = F.normalize(s_raw - s_mean, p=2, dim=-1)
            else:
                s_vec = F.normalize(s_raw, p=2, dim=-1)
            s_gate = 1.0 + torch.tanh(self.stance_film(h_hdr).float()).unsqueeze(1)
            s_mod = F.normalize(s_vec * s_gate, p=2, dim=-1)
            stance_cos: torch.Tensor | None = torch.matmul(s_mod, s_mod.transpose(1, 2))
            edge_sign_logits: torch.Tensor | None = (
                self.head_edge_sign(z).squeeze(-1).float()
                + self.stance_scale * stance_cos
                + self.stance_bias
                + phrase_sign_delta
            )
            if intrinsic_out is not None and self.intrinsic_branch is not None:
                d_pres_int, d_sign_int = self.intrinsic_branch.compute_signed_deltas(
                    z, intrinsic_out["z_local"], intrinsic_out.get("item_mask", batch.item_mask)
                )
                edge_pres_logits = edge_pres_logits + d_pres_int
                edge_sign_logits = edge_sign_logits + d_sign_int
            p_pres = torch.sigmoid(edge_pres_logits)
            p_sup_given = torch.sigmoid(edge_sign_logits)
            signed_edge_probs: torch.Tensor | None = torch.stack(
                [p_pres * p_sup_given, p_pres * (1.0 - p_sup_given), 1.0 - p_pres],
                dim=-1,
            )
        else:
            edge_pres_logits = edge_sign_logits = stance_cos = signed_edge_probs = None

        link_outputs: list[dict[str, torch.Tensor] | None] = []
        if want_link:
            assert link_scale_eff is not None and link_bias_eff is not None
            raw_link: torch.Tensor | None = (
                self.head_link(z).squeeze(-1).float()
                + link_scale_eff * cos_mat
                + link_bias_eff
                + (self.hint_subspace_link_scale * direct_sub_score).float()
            )
            u_left_all: torch.Tensor | None = self.head_unmatched_left(h_items).squeeze(-1).float()
            u_right_all: torch.Tensor | None = self.head_unmatched_right(h_items).squeeze(-1).float()

            for b in range(bsz):
                nl, nr = batch.n_left[b], batch.n_right[b]
                if nr <= 0 or nl <= 0:
                    link_outputs.append(None)
                    continue

                card = batch.link_cardinalities[b]
                scores_lr = raw_link[b, :nl, nl : nl + nr]
                ul = u_left_all[b, :nl]
                ur = u_right_all[b, nl : nl + nr]

                if card == "1:1":
                    logw = scores_lr - ul[:, None] - ur[None, :]
                    log_p_ij, log_p_i0, log_p_0j, max_res = choo_siow_log_matching(
                        logw, n_iters=self.cfg.choo_siow_iters
                    )
                    link_outputs.append(
                        {
                            "cardinality": card,
                            "raw_scores": scores_lr,
                            "raw_net_logits": logw,
                            "nm_net_logits": self.calibrate_link_nm_logits(logw, detach_bias=True),
                            "log_p_ij": log_p_ij,
                            "log_p_unmatched_left": log_p_i0,
                            "log_p_unmatched_right": log_p_0j,
                            "p_ij": log_p_ij.exp(),
                            "p_unmatched_left": log_p_i0.exp(),
                            "p_unmatched_right": log_p_0j.exp(),
                            "max_row_residual": max_res,
                        }
                    )
                elif card == "n:1":
                    logits_with_null = torch.cat([scores_lr, ul[:, None]], dim=1)
                    log_probs = F.log_softmax(logits_with_null, dim=1)
                    link_outputs.append(
                        {
                            "cardinality": card,
                            "raw_scores": scores_lr,
                            "raw_net_logits": scores_lr - ul[:, None],
                            "nm_net_logits": self.calibrate_link_nm_logits(
                                scores_lr - ul[:, None] - ur[None, :], detach_bias=True
                            ),
                            "log_p_ij": log_probs[:, :nr],
                            "log_p_unmatched_left": log_probs[:, nr],
                            "p_ij": log_probs[:, :nr].exp(),
                            "p_unmatched_left": log_probs[:, nr].exp(),
                        }
                    )
                elif card == "n:m":
                    raw_net = scores_lr - ul[:, None] - ur[None, :]
                    net = self.calibrate_link_nm_logits(raw_net)
                    log_p_ij = F.logsigmoid(net)
                    p_ij = torch.sigmoid(net)
                    p_unm_l = (1.0 - p_ij).clamp(min=1e-7).prod(dim=1)
                    p_unm_r = (1.0 - p_ij).clamp(min=1e-7).prod(dim=0)
                    link_outputs.append(
                        {
                            "cardinality": card,
                            "raw_scores": scores_lr,
                            "raw_net_logits": raw_net,
                            "net_logits": net,
                            "log_p_ij": log_p_ij,
                            "p_ij": p_ij,
                            "p_unmatched_left": p_unm_l,
                            "p_unmatched_right": p_unm_r,
                        }
                    )
                else:
                    raise ValueError(f"Unknown link cardinality: {card!r}")
        else:
            raw_link = u_left_all = u_right_all = None
            link_outputs = [None] * bsz

        return {
            "item_embeddings": h_norm,
            "cosine_matrix": cos_mat,
            "pair_repr": z,
            "same_logits": same_logits,
            "same_probs": same_probs,
            "order_logits": order_logits,
            "order_probs": order_probs,
            "order_pot_diff": order_pot_diff,
            "order_comparable_logits": order_comparable_logits,
            "order_comparable_probs": order_comparable_probs,
            "order_scores": order_scores,
            "order_curl_ratio": curl_ratio,
            "edge_logits": edge_logits,
            "edge_probs": edge_probs,
            "edge_presence_logits": edge_pres_logits,
            "edge_sign_logits": edge_sign_logits,
            "stance_cos": stance_cos,
            "tok_sim_top": tok_sim_top,
            "phrase_aux_sign": phrase_out["phrase_aux_sign"] if phrase_out is not None else None,
            "phrase_aux_pres": phrase_out["phrase_aux_pres"] if phrase_out is not None else None,
            "intrinsic_item_mask": intrinsic_out.get("item_mask") if intrinsic_out is not None else None,
            "intrinsic_aux_same": intrinsic_out["aux_same"] if intrinsic_out is not None else None,
            "intrinsic_aux_order": intrinsic_out["aux_order"] if intrinsic_out is not None else None,
            "intrinsic_aux_pres": intrinsic_out["aux_pres"] if intrinsic_out is not None else None,
            "intrinsic_aux_sign": intrinsic_out["aux_sign"] if intrinsic_out is not None else None,
            "intrinsic_z_local": intrinsic_out["z_local"] if intrinsic_out is not None else None,
            "signed_edge_probs": signed_edge_probs,
            "link_raw_logits": raw_link,
            "link_unmatched_left": u_left_all,
            "link_unmatched_right": u_right_all,
            "link_outputs": link_outputs,
        }

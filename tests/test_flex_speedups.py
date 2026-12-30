from __future__ import annotations

import inspect
import time

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3Model

from weave.model import (
    PhrasePairCrossScorer,
    WeaveConfig,
    WeaveModel,
    _build_fast_block_masks_dense_flags,
    _build_weave_flex_ctx,
    _compute_token_scale_stats,
    _make_fast_flex_score_mod,
    _make_pair_bias_score_mod,
    _resolve_dialable_cross_start,
)
from weave.packing import PackedRelationalBatch


def test_hoisted_flex_score_mod_exact_forward_and_grad_parity_with_zero_captured_grads() -> None:
    torch.manual_seed(2026)
    bsz, h_q, seq_t, d_h, n_items = 2, 8, 96, 16, 12
    scaling = 1.0 / (d_h**0.5)

    q0 = torch.randn(bsz, h_q, seq_t, d_h, dtype=torch.float32)
    k0 = torch.randn(bsz, h_q, seq_t, d_h, dtype=torch.float32)
    v0 = torch.randn(bsz, h_q, seq_t, d_h, dtype=torch.float32)
    seg_safe = torch.randint(0, n_items + 1, (bsz, seq_t), dtype=torch.long)
    ckv = seg_safe > 0
    ltf, lkl, has_f = _compute_token_scale_stats(seg_safe, ckv, immutable_header=True, max_seg=n_items + 1)

    pgrid0 = torch.randn(bsz, n_items + 1, n_items + 1, dtype=torch.float32)
    ssmax0 = torch.randn(h_q, dtype=torch.float32) * 0.15
    lenb0 = torch.randn(h_q, dtype=torch.float32) * 0.15
    knull0 = torch.randn(h_q, 1, d_h, dtype=torch.float32) * 0.1
    ncnt0 = torch.randn(h_q, dtype=torch.float32) * 0.1
    nbias0 = torch.randn(h_q, dtype=torch.float32) * 0.1

    b_ix = torch.arange(bsz)[:, None, None, None]
    h_ix = torch.arange(h_q)[None, :, None, None]
    q_ix = torch.arange(seq_t)[None, None, :, None]
    kv_ix = torch.arange(seq_t)[None, None, None, :]

    sq = seg_safe[:, :, None]
    sk = seg_safe[:, None, :]
    is_for = (sq >= 1) & (sk != sq) & ckv[:, None, :]
    diag_fb = (~has_f[:, :, None]) & (
        torch.arange(seq_t)[None, :, None] == torch.arange(seq_t)[None, None, :]
    )
    mask_4d = (is_for | diag_fb).unsqueeze(1)

    # 1. Reference path (_make_pair_bias_score_mod with in-kernel tanh/exp)
    q_ref = q0.clone().requires_grad_(True)
    k_ref = k0.clone().requires_grad_(True)
    v_ref = v0.clone().requires_grad_(True)
    ss_ref = nn.Parameter(ssmax0.clone())
    lb_ref = nn.Parameter(lenb0.clone(), requires_grad=False)
    pg_ref = pgrid0.clone().requires_grad_(False)
    kn_ref = nn.Parameter(knull0.clone())

    smod_ref = _make_pair_bias_score_mod(seg_safe, pg_ref, ss_ref, lb_ref, ltf, lkl)
    raw_ref = torch.matmul(q_ref, k_ref.transpose(-2, -1)) * scaling
    mod_ref = smod_ref(raw_ref, b_ix, h_ix, q_ix, kv_ix).masked_fill(~mask_4d, -1e9)
    lse_ref = torch.logsumexp(mod_ref, dim=-1)
    o_f_ref = torch.matmul(F.softmax(mod_ref, dim=-1), v_ref)
    s0_ref = (q_ref * kn_ref.unsqueeze(0)).sum(dim=-1) * scaling
    mult_ref = torch.exp(1.5 * torch.tanh(ss_ref.view(1, -1, 1) * ltf[:, None, :] / 1.5))
    s0_ref = s0_ref * mult_ref + ncnt0.view(1, -1, 1) * ltf[:, None, :] - nbias0.view(1, -1, 1)
    ctx_ref = o_f_ref * (torch.sigmoid(lse_ref - s0_ref) * has_f[:, None, :].float()).unsqueeze(-1)
    (ctx_ref**2).sum().backward()

    # 2. Hoisted O(T) Q-prescaled path (_make_fast_flex_score_mod)
    q_fast = q0.clone().requires_grad_(True)
    k_fast = k0.clone().requires_grad_(True)
    v_fast = v0.clone().requires_grad_(True)
    ss_fast = nn.Parameter(ssmax0.clone())
    lb_fast = nn.Parameter(lenb0.clone(), requires_grad=False)
    kn_fast = nn.Parameter(knull0.clone())

    log_tf = ltf[:, None, :]
    log_kl = lkl[:, None, :]
    s0_fast = (q_fast.float() * kn_fast.float().unsqueeze(0)).sum(dim=-1) * scaling
    mult_q = torch.exp(1.5 * torch.tanh(ss_fast.float().view(1, -1, 1) * log_tf / 1.5))
    q_ctx = (q_fast.float() * mult_q.unsqueeze(-1)).to(q_fast.dtype)
    s0_fast = s0_fast * mult_q + ncnt0.view(1, -1, 1) * log_tf - nbias0.view(1, -1, 1)
    lb_kv = (lb_fast.float().view(1, -1, 1) * log_kl).to(q_fast.dtype).contiguous()
    smod_fast = _make_fast_flex_score_mod(seg_safe, pg_ref, lb_kv)
    assert smod_fast is not None

    cvars = inspect.getclosurevars(smod_fast).nonlocals
    captured_grad_tensors = [
        name for name, val in cvars.items() if isinstance(val, torch.Tensor) and val.requires_grad
    ]
    assert captured_grad_tensors == [], f"Expected 0 captured requires_grad tensors, got {captured_grad_tensors}"

    raw_fast = torch.matmul(q_ctx, k_fast.transpose(-2, -1)) * scaling
    mod_fast = smod_fast(raw_fast, b_ix, h_ix, q_ix, kv_ix).masked_fill(~mask_4d, -1e9)
    lse_fast = torch.logsumexp(mod_fast, dim=-1)
    o_f_fast = torch.matmul(F.softmax(mod_fast, dim=-1), v_fast)
    ctx_fast = o_f_fast * (torch.sigmoid(lse_fast - s0_fast) * has_f[:, None, :].float()).unsqueeze(-1)
    (ctx_fast**2).sum().backward()

    assert torch.allclose(ctx_ref, ctx_fast, atol=1e-5)
    assert torch.allclose(q_ref.grad, q_fast.grad, atol=1e-5)
    assert torch.allclose(k_ref.grad, k_fast.grad, atol=1e-5)
    assert torch.allclose(v_ref.grad, v_fast.grad, atol=1e-5)
    assert torch.allclose(ss_ref.grad, ss_fast.grad, atol=1e-5)
    assert torch.allclose(kn_ref.grad, kn_fast.grad, atol=1e-5)


@pytest.mark.parametrize("immutable_header", [True, False])
@pytest.mark.parametrize("seq_len", [96, 512, 2300, 4096, 8500])
def test_sparse_overlap_block_masks_zero_bit_diff(immutable_header: bool, seq_len: int) -> None:
    rng = np.random.default_rng(1234 + seq_len + int(immutable_header))
    bsz = 2
    blk_sz = 128
    n_qb = (seq_len + blk_sz - 1) // blk_sz
    q_pad = n_qb * blk_sz
    full_sum = blk_sz * blk_sz

    seg_np = np.full((bsz, seq_len), -1, dtype=np.int64)
    ckv_np = np.zeros((bsz, seq_len), dtype=bool)
    for b in range(bsz):
        h_l = int(rng.integers(6, min(160, max(7, seq_len // 3))))
        seg_np[b, :h_l] = 0
        cur = h_l
        seg_id = 1
        valid_lim = seq_len - int(rng.integers(0, min(350, max(1, seq_len // 4))))
        while cur < valid_lim:
            il = int(rng.choice([1, 5, 42, 73, 128, 215]))
            end = min(valid_lim, cur + il)
            seg_np[b, cur:end] = seg_id
            ckv_np[b, cur:end] = True
            cur = end
            seg_id += 1

    seg_ids = torch.from_numpy(seg_np)
    cross_valid = torch.from_numpy(ckv_np)
    _, _, has_foreign = _compute_token_scale_stats(seg_ids, cross_valid, immutable_header=immutable_header)
    min_q_seg = 1 if immutable_header else 0
    k_idx_all = torch.arange(seq_len)[None, None, :]

    def _ref_flags(row_fn):
        p_ch, f_ch = [], []
        for qb0 in range(0, n_qb, 8):
            qb1 = min(n_qb, qb0 + 8)
            q0 = qb0 * blk_sz
            q1_v = min(seq_len, qb1 * blk_sz)
            q1_p = min(q_pad, qb1 * blk_sz)
            mc = row_fn(q0, q1_v)
            if q1_p > q1_v or q_pad > seq_len:
                mc = F.pad(mc, (0, q_pad - seq_len, 0, q1_p - q1_v), value=False)
            bs = mc.view(bsz, 1, qb1 - qb0, blk_sz, n_qb, blk_sz).sum(dim=(3, 5))
            f_ch.append((bs == full_sum).to(torch.int8))
            p_ch.append(((bs > 0) & (bs < full_sum)).to(torch.int8))
        return torch.cat(p_ch, dim=2), torch.cat(f_ch, dim=2)

    t0 = time.perf_counter()
    ref_own_p, ref_own_f = _ref_flags(
        lambda q0, q1: (
            (
                ((seg_ids[:, None, :] >= 0) & ((seg_ids[:, q0:q1, None] == seg_ids[:, None, :]) | (seg_ids[:, None, :] == 0)))
                & (k_idx_all <= torch.arange(q0, q1)[None, :, None])
            )
            | (k_idx_all == torch.arange(q0, q1)[None, :, None])
        )
    )
    ref_ctx_p, ref_ctx_f = _ref_flags(
        lambda q0, q1: (
            ((seg_ids[:, q0:q1, None] >= min_q_seg) & (seg_ids[:, None, :] != seg_ids[:, q0:q1, None]) & cross_valid[:, None, :])
            | ((~has_foreign[:, q0:q1, None]) & (k_idx_all == torch.arange(q0, q1)[None, :, None]))
        )
    )
    _dt_ref = time.perf_counter() - t0

    t1 = time.perf_counter()
    (fast_own_p, fast_own_f), (fast_ctx_p, fast_ctx_f) = _build_fast_block_masks_dense_flags(
        seg_ids,
        cross_valid,
        has_foreign,
        immutable_header=immutable_header,
        blk_sz=blk_sz,
    )
    _dt_fast = time.perf_counter() - t1

    assert torch.equal(ref_own_p, fast_own_p)
    assert torch.equal(ref_own_f, fast_own_f)
    assert torch.equal(ref_ctx_p, fast_ctx_p)
    assert torch.equal(ref_ctx_f, fast_ctx_f)

    flex_ctx = _build_weave_flex_ctx(seg_ids, cross_valid, immutable_header=immutable_header)
    assert flex_ctx["own_block_mask"].shape[-2:] == (seq_len, seq_len)
    assert flex_ctx["ctx_block_mask"].shape[-2:] == (seq_len, seq_len)


def test_phrase_scorer_static_kbins_dialable_cpu_check_and_active_verbs_parity() -> None:
    torch.manual_seed(99)
    scorer = PhrasePairCrossScorer(
        hidden_size=32, pair_dim=16, phrase_dim=16, num_heads=2, max_bins=12, val_dim=16, dropout=0.0
    )
    with torch.no_grad():
        scorer.to_pair.weight.normal_(0.0, 0.1)
        scorer.sign_head.weight.normal_(0.0, 0.1)
        scorer.pres_head.weight.normal_(0.0, 0.1)

    # Items have max length 4 < max_bins=12 while seq_len=40 > max_bins=12
    hidden = torch.randn(2, 40, 32)
    seg_ids = torch.full((2, 40), -1, dtype=torch.long)
    seg_ids[:, :6] = 0
    for idx in range(5):
        s = 6 + idx * 4
        seg_ids[:, s : s + 4] = idx + 1
    item_mask = torch.tensor([[True, True, True, True, True], [True, True, True, False, False]])

    scorer.train()
    out_train = scorer(hidden, seg_ids, item_mask)
    scorer.eval()
    out_eval = scorer(hidden, seg_ids, item_mask)
    for k in ("phrase_to_pair", "phrase_sign_logit", "phrase_pres_logit", "tok_sim_top"):
        assert torch.allclose(out_train[k], out_eval[k], atol=1e-6), f"Mismatch on {k}"

    # Verify _resolve_dialable_cross_start matches GPU item_mask.sum(dim=1) <= 4 across mixed batches
    def _dummy_batch(n_left: list[int], n_right: list[int]) -> PackedRelationalBatch:
        b = len(n_left)
        max_n = max(nl + nr for nl, nr in zip(n_left, n_right))
        im = torch.zeros((b, max_n), dtype=torch.bool)
        for i, (nl, nr) in enumerate(zip(n_left, n_right)):
            im[i, : nl + nr] = True
        z1 = torch.zeros((b, 8), dtype=torch.long)
        return PackedRelationalBatch(
            input_ids=z1,
            segment_ids=z1,
            position_ids=z1,
            cross_key_valid=torch.zeros((b, 8), dtype=torch.bool),
            header_pos=torch.zeros((b,), dtype=torch.long),
            item_positions=torch.zeros((b, max_n), dtype=torch.long),
            item_mask=im,
            item_sides=torch.zeros((b, max_n), dtype=torch.long),
            pair_hints=torch.zeros((b, max_n, max_n), dtype=torch.long),
            mode_ids=torch.zeros((b,), dtype=torch.long),
            n_left=n_left,
            n_right=n_right,
            link_cardinalities=["1:1"] * b,
        )

    assert _resolve_dialable_cross_start(_dummy_batch([6], [0]), 16) == (16, None)
    assert _resolve_dialable_cross_start(_dummy_batch([2], [2]), 16) == (0, None)
    eff_s, em = _resolve_dialable_cross_start(_dummy_batch([8, 2, 6], [0, 0, 0]), 16)
    assert eff_s == 0 and em is not None and em.tolist() == [False, True, False]

    # Verify active_verbs gating produces identical outputs on the requested verb
    qcfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    wcfg = WeaveConfig(hidden_size=32, pair_dim=16, num_pairformer_layers=1, dropout=0.0, cross_start_layer=2)
    model = WeaveModel(Qwen3Model(qcfg).float(), wcfg, patch_backbone=True).eval()
    model.set_attention_backend("fast_dense")

    batch = _dummy_batch([3], [3])
    batch.segment_ids = torch.tensor([[0, 0, 1, 2, 3, 4, 5, 6]], dtype=torch.long)
    batch.cross_key_valid = batch.segment_ids > 0
    batch.header_pos = torch.tensor([1], dtype=torch.long)
    batch.item_positions = torch.tensor([[2, 3, 4, 5, 6, 7]], dtype=torch.long)
    batch.item_sides = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.long)

    with torch.no_grad():
        full_out = model(batch)
        edge_only = model(batch, active_verbs=frozenset({"edge"}))
        link_only = model(batch, active_verbs=frozenset({"link"}))

    assert torch.allclose(full_out["edge_logits"], edge_only["edge_logits"], atol=1e-6)
    assert edge_only["same_logits"] is None and edge_only["order_logits"] is None and edge_only["link_outputs"] == [None]
    assert torch.allclose(full_out["link_outputs"][0]["log_p_ij"], link_only["link_outputs"][0]["log_p_ij"], atol=1e-6)
    assert link_only["edge_logits"] is None and link_only["same_logits"] is None

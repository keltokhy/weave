from __future__ import annotations

import torch
from transformers import Qwen3Config, Qwen3Model

from weave.model import WeaveConfig, WeaveModel, choo_siow_log_matching
from weave.packing import PackedRelationalBatch


def _make_batch(item_counts, item_lens, header_len=6, mode_id=3):
    bsz = len(item_counts)
    max_n = max(item_counts)
    max_t = max(header_len + sum(ls) for ls in item_lens)

    input_ids = torch.zeros((bsz, max_t), dtype=torch.long)
    segment_ids = torch.full((bsz, max_t), -1, dtype=torch.long)
    position_ids = torch.zeros((bsz, max_t), dtype=torch.long)
    cross_key_valid = torch.zeros((bsz, max_t), dtype=torch.bool)
    header_pos = torch.full((bsz,), header_len - 1, dtype=torch.long)
    item_positions = torch.zeros((bsz, max_n), dtype=torch.long)
    item_mask = torch.zeros((bsz, max_n), dtype=torch.bool)
    item_sides = torch.zeros((bsz, max_n), dtype=torch.long)
    pair_hints = torch.zeros((bsz, max_n, max_n), dtype=torch.long)
    mode_ids = torch.full((bsz,), mode_id, dtype=torch.long)

    rng = torch.Generator().manual_seed(2026)
    for b in range(bsz):
        input_ids[b, :header_len] = torch.randint(5, 100, (header_len,), generator=rng)
        segment_ids[b, :header_len] = 0
        position_ids[b, :header_len] = torch.arange(header_len)
        t = header_len
        for idx, ilen in enumerate(item_lens[b]):
            input_ids[b, t : t + ilen] = torch.randint(5, 100, (ilen,), generator=rng)
            segment_ids[b, t : t + ilen] = idx + 1
            position_ids[b, t : t + ilen] = header_len + torch.arange(ilen)
            cross_key_valid[b, t : t + ilen] = True
            item_positions[b, idx] = t + ilen - 1
            item_mask[b, idx] = True
            t += ilen

    return PackedRelationalBatch(
        input_ids=input_ids,
        segment_ids=segment_ids,
        position_ids=position_ids,
        cross_key_valid=cross_key_valid,
        header_pos=header_pos,
        item_positions=item_positions,
        item_mask=item_mask,
        item_sides=item_sides,
        pair_hints=pair_hints,
        mode_ids=mode_ids,
        n_left=item_counts,
        n_right=[0] * bsz,
        link_cardinalities=[None] * bsz,
    )


def _tiny_model():
    torch.manual_seed(7)
    qcfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    backbone = Qwen3Model(qcfg).float()
    wcfg = WeaveConfig(
        hidden_size=64,
        pair_dim=32,
        num_pairformer_layers=2,
        dropout=0.0,
        cross_start_layer=0,
        stance_block_center=False,
        exclude_diag_in_triangles=True,
        use_phrase_cross_scorer=True,
        use_evoformer_feedback=True,
        evoformer_layer=4,
        use_recurrent_loops=True,
        loop_start_layer=3,
        loop_latent_dim=32,
        use_analytic_gqa_sink=True,
        immutable_header=True,
        use_scalable_softmax=True,
        dialable_cross_start=True,
        lower_cache_layer=3,
        use_selective_witness=True,
        use_intrinsic_pair_residual=True,
        vectorized_phrase_pooling=True,
        order_block_center=False,
    )
    model = WeaveModel(backbone, wcfg, patch_backbone=True).float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(
                k in name
                for k in (
                    "weave_cross_gate",
                    "weave_ssmax_scale",
                    "weave_len_bias",
                    "weave_null_cnt",
                    "weave_null_bias",
                    "weave_null_key",
                    "bias_head",
                    "pair_bias_head",
                    "pair_z_proj",
                    "fuse",
                )
            ):
                p.uniform_(-0.25, 0.25)
    return model


def test_fast_dense_fp32_parity():
    model = _tiny_model()
    batches = [
        _make_batch([6, 6], [[5] * 6, [4] * 6]),
        _make_batch([8, 2, 6], [[7] * 8, [3, 3], [5] * 6]),
        _make_batch([1, 3], [[5], [4, 4, 4]]),
    ]
    for batch in batches:
        for k_steps, rec in ((1, False), (2, True)):
            outputs = {}
            grads = {}
            for backend in ("reference", "fast_dense"):
                model.zero_grad(set_to_none=True)
                model.train()
                model.set_attention_backend(backend, fp32_cross=(backend == "reference"))
                out = model(batch, loop_steps=k_steps, enable_latent_loop=False, enable_matrix_recycle=rec)
                loss = sum(
                    v.float().square().mean()
                    for k, v in out.items()
                    if isinstance(v, torch.Tensor) and v.requires_grad and k.endswith("logits")
                )
                loss.backward()
                outputs[backend] = {k: v.detach().clone() for k, v in out.items() if isinstance(v, torch.Tensor) and k.endswith("logits")}
                grads[backend] = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

            for k in outputs["reference"]:
                diff = (outputs["fast_dense"][k] - outputs["reference"][k]).abs().max().item()
                assert diff < 1e-4, f"fast_dense/{k} out diff={diff}"
            assert set(grads["fast_dense"].keys()) == set(grads["reference"].keys())
            for n, rg in grads["reference"].items():
                cg = grads["fast_dense"][n]
                assert torch.isfinite(cg).all()
                assert (cg - rg).abs().max().item() < 1e-3, f"fast_dense/{n} grad diff too high"


def test_permutation_equivariance_fast_and_deep():
    model = _tiny_model()
    model.eval()
    model.set_attention_backend("fast_dense")

    lens = [4, 6, 3, 5, 7]
    perm = [3, 0, 4, 1, 2]
    b1 = _make_batch([5], [lens], mode_id=2)
    hdr_len = 6
    spans = []
    t = hdr_len
    for il in lens:
        spans.append(b1.input_ids[0, t : t + il].clone())
        t += il
    perm_lens = [lens[i] for i in perm]
    b2 = _make_batch([5], [perm_lens], mode_id=2)
    b2.input_ids[0, :hdr_len] = b1.input_ids[0, :hdr_len]
    t = hdr_len
    for idx, orig_i in enumerate(perm):
        sp = spans[orig_i]
        b2.input_ids[0, t : t + len(sp)] = sp
        t += len(sp)

    p_idx = torch.tensor(perm, dtype=torch.long)
    with torch.no_grad():
        for k_steps, rec in ((1, False), (2, True)):
            o1 = model(b1, loop_steps=k_steps, enable_latent_loop=False, enable_matrix_recycle=rec)
            o2 = model(b2, loop_steps=k_steps, enable_latent_loop=False, enable_matrix_recycle=rec)
            for key in ("same_probs", "order_probs", "edge_probs"):
                m1 = o1[key][0][p_idx][:, p_idx]
                m2 = o2[key][0]
                assert (m1 - m2).abs().max().item() < 1e-4, f"Permutation error on {key} (K={k_steps})"


def test_choo_siow_1to1_marginals():
    torch.manual_seed(0)
    phi = torch.randn(6, 5)
    log_p, log_ul, log_ur, max_res = choo_siow_log_matching(phi, n_iters=30)
    p = log_p.exp()
    row_sum = p.sum(dim=-1) + log_ul.exp()
    col_sum = p.sum(dim=-2) + log_ur.exp()
    assert max_res.item() < 1e-5
    assert (row_sum - 1.0).abs().max().item() < 1e-5
    assert (col_sum - 1.0).abs().max().item() < 1e-5


def test_hint_and_contextual_upgrades_permutation_equivariance():
    torch.manual_seed(17)
    qcfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    backbone = Qwen3Model(qcfg).float()
    wcfg = WeaveConfig(
        hidden_size=64,
        pair_dim=32,
        num_pairformer_layers=2,
        dropout=0.0,
        cross_start_layer=3,
        stance_block_center=False,
        exclude_diag_in_triangles=True,
        use_phrase_cross_scorer=True,
        use_evoformer_feedback=True,
        evoformer_layer=4,
        use_recurrent_loops=True,
        loop_start_layer=3,
        loop_latent_dim=32,
        use_analytic_gqa_sink=True,
        immutable_header=True,
        use_scalable_softmax=True,
        dialable_cross_start=True,
        lower_cache_layer=3,
        use_selective_witness=True,
        use_intrinsic_pair_residual=True,
        vectorized_phrase_pooling=True,
        order_block_center=False,
    )
    model = WeaveModel(backbone, wcfg, patch_backbone=True).float().eval()
    model.set_attention_backend("fast_dense")

    lens = [4, 6, 3, 5, 7]
    perm = [3, 0, 4, 1, 2]
    b1 = _make_batch([5], [lens], mode_id=2)
    b1.pair_hints[0, 0, 1] = 1
    b1.pair_hints[0, 1, 0] = 2

    hdr_len = 6
    spans = []
    t = hdr_len
    for il in lens:
        spans.append(b1.input_ids[0, t : t + il].clone())
        t += il
    b2 = _make_batch([5], [[lens[i] for i in perm]], mode_id=2)
    b2.input_ids[0, :hdr_len] = b1.input_ids[0, :hdr_len]
    t = hdr_len
    for idx, orig_i in enumerate(perm):
        sp = spans[orig_i]
        b2.input_ids[0, t : t + len(sp)] = sp
        t += len(sp)
    inv_perm = {orig_i: new_i for new_i, orig_i in enumerate(perm)}
    b2.pair_hints[0, inv_perm[0], inv_perm[1]] = 1
    b2.pair_hints[0, inv_perm[1], inv_perm[0]] = 2

    p_idx = torch.tensor(perm, dtype=torch.long)
    with torch.no_grad():
        o1 = model(b1, loop_steps=1, enable_latent_loop=False, enable_matrix_recycle=False)
        o2 = model(b2, loop_steps=1, enable_latent_loop=False, enable_matrix_recycle=False)
        for key in ("same_probs", "order_probs", "edge_probs"):
            diff = (o1[key][0][p_idx][:, p_idx] - o2[key][0]).abs().max().item()
            assert diff < 1e-4, f"Permutation error on {key}: {diff}"


def test_flex_bucket_padding_parity_and_link_raw_net_logits():
    from weave.engine import _pad_batch_for_flex

    torch.manual_seed(23)
    qcfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    backbone = Qwen3Model(qcfg).float()
    wcfg = WeaveConfig(
        hidden_size=64,
        pair_dim=32,
        num_pairformer_layers=1,
        dropout=0.0,
        cross_start_layer=2,
        use_analytic_gqa_sink=True,
        immutable_header=True,
        use_scalable_softmax=True,
    )
    model = WeaveModel(backbone, wcfg, patch_backbone=True).float().eval()
    model.set_attention_backend("fast_dense")

    # Sequence > 512 triggers bucket padding to 1024; verify exact numerical parity.
    lens = [110, 110, 110, 110, 110]
    b_unpadded = _make_batch([5], [lens], mode_id=3)
    assert b_unpadded.input_ids.shape[1] > 512
    b_padded = _make_batch([5], [lens], mode_id=3)
    b_padded.input_ids.copy_(b_unpadded.input_ids)
    b_padded = _pad_batch_for_flex(b_padded, pad_token_id=0)
    assert b_padded.input_ids.shape[1] == 1024
    with torch.no_grad():
        o_raw = model(b_unpadded)
        o_pad = model(b_padded)
        for key in ("same_logits", "order_logits", "edge_logits"):
            diff = (o_raw[key] - o_pad[key]).abs().max().item()
            assert diff < 1e-5, f"Bucket padding drift on {key}: {diff}"

    # Verify raw_net_logits is emitted consistently across 1:1, n:1, and n:m.
    for card in ("1:1", "n:1", "n:m"):
        bl = _make_batch([5], [[6, 5, 4, 6, 5]], mode_id=1)
        bl.n_left = [2]
        bl.n_right = [3]
        bl.link_cardinalities = [card]
        bl.item_sides[0, :2] = 0
        bl.item_sides[0, 2:5] = 1
        with torch.no_grad():
            out = model(bl)
        lo = out["link_outputs"][0]
        assert lo is not None and "raw_net_logits" in lo
        ul = out["link_unmatched_left"][0, :2].float()
        ur = out["link_unmatched_right"][0, 2:5].float()
        expected = lo["raw_scores"] - ul[:, None] if card == "n:1" else lo["raw_scores"] - ul[:, None] - ur[None, :]
        assert (lo["raw_net_logits"] - expected).abs().max().item() < 1e-5



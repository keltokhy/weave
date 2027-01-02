from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as safetensors_save
from transformers import Qwen3Config, Qwen3Model

import weave
from weave import Weave
from weave.engine import (
    _aggregate_edge_tiles_preserve_nonfinite,
    _extract_signed_cal_params,
    _is_non_equivalence_same_criterion,
    _validate_calibration,
)
from weave.evidence_packing import (
    apply_evidence_preservation_to_blocks,
    compute_room_evidence_retention_stats,
    evidence_preserve_items_for_packing,
)
from weave.model import WeaveConfig, WeaveModel
from weave.packing import pack_relational_blocks
from weave.v02_modules import (
    V02_EXPORT_FORMAT_VERSION,
    V02_HEAD_BUNDLE_FILENAME,
    V02_MANIFEST_FILENAME,
    attach_v02_modules,
    compute_deployed_edge_probs,
    dag_marginal_logits_fp64,
    is_custom_weave_backbone_param,
)


# ---------------------------------------------------------------------------
# Deterministic Tiny Tokenizer & Model Builders (64-dim Qwen3Config)
# ---------------------------------------------------------------------------


class _DeterministicWordTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    vocab_size = 128

    def get_vocab(self) -> dict[str, int]:
        return {"<|endoftext|>": 1}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks: list[int] = []
        for w in str(text).split():
            if w == "<|endoftext|>":
                toks.append(1)
            else:
                h = int(hashlib.blake2b(w.encode("utf-8"), digest_size=4).hexdigest(), 16)
                toks.append(10 + (h % 100))
        return toks or [10]

    def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
        if isinstance(texts, str):
            texts = [texts]
        seqs = [self.encode(t)[:max_length] for t in texts]
        m = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), m), dtype=torch.long)
        mask = torch.zeros((len(seqs), m), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class _ReversibleWordTokenizer:
    """Bijective word-level tokenizer with `encode` and `decode` for evidence-packing checks."""

    pad_token_id = 0
    eos_token_id = 1

    def __init__(self) -> None:
        self._w2i: dict[str, int] = {"<pad>": 0, "<|endoftext|>": 1}
        self._i2w: dict[int, str] = {0: "<pad>", 1: "<|endoftext|>"}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._w2i)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks: list[int] = []
        for w in str(text).split():
            if w not in self._w2i:
                idx = len(self._w2i)
                self._w2i[w] = idx
                self._i2w[idx] = w
            toks.append(self._w2i[w])
        return toks or [0]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(self._i2w.get(int(i), "") for i in ids if not (skip_special_tokens and i in (0, 1)))


def _tiny_qwen_cfg() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )


def _tiny_weave_cfg() -> WeaveConfig:
    return WeaveConfig(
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


def _activate_all_v02_branches(model: WeaveModel, *, seed: int = 123) -> None:
    """Set non-zero gates, projections, and non-default buffers so every v0.2 branch is exercised."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not name.startswith("backbone.") or is_custom_weave_backbone_param(name):
                p.data = p.data.float()
            if is_custom_weave_backbone_param(name):
                p.normal_(0.0, 0.15, generator=g)
            elif name.endswith("latent_gate"):
                p.fill_(0.25)
        if hasattr(model, "relation_branches"):
            for idx, bname in enumerate(("role", "same", "triangle", "applicability")):
                model.relation_branches.gates[bname].fill_(0.20 + 0.05 * idx)
                getattr(model.relation_branches, bname).residual_gain.fill_(1.25 + 0.10 * idx)
            for mod in (
                model.relation_branches.role.to_pair_sym,
                model.relation_branches.role.to_pair_anti,
                model.relation_branches.role.rel_head,
                model.relation_branches.role.dir_head,
            ):
                mod.weight.normal_(0.0, 0.15, generator=g)
                if mod.bias is not None:
                    mod.bias.normal_(0.0, 0.1, generator=g)
        if hasattr(model, "v02_edge_gate"):
            model.v02_edge_gate.fill_(0.35)
            model.v02_edge_head.bi_scale.fill_(0.2)
            model.v02_edge_head.beta_prox.fill_(0.3)
        if hasattr(model, "v02_order_gate"):
            model.v02_order_gate.fill_(0.30)
            model.v02_order_head.head_tie.weight.normal_(0.0, 0.1, generator=g)
            model.v02_order_head.head_tie.bias.fill_(0.15)
        if hasattr(model, "refinement"):
            refiner = model.refinement
            refiner["depth_router"].mix_gate.fill_(0.40)
            refiner["token_features"].z0_proj.weight.normal_(0.0, 0.12, generator=g)
            refiner["token_features"].verb_skip.weight.normal_(0.0, 0.12, generator=g)
            refiner["pair_recycler"].rec_proj.weight.normal_(0.0, 0.10, generator=g)
            refiner["pair_recycler"].slow_readout.weight.normal_(0.0, 0.10, generator=g)
            refiner["pair_recycler"].base_alpha.copy_(
                torch.linspace(0.22, 0.88, refiner["pair_recycler"].base_alpha.numel())
            )
            refiner["order_projection"].raw_alpha.fill_(0.45)
        if hasattr(model, "room_density_prior"):
            model.room_density_prior.net[-1].weight.normal_(0.0, 0.12, generator=g)
            model.room_density_prior.net[-1].bias.fill_(-0.35)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _export_tiny_v02_dir(
    out_dir: Path,
    *,
    seed: int = 17,
    pair_recycles: int = 2,
    signed_cal: dict[str, Any] | None = None,
    prefix_head_keys: bool = False,
    head_dtype: torch.dtype = torch.float32,
) -> tuple[WeaveModel, dict[str, Any]]:
    """Build and export a self-contained tiny 64-dim Weave v0.2 HF artifact directory."""
    torch.manual_seed(seed)
    qcfg = _tiny_qwen_cfg()
    raw_backbone = Qwen3Model(qcfg).float()
    bb_dir = out_dir / "backbone"
    bb_dir.mkdir(parents=True, exist_ok=True)
    raw_backbone.save_pretrained(bb_dir)
    (bb_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    wcfg = _tiny_weave_cfg()
    src_model = WeaveModel(raw_backbone, wcfg, patch_backbone=True)
    arch_flags = {
        "use_relation_branches": True,
        "use_v02_edge_head": True,
        "use_hodge_order_head": True,
        "use_refinement": True,
        "use_room_density_prior": True,
        "use_v02_stance_head": True,
        "use_step_halt": True,
        "pair_recycles": int(pair_recycles),
    }
    attach_v02_modules(src_model, arch_flags)
    _activate_all_v02_branches(src_model, seed=seed + 100)
    src_model.eval()

    head_sd: dict[str, torch.Tensor] = {}
    for k, v in src_model.state_dict().items():
        if (not k.startswith("backbone.")) or is_custom_weave_backbone_param(k):
            t = v.detach().cpu().contiguous()
            if t.is_floating_point():
                t = t.to(dtype=head_dtype)
            out_k = k
            if prefix_head_keys:
                if k.startswith("backbone."):
                    out_k = "weave_model." + k.replace("backbone.", "backbone.base_model.model.", 1)
                else:
                    out_k = "weave_model." + k
            head_sd[out_k] = t

    head_path = out_dir / V02_HEAD_BUNDLE_FILENAME
    safetensors_save(head_sd, str(head_path))

    cal_rel: str | None = None
    if signed_cal is not None:
        cal_rel = "signed_calibration.json"
        (out_dir / cal_rel).write_text(json.dumps(signed_cal, indent=2, sort_keys=True), encoding="utf-8")

    sha_map = {
        p.relative_to(out_dir).as_posix(): _sha256_file(p)
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and p.name != V02_MANIFEST_FILENAME
    }
    manifest = {
        "manifest_version": 2,
        "format_version": V02_EXPORT_FORMAT_VERSION,
        "release_version": "0.2.0",
        "weave_version": "0.2",
        "backbone_merged": True,
        "backbone_dtype": "float32",
        "head_dtype": "float32",
        "architecture_flags": arch_flags,
        "weave_config": asdict(wcfg),
        "artifacts": {
            "backbone_dir": "backbone",
            "head_safetensors": V02_HEAD_BUNDLE_FILENAME,
            "signed_calibration": cal_rel,
        },
        "sha256": sha_map,
    }
    (out_dir / V02_MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return src_model, manifest


# ---------------------------------------------------------------------------
# Group 1: v0.1 Backward Compatibility & Error Contracts
# ---------------------------------------------------------------------------


def test_group1_v01_backward_compat_and_error_contracts(tmp_path: Path):
    # Legacy v0.1 FileNotFoundError contracts remain untouched
    with pytest.raises(FileNotFoundError, match="missing meta.json"):
        Weave.from_pretrained(tmp_path)

    (tmp_path / "meta.json").write_text(json.dumps({"lora_r": 16}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing weave_head.safetensors"):
        Weave.from_pretrained(tmp_path)

    safetensors_save({"dummy": torch.zeros(1)}, str(tmp_path / "weave_head.safetensors"))
    with pytest.raises(FileNotFoundError, match=r"missing lora_adapter/adapter_model\.safetensors"):
        Weave.from_pretrained(tmp_path)

    # Fresh v0.1 Weave engine defaults: is_v02=False, same() keeps equivalence clustering by default
    torch.manual_seed(7)
    bb = Qwen3Model(_tiny_qwen_cfg()).float()
    v01_model = WeaveModel(bb, _tiny_weave_cfg(), patch_backbone=True).eval()
    eng = Weave(model=v01_model, tokenizer=_DeterministicWordTokenizer(), device="cpu", max_item_tokens=64)
    assert eng.is_v02 is False

    # v0.1 same() defaults to is_equivalence=True even on a negated criterion when unspecified
    items = ["Alpha", "Beta", "Gamma"]
    r_same_v01 = eng.same(items, "Identify distinct entities", threshold=0.0)
    assert len(r_same_v01.clusters) >= 1
    assert np.allclose(np.diag(r_same_v01.matrix), 1.0)


# ---------------------------------------------------------------------------
# Group 2: v0.2 Manifest Round-Trip, Buffer Restoration, Fail-Closed Checks,
#          and Standalone 5-Verb FP32 Runtime Parity
# ---------------------------------------------------------------------------


def test_group2_v02_roundtrip_buffers_key_norm_and_fail_closed_checks(tmp_path: Path, monkeypatch):
    export_dir = tmp_path / "v02_export"
    src_model, manifest = _export_tiny_v02_dir(
        export_dir,
        seed=23,
        pair_recycles=2,
        prefix_head_keys=True,
        head_dtype=torch.bfloat16,
    )
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DeterministicWordTokenizer())

    loaded = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True)
    assert loaded.is_v02 is True
    assert loaded._v02_eval_pair_recycles == 2

    # Non-default registered buffers MUST be restored verbatim (never silently left at init defaults!)
    for idx, bname in enumerate(("role", "same", "triangle", "applicability")):
        buf = getattr(loaded.model.relation_branches, bname).residual_gain
        assert buf.dtype == torch.float32
        assert float(buf.item()) == pytest.approx(1.25 + 0.10 * idx, abs=1e-2)
    assert loaded.model.refinement["pair_recycler"].base_alpha.dtype == torch.float32
    expected_alpha = src_model.refinement["pair_recycler"].base_alpha.to(torch.bfloat16).float()
    assert torch.allclose(loaded.model.refinement["pair_recycler"].base_alpha, expected_alpha, atol=1e-6)

    # All non-backbone params, non-backbone buffers, and 6 custom backbone gate tags are FP32
    for name, p in loaded.model.named_parameters():
        if not name.startswith("backbone.") or is_custom_weave_backbone_param(name):
            assert p.dtype == torch.float32, f"Expected FP32 parameter for {name}, got {p.dtype}"
    for name, buf in loaded.model.named_buffers():
        if buf.is_floating_point() and not name.startswith("backbone."):
            assert buf.dtype == torch.float32, f"Expected FP32 buffer for {name}, got {buf.dtype}"

    # Fail-closed: wrong format_version / weave_version / backbone_merged=False
    bad_dir = tmp_path / "bad_manifest"
    _export_tiny_v02_dir(bad_dir, seed=24)
    m_path = bad_dir / V02_MANIFEST_FILENAME
    orig_m = json.loads(m_path.read_text(encoding="utf-8"))

    for mut in (
        {"format_version": "legacy_v0"},
        {"format_version": "weave_v02_hf_export_v1"},
        {"weave_version": "0.1"},
        {"backbone_merged": False},
    ):
        m_path.write_text(json.dumps({**orig_m, **mut}), encoding="utf-8")
        with pytest.raises(ValueError):
            Weave.from_pretrained(bad_dir, device="cpu", local_files_only=True)
    m_path.write_text(json.dumps(orig_m), encoding="utf-8")

    # Fail-closed: tampered SHA-256 on head bundle fails when verify_checksums=True, passes with False
    head_p = bad_dir / V02_HEAD_BUNDLE_FILENAME
    raw_bytes = head_p.read_bytes()
    bad_m = {**orig_m, "sha256": {**orig_m["sha256"], V02_HEAD_BUNDLE_FILENAME: "0" * 64}}
    m_path.write_text(json.dumps(bad_m), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        Weave.from_pretrained(bad_dir, device="cpu", local_files_only=True, verify_checksums=True)
    loaded_unverified = Weave.from_pretrained(bad_dir, device="cpu", local_files_only=True, verify_checksums=False)
    assert loaded_unverified.is_v02 is True
    m_path.write_text(json.dumps(orig_m), encoding="utf-8")
    assert head_p.read_bytes() == raw_bytes

    # Fail-closed: missing key, unexpected key, and shape mismatch in weave_v02_head.safetensors
    from safetensors.torch import load_file as st_load

    orig_head = st_load(str(head_p))
    # Missing key
    missing_head = {k: v for k, v in orig_head.items() if k != "v02_edge_gate"}
    safetensors_save(missing_head, str(head_p))
    with pytest.raises(RuntimeError, match="missing="):
        Weave.from_pretrained(bad_dir, device="cpu", local_files_only=True, verify_checksums=False)

    # Unexpected key
    unexpected_head = {**orig_head, "bogus_extra_weight": torch.zeros(2, 2)}
    safetensors_save(unexpected_head, str(head_p))
    with pytest.raises(RuntimeError, match="unexpected="):
        Weave.from_pretrained(bad_dir, device="cpu", local_files_only=True, verify_checksums=False)

    # Shape mismatch
    bad_shape_head = {**orig_head, "v02_edge_gate": torch.zeros(3)}
    safetensors_save(bad_shape_head, str(head_p))
    with pytest.raises(RuntimeError, match="shape mismatch"):
        Weave.from_pretrained(bad_dir, device="cpu", local_files_only=True, verify_checksums=False)


def test_group2_five_verb_fp32_end_to_end_and_runtime_parity(tmp_path: Path, monkeypatch):
    """Verify <1e-5 FP32 parity between public Weave methods and WeaveV02Runtime across all 5 verbs."""
    export_dir = tmp_path / "v02_parity"
    cal_cfg = {
        "graph": {"pres_temp": 1.25, "pres_bias": 0.15, "sign_temp": 0.90, "sign_bias": -0.05},
        "n2": {"pres_temp": 1.10, "pres_bias": 0.05, "sign_temp": 1.0, "sign_bias": 0.0},
    }
    _export_tiny_v02_dir(export_dir, seed=31, pair_recycles=2, signed_cal=cal_cfg)
    tok = _DeterministicWordTokenizer()
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: tok)

    pub_weave = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)
    pub_weave.max_item_tokens = 64

    items = [
        "Alpha holding company registered in Delaware",
        "Beta subsidiary operating regional transit",
        "Gamma regulatory filing amending prior clause",
        "Delta municipal report on infrastructure budget",
    ]
    left_items = items[:2]
    right_items = items[2:]
    mask4 = ~np.eye(4, dtype=bool)

    def _run_direct(blk: dict[str, Any], *, is_dag: bool = False) -> dict[str, Any]:
        packed = pack_relational_blocks(tok, [blk], max_item_tokens=64, pool_token_id=1)
        dag_t = torch.tensor([is_dag], dtype=torch.bool)
        with torch.no_grad():
            return pub_weave._v02_runtime.forward_packed_v02(
                packed,
                is_dag_flags=dag_t,
                k_bb=1,
                pair_recycles=2,
            )["final_out"]

    # 1. same
    r_same = pub_weave.same(items, "Same parent organization", calibrated=False)
    o_same = _run_direct({"mode": "same", "criterion": "Same parent organization", "items": items, "hints": []})
    p_same = o_same["same_probs"][0, :4, :4].float().cpu().numpy()
    p_same = 0.5 * (p_same + p_same.T)
    assert float(np.max(np.abs(r_same.matrix[mask4] - p_same[mask4]))) < 1e-5

    # 2. link (1:1, n:1, n:m)
    for card in ("1:1", "n:1", "n:m"):
        r_link = pub_weave.link(left_items, right_items, "Match filing", cardinality=card, calibrated=False)
        o_link = _run_direct(
            {
                "mode": "link",
                "cardinality": card,
                "criterion": "Match filing",
                "left": left_items,
                "right": right_items,
                "hints": [],
            }
        )
        p_link = o_link["link_outputs"][0]["p_ij"].float().cpu().numpy()
        assert float(np.max(np.abs(r_link.matrix - p_link))) < 1e-5

    # 3. order
    r_ord = pub_weave.order(items, "Higher priority", mode="fast")
    o_ord = _run_direct({"mode": "order", "criterion": "Higher priority", "items": items, "hints": []})
    p_ord = o_ord["order_probs"][0, :4, :4].float().cpu().numpy()
    assert float(np.max(np.abs(r_ord.matrix[mask4] - p_ord[mask4]))) < 1e-5

    # 4. edge (non-DAG and DAG)
    for dag_flag in (False, True):
        r_edge = pub_weave.edge(items, "Amends or cites", is_dag=dag_flag, calibrated=False)
        o_edge = _run_direct(
            {"mode": "edge", "criterion": "Amends or cites", "items": items, "hints": [], "is_dag": dag_flag},
            is_dag=dag_flag,
        )
        p_edge = o_edge["edge_probs"][0, :4, :4].float().cpu().numpy()
        assert float(np.max(np.abs(r_edge.matrix[mask4] - p_edge[mask4]))) < 1e-5

    # 5. stance / signed_edge (with signed_calibration.json)
    r_st = pub_weave.stance(items, "Supports or opposes", calibrated=True)
    o_st = _run_direct({"mode": "signed_edge", "criterion": "Supports or opposes", "items": items, "hints": []})
    pl = o_st["edge_presence_logits"][0, :4, :4].float().cpu().numpy()
    sl = o_st["edge_sign_logits"][0, :4, :4].float().cpu().numpy()
    pl = 0.5 * (pl + pl.T)
    sl = 0.5 * (sl + sl.T)
    p_st = pub_weave._apply_signed_calibration(pl, sl, 4, calibrated=True)
    assert float(np.max(np.abs(r_st.matrix[mask4] - p_st[mask4]))) < 1e-5


# ---------------------------------------------------------------------------
# Group 3: DAG 3-Way Softmax, Equal-Logit Tie Abstention, Tiling & Hint Conflicts
# ---------------------------------------------------------------------------


def test_group3_dag_softmax_tie_abstention_tiling_and_hint_conflicts(tmp_path: Path, monkeypatch):
    # 1. Exact 3-way DAG softmax and two-sided tie/boundary clamping in FP32 and BF16
    z_tie = torch.tensor([[0.0, 20.0, 4.0], [20.0, 0.0, -2.0], [4.0, 1.0, 0.0]], dtype=torch.float32)
    p_dag = compute_deployed_edge_probs(z_tie, is_dag=True)
    # Equal large opposing logits (20.0, 20.0) MUST strictly abstain (< 0.5 on both sides!)
    assert float(p_dag[0, 1].item()) < 0.5
    assert float(p_dag[1, 0].item()) < 0.5
    # Dominant direction (0 -> 2: 4.0 vs 4.0 tied -> < 0.5; 2 -> 1: 1.0 vs -2.0 -> exp(1)/(1+exp(1)+exp(-2)) > 0.5)
    assert float(p_dag[0, 2].item()) < 0.5 and float(p_dag[2, 0].item()) < 0.5
    expected_21 = math.exp(1.0) / (1.0 + math.exp(1.0) + math.exp(-2.0))
    assert float(p_dag[2, 1].item()) == pytest.approx(expected_21, abs=1e-6)
    assert float(p_dag[2, 1].item() + p_dag[1, 2].item()) < 1.0

    # BF16 equal-logit tie clamping
    p_dag_bf16 = compute_deployed_edge_probs(z_tie.to(torch.bfloat16), is_dag=True)
    assert float(p_dag_bf16[0, 1].item()) < 0.5 and float(p_dag_bf16[1, 0].item()) < 0.5

    # Winning entry just above 0.5 in FP64 must stay strictly > 0.5 after FP32 cast
    z_win = torch.tensor([[0.0, 1e-8], [-40.0, 0.0]], dtype=torch.float32)
    p_win = compute_deployed_edge_probs(z_win, is_dag=True)
    assert float(p_win[0, 1].item()) > 0.5

    # 2. dag_marginal_logits_fp64: z_ij - softplus(z_ji), tie clamp < 0, NaN/Inf preserved
    z_np = np.array([[0.0, 20.0, np.nan], [20.0, 0.0, -np.inf], [3.0, 2.0, 0.0]], dtype=np.float64)
    ell = dag_marginal_logits_fp64(z_np)
    assert ell[0, 1] < 0.0 and ell[1, 0] < 0.0
    assert np.isnan(ell[0, 2])
    assert ell[2, 1] == pytest.approx(2.0 - 0.0, abs=1e-9)

    # 3. _aggregate_edge_tiles_preserve_nonfinite: aggregates raw logits once, preserves NaN/Inf
    t1 = np.array([[0.0, 4.0, np.nan], [-2.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    t2 = np.array([[0.0, 2.0, 5.0], [-4.0, 0.0, np.inf], [0.0, 0.0, 0.0]], dtype=np.float64)
    z_agg, obs = _aggregate_edge_tiles_preserve_nonfinite(3, [([0, 1, 2], t1), ([0, 1, 2], t2)])
    assert obs[0, 1] and z_agg[0, 1] == pytest.approx(3.0)
    assert obs[1, 0] and z_agg[1, 0] == pytest.approx(-3.0)
    assert obs[0, 2] and np.isnan(z_agg[0, 2])
    assert obs[1, 2] and np.isposinf(z_agg[1, 2])

    # 4. End-to-end tiled DAG edge() + equal-logit tie abstention + select() + refine() + conflict guard
    export_dir = tmp_path / "v02_dag"
    _export_tiny_v02_dir(export_dir, seed=41)
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DeterministicWordTokenizer())
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)

    from weave.relation import resolve_examples

    items = [f"node_{i}" for i in range(4)]
    monkeypatch.setattr(
        eng,
        "_prepare_1side",
        lambda *a, **kw: (
            items,
            list(range(4)),
            None,
            None,
            resolve_examples(kw.get("examples"), list(range(4)), same_side=True),
            "Cites",
            [[0, 1, 2], [1, 2, 3]],
            "exact",
            1,
            False,
            False,
        ),
    )

    def _fake_dag_tile(block, **kwargs):
        assert block.get("is_dag") is True
        m = len(block["items"])
        idxs = [items.index(t) for t in block["items"]]
        z = np.full((m, m), -5.0, dtype=np.float32)
        np.fill_diagonal(z, 0.0)
        for li, gi in enumerate(idxs):
            for lj, gj in enumerate(idxs):
                if (gi, gj) in ((0, 1), (1, 0)):
                    z[li, lj] = 20.0  # exact tie -> must abstain!
                elif (gi, gj) == (1, 2):
                    z[li, lj] = 4.0  # clear winner 1 -> 2
                elif (gi, gj) == (2, 1):
                    z[li, lj] = 1.0  # dominated loser 2 -> 1
        return {"edge_logits": torch.from_numpy(z).unsqueeze(0)}, 0

    monkeypatch.setattr(eng, "_run_packed", _fake_dag_tile)
    rel = eng.edge(items, "Cites", is_dag=True, calibrated=False, threshold=0.50)
    edge_pairs = {(e["a"], e["b"]) for e in rel.edges}
    assert (0, 1) not in edge_pairs and (1, 0) not in edge_pairs
    assert (1, 2) in edge_pairs and (2, 1) not in edge_pairs
    assert rel.at(0, 1) < 0.5 and rel.at(1, 0) < 0.5
    assert rel.at(1, 2) == pytest.approx(math.exp(4.0) / (1.0 + math.exp(4.0) + math.exp(1.0)), abs=1e-4)

    # .select() preserves is_dag=True (even at low threshold=0.10, tied (0,1)/(1,0) and loser (2,1) cannot both win!)
    rel_lo = rel.select(threshold=0.10)
    lo_pairs = {(e["a"], e["b"]) for e in rel_lo.edges}
    assert (0, 1) not in lo_pairs and (1, 0) not in lo_pairs
    assert (1, 2) in lo_pairs and (2, 1) not in lo_pairs

    # DAG hard-clamp conflict guard: HINT_YES on (2, 1) forces reverse (1, 2) to 0.0
    rel_clamped = eng.edge(items, "Cites", is_dag=True, examples=[(2, 1, "yes")], hard_clamp=True, calibrated=False)
    assert rel_clamped.at(2, 1) == pytest.approx(1.0)
    assert rel_clamped.at(1, 2) == pytest.approx(0.0)
    assert not any(e["a"] == 1 and e["b"] == 2 for e in rel_clamped.edges)

    # .refine() preserves is_dag=True and forces reverse to 0.0
    rel_ref = rel.refine([(2, 1, "yes")])
    assert rel_ref.at(2, 1) == pytest.approx(1.0)
    assert rel_ref.at(1, 2) == pytest.approx(0.0)

    # Opposing positive DAG hints raise ValueError
    with pytest.raises(ValueError, match="Contradictory opposing positive DAG hints"):
        eng.edge(items, "Cites", is_dag=True, examples=[(0, 1, "yes"), (1, 0, "yes")], hard_clamp=True)


# ---------------------------------------------------------------------------
# Group 4: pair_recycles=2 + k_steps=2 Latent Loop
# ---------------------------------------------------------------------------


def test_group4_pair_recycles_2_and_k_steps_2_latent_loop(tmp_path: Path, monkeypatch):
    export_dir = tmp_path / "v02_loops"
    _export_tiny_v02_dir(export_dir, seed=53, pair_recycles=2)
    tok = _DeterministicWordTokenizer()
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: tok)
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)

    items = ["Clause A on tax", "Clause B amends A", "Clause C repeals B", "Clause D unrelated"]
    packed = pack_relational_blocks(
        tok,
        [{"mode": "edge", "criterion": "Modifies", "items": items, "hints": []}],
        max_item_tokens=64,
        pool_token_id=1,
    )

    with torch.no_grad():
        r_one_recycle = eng._v02_runtime.forward_packed_v02(packed, k_bb=1, enable_latent_loop=False, pair_recycles=1)
        r_two_recycles = eng._v02_runtime.forward_packed_v02(packed, k_bb=1, enable_latent_loop=False, pair_recycles=2)
        r_k2 = eng._v02_runtime.forward_packed_v02(packed, k_bb=2, enable_latent_loop=True, pair_recycles=2)

    assert r_one_recycle["final_out"]["pair_recycle_steps"] == 1
    assert r_two_recycles["final_out"]["pair_recycle_steps"] == 2
    assert float((r_two_recycles["final_out"]["edge_logits"] - r_one_recycle["final_out"]["edge_logits"]).abs().max().item()) > 1e-5

    assert r_k2["latent_loop_used"] is True
    assert len(r_k2["step_outputs"]) == 2
    assert len(r_k2["halt_logits"]) == 2
    assert float((r_k2["final_out"]["edge_logits"] - r_two_recycles["final_out"]["edge_logits"]).abs().max().item()) > 1e-5

    # High-level mode="deep" executes cleanly across all 5 verbs
    for rel in (
        eng.same(items, "Same", mode="deep"),
        eng.link(items[:2], items[2:], "Match", mode="deep"),
        eng.order(items, "Newer", mode="deep"),
        eng.edge(items, "Modifies", mode="deep", is_dag=True),
        eng.stance(items, "Supports or opposes", mode="deep"),
    ):
        assert rel.mode == "deep"
        assert np.all(np.isfinite(rel.matrix[~np.isnan(rel.matrix)]))


# ---------------------------------------------------------------------------
# Group 5: room_density_prior + Hook Cleanup on Exception
# ---------------------------------------------------------------------------


def test_group5_room_density_prior_and_hook_cleanup_on_exception(tmp_path: Path, monkeypatch):
    export_dir = tmp_path / "v02_density_hooks"
    _export_tiny_v02_dir(export_dir, seed=61)
    tok = _DeterministicWordTokenizer()
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: tok)
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)

    items = ["Doc 1", "Doc 2", "Doc 3", "Doc 4"]
    packed = pack_relational_blocks(
        tok,
        [{"mode": "edge", "criterion": "Cites", "items": items, "hints": []}],
        max_item_tokens=64,
        pool_token_id=1,
    )

    with torch.no_grad():
        res = eng._v02_runtime.forward_packed_v02(packed, k_bb=1, pair_recycles=2)["final_out"]
    assert "edge_z_bal" in res and "edge_b_prior" in res and "edge_z_cal" in res
    assert float(res["edge_b_prior"].abs().max().item()) > 1e-4
    assert torch.allclose(
        res["edge_z_cal"],
        res["edge_z_bal"] + res["edge_b_prior"][:, None, None],
        atol=1e-6,
    )

    # Verify depth_router forward hooks are ALWAYS cleaned up even if an upper layer raises!
    core = eng.model._unwrap_qwen3_core()
    assert all(len(layer._forward_hooks) == 0 for layer in core.layers)
    boom_layer = core.layers[-1]
    orig_fwd = boom_layer.forward

    def _raising_fwd(*args, **kwargs):
        raise RuntimeError("injected upper-layer failure")

    monkeypatch.setattr(boom_layer, "forward", _raising_fwd)
    with pytest.raises(RuntimeError, match="injected upper-layer failure"):
        eng._v02_runtime.forward_packed_v02(packed, k_bb=1, pair_recycles=1)

    # Zero leaked hooks on ANY backbone layer
    for idx, layer in enumerate(core.layers):
        assert len(layer._forward_hooks) == 0, f"Hook leaked on layer {idx}"

    # Subsequent inference recovers cleanly
    monkeypatch.setattr(boom_layer, "forward", orig_fwd)
    rel_ok = eng.edge(items, "Cites", is_dag=True)
    assert rel_ok.verb == "edge"
    assert all(len(layer._forward_hooks) == 0 for layer in core.layers)


# ---------------------------------------------------------------------------
# Group 6: evidence_preserving_packing
# ---------------------------------------------------------------------------


def test_group6_evidence_preserving_packing_unit_and_v02_wiring(tmp_path: Path, monkeypatch):
    tok = _ReversibleWordTokenizer()
    filler = " ".join(f"boilerplate_{i}" for i in range(60))
    items = [
        f"Deed A recorded at Vol. 120, p. 45 instrument 2009-4133",  # short, non-overflowing
        f"Instrument B header text {filler} save and except Vol. 120, p. 45 and 2009-4133 reserving 1/64 interest under § 42.1(b)",
        f"Instrument C header text {filler} referencing DR 231/54 and 2009-4133",
    ]
    cap = 40
    packed_items = evidence_preserve_items_for_packing(items, tok, cap, prefix_tokens=10, separator=" ... ", enabled=True)

    # Non-overflowing item 0 MUST be byte-identical
    assert packed_items[0] == items[0]
    # Overflowing items MUST fit strictly within cap and retain cross-item late evidence
    for idx in (1, 2):
        assert len(tok.encode(packed_items[idx])) <= cap
    assert "2009-4133" in packed_items[1]
    assert "Vol. 120, p. 45" in packed_items[1]
    assert "2009-4133" in packed_items[2]

    stats = compute_room_evidence_retention_stats(items, packed_items, edges=[(0, 1), (0, 2)], tokenizer=tok)
    assert stats["edge_citation_survival_rate"] == pytest.approx(1.0)
    assert stats["max_packed_tokens"] <= cap

    # apply_evidence_preservation_to_blocks preserves both 1-side and link blocks
    blks, n_comp = apply_evidence_preservation_to_blocks(
        [{"mode": "edge", "criterion": "Cites", "items": items}],
        tok,
        max_item_tokens=41,
    )
    assert n_comp == 2 and blks[0]["items"][0] == items[0]

    # Verify v0.2 _run_packed_batch applies evidence preservation while v0.1 does NOT
    export_dir = tmp_path / "v02_ev"
    _export_tiny_v02_dir(export_dir, seed=71)
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: tok)
    v02_eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, max_item_tokens=41, local_files_only=True)

    called = {"v02": 0}
    orig_apply = apply_evidence_preservation_to_blocks

    def _spy_apply(*args, **kwargs):
        called["v02"] += 1
        return orig_apply(*args, **kwargs)

    monkeypatch.setattr("weave.engine.apply_evidence_preservation_to_blocks", _spy_apply)
    v02_eng.edge(items, "Cites")
    assert called["v02"] == 1

    # v0.1 must NOT invoke evidence preservation
    v01_model = WeaveModel(Qwen3Model(_tiny_qwen_cfg()).float(), _tiny_weave_cfg(), patch_backbone=True).eval()
    v01_eng = Weave(model=v01_model, tokenizer=tok, device="cpu", max_item_tokens=41)
    v01_eng.edge(items, "Cites")
    assert called["v02"] == 1


# ---------------------------------------------------------------------------
# Group 7: v0.2 signed_calibration & Non-Equivalence `same`
# ---------------------------------------------------------------------------


def test_group7_v02_signed_calibration_and_non_equivalence_same(tmp_path: Path, monkeypatch):
    # v0.2 calibration schemas: default bucket, presence_temp/presence_scale/sign_scale, flat dict
    cal_default = _validate_calibration(
        {"default": {"presence_temp": 2.0, "presence_bias": 0.4, "sign_temp": 0.5, "sign_bias": -0.2}}
    )
    assert _extract_signed_cal_params(cal_default, is_n2=False) == pytest.approx((0.5, 0.4, 2.0, -0.2))

    cal_flat = _validate_calibration({"presence_scale": 0.75, "pres_bias": 0.2, "sign_scale": 1.25, "sign_bias": 0.1})
    assert _extract_signed_cal_params(cal_flat, is_n2=True) == pytest.approx((0.75, 0.2, 1.25, 0.1))

    # Empty n2 bucket falls back to graph bucket (preserving v0.1 fallback semantics)
    cal_empty_n2 = _validate_calibration(
        {"n2": {}, "graph": {"pres_temp": 2.0, "pres_bias": 0.5, "sign_temp": 0.5, "sign_bias": -0.25}}
    )
    assert _extract_signed_cal_params(cal_empty_n2, is_n2=True) == pytest.approx((0.5, 0.5, 2.0, -0.25))

    # Strict validation errors preserved
    with pytest.raises(ValueError, match="must be finite and > 0"):
        _validate_calibration({"default": {"presence_temp": 0.0}})
    with pytest.raises(ValueError, match="must be finite and > 0"):
        _validate_calibration({"presence_scale": -1.0})
    with pytest.raises(ValueError, match="must be finite"):
        _validate_calibration({"graph": {"pres_bias": float("nan")}})
    with pytest.raises(ValueError, match="no recognized buckets"):
        _validate_calibration({"unknown_bucket": {"foo": 1.0}})

    # End-to-end loading of v0.2 checkpoint with flat signed_calibration.json
    export_dir = tmp_path / "v02_cal_same"
    _export_tiny_v02_dir(export_dir, seed=83, signed_cal={"default": {"presence_scale": 0.5, "pres_bias": 2.0, "sign_scale": 1.0, "sign_bias": 0.0}})
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DeterministicWordTokenizer())
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)

    items = ["Alpha entity", "Beta entity", "Gamma entity"]
    st_cal = eng.stance(items, "Supports or opposes", calibrated=True)
    st_raw = eng.stance(items, "Supports or opposes", calibrated=False)
    mask3 = ~np.eye(3, dtype=bool)
    p_pres_cal = float((st_cal.matrix[:, :, 0] + st_cal.matrix[:, :, 1])[mask3].mean())
    p_pres_raw = float((st_raw.matrix[:, :, 0] + st_raw.matrix[:, :, 1])[mask3].mean())
    assert p_pres_cal > p_pres_raw

    # Non-equivalence criterion detector & automatic inference on v0.2
    assert _is_non_equivalence_same_criterion("Identify distinct entities") is True
    assert _is_non_equivalence_same_criterion("Same corporate operating entity") is False

    # Inject non-transitive probabilities: (0,1)=0.9, (1,2)=0.9, (0,2)=0.1
    def _fake_same_non_trans(block, **kwargs):
        p = np.array([[1.0, 0.9, 0.1], [0.9, 1.0, 0.9], [0.1, 0.9, 1.0]], dtype=np.float32)
        return {"same_probs": torch.from_numpy(p).unsqueeze(0)}, 0

    monkeypatch.setattr(eng, "_run_packed", _fake_same_non_trans)
    r_noneq = eng.same(items, "Identify distinct entities", threshold=0.50, calibrated=False)
    assert r_noneq.clusters == []
    assert np.allclose(np.diag(r_noneq.matrix), 0.0)
    assert {(p["a"], p["b"]) for p in r_noneq.pairs} == {(0, 1), (1, 2)}

    # .select() and .refine() preserve is_equivalence=False
    r_noneq_sel = r_noneq.select(threshold=0.50)
    assert r_noneq_sel.clusters == []
    r_noneq_ref = r_noneq.refine([(0, 2, "no")])
    assert r_noneq_ref.clusters == []

    # Explicit override is_equivalence=True restores clustering even on negated text
    r_equiv_override = eng.same(items, "Identify distinct entities", is_equivalence=True, threshold=0.50, calibrated=False)
    assert len(r_equiv_override.clusters) >= 1
    assert np.allclose(np.diag(r_equiv_override.matrix), 1.0)


# ---------------------------------------------------------------------------
# Group 8: weave.__all__ & v0.2 Permutation Equivariance
# ---------------------------------------------------------------------------


def test_group8_public_exports_and_v02_permutation_equivariance(tmp_path: Path, monkeypatch):
    assert set(weave.__all__) == {"__version__", "Weave", "Relation", "Plan", "Index"}

    export_dir = tmp_path / "v02_perm"
    _export_tiny_v02_dir(export_dir, seed=97, pair_recycles=2)
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DeterministicWordTokenizer())
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)

    items = [
        "Filing one establishing primary mineral lease",
        "Filing two assigning partial override royalty",
        "Filing three releasing northern tract rights",
        "Filing four recording independent easement",
    ]
    perm = [2, 0, 3, 1]
    perm_items = [items[i] for i in perm]
    ix = np.ix_(perm, perm)

    # same
    s1 = eng.same(items, "Same lease chain", calibrated=False).matrix
    s2 = eng.same(perm_items, "Same lease chain", calibrated=False).matrix
    assert float(np.max(np.abs(s1[ix] - s2))) < 1e-4

    # order
    o1 = eng.order(items, "Earlier recording date").matrix
    o2 = eng.order(perm_items, "Earlier recording date").matrix
    assert float(np.max(np.abs(o1[ix] - o2))) < 1e-4

    # edge (both non-DAG and DAG)
    for dag_flag in (False, True):
        e1 = eng.edge(items, "Derived from", is_dag=dag_flag, calibrated=False).matrix
        e2 = eng.edge(perm_items, "Derived from", is_dag=dag_flag, calibrated=False).matrix
        off = ~np.eye(len(items), dtype=bool)
        assert float(np.max(np.abs(e1[ix][off] - e2[off]))) < 1e-4

    # stance
    st1 = eng.stance(items, "Supports or opposes", calibrated=False).matrix
    st2 = eng.stance(perm_items, "Supports or opposes", calibrated=False).matrix
    off = ~np.eye(len(items), dtype=bool)
    assert float(np.max(np.abs(st1[ix][off] - st2[off]))) < 1e-4

    # link (permute left and right independently)
    l_perm = [1, 0]
    r_perm = [1, 0]
    lk1 = eng.link(items[:2], items[2:], "Matches filing", cardinality="1:1", calibrated=False).matrix
    lk2 = eng.link([items[i] for i in l_perm], [items[2 + j] for j in r_perm], "Matches filing", cardinality="1:1", calibrated=False).matrix
    assert float(np.max(np.abs(lk1[np.ix_(l_perm, r_perm)] - lk2))) < 1e-4


# ---------------------------------------------------------------------------
# Runtime, Packaging & Cross-Backend Regression Tests
# ---------------------------------------------------------------------------


def test_hf_snapshot_blob_symlinks_allowed_local_rejected(tmp_path: Path, monkeypatch):
    src_dir = tmp_path / "src_export"
    _export_tiny_v02_dir(src_dir, seed=109)

    # Build a standard HF Hub cache layout: hub/models--acme--weave-v02/{blobs,snapshots/<rev>}
    repo_cache = tmp_path / "hub" / "models--acme--weave-v02"
    blobs_dir = repo_cache / "blobs"
    snap_dir = repo_cache / "snapshots" / "0123456789abcdef"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    for src_fp in sorted(src_dir.rglob("*")):
        if not src_fp.is_file():
            continue
        rel = src_fp.relative_to(src_dir)
        digest = _sha256_file(src_fp)
        blob_fp = blobs_dir / digest
        blob_fp.write_bytes(src_fp.read_bytes())
        link_fp = snap_dir / rel
        link_fp.parent.mkdir(parents=True, exist_ok=True)
        # Relative symlink matching HF snapshot_download (../../blobs/<sha> or ../../../blobs/<sha>)
        rel_target = Path(*([".."] * (len(rel.parts) + 1))) / "blobs" / digest
        link_fp.symlink_to(rel_target)

    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DeterministicWordTokenizer())
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kw: str(snap_dir))

    # 1. Loading via HF repo ID (snapshot_download) succeeds with full SHA-256 verification
    eng = Weave.from_pretrained("acme/weave-v02", device="cpu", dtype=torch.float32, verify_checksums=True)
    assert eng.is_v02 is True
    r = eng.edge(["Deed A", "Deed B", "Deed C"], "Derived from", is_dag=True, calibrated=False)
    assert r.matrix.shape == (3, 3)

    # 2. Loading the same symlinked directory directly as a local path (not snapshot_download) MUST fail closed
    with pytest.raises(ValueError, match="Symlink alias forbidden"):
        Weave.from_pretrained(snap_dir, device="cpu", dtype=torch.float32, verify_checksums=True)

    # 3. Even under snapshot_download, a leaf symlink escaping outside blobs/ MUST fail closed
    outside_file = tmp_path / "outside.safetensors"
    outside_file.write_bytes((src_dir / V02_HEAD_BUNDLE_FILENAME).read_bytes())
    bad_leaf_snap = repo_cache / "snapshots" / "bad_leaf_rev"
    bad_leaf_snap.mkdir(parents=True, exist_ok=True)
    for src_fp in sorted(src_dir.rglob("*")):
        if not src_fp.is_file():
            continue
        rel = src_fp.relative_to(src_dir)
        link_fp = bad_leaf_snap / rel
        link_fp.parent.mkdir(parents=True, exist_ok=True)
        if rel.as_posix() == V02_HEAD_BUNDLE_FILENAME:
            link_fp.symlink_to(outside_file)
        else:
            digest = _sha256_file(src_fp)
            link_fp.symlink_to(blobs_dir / digest)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kw: str(bad_leaf_snap))
    with pytest.raises(ValueError, match="outside HF blobs cache"):
        Weave.from_pretrained("acme/weave-v02-bad-leaf", device="cpu", dtype=torch.float32, verify_checksums=True)

    # 4. Even under snapshot_download, a directory symlink (e.g. backbone -> ...) MUST fail closed
    bad_dir_snap = repo_cache / "snapshots" / "bad_dir_rev"
    bad_dir_snap.mkdir(parents=True, exist_ok=True)
    (bad_dir_snap / V02_MANIFEST_FILENAME).symlink_to(blobs_dir / _sha256_file(src_dir / V02_MANIFEST_FILENAME))
    (bad_dir_snap / V02_HEAD_BUNDLE_FILENAME).symlink_to(blobs_dir / _sha256_file(src_dir / V02_HEAD_BUNDLE_FILENAME))
    (bad_dir_snap / "backbone").symlink_to(src_dir / "backbone")
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kw: str(bad_dir_snap))
    with pytest.raises(ValueError, match="Symlink alias forbidden"):
        Weave.from_pretrained("acme/weave-v02-bad-dir", device="cpu", dtype=torch.float32, verify_checksums=True)

    # 5. Tampering with a blob still fails SHA-256 verification
    head_blob = blobs_dir / _sha256_file(src_dir / V02_HEAD_BUNDLE_FILENAME)
    orig_bytes = head_blob.read_bytes()
    head_blob.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kw: str(snap_dir))
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        Weave.from_pretrained("acme/weave-v02", device="cpu", dtype=torch.float32, verify_checksums=True)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS backend not available")
def test_mps_all_five_verbs_parity(tmp_path: Path, monkeypatch):
    # Direct unit check of compute_deployed_edge_probs on MPS (including exact tie clamping)
    z_cpu = torch.tensor(
        [[[0.0, 2.5, 4.0], [-1.0, 0.0, 4.0], [-2.0, 4.0, 0.0]]],
        dtype=torch.float32,
    )
    z_mps = z_cpu.to("mps")
    for dag_flag in (False, True):
        p_cpu = compute_deployed_edge_probs(z_cpu, is_dag=dag_flag)
        p_mps = compute_deployed_edge_probs(z_mps, is_dag=dag_flag)
        assert p_mps.device.type == "mps"
        assert torch.allclose(p_mps.cpu(), p_cpu, atol=1e-6)
        if dag_flag:
            assert float(p_mps[0, 1, 2].cpu().item()) < 0.5
            assert float(p_mps[0, 2, 1].cpu().item()) < 0.5

    export_dir = tmp_path / "v02_mps"
    _export_tiny_v02_dir(export_dir, seed=113, pair_recycles=2)
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DeterministicWordTokenizer())

    eng_cpu = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)
    eng_mps = Weave.from_pretrained(export_dir, device="mps", dtype=torch.float32, local_files_only=True)

    items = [
        "Filing one establishing primary mineral lease",
        "Filing two assigning partial override royalty",
        "Filing three releasing northern tract rights",
        "Filing four recording independent easement",
    ]
    off = ~np.eye(len(items), dtype=bool)

    # 1. same
    s_cpu = eng_cpu.same(items, "Same lease chain", calibrated=False).matrix
    s_mps = eng_mps.same(items, "Same lease chain", calibrated=False).matrix
    assert float(np.max(np.abs(s_cpu - s_mps))) < 1e-3

    # 2. link
    lk_cpu = eng_cpu.link(items[:2], items[2:], "Matches filing", cardinality="1:1", calibrated=False).matrix
    lk_mps = eng_mps.link(items[:2], items[2:], "Matches filing", cardinality="1:1", calibrated=False).matrix
    assert float(np.max(np.abs(lk_cpu - lk_mps))) < 1e-3

    # 3. order
    o_cpu = eng_cpu.order(items, "Earlier recording date").matrix
    o_mps = eng_mps.order(items, "Earlier recording date").matrix
    assert float(np.max(np.abs(o_cpu - o_mps))) < 1e-3

    # 4. edge (non-DAG & DAG, plus reverse_ensemble exercise)
    for dag_flag in (False, True):
        e_cpu = eng_cpu.edge(items, "Derived from", is_dag=dag_flag, calibrated=False).matrix
        e_mps = eng_mps.edge(items, "Derived from", is_dag=dag_flag, calibrated=False).matrix
        assert float(np.max(np.abs(e_cpu[off] - e_mps[off]))) < 1e-3

    e_rev_cpu = eng_cpu.edge(items, "Derived from", is_dag=True, reverse_ensemble=True, calibrated=False).matrix
    e_rev_mps = eng_mps.edge(items, "Derived from", is_dag=True, reverse_ensemble=True, calibrated=False).matrix
    assert float(np.max(np.abs(e_rev_cpu[off] - e_rev_mps[off]))) < 1e-3

    # 5. stance
    st_cpu = eng_cpu.stance(items, "Supports or opposes", calibrated=False).matrix
    st_mps = eng_mps.stance(items, "Supports or opposes", calibrated=False).matrix
    assert float(np.max(np.abs(st_cpu[off] - st_mps[off]))) < 1e-3

    # Also verify default bfloat16 backbone on MPS runs DAG edge without float64 crash
    eng_mps_bf16 = Weave.from_pretrained(export_dir, device="mps", dtype=torch.bfloat16, local_files_only=True)
    e_bf16 = eng_mps_bf16.edge(items, "Derived from", is_dag=True, calibrated=False).matrix
    assert np.all(np.isfinite(e_bf16[off]))


def test_split_tok_and_bb_local_files_only(tmp_path: Path, monkeypatch):
    from transformers import AutoModel as RealAutoModel

    export_dir = tmp_path / "v02_no_local_tok"
    _export_tiny_v02_dir(export_dir, seed=127)

    # Remove local tokenizer file and update manifest sha256 so tokenizer falls back to remote ID
    tok_cfg = export_dir / "backbone" / "tokenizer_config.json"
    tok_cfg.unlink()
    mpath = export_dir / V02_MANIFEST_FILENAME
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["sha256"].pop("backbone/tokenizer_config.json", None)
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    orig_model_from_pretrained = RealAutoModel.from_pretrained
    recorded: list[tuple[str, Any, bool]] = []

    def _spy_tok(src, *args, **kwargs):
        recorded.append(("tok", src, bool(kwargs.get("local_files_only"))))
        return _DeterministicWordTokenizer()

    def _spy_model(src, *args, **kwargs):
        recorded.append(("bb", src, bool(kwargs.get("local_files_only"))))
        return orig_model_from_pretrained(src, *args, **kwargs)

    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", _spy_tok)
    monkeypatch.setattr("weave.engine.AutoModel.from_pretrained", _spy_model)

    # Caller allows remote fetches -> tokenizer fallback must get local_files_only=False while local backbone gets True
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=False)
    assert eng.is_v02 is True
    assert recorded == [
        ("tok", "Qwen/Qwen3-Embedding-8B", False),
        ("bb", export_dir / "backbone", True),
    ]

    # Caller passes local_files_only=True -> both must get local_files_only=True
    recorded.clear()
    Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)
    assert recorded == [
        ("tok", "Qwen/Qwen3-Embedding-8B", True),
        ("bb", export_dir / "backbone", True),
    ]


def test_v02_index_add_routes_through_v02_runtime(tmp_path: Path, monkeypatch):
    export_dir = tmp_path / "v02_index_add"
    _export_tiny_v02_dir(export_dir, seed=131, pair_recycles=2)
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DeterministicWordTokenizer())
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)

    # n_all = 6 (4 base + 2 added) falls strictly in the previously broken 4 < n_all <= 200 window
    items = [
        "Filing 1 establishing original lease",
        "Filing 2 assigning half mineral interest",
        "Filing 3 ratifying northern lease boundary",
        "Filing 4 recording surface use agreement",
        "Filing 5 releasing southern tract option",
        "Filing 6 amending royalty payment terms",
    ]
    base_items, new_items = items[:4], items[4:]
    off = ~np.eye(len(items), dtype=bool)

    for verb, crit in (
        ("same", "Same mineral lease"),
        ("order", "Earlier recording date"),
        ("edge", "Derived from"),
        ("stance", "Supports or opposes"),
    ):
        idx = eng.index(base_items, crit, verb=verb, mode="fast", threshold=0.50)
        rel_idx = idx.add(new_items)
        fn = getattr(eng, verb)
        rel_direct = fn(items, crit, mode="fast") if verb == "order" else fn(items, crit, mode="fast", threshold=0.50)
        if verb in ("edge", "stance"):
            assert float(np.max(np.abs(rel_idx.matrix[off] - rel_direct.matrix[off]))) < 1e-4
        else:
            assert float(np.max(np.abs(rel_idx.matrix - rel_direct.matrix))) < 1e-4

    # Also verify custom record IDs are preserved through index().add() on v0.2
    records = [{"doc_id": f"D{i}", "body": txt} for i, txt in enumerate(items)]
    idx_custom = eng.index(records[:4], "Derived from", verb="edge", on="body", id="doc_id", mode="fast")
    rel_custom = idx_custom.add(records[4:])
    rel_custom_direct = eng.edge(records, "Derived from", on="body", id="doc_id", mode="fast")
    assert rel_custom.ids == [f"D{i}" for i in range(6)]
    assert float(np.max(np.abs(rel_custom.matrix[off] - rel_custom_direct.matrix[off]))) < 1e-4

    # Confirm v0.2 edge scores actually differ from stale v0.1 forward_from_lower_cache
    stale_cache = eng.model.precompute_lower_item_cache(
        eng.tokenizer,
        mode="edge",
        criterion="Derived from",
        items=items,
        max_header_tokens=eng.max_header_tokens,
        max_item_tokens=eng.max_item_tokens,
        pool_token_id=eng.pool_token_id,
        batch_size=6,
        offload_cpu=False,
    )
    stale_out = eng.model.forward_from_lower_cache(
        stale_cache,
        blocks_item_indices=[list(range(6))],
        hints_list=[[]],
        loop_steps=1,
        enable_latent_loop=False,
        enable_matrix_recycle=False,
    )
    stale_probs = 1.0 / (1.0 + np.exp(-stale_out["edge_logits"][0, :6, :6].float().cpu().numpy()))
    v02_probs = eng.edge(items, "Derived from", mode="fast").matrix
    assert float(np.max(np.abs(v02_probs[off] - stale_probs[off]))) > 1e-3


def test_active_verb_head_selection_parity_k1_and_k2(tmp_path: Path, monkeypatch):
    export_dir = tmp_path / "v02_active_verb"
    _export_tiny_v02_dir(export_dir, seed=149, pair_recycles=2)
    tok = _DeterministicWordTokenizer()
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: tok)
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)

    items = [
        "Filing alpha establishing mineral lease",
        "Filing beta assigning partial override royalty",
        "Filing gamma releasing northern tract rights",
        "Filing delta recording independent easement",
    ]
    verb_specs: list[tuple[str, dict[str, Any], bool, tuple[str, ...], tuple[str, ...]]] = [
        (
            "same",
            {"mode": "same", "criterion": "Same lease chain", "items": items, "hints": []},
            False,
            ("same_logits", "same_probs"),
            ("order_logits", "edge_logits", "edge_presence_logits", "link_raw_logits", "order_projection"),
        ),
        (
            "link",
            {
                "mode": "link",
                "cardinality": "1:1",
                "criterion": "Matches filing",
                "left": items[:2],
                "right": items[2:],
                "hints": [],
            },
            False,
            ("link_raw_logits", "link_unmatched_left", "link_unmatched_right"),
            ("same_logits", "order_logits", "edge_logits", "edge_presence_logits", "order_projection"),
        ),
        (
            "order",
            {"mode": "order", "criterion": "Earlier date", "items": items, "hints": []},
            False,
            ("order_logits", "order_probs", "order_scores", "order_comparable_logits", "order_tie_logits"),
            ("same_logits", "edge_logits", "edge_presence_logits", "link_raw_logits"),
        ),
        (
            "edge",
            {"mode": "edge", "criterion": "Derived from", "items": items, "hints": [], "is_dag": True},
            True,
            ("edge_logits", "edge_z_cal", "edge_b_prior", "edge_probs"),
            ("same_logits", "order_logits", "edge_presence_logits", "link_raw_logits", "order_projection"),
        ),
        (
            "signed_edge",
            {"mode": "signed_edge", "criterion": "Supports or opposes", "items": items, "hints": []},
            False,
            ("edge_presence_logits", "edge_sign_logits", "signed_edge_probs", "v02_stance_z_pol", "v02_stance_z_top"),
            ("same_logits", "order_logits", "edge_logits", "link_raw_logits", "order_projection"),
        ),
    ]

    for verb, blk, is_dag, check_keys, skipped_keys in verb_specs:
        packed = pack_relational_blocks(tok, [blk], max_item_tokens=64, pool_token_id=1)
        dag_t = torch.tensor([is_dag], dtype=torch.bool)
        for k_bb in (1, 2):
            with torch.no_grad():
                full_out = eng._v02_runtime.forward_packed_v02(
                    packed,
                    is_dag_flags=dag_t,
                    k_bb=k_bb,
                    enable_latent_loop=(k_bb > 1),
                    enable_matrix_recycle=True,
                    pair_recycles=2,
                    active_verb=None,
                    compute_cross_verb_heads=True,
                )["final_out"]
                act_out = eng._v02_runtime.forward_packed_v02(
                    packed,
                    is_dag_flags=dag_t,
                    k_bb=k_bb,
                    enable_latent_loop=(k_bb > 1),
                    enable_matrix_recycle=True,
                    pair_recycles=2,
                    active_verb=verb,
                    compute_cross_verb_heads=False,
                )["final_out"]
            for key in check_keys:
                assert act_out.get(key) is not None and full_out.get(key) is not None, f"Missing {key!r} for {verb}"
                diff = float((act_out[key].float() - full_out[key].float()).abs().max().item())
                assert diff < 1e-5, f"Parity mismatch on {verb} K={k_bb} {key}: {diff:.3e}"
            if verb == "link":
                diff_p = float(
                    (act_out["link_outputs"][0]["p_ij"].float() - full_out["link_outputs"][0]["p_ij"].float())
                    .abs()
                    .max()
                    .item()
                )
                assert diff_p < 1e-5
            for skey in skipped_keys:
                assert act_out.get(skey) is None, f"Expected unused key {skey!r} skipped for {verb}"

    # Verify public verb methods forward active_verb and compute_cross_verb_heads=False
    seen_calls: list[tuple[str | None, bool]] = []
    orig_fwd = eng._v02_runtime.forward_packed_v02

    def _spy_fwd(*args, **kwargs):
        seen_calls.append((kwargs.get("active_verb"), bool(kwargs.get("compute_cross_verb_heads"))))
        return orig_fwd(*args, **kwargs)

    monkeypatch.setattr(eng._v02_runtime, "forward_packed_v02", _spy_fwd)
    eng.same(items, "Same lease chain", calibrated=False)
    eng.link(items[:2], items[2:], "Matches filing", calibrated=False)
    eng.order(items, "Earlier date")
    eng.edge(items, "Derived from", is_dag=True, calibrated=False)
    eng.stance(items, "Supports or opposes", calibrated=False)
    assert seen_calls == [
        ("same", False),
        ("link", False),
        ("order", False),
        ("edge", False),
        ("signed_edge", False),
    ]


def test_evidence_packing_preserves_tail_after_truncated_blocking_tokenization(tmp_path: Path, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    filler_words = [f"filler_{i}" for i in range(650)]
    extra_words = [
        "Deed",
        "A",
        "B",
        "recorded",
        "at",
        "Vol.",
        "120,",
        "p.",
        "45",
        "instrument",
        "2009-4133",
        "save",
        "and",
        "except",
        "...",
        "header",
        "text",
        "tail",
        "citation",
        "Instruct:",
        "Query:",
        "Cites",
    ]
    vocab: dict[str, int] = {"<pad>": 0, "<|endoftext|>": 1, "<unk>": 2}
    for w in filler_words + extra_words:
        if w not in vocab:
            vocab[w] = len(vocab)

    raw_bt = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    raw_bt.pre_tokenizer = WhitespaceSplit()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=raw_bt,
        pad_token="<pad>",
        eos_token="<|endoftext|>",
        unk_token="<unk>",
    )

    short_doc = "Deed A recorded at Vol. 120, p. 45 instrument 2009-4133"
    long_doc = (
        "Deed B header text "
        + " ".join(filler_words[:620])
        + " tail citation save and except Vol. 120, p. 45 instrument 2009-4133"
    )
    assert len(fast_tok.encode(long_doc, add_special_tokens=False)) > 620

    # 1. Directly pollute backend_tokenizer with truncation=True, max_length=512 (matching blocking)
    _ = fast_tok([short_doc, long_doc], padding=True, truncation=True, max_length=512, return_tensors="pt")
    assert fast_tok.backend_tokenizer.truncation is not None
    assert fast_tok.backend_tokenizer.truncation["max_length"] == 512
    saved_trunc = dict(fast_tok.backend_tokenizer.truncation)
    saved_pad = dict(fast_tok.backend_tokenizer.padding)

    packed = evidence_preserve_items_for_packing(
        [short_doc, long_doc],
        fast_tok,
        item_token_caps=120,
        prefix_tokens=16,
        separator=" ... ",
        enabled=True,
    )
    assert packed[0] == short_doc
    assert "2009-4133" in packed[1]
    assert "Vol. 120, p. 45" in packed[1]
    # Prior backend truncation/padding settings must remain intact after packing
    assert fast_tok.backend_tokenizer.truncation == saved_trunc
    assert fast_tok.backend_tokenizer.padding == saved_pad
    assert len(fast_tok.encode(packed[1], add_special_tokens=False)) <= 120

    # 2. Verify encode_for_blocking does not leave mutated truncation/padding state behind
    #    and is safe under concurrent blocking + evidence packing threads
    fast_tok.backend_tokenizer.no_truncation()
    fast_tok.backend_tokenizer.no_padding()
    export_dir = tmp_path / "v02_tok_state"
    _export_tiny_v02_dir(export_dir, seed=151)
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: fast_tok)
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, max_item_tokens=128, local_files_only=True)
    eng.model._unwrap_qwen3_core().embed_tokens = torch.nn.Embedding(len(vocab) + 8, eng.model.cfg.hidden_size)
    _ = eng.encode_for_blocking([short_doc, long_doc], criterion="Cites")
    assert fast_tok.backend_tokenizer.truncation is None
    assert fast_tok.backend_tokenizer.padding is None

    import threading

    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def _blocking_worker() -> None:
        try:
            barrier.wait()
            for _ in range(15):
                eng.encode_for_blocking([short_doc, long_doc], criterion="Cites")
        except BaseException as exc:
            errors.append(exc)

    def _packing_worker() -> None:
        try:
            barrier.wait()
            for _ in range(15):
                out_p = evidence_preserve_items_for_packing(
                    [short_doc, long_doc],
                    fast_tok,
                    item_token_caps=120,
                    prefix_tokens=16,
                    separator=" ... ",
                    enabled=True,
                )
                assert "2009-4133" in out_p[1]
                assert "Vol. 120, p. 45" in out_p[1]
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_blocking_worker)
    t2 = threading.Thread(target=_packing_worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert errors == []
    assert fast_tok.backend_tokenizer.truncation is None
    assert fast_tok.backend_tokenizer.padding is None

    # 3. Very long (>4300-digit) numeric identifiers must not trigger int-to-str conversion errors
    huge_digits = "9" * 5000
    huge_doc = f"Header ID: {huge_digits} and Vol. {huge_digits}, p. {huge_digits} " + " ".join(filler_words[:200])
    packed_huge = evidence_preserve_items_for_packing(
        [short_doc, huge_doc],
        fast_tok,
        item_token_caps=60,
        prefix_tokens=10,
        separator=" ... ",
        enabled=True,
    )
    assert len(packed_huge) == 2


def test_link_decode_modes_and_refine_preserves_settings(tmp_path: Path, monkeypatch):
    from weave.engine import _solve_link_assignment

    # Direct unit tests for _solve_link_assignment across partial / full / scores
    p_low = np.array(
        [
            [0.20, 0.05, 0.10],
            [0.05, 0.15, 0.30],
            [0.10, 0.25, 0.05],
        ],
        dtype=np.float32,
    )
    p_unm = np.array([0.80, 0.80, 0.80], dtype=np.float32)

    assert _solve_link_assignment(p_low, p_unm, "1:1", 0.50, [], set(), decode="partial") == []
    assert _solve_link_assignment(p_low, p_unm, "1:1", 0.50, [], set(), decode="scores") == []

    full_11 = _solve_link_assignment(p_low, p_unm, "1:1", 0.50, [], set(), decode="full")
    assert {(i, j) for i, j, _ in full_11} == {(0, 0), (1, 2), (2, 1)}

    # Respect forbidden pairs while maximizing cardinality
    full_forbid = _solve_link_assignment(p_low, p_unm, "1:1", 0.50, [], {(0, 0)}, decode="full")
    assert len(full_forbid) == 3
    assert (0, 0) not in {(i, j) for i, j, _ in full_forbid}

    # Respect unobserved NaN support (row 2 has no observed pairs -> stays unmatched)
    p_sparse = p_low.copy()
    p_sparse[2, :] = np.nan
    p_sparse[0, 0] = np.nan
    full_sparse = _solve_link_assignment(p_sparse, p_unm, "1:1", 0.50, [], set(), decode="full")
    assert len(full_sparse) == 2
    assert all(i != 2 and (i, j) != (0, 0) for i, j, _ in full_sparse)

    # Respect forced pairs in full mode
    full_forced = _solve_link_assignment(p_low, p_unm, "1:1", 0.50, [(0, 1)], set(), decode="full")
    assert len(full_forced) == 3 and (0, 1) in {(i, j) for i, j, _ in full_forced}

    # Rectangular 1:1 (nl != nr) and n:1 full mode
    full_rect = _solve_link_assignment(p_low[:2, :], p_unm[:2], "1:1", 0.50, [], set(), decode="full")
    assert len(full_rect) == 2 and len({j for _, j, _ in full_rect}) == 2
    full_n1 = _solve_link_assignment(p_low, p_unm, "n:1", 0.50, [], {(1, 2)}, decode="full")
    assert {(i, j) for i, j, _ in full_n1} == {(0, 0), (1, 1), (2, 1)}

    with pytest.raises(ValueError, match="Unknown link decode mode"):
        _solve_link_assignment(p_low, p_unm, "1:1", 0.50, [], set(), decode="bogus")
    with pytest.raises(ValueError, match="decode='full' is only supported"):
        _solve_link_assignment(p_low, p_unm, "n:m", 0.50, [], set(), decode="full")

    # End-to-end Weave.link decode modes, .select(), and .refine() option preservation
    export_dir = tmp_path / "v02_link_decode"
    _export_tiny_v02_dir(export_dir, seed=157)
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DeterministicWordTokenizer())
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)

    left = ["Left A", "Left B", "Left C"]
    right = ["Right 1", "Right 2", "Right 3"]

    with pytest.raises(ValueError, match="decode='full' is only supported"):
        eng.link(left, right, "Match", cardinality="n:m", decode="full")

    r_scores = eng.link(left, right, "Match", cardinality="1:1", decode="scores", calibrated=False)
    assert r_scores.matches == []
    assert r_scores.unmatched_left == [0, 1, 2]
    assert r_scores.unmatched_right == [0, 1, 2]
    assert r_scores.matrix.shape == (3, 3) and np.all(np.isfinite(r_scores.matrix))
    assert r_scores.p_unmatched_left is not None and r_scores.p_unmatched_right is not None

    r_full = eng.link(
        left,
        right,
        "Match",
        cardinality="1:1",
        decode="full",
        calibrated=False,
        bidirectional=True,
        threshold=0.99,
    )
    assert len(r_full.matches) == 3
    assert len({m["a"] for m in r_full.matches}) == 3 and len({m["b"] for m in r_full.matches}) == 3

    # .select() preserves decode="full"
    r_full_sel = r_full.select(threshold=0.99)
    assert len(r_full_sel.matches) == 3

    # .refine() preserves calibrated, bidirectional, and decode settings
    recorded_kw: list[dict[str, Any]] = []
    orig_link = eng.link

    def _spy_link(*args, **kwargs):
        recorded_kw.append(dict(kwargs))
        return orig_link(*args, **kwargs)

    monkeypatch.setattr(eng, "link", _spy_link)
    r_ref = r_full.refine([(0, 0, "no")])
    assert len(recorded_kw) == 1
    assert recorded_kw[0]["calibrated"] is False
    assert recorded_kw[0]["bidirectional"] is True
    assert recorded_kw[0]["decode"] == "full"
    assert len(r_ref.matches) == 3
    assert all(not (m["a"] == 0 and m["b"] == 0) for m in r_ref.matches)


def test_v02_index_skips_unused_lower_cache(tmp_path: Path, monkeypatch):
    export_dir = tmp_path / "v02_index_nocache"
    _export_tiny_v02_dir(export_dir, seed=163)
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DeterministicWordTokenizer())
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)

    def _boom(*args, **kwargs):
        raise AssertionError("precompute_lower_item_cache must NOT be called for v0.2 index()")

    monkeypatch.setattr(eng.model, "precompute_lower_item_cache", _boom)
    items = ["Doc 1", "Doc 2", "Doc 3", "Doc 4", "Doc 5"]
    idx = eng.index(items[:4], "Derived from", verb="edge", mode="fast")
    assert idx._cache == {}
    rel = idx.add(items[4:])
    assert rel.matrix.shape == (5, 5)

    # Custom IDs on v0.2 index().add() must not leak internal wrapper keys into to_records()
    recs = [{"doc_id": f"D{i}", "body": t} for i, t in enumerate(items)]
    idx_same = eng.index(recs[:4], "Same", verb="same", on="body", id="doc_id", mode="fast")
    rel_same = idx_same.add(recs[4:])
    assert rel_same.ids == [f"D{i}" for i in range(5)]
    out_recs = rel_same.to_records()
    assert all("_weave_text" not in r and "_weave_id" not in r for r in out_recs)
    assert [r["id"] for r in out_recs] == [f"D{i}" for i in range(5)]


def test_version_bump_and_cli_v02_doctor_and_edge_is_dag(tmp_path: Path, monkeypatch, capsys):
    from weave import cli

    assert weave.__version__ == "0.2.0"
    assert set(weave.__all__) == {"__version__", "Weave", "Relation", "Plan", "Index"}
    pyproject_text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.2.0"' in pyproject_text

    # weave doctor validates declared backbone/head paths in weave_v02_manifest.json
    v02_dir = tmp_path / "v02_ckpt"
    (v02_dir / "backbone").mkdir(parents=True)
    (v02_dir / "backbone" / "config.json").write_text("{}", encoding="utf-8")
    (v02_dir / V02_HEAD_BUNDLE_FILENAME).write_bytes(b"")
    (v02_dir / "signed_calibration.json").write_text("{}", encoding="utf-8")
    cal_sha = _sha256_file(v02_dir / "signed_calibration.json")
    (v02_dir / V02_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "manifest_version": 2,
                "format_version": V02_EXPORT_FORMAT_VERSION,
                "weave_version": "0.2",
                "backbone_merged": True,
                "artifacts": {
                    "backbone_dir": "backbone",
                    "head_safetensors": V02_HEAD_BUNDLE_FILENAME,
                    "signed_calibration": "signed_calibration.json",
                },
                "sha256": {
                    "backbone/config.json": "0" * 64,
                    V02_HEAD_BUNDLE_FILENAME: "0" * 64,
                    "signed_calibration.json": cal_sha,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("WEAVE_MODEL", str(v02_dir))
    assert cli.main(["doctor"]) == 0
    doc_v02 = json.loads(capsys.readouterr().out)
    assert doc_v02["weave"] == "0.2.0"
    assert (
        "local v0.2 dir (manifest=True, verification=structural, backbone=True, head=True, calibration=True)"
        == doc_v02["WEAVE_MODEL"]
    )

    # weave doctor preserves v0.1 reporting even if a stray v0.2 head file exists without manifest
    v01_dir = tmp_path / "v01_ckpt"
    v01_dir.mkdir()
    (v01_dir / "meta.json").write_text("{}", encoding="utf-8")
    (v01_dir / "weave_head.safetensors").write_bytes(b"")
    (v01_dir / V02_HEAD_BUNDLE_FILENAME).write_bytes(b"")
    monkeypatch.setenv("WEAVE_MODEL", str(v01_dir))
    assert cli.main(["doctor"]) == 0
    doc_v01 = json.loads(capsys.readouterr().out)
    assert "local dir (meta=True, head=True, calibration=False)" == doc_v01["WEAVE_MODEL"]

    # weave edge --is-dag forwards is_dag=True cleanly
    export_dir = tmp_path / "v02_cli_edge"
    _export_tiny_v02_dir(export_dir, seed=167)
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DeterministicWordTokenizer())
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)
    monkeypatch.setattr(cli, "_load_engine", lambda args, model_id: eng)

    seen_dag: list[bool] = []
    orig_edge = eng.edge

    def _spy_edge(*args, **kwargs):
        seen_dag.append(bool(kwargs.get("is_dag")))
        return orig_edge(*args, **kwargs)

    monkeypatch.setattr(eng, "edge", _spy_edge)

    inp = tmp_path / "nodes.txt"
    inp.write_text("Node A\nNode B\nNode C\n", encoding="utf-8")
    assert cli.main(["edge", str(inp), "-c", "Cites", "--is-dag", "--format", "jsonl"]) == 0
    _ = capsys.readouterr()
    assert cli.main(["edge", str(inp), "-c", "Cites", "--format", "jsonl"]) == 0
    _ = capsys.readouterr()
    assert seen_dag == [True, False]


def test_link_partial_choo_siow_1to1_and_map_nto1():
    from weave.engine import _solve_link_assignment

    # 1:1 partial: competitive sub-0.50 candidates with positive Choo-Siow surplus MUST match at threshold=0.50
    p_comp = np.array([[0.46, 0.42], [0.42, 0.46]], dtype=np.float64)
    u_comp = np.array([0.12, 0.12], dtype=np.float64)
    res_11 = _solve_link_assignment(p_comp, u_comp, "1:1", 0.50, [], set(), decode="partial", p_unm_r=u_comp)
    assert {(i, j) for i, j, _ in res_11} == {(0, 0), (1, 1)}

    # 1:1 partial: symmetric p_unm_r participates in Choo-Siow surplus vs p_unm_r=None fallback
    p_asym = np.array([[0.30]], dtype=np.float64)
    ul_asym = np.array([0.20], dtype=np.float64)
    ur_high = np.array([0.70], dtype=np.float64)
    ur_low = np.array([0.20], dtype=np.float64)
    # sqrt(0.20 * 0.70) ~= 0.374 > 0.30 -> negative surplus -> abstain
    assert _solve_link_assignment(p_asym, ul_asym, "1:1", 0.50, [], set(), decode="partial", p_unm_r=ur_high) == []
    # sqrt(0.20 * 0.20) = 0.20 < 0.30 -> positive surplus -> match
    assert len(_solve_link_assignment(p_asym, ul_asym, "1:1", 0.50, [], set(), decode="partial", p_unm_r=ur_low)) == 1
    # p_unm_r=None fallback compares p_ij against p_unm_l -> 0.30 > 0.20 -> match
    assert len(_solve_link_assignment(p_asym, ul_asym, "1:1", 0.50, [], set(), decode="partial")) == 1

    # 1:1 partial: negative-surplus and exact-tie abstention
    p_neg = np.array([[0.15, 0.05], [0.05, 0.15]], dtype=np.float64)
    u_neg = np.array([0.80, 0.80], dtype=np.float64)
    assert _solve_link_assignment(p_neg, u_neg, "1:1", 0.50, [], set(), decode="partial", p_unm_r=u_neg) == []
    p_tie = np.array([[0.50]], dtype=np.float64)
    u_tie = np.array([0.50], dtype=np.float64)
    assert _solve_link_assignment(p_tie, u_tie, "1:1", 0.50, [], set(), decode="partial", p_unm_r=u_tie) == []

    # 1:1 partial: threshold monotonicity, threshold=0.0/1.0, forced_pairs, and forbidden
    p_mono = np.array(
        [
            [0.80, 0.05, 0.05],
            [0.05, 0.45, 0.40],
            [0.05, 0.10, 0.15],
        ],
        dtype=np.float64,
    )
    ul_mono = np.array([0.10, 0.10, 0.70], dtype=np.float64)
    ur_mono = np.array([0.10, 0.45, 0.40], dtype=np.float64)
    counts_11 = [
        len(_solve_link_assignment(p_mono, ul_mono, "1:1", t, [], set(), decode="partial", p_unm_r=ur_mono))
        for t in (0.0, 0.15, 0.50, 0.75, 0.90, 1.0)
    ]
    assert counts_11 == sorted(counts_11, reverse=True)
    assert counts_11[0] == 3
    assert counts_11[-1] == 0

    # Forced pair survives threshold=1.0; forbidden pair is excluded even at threshold=0.0
    forced_at_1 = _solve_link_assignment(p_comp, u_comp, "1:1", 1.0, [(0, 1)], set(), decode="partial", p_unm_r=u_comp)
    assert {(i, j) for i, j, _ in forced_at_1} == {(0, 1)}
    forbid_at_0 = _solve_link_assignment(p_comp, u_comp, "1:1", 0.0, [], {(0, 0), (1, 1)}, decode="partial", p_unm_r=u_comp)
    assert {(i, j) for i, j, _ in forbid_at_0} == {(0, 1), (1, 0)}

    # n:1 partial: Bayes MAP matches sub-0.50 positive margin and abstains on negative margin / tie
    p_n1 = np.array(
        [
            [0.46, 0.42],  # p_unm=0.12 -> margin > 0 -> match col 0
            [0.25, 0.20],  # p_unm=0.55 -> margin < 0 -> abstain
            [0.40, 0.20],  # p_unm=0.40 -> margin == 0 -> abstain
        ],
        dtype=np.float64,
    )
    ul_n1 = np.array([0.12, 0.55, 0.40], dtype=np.float64)
    res_n1 = _solve_link_assignment(p_n1, ul_n1, "n:1", 0.50, [], set(), decode="partial")
    assert [(i, j) for i, j, _ in res_n1] == [(0, 0)]

    # n:1 partial: threshold monotonicity, forced_pairs, forbidden, and threshold=0.0/1.0
    counts_n1 = [
        len(_solve_link_assignment(p_n1, ul_n1, "n:1", t, [], set(), decode="partial"))
        for t in (0.0, 0.20, 0.50, 0.70, 0.85, 1.0)
    ]
    assert counts_n1 == sorted(counts_n1, reverse=True)
    assert counts_n1[0] == 3
    assert counts_n1[-1] == 0
    assert [(i, j) for i, j, _ in _solve_link_assignment(p_n1, ul_n1, "n:1", 1.0, [(1, 1)], set(), decode="partial")] == [(1, 1)]
    assert [(i, j) for i, j, _ in _solve_link_assignment(p_n1, ul_n1, "n:1", 0.50, [], {(0, 0)}, decode="partial")] == [(0, 1)]

    # n:m keeps direct probability threshold cutoff unchanged
    assert _solve_link_assignment(p_comp, u_comp, "n:m", 0.50, [], set(), decode="partial") == []
    assert len(_solve_link_assignment(p_comp, u_comp, "n:m", 0.45, [], set(), decode="partial")) == 2


def test_link_partial_precision_review_large_sparse_and_numeric_ties(tmp_path: Path, monkeypatch):
    from weave.engine import _solve_link_assignment

    # 1. Precision floor contract, .review disjointness, and precision+decode="full" rejection
    export_dir = tmp_path / "v02_link_prec"
    _export_tiny_v02_dir(export_dir, seed=173)
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DeterministicWordTokenizer())
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)

    p_comp = np.array([[0.46, 0.42], [0.42, 0.46]], dtype=np.float32)
    u_comp = np.array([0.12, 0.12], dtype=np.float32)
    obs2 = np.ones((2, 2), dtype=bool)
    common_kw = dict(
        l_items=["L0", "L1"],
        r_items=["R0", "R1"],
        l_ids=[0, 1],
        r_ids=[0, 1],
        l_rows=None,
        r_rows=None,
        l_id_col=None,
        r_id_col=None,
        crit="Match",
        cardinality="1:1",
        p_mat_raw=p_comp,
        p_unm_l_raw=u_comp,
        p_unm_r_raw=u_comp,
        obs=obs2,
        cs_res=0.0,
        hints=[],
        hard_clamp=False,
        threshold=0.50,
        rooms=1,
        truncated=0,
        latency_ms=1.0,
        mode="fast",
        strategy="exact",
        refine_fn=None,
    )

    rel_open = eng._decode_link(precision=None, decode="partial", **common_kw)
    matched_open = {(m["a"], m["b"]) for m in rel_open.pairs}
    review_open = {(r["a"], r["b"]) for r in rel_open.review}
    assert matched_open == {(0, 0), (1, 1)}
    assert matched_open.isdisjoint(review_open)

    rel_prec = eng._decode_link(precision=0.95, decode="partial", **common_kw)
    assert rel_prec.pairs == []

    rel_prec_n1 = eng._decode_link(precision=0.95, decode="partial", **{**common_kw, "cardinality": "n:1"})
    assert rel_prec_n1.pairs == []

    # Qualifying 0.96 match still passes precision=0.95 cleanly
    p_hi = np.array([[0.96, 0.00], [0.00, 0.46]], dtype=np.float32)
    ul_hi = np.array([0.04, 0.54], dtype=np.float32)
    ur_hi = np.array([0.04, 0.54], dtype=np.float32)
    rel_hi = eng._decode_link(
        precision=0.95,
        decode="partial",
        **{**common_kw, "p_mat_raw": p_hi, "p_unm_l_raw": ul_hi, "p_unm_r_raw": ur_hi},
    )
    assert {(m["a"], m["b"]) for m in rel_hi.pairs} == {(0, 0)}

    # precision cannot be combined with decode="full" (via link(), _decode_link(), or select())
    with pytest.raises(ValueError, match="precision target cannot be combined with decode='full'"):
        eng.link(["L0", "L1"], ["R0", "R1"], "Match", cardinality="1:1", decode="full", precision=0.95)
    with pytest.raises(ValueError, match="precision target cannot be combined with decode='full'"):
        eng._decode_link(precision=0.95, decode="full", **common_kw)
    rel_full = eng._decode_link(precision=None, decode="full", **common_kw)
    with pytest.raises(ValueError, match="precision target cannot be combined with decode='full'"):
        rel_full.select(precision=0.95)

    # 2. 80x80 sparse matrix at threshold=0.0 must achieve maximum cardinality (80, not 79)
    n = 80
    p_sparse80 = np.full((n, n), np.nan, dtype=np.float64)
    for i in range(n):
        p_sparse80[i, i] = 1e-6
        if i + 1 < n:
            p_sparse80[i, i + 1] = 0.9
    ul_80 = np.full((n,), 0.1, dtype=np.float64)
    ur_80 = np.full((n,), 0.1, dtype=np.float64)
    ul_80[-1] = 1.0 - 1e-6
    ur_80[0] = 1.0 - 1e-6
    res_80 = _solve_link_assignment(p_sparse80, ul_80, "1:1", 0.0, [], set(), decode="partial", p_unm_r=ur_80)
    assert len(res_80) == n
    assert {(i, j) for i, j, _ in res_80} == {(i, i) for i in range(n)}

    # 3. Exact mathematical tie with FP noise (+2.22e-16) abstains; NaN marginals do not crash or poison other rows
    p_exact_tie = np.array([[0.125]], dtype=np.float64)
    ul_exact_tie = np.array([0.5], dtype=np.float64)
    ur_exact_tie = np.array([0.03125], dtype=np.float64)
    assert _solve_link_assignment(
        p_exact_tie, ul_exact_tie, "1:1", 0.50, [], set(), decode="partial", p_unm_r=ur_exact_tie
    ) == []

    p_nan_u = np.array([[0.46, 0.02], [0.02, 0.46]], dtype=np.float64)
    ul_nan = np.array([np.nan, 0.12], dtype=np.float64)
    ur_nan = np.array([np.nan, 0.12], dtype=np.float64)
    res_nan_11 = _solve_link_assignment(p_nan_u, ul_nan, "1:1", 0.50, [], set(), decode="partial", p_unm_r=ur_nan)
    assert {(i, j) for i, j, _ in res_nan_11} == {(1, 1)}
    res_nan_n1 = _solve_link_assignment(p_nan_u, ul_nan, "n:1", 0.50, [], set(), decode="partial")
    assert {(i, j) for i, j, _ in res_nan_n1} == {(1, 1)}


def test_cli_doctor_rejects_malformed_v02_manifest_header(tmp_path: Path, monkeypatch, capsys):
    from weave import cli

    v02_dir = tmp_path / "v02_bad_header"
    (v02_dir / "backbone").mkdir(parents=True)
    (v02_dir / "backbone" / "config.json").write_text("{}", encoding="utf-8")
    (v02_dir / V02_HEAD_BUNDLE_FILENAME).write_bytes(b"")

    valid_manifest: dict[str, Any] = {
        "manifest_version": 2,
        "format_version": V02_EXPORT_FORMAT_VERSION,
        "weave_version": "0.2",
        "backbone_merged": True,
        "artifacts": {
            "backbone_dir": "backbone",
            "head_safetensors": V02_HEAD_BUNDLE_FILENAME,
        },
        "sha256": {
            "backbone/config.json": "0" * 64,
            V02_HEAD_BUNDLE_FILENAME: "0" * 64,
        },
    }
    monkeypatch.setenv("WEAVE_MODEL", str(v02_dir))

    bad_cases = [
        {**valid_manifest, "format_version": "legacy_v0"},
        {**valid_manifest, "format_version": "weave_v02_hf_export_v1"},
        {**valid_manifest, "weave_version": "0.1"},
        {**valid_manifest, "backbone_merged": False},
        {k: v for k, v in valid_manifest.items() if k != "sha256"},
        {**valid_manifest, "sha256": {}},
        {**valid_manifest, "sha256": ["not-a-dict"]},
    ]
    for bad in bad_cases:
        (v02_dir / V02_MANIFEST_FILENAME).write_text(json.dumps(bad), encoding="utf-8")
        assert cli.main(["doctor"]) == 1
        out = json.loads(capsys.readouterr().out)
        assert out["WEAVE_MODEL"].startswith("local v0.2 dir (manifest=invalid:"), out["WEAVE_MODEL"]


def test_stance_focus_topics_small_cluster_neutral_guard(tmp_path: Path, monkeypatch):
    export_dir = tmp_path / "v02_focus_guard"
    _export_tiny_v02_dir(export_dir, seed=181)
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DeterministicWordTokenizer())
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)

    # Case A/B/C: 5 items where items [0, 1, 2] form a 3-item topic cluster (mc=3 <= 4).
    # - (0, 1): full-room engaged (pl=1.2 > 0, sl=4.0), crop collapses to neutral (pl=0.0 <= 0, sl=-2.0) -> preserved!
    # - (0, 2): full-room neutral (pl=-1.5 <= 0, sl=0.5), crop rescues as oppose (pl=4.0, sl=-3.5) -> rescued!
    # - (1, 2): full-room high-conf engaged (pl=5.0 > 2.0, sl=4.0), crop stays engaged (pl=1.5 > 0) & flips sign (sl=-4.0) -> full (pl_c, sl_c) applied!
    items5 = [f"stmt_{i}" for i in range(5)]

    class _FakeRel:
        def __init__(self, mat: np.ndarray) -> None:
            self.matrix = mat

    topic_mat5 = np.zeros((5, 5), dtype=np.float32)
    np.fill_diagonal(topic_mat5, 1.0)
    for i in (0, 1, 2):
        for j in (0, 1, 2):
            if i != j:
                topic_mat5[i, j] = 0.95

    monkeypatch.setattr(eng, "same", lambda *a, **kw: _FakeRel(topic_mat5))

    def _fake_run_packed_5(block, **kwargs):
        m = len(block["items"])
        pl = np.full((m, m), -4.0, dtype=np.float32)
        sl = np.zeros((m, m), dtype=np.float32)
        np.fill_diagonal(pl, 0.0)
        if m == 5:
            pl[0, 1] = pl[1, 0] = 1.2
            sl[0, 1] = sl[1, 0] = 4.0
            pl[0, 2] = pl[2, 0] = -1.5
            sl[0, 2] = sl[2, 0] = 0.5
            pl[1, 2] = pl[2, 1] = 5.0
            sl[1, 2] = sl[2, 1] = 4.0
        elif m == 3:
            pl[0, 1] = pl[1, 0] = 0.0
            sl[0, 1] = sl[1, 0] = -2.0
            pl[0, 2] = pl[2, 0] = 4.0
            sl[0, 2] = sl[2, 0] = -3.5
            pl[1, 2] = pl[2, 1] = 1.5
            sl[1, 2] = sl[2, 1] = -4.0
        return {
            "edge_presence_logits": torch.from_numpy(pl).unsqueeze(0),
            "edge_sign_logits": torch.from_numpy(sl).unsqueeze(0),
        }, 0

    monkeypatch.setattr(eng, "_run_packed", _fake_run_packed_5)
    rel = eng.stance(items5, "Supports or opposes", focus_topics=True, calibrated=False, symmetric=True)
    p01_eng = float(rel.matrix[0, 1, 0] + rel.matrix[0, 1, 1])
    assert p01_eng == pytest.approx(1.0 / (1.0 + math.exp(-1.2)), abs=1e-4)  # prevented neutral collapse
    assert float(rel.matrix[0, 1, 0]) > float(rel.matrix[0, 1, 1])  # preserved support sign

    p02_eng = float(rel.matrix[0, 2, 0] + rel.matrix[0, 2, 1])
    assert p02_eng > 0.95
    assert float(rel.matrix[0, 2, 1]) > float(rel.matrix[0, 2, 0])  # rescued oppose sign

    p12_eng = float(rel.matrix[1, 2, 0] + rel.matrix[1, 2, 1])
    assert p12_eng == pytest.approx(1.0 / (1.0 + math.exp(-1.5)), abs=1e-4)  # applied engaged crop presence
    assert float(rel.matrix[1, 2, 1]) > float(rel.matrix[1, 2, 0])  # allowed engaged polarity flip to oppose

    # Case D: larger topic cluster (mc=5 > 4 inside 6-item room) overwrites normally without guard.
    items6 = [f"stmt_{i}" for i in range(6)]
    topic_mat6 = np.zeros((6, 6), dtype=np.float32)
    np.fill_diagonal(topic_mat6, 1.0)
    for i in range(5):
        for j in range(5):
            if i != j:
                topic_mat6[i, j] = 0.95
    monkeypatch.setattr(eng, "same", lambda *a, **kw: _FakeRel(topic_mat6))

    def _fake_run_packed_6(block, **kwargs):
        m = len(block["items"])
        pl = np.full((m, m), -4.0, dtype=np.float32)
        sl = np.zeros((m, m), dtype=np.float32)
        np.fill_diagonal(pl, 0.0)
        if m == 6:
            pl[0, 1] = pl[1, 0] = 6.0
            sl[0, 1] = sl[1, 0] = 4.0
        elif m == 5:
            pl[0, 1] = pl[1, 0] = -3.0
            sl[0, 1] = sl[1, 0] = -2.0
        return {
            "edge_presence_logits": torch.from_numpy(pl).unsqueeze(0),
            "edge_sign_logits": torch.from_numpy(sl).unsqueeze(0),
        }, 0

    monkeypatch.setattr(eng, "_run_packed", _fake_run_packed_6)
    rel6 = eng.stance(items6, "Supports or opposes", focus_topics=True, calibrated=False, symmetric=True)
    assert float(rel6.matrix[0, 1, 2]) > 0.90  # neutral overwrite applied for mc=5


def test_v02_verb_calibration_stance_loading_validation_and_precision_threshold(tmp_path: Path, monkeypatch):
    from weave.engine import _validate_verb_calibration, calibrated_precision_threshold

    # 1. Validation contracts
    good_vc = {
        "same": {"temp": 1.15, "bias": -0.2},
        "link_nm": {"temp": 1.25, "bias": 0.1},
        "order": {"temp": 1.05, "bias": 0.0},
        "edge": {"temp": 1.10, "bias": 0.3},
        "stance": {"pres_temp": 3.5, "pres_bias": -0.1, "sign_temp": 2.0, "sign_bias": 0.05},
    }
    parsed = _validate_verb_calibration(good_vc)
    assert parsed["stance"]["pres_temp"] == pytest.approx(3.5)

    with pytest.raises(ValueError, match="must be finite and > 0"):
        _validate_verb_calibration({"edge": {"temp": 0.0}})
    with pytest.raises(ValueError, match="must be finite"):
        _validate_verb_calibration({"same": {"temp": 1.0, "bias": float("nan")}})
    with pytest.raises(ValueError, match="must be finite and > 0"):
        _validate_verb_calibration({"stance": {"pres_temp": -1.0}})

    # 2. Load v0.2 checkpoint with verb_calibration.json (no signed_calibration.json) and verify stance calibration
    export_dir = tmp_path / "v02_vcal"
    _export_tiny_v02_dir(export_dir, seed=191, signed_cal=None)
    vcal_path = export_dir / "verb_calibration.json"
    vcal_path.write_text(json.dumps(good_vc, indent=2), encoding="utf-8")
    m_path = export_dir / V02_MANIFEST_FILENAME
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["verb_calibration"] = "verb_calibration.json"
    manifest["sha256"]["verb_calibration.json"] = _sha256_file(vcal_path)
    m_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DeterministicWordTokenizer())
    eng = Weave.from_pretrained(export_dir, device="cpu", dtype=torch.float32, local_files_only=True)
    assert eng.signed_calibration is None
    assert eng.verb_calibration is not None

    pl = np.array([[0.0, 7.0, -7.0], [7.0, 0.0, 0.0], [-7.0, 0.0, 0.0]], dtype=np.float32)
    sl = np.array([[0.0, 4.0, -4.0], [4.0, 0.0, 0.0], [-4.0, 0.0, 0.0]], dtype=np.float32)
    p_raw = eng._apply_signed_calibration(pl, sl, 3, calibrated=False)
    p_cal = eng._apply_signed_calibration(pl, sl, 3, calibrated=True)
    # Raw logit 7.0 -> sigmoid(7.0) ~= 0.9991; calibrated with T=3.5, b=-0.1 -> sigmoid(1.9) ~= 0.8699
    assert float(p_raw[0, 1, 0] + p_raw[0, 1, 1]) == pytest.approx(1.0 / (1.0 + math.exp(-7.0)), abs=1e-5)
    assert float(p_cal[0, 1, 0] + p_cal[0, 1, 1]) == pytest.approx(1.0 / (1.0 + math.exp(-(7.0 / 3.5 - 0.1))), abs=1e-5)
    # Sign logit 4.0 -> calibrated with T=2.0, b=0.05 -> sigmoid(2.05)
    p_sign_cal = float(p_cal[0, 1, 0] / (p_cal[0, 1, 0] + p_cal[0, 1, 1]))
    assert p_sign_cal == pytest.approx(1.0 / (1.0 + math.exp(-(4.0 / 2.0 + 0.05))), abs=1e-5)

    # Also verify flat temp/bias fallback on stance key when pres_temp is omitted
    eng.verb_calibration = {"stance": {"temp": 4.0, "bias": 0.0}}
    p_flat = eng._apply_signed_calibration(pl, sl, 3, calibrated=True)
    assert float(p_flat[0, 1, 0] + p_flat[0, 1, 1]) == pytest.approx(1.0 / (1.0 + math.exp(-7.0 / 4.0)), abs=1e-5)

    # 3. calibrated_precision_threshold tie-safety and edge cases
    thr_tie, exp_tie = calibrated_precision_threshold([0.96, 0.96, 0.60], target_precision=0.95, min_threshold=0.50)
    assert thr_tie == pytest.approx(0.96)
    assert exp_tie == pytest.approx(0.96)
    thr_none, exp_none = calibrated_precision_threshold([0.85, 0.70], target_precision=0.95, min_threshold=0.50)
    assert exp_none is None and thr_none > 0.85



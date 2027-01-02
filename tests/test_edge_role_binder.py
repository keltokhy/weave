"""Unit, zero-overhead, security, and public SDK integration tests for `weave.edge_role_binder`."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save as safetensors_save_bytes
from safetensors.torch import save_file as safetensors_save_file
from transformers import AutoModel, Qwen3Config, Qwen3Model

from weave import Weave, cli
from weave.edge_role_binder import (
    ROLE_BINDER_FILENAME,
    ROLE_BINDER_SCHEMA_VERSION,
    EdgeRoleBinder,
    EdgeRoleBinderConfig,
    _RoleBinderHandle,
    blend_edge_logits,
    compute_export_parent_sha256,
    compute_role_binder_spec_sha256,
    validate_production_role_binder_config,
    validate_role_binder_descriptor,
)
from weave.model import WeaveConfig, WeaveModel
from weave.packing import pack_relational_blocks
from weave.v02_modules import (
    V02_HEAD_BUNDLE_FILENAME,
    V02_MANIFEST_FILENAME,
    attach_v02_modules,
    is_custom_weave_backbone_param,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _small_cfg(*, layer_indices: tuple[int, ...] = (2, 3, 5, 6), d_model: int = 64) -> EdgeRoleBinderConfig:
    return EdgeRoleBinderConfig(
        d_model=d_model,
        layer_indices=layer_indices,
        low_layer_count=2,
        d_bind=32,
        d_id=16,
        n_binder_layers=2,
        n_heads=4,
        d_ff=48,
        dropout=0.05,
        top_k_span=16,
        combiner_hidden=16,
        gate_hidden=16,
        gate_bias_init=0.0,
        gate_threshold=0.0,
    )


# ---------------------------------------------------------------------------
# 1. Schema, Public Surface Hygiene, Config & Profile Validation
# ---------------------------------------------------------------------------


def test_default_schema_95_tensors_and_public_api_hygiene() -> None:
    with torch.device("meta"):
        mod = EdgeRoleBinder(EdgeRoleBinderConfig())
    sd = mod.state_dict()
    assert len(sd) == 95
    assert sum(int(v.numel()) for v in sd.values()) == 16_509_144

    # Verify __init__.py stays untouched (exports only __version__, Weave, Relation, Plan, Index)
    init_src = (REPO_ROOT / "src" / "weave" / "__init__.py").read_text(encoding="utf-8")
    assert "edge_role_binder" not in init_src
    assert "EdgeRoleBinder" not in init_src

    # Verify MODEL_CARD.md and README.md attribute Apache 2.0 to Qwen3-Embedding-8B
    for doc_name in ("MODEL_CARD.md", "README.md"):
        doc_txt = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
        assert "`Qwen/Qwen3-Embedding-8B` (text-only, licensed under `CC-BY-NC-4.0`)" not in doc_txt
        assert "`Qwen/Qwen3-Embedding-8B` (`Apache 2.0`)" in doc_txt


def test_production_36_layer_config_profile_and_strict_types_validation() -> None:
    prod_bb = {"num_hidden_layers": 36, "hidden_size": 4096}
    small_bb = {"num_hidden_layers": 6, "hidden_size": 64}

    # Certified 36-layer 1-based layer taps pass
    ok_cfg = EdgeRoleBinderConfig(d_model=4096, layer_indices=(8, 16, 24, 36), low_layer_count=2)
    validate_production_role_binder_config(ok_cfg, backbone_config=prod_bb)

    # Off-by-one 0-based indices [7, 15, 23, 35] on 36-layer model MUST be rejected
    bad_zero_based = EdgeRoleBinderConfig(d_model=4096, layer_indices=(7, 15, 23, 35), low_layer_count=2)
    with pytest.raises(ValueError, match="certified 1-based layer_indices"):
        validate_production_role_binder_config(bad_zero_based, backbone_config=prod_bb)

    # Wrong low_layer_count on 36-layer model rejected
    bad_low = EdgeRoleBinderConfig(d_model=4096, layer_indices=(8, 16, 24, 36), low_layer_count=1)
    with pytest.raises(ValueError, match="low_layer_count=2"):
        validate_production_role_binder_config(bad_low, backbone_config=prod_bb)

    # Altered production architecture (1-layer / reduced heads / reduced d_bind) MUST be rejected!
    bad_1layer = EdgeRoleBinderConfig(d_model=4096, layer_indices=(8, 16, 24, 36), n_binder_layers=1)
    with pytest.raises(ValueError, match="n_binder_layers=4"):
        validate_production_role_binder_config(bad_1layer, backbone_config=prod_bb)

    bad_heads = EdgeRoleBinderConfig(d_model=4096, layer_indices=(8, 16, 24, 36), n_heads=4)
    with pytest.raises(ValueError, match="n_heads=8"):
        validate_production_role_binder_config(bad_heads, backbone_config=prod_bb)

    bad_dbind = EdgeRoleBinderConfig(d_model=4096, layer_indices=(8, 16, 24, 36), d_bind=256)
    with pytest.raises(ValueError, match="d_bind=512"):
        validate_production_role_binder_config(bad_dbind, backbone_config=prod_bb)

    # Descriptor tensor inventory mismatch on production 36-layer model rejected!
    prod_bad_inv = {
        "schema": ROLE_BINDER_SCHEMA_VERSION,
        "dtype": "float32",
        "num_tensors": 50,
        "num_elements": 1234,
        "config": ok_cfg.to_wire_config(),
        "policy": {
            "activation": "explicit",
            "profile": "native_dag_v1",
            "max_item_tokens": 256,
            "gate_threshold": 0.1,
        },
        "parent_sha256": "a" * 64,
    }
    with pytest.raises(ValueError, match="tensor inventory mismatch"):
        validate_role_binder_descriptor(prod_bad_inv, expected_parent_sha256="a" * 64, backbone_config=prod_bb)

    # Unknown execution profile rejected by descriptor validator
    base_cfg = _small_cfg(layer_indices=(1, 2, 4, 6), d_model=64)
    base_desc: dict[str, Any] = {
        "schema": ROLE_BINDER_SCHEMA_VERSION,
        "dtype": "float32",
        "num_tensors": 95,
        "num_elements": 1234,
        "config": base_cfg.to_wire_config(),
        "policy": {
            "activation": "explicit",
            "profile": "unrecognized_profile_v9",
            "max_item_tokens": 256,
            "gate_threshold": 0.1,
        },
        "parent_sha256": "a" * 64,
    }
    with pytest.raises(ValueError, match=r"Unsupported role_binder\.policy\.profile"):
        validate_role_binder_descriptor(base_desc, expected_parent_sha256="a" * 64, backbone_config=small_bb)

    # Strict type checking rejects string or bool values in wire config
    bad_str_desc = json.loads(json.dumps(base_desc))
    bad_str_desc["policy"]["profile"] = "native_dag_v1"
    bad_str_desc["config"]["d_model"] = "64"
    with pytest.raises(ValueError, match="must be.*int"):
        validate_role_binder_descriptor(bad_str_desc, expected_parent_sha256="a" * 64, backbone_config=small_bb)

    bad_bool_desc = json.loads(json.dumps(base_desc))
    bad_bool_desc["policy"]["profile"] = "native_dag_v1"
    bad_bool_desc["config"]["n_heads"] = True
    with pytest.raises(ValueError, match="must be.*int"):
        validate_role_binder_descriptor(bad_bool_desc, expected_parent_sha256="a" * 64, backbone_config=small_bb)


# ---------------------------------------------------------------------------
# 2. Hard-Gate Cutoff `g <= tau`, Strict Finiteness & Ragged Padding Invariance
# ---------------------------------------------------------------------------


def test_hard_gate_cutoff_bit_identical_and_nonfinite_safe() -> None:
    torch.manual_seed(77)
    bsz, n = 4, 5
    z_base = torch.randn(bsz, n, n, dtype=torch.float32) * 3.0
    for b in range(bsz):
        z_base[b].fill_diagonal_(-99.5)
    eye = torch.eye(n, dtype=torch.bool).unsqueeze(0)
    pair_valid = ~eye.expand(bsz, n, n)

    z_bind = torch.randn(bsz, n, n, dtype=torch.float32)
    # Gated-off rows carry NaN/+Inf/-Inf in z_bind
    z_bind[0, 0, 1] = float("nan")
    z_bind[0, 2, 3] = float("inf")
    z_bind[1, 1, 0] = float("-inf")
    z_bind[1, 3, 4] = float("nan")
    z_bind[2].fill_(float("nan"))

    g = torch.tensor([0.12, 0.30, 0.0, 0.72], dtype=torch.float32)
    # strict_finite=True is now the default!
    z_final, eff_g = blend_edge_logits(
        z_base,
        z_bind,
        g,
        pair_valid=pair_valid,
        gate_threshold=0.30,
    )
    assert eff_g.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.72])
    assert torch.isfinite(z_final).all()
    assert torch.equal(z_final[0], z_base[0])
    assert torch.equal(z_final[1], z_base[1])
    assert torch.equal(z_final[2], z_base[2])
    expected_row3 = torch.where(pair_valid[3], z_base[3] + 0.72 * (z_bind[3] - z_base[3]), z_base[3])
    assert torch.allclose(z_final[3], expected_row3, atol=0.0)
    assert torch.equal(torch.diagonal(z_final[3]), torch.full((n,), -99.5))

    # Even with gate_threshold=0.0, g == 0.0 returns exact bit-identical z_base with no 0 * NaN
    z_all_off, eff_off = blend_edge_logits(
        z_base,
        torch.full_like(z_bind, float("nan")),
        torch.zeros(bsz, dtype=torch.float32),
        pair_valid=pair_valid,
        gate_threshold=0.0,
    )
    assert torch.equal(z_all_off, z_base)
    assert float(eff_off.abs().max().item()) == 0.0

    # Active row with NaN in z_bind raises FloatingPointError by default
    z_bad = z_bind.clone()
    z_bad[3, 0, 1] = float("nan")
    with pytest.raises(FloatingPointError):
        blend_edge_logits(z_base, z_bad, g, pair_valid=pair_valid, gate_threshold=0.30)

    # Nonfinite gate itself raises FloatingPointError by default (never silently treats NaN gate as off!)
    g_nan = torch.tensor([0.12, float("nan"), 0.0, 0.72], dtype=torch.float32)
    with pytest.raises(FloatingPointError, match="Non-finite gate"):
        blend_edge_logits(z_base, torch.zeros_like(z_base), g_nan, pair_valid=pair_valid, gate_threshold=0.30)


def test_ragged_batch_padding_invariance_and_pool_only_items() -> None:
    """Padded token slots must NOT affect z_bind or gate regardless of pad length or pad values."""
    torch.manual_seed(404)
    cfg = _small_cfg(layer_indices=(1, 2, 4, 6), d_model=64)
    mod = EdgeRoleBinder(cfg)
    with torch.no_grad():
        mod.gate_scale.fill_(0.85)
        mod.gate_bias.fill_(1.0)
    mod.eval()

    bsz, k_l, n_items, l_hdr, l_short, d_m = 2, 4, 4, 7, 8, 64
    hdr_layers = torch.randn(bsz, k_l, l_hdr, d_m)
    hdr_mask = torch.ones(bsz, l_hdr, dtype=torch.bool)
    hdr_mask[1, -2:] = False

    item_layers_short = torch.randn(bsz, k_l, n_items, l_short, d_m)
    tok_mask_short = torch.ones(bsz, n_items, l_short, dtype=torch.bool)
    tok_mask_short[0, 1, 5:] = False
    tok_mask_short[0, 2, :] = False  # pool-only item (0 valid content tokens)
    tok_mask_short[1, 3, 4:] = False

    item_mask = torch.ones(bsz, n_items, dtype=torch.bool)
    item_mask[1, 3] = False

    # Construct a wider padded tensor (L_long = L_short + 20) with LARGE finite garbage in ALL masked slots
    extra = 20
    l_long = l_short + extra
    item_layers_long = torch.randn(bsz, k_l, n_items, l_long, d_m) * 500.0 + 123.0
    item_layers_long[:, :, :, :l_short, :] = item_layers_short
    tok_mask_long = torch.zeros(bsz, n_items, l_long, dtype=torch.bool)
    tok_mask_long[:, :, :l_short] = tok_mask_short
    # Also perturb existing masked slots inside :l_short to extreme values
    item_layers_long = torch.where(
        tok_mask_long.unsqueeze(1).unsqueeze(-1),
        item_layers_long,
        torch.full_like(item_layers_long, 777.0),
    )

    with torch.no_grad():
        out_short = mod(hdr_layers, hdr_mask, item_layers_short, tok_mask_short, item_mask=item_mask)
        out_long = mod(hdr_layers, hdr_mask, item_layers_long, tok_mask_long, item_mask=item_mask)

    assert torch.isfinite(out_short["z_bind"]).all()
    assert torch.isfinite(out_long["z_bind"]).all()
    assert torch.allclose(out_short["z_bind"], out_long["z_bind"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_short["gate"], out_long["gate"], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. _RoleBinderHandle Validation, Safetensors Roundtrip & Zero-RNG Borrow
# ---------------------------------------------------------------------------


def test_role_binder_handle_safetensors_and_zero_rng_borrow() -> None:
    torch.manual_seed(11)
    cfg = _small_cfg()
    mod = EdgeRoleBinder(cfg)
    with torch.no_grad():
        mod.gate_scale.fill_(0.5)
    raw_st = safetensors_save_bytes({k: v.detach().cpu().contiguous() for k, v in mod.state_dict().items()})

    handle = _RoleBinderHandle.from_safetensors_bytes(raw_st, cfg, gate_threshold=0.15, require_positive_scale=True)
    assert handle.scale_is_zero is False
    assert handle.gate_threshold == pytest.approx(0.15)
    assert handle.num_tensors == len(mod.state_dict())

    # Borrow consumes ZERO global PyTorch RNG state and does not mutate state_dict_cpu
    rng_before = torch.get_rng_state()
    ref_scale_before = handle.state_dict_cpu["gate_scale"].clone()
    with handle.borrow_device_module("cpu") as borrowed:
        assert borrowed.training is False
        assert float(borrowed.gate_scale.item()) == pytest.approx(0.5)
        with torch.no_grad():
            borrowed.gate_scale.fill_(9.9)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert torch.equal(handle.state_dict_cpu["gate_scale"], ref_scale_before)

    # Rejects negative gate_scale
    bad_sd = {k: v.clone() for k, v in handle.state_dict_cpu.items()}
    bad_sd["gate_scale"] = torch.tensor(-0.1, dtype=torch.float32)
    with pytest.raises(ValueError, match="non-negative"):
        _RoleBinderHandle.from_state_dict(bad_sd, cfg)


# ---------------------------------------------------------------------------
# 4. Public SDK Manifest v1/v2, Sidecar Auto-Loading, Security & Eligibility
# ---------------------------------------------------------------------------


def _build_sdk_v2_dir_with_optional_sidecar(
    out_dir: Path,
    *,
    include_sidecar: bool = True,
    activation: str = "explicit",
    gate_scale: float = 0.85,
    gate_bias: float = 2.0,
    gate_threshold: float = 0.05,
    max_item_tokens_policy: int = 256,
    format_version: str = "weave_v02_hf_export_v2",
    seed: int = 313,
) -> dict[str, Any]:
    """Create a self-contained public SDK tiny v0.2 directory (v1 or v2, with or without sidecar)."""
    torch.manual_seed(seed)
    qcfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    raw_bb = Qwen3Model(qcfg).float()
    bb_dir = out_dir / "backbone"
    bb_dir.mkdir(parents=True, exist_ok=True)
    raw_bb.save_pretrained(bb_dir)
    (bb_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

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
    arch_flags = {
        "use_relation_branches": True,
        "use_v02_edge_head": True,
        "use_hodge_order_head": True,
        "use_refinement": False,
        "use_room_density_prior": True,
        "use_v02_stance_head": True,
        "use_step_halt": True,
        "pair_recycles": 1,
    }
    model = WeaveModel(raw_bb, wcfg, patch_backbone=True)
    attach_v02_modules(model, arch_flags)
    model.eval()
    head_sd = {
        k: v.detach().cpu().contiguous().float()
        for k, v in model.state_dict().items()
        if (not k.startswith("backbone.")) or is_custom_weave_backbone_param(k)
    }
    safetensors_save_file(head_sd, str(out_dir / V02_HEAD_BUNDLE_FILENAME))

    def _sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    sha_map = {
        p.relative_to(out_dir).as_posix(): _sha(p)
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and p.name != V02_MANIFEST_FILENAME
    }
    manifest: dict[str, Any] = {
        "format_version": format_version,
        "release_version": "0.2.0",
        "weave_version": "0.2",
        "backbone_merged": True,
        "backbone_dtype": "float32",
        "head_dtype": "float32",
        "architecture_flags": arch_flags,
        "weave_config": asdict(wcfg),
        "backbone_config": {"hidden_size": 64, "num_hidden_layers": 6},
        "artifacts": {
            "backbone_dir": "backbone",
            "head_safetensors": V02_HEAD_BUNDLE_FILENAME,
            "signed_calibration": None,
        },
        "sha256": sha_map,
    }
    if format_version == "weave_v02_hf_export_v2":
        manifest["manifest_version"] = 2

    if include_sidecar:
        parent_sha = compute_export_parent_sha256(manifest)
        rb_cfg = _small_cfg(layer_indices=(1, 2, 4, 6), d_model=64)
        rb_mod = EdgeRoleBinder(rb_cfg)
        with torch.no_grad():
            rb_mod.gate_scale.fill_(gate_scale)
            rb_mod.gate_bias.fill_(gate_bias)
        rb_sd = {k: v.detach().cpu().contiguous().float() for k, v in sorted(rb_mod.state_dict().items())}
        rb_desc = {
            "schema": ROLE_BINDER_SCHEMA_VERSION,
            "dtype": "float32",
            "num_tensors": len(rb_sd),
            "num_elements": sum(int(t.numel()) for t in rb_sd.values()),
            "config": rb_cfg.to_wire_config(),
            "policy": {
                "activation": activation,
                "profile": "native_dag_v1",
                "max_item_tokens": int(max_item_tokens_policy),
                "gate_threshold": float(gate_threshold),
            },
            "parent_sha256": parent_sha,
        }
        spec_sha = compute_role_binder_spec_sha256(rb_desc)
        rb_path = out_dir / ROLE_BINDER_FILENAME
        safetensors_save_file(
            rb_sd,
            str(rb_path),
            metadata={"format": "pt", "schema": str(ROLE_BINDER_SCHEMA_VERSION), "spec_sha256": spec_sha},
        )
        manifest["artifacts"]["role_binder_safetensors"] = ROLE_BINDER_FILENAME
        manifest["role_binder"] = rb_desc
        manifest["sha256"][ROLE_BINDER_FILENAME] = _sha(rb_path)

    (out_dir / V02_MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


class _MinimalTok:
    pad_token_id = 0
    eos_token_id = 1
    vocab_size = 128

    def get_vocab(self) -> dict[str, int]:
        return {"<|endoftext|>": 1}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (sum(ord(ch) for ch in w) % 100) for w in str(text).split()] or [10]

    def __call__(
        self,
        texts: list[str] | str,
        *,
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 512,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        batch = [texts] if isinstance(texts, str) else list(texts)
        seqs = [self.encode(t)[: int(max_length)] for t in batch]
        m = max((len(s) for s in seqs), default=1)
        ids = torch.full((len(seqs), m), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), m), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def test_sdk_manifest_v1_and_v2_sidecar_autoload_modes_and_zero_overhead(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _MinimalTok())

    # 1. Legacy v1 format is cleanly rejected with a neutral format_version error
    v1_dir = tmp_path / "sdk_v1"
    _build_sdk_v2_dir_with_optional_sidecar(
        v1_dir, include_sidecar=False, format_version="weave_v02_hf_export_v1"
    )
    with pytest.raises(ValueError, match="Unsupported Weave v0.2 manifest format_version"):
        Weave.from_pretrained(v1_dir, device="cpu", dtype=torch.float32, local_files_only=True)

    # 2. v2 base-only (no sidecar): silent no-op for auto/off, fail-closed for required/calibrated
    v2_base = tmp_path / "sdk_v2_base"
    _build_sdk_v2_dir_with_optional_sidecar(v2_base, include_sidecar=False)
    # Undeclared signed_calibration.json on disk MUST be ignored in v2 (and in weave doctor!)
    (v2_base / "signed_calibration.json").write_text(
        json.dumps({"default": {"pres_temp": 2.0, "pres_bias": 5.0, "sign_temp": 1.0, "sign_bias": 0.0}}),
        encoding="utf-8",
    )
    w_base = Weave.from_pretrained(v2_base, device="cpu", dtype=torch.float32, local_files_only=True)
    assert w_base.has_role_binder is False
    assert w_base.role_binder_mode == "off"
    assert w_base.signed_calibration is None
    with pytest.raises(FileNotFoundError):
        Weave.from_pretrained(v2_base, device="cpu", local_files_only=True, role_binder="required")
    with pytest.raises(FileNotFoundError):
        Weave.from_pretrained(v2_base, device="cpu", local_files_only=True, role_binder_mode="calibrated")

    monkeypatch.setenv("WEAVE_MODEL", str(v2_base))
    assert cli.main(["doctor"]) == 0
    doc_base = json.loads(capsys.readouterr().out)
    assert "verification=structural" in doc_base["WEAVE_MODEL"]
    assert "calibration=False" in doc_base["WEAVE_MODEL"]

    # 3. v2 with sidecar (explicit activation): auto-loads calibrated, off disables, hooks fire ONLY when eligible
    v2_rb = tmp_path / "sdk_v2_rb"
    _build_sdk_v2_dir_with_optional_sidecar(
        v2_rb, include_sidecar=True, activation="explicit", gate_scale=0.85, gate_bias=2.0, gate_threshold=0.05
    )
    w_cal = Weave.from_pretrained(v2_rb, device="cpu", dtype=torch.float32, local_files_only=True)
    w_off = Weave.from_pretrained(
        v2_rb, device="cpu", dtype=torch.float32, local_files_only=True, role_binder_mode="off"
    )
    assert w_cal.has_role_binder is True
    assert w_cal.role_binder_mode == "calibrated"
    assert w_off.has_role_binder is False
    assert w_off.role_binder_mode == "off"
    assert not any("role_binder" in k for k in w_cal.model.state_dict().keys())

    with pytest.raises(ValueError, match="Conflicting"):
        Weave.from_pretrained(
            v2_rb, device="cpu", local_files_only=True, role_binder="off", role_binder_mode="calibrated"
        )
    with pytest.raises(ValueError, match="base_model_id"):
        Weave.from_pretrained(v2_rb, device="cpu", local_files_only=True, base_model_id=str(v2_rb / "backbone"))

    items = ["Entity Alpha refs DocA", "Entity Beta refs DocB", "Entity Gamma refs DocA"]
    crit = "Match entity A of i to B of j"

    core = w_cal.model._unwrap_qwen3_core()
    hook_calls: list[int] = []
    orig_reg = nn.Module.register_forward_hook

    def _spy_reg(self_m: nn.Module, *args: Any, **kwargs: Any):
        for li, lyr in enumerate(core.layers):
            if self_m is lyr:
                hook_calls.append(li)
        return orig_reg(self_m, *args, **kwargs)

    with contextlib.ExitStack() as st:
        nn.Module.register_forward_hook = _spy_reg  # type: ignore[assignment]
        st.callback(setattr, nn.Module, "register_forward_hook", orig_reg)

        # Default edge() on explicit policy -> ZERO hooks, bit-identical to off
        hook_calls.clear()
        r_def = w_cal.edge(items, crit, is_dag=True, calibrated=False)
        assert hook_calls == []
        r_off = w_off.edge(items, crit, is_dag=True, calibrated=False)
        assert np.array_equal(r_def.matrix, r_off.matrix, equal_nan=True)

        # Non-edge verbs -> ZERO hooks
        hook_calls.clear()
        w_cal.same(items, "Same entity")
        w_cal.order(items, "Higher")
        w_cal.stance(items, "Supports or opposes")
        assert hook_calls == []

        # Non-DAG edge even with role_binding=True -> ZERO hooks, bit-identical to off
        hook_calls.clear()
        r_nondag_cal = w_cal.edge(items, crit, is_dag=False, role_binding=True, calibrated=False)
        assert hook_calls == []
        r_nondag_off = w_off.edge(items, crit, is_dag=False, calibrated=False)
        assert np.array_equal(r_nondag_cal.matrix, r_nondag_off.matrix, equal_nan=True)

        # Eligible DAG edge with role_binding=True -> EXACT 4 hooks, cleaned up, logits change
        hook_calls.clear()
        r_bound = w_cal.edge(items, crit, is_dag=True, role_binding=True, calibrated=False)
        assert sorted(hook_calls) == [0, 1, 3, 5]
        assert all(len(lyr._forward_hooks) == 0 for lyr in core.layers)
        assert not np.array_equal(r_bound.matrix, r_off.matrix, equal_nan=True)

    with pytest.raises(RuntimeError, match="no edge role binder sidecar is loaded"):
        w_off.edge(items, crit, is_dag=True, role_binding=True)

    # 4. Automatic policy activates by default, while role_binding=False overrides to exact baseline
    v2_auto = tmp_path / "sdk_v2_auto"
    _build_sdk_v2_dir_with_optional_sidecar(
        v2_auto, include_sidecar=True, activation="automatic", gate_scale=0.85, gate_bias=2.0, gate_threshold=0.05
    )
    w_auto = Weave.from_pretrained(v2_auto, device="cpu", dtype=torch.float32, local_files_only=True)
    w_auto_off = Weave.from_pretrained(
        v2_auto, device="cpu", dtype=torch.float32, local_files_only=True, role_binder_mode="off"
    )
    r_auto_def = w_auto.edge(items, crit, is_dag=True, calibrated=False)
    r_auto_bypass = w_auto.edge(items, crit, is_dag=True, calibrated=False, role_binding=False)
    r_auto_off = w_auto_off.edge(items, crit, is_dag=True, calibrated=False)
    assert np.array_equal(r_auto_bypass.matrix, r_auto_off.matrix, equal_nan=True)
    assert not np.array_equal(r_auto_def.matrix, r_auto_off.matrix, equal_nan=True)

    # 5. weave doctor reports role_binder=True and verification=full on valid sidecar export
    monkeypatch.setenv("WEAVE_MODEL", str(v2_rb))
    assert cli.main(["doctor"]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert "role_binder=True" in doc_out["WEAVE_MODEL"]
    assert "verification=full" in doc_out["WEAVE_MODEL"]

    # 6. Fail-closed sidecar tamper / corruption checks (even when verify_checksums=False!)
    bad_hash_dir = tmp_path / "sdk_bad_rb_hash"
    shutil.copytree(v2_rb, bad_hash_dir)
    rb_p = bad_hash_dir / ROLE_BINDER_FILENAME
    rb_p.write_bytes(rb_p.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        Weave.from_pretrained(bad_hash_dir, device="cpu", local_files_only=True, verify_checksums=False)

    bad_pol_dir = tmp_path / "sdk_bad_rb_pol"
    shutil.copytree(v2_rb, bad_pol_dir)
    mp = bad_pol_dir / V02_MANIFEST_FILENAME
    md = json.loads(mp.read_text(encoding="utf-8"))
    md["role_binder"]["policy"]["gate_threshold"] = 0.99
    mp.write_text(json.dumps(md, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="spec_sha256 mismatch"):
        Weave.from_pretrained(bad_pol_dir, device="cpu", local_files_only=True, verify_checksums=False)

    # Declared calibration missing/corrupt fails closed even when verify_checksums=False
    bad_cal_dir = tmp_path / "sdk_bad_cal"
    shutil.copytree(v2_base, bad_cal_dir)
    (bad_cal_dir / "signed_calibration.json").write_text('{"default":{"pres_temp":1.0}}', encoding="utf-8")
    mp_c = bad_cal_dir / V02_MANIFEST_FILENAME
    md_c = json.loads(mp_c.read_text(encoding="utf-8"))
    md_c["artifacts"]["signed_calibration"] = "signed_calibration.json"
    md_c["sha256"]["signed_calibration.json"] = "0" * 64
    mp_c.write_text(json.dumps(md_c, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        Weave.from_pretrained(bad_cal_dir, device="cpu", local_files_only=True, verify_checksums=False)


def test_sdk_transaction_pinning_and_sidecar_parent_verification_when_verify_checksums_false(
    tmp_path: Path, monkeypatch
) -> None:
    """When a sidecar is declared, full parent SHA-256 MUST be verified even with verify_checksums=False,
    and mutable symlink swaps mid-load MUST remain pinned to the verified generation directory."""
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _MinimalTok())

    gen1 = tmp_path / "gen1"
    gen2 = tmp_path / "gen2"
    _build_sdk_v2_dir_with_optional_sidecar(gen1, include_sidecar=True, seed=401)
    _build_sdk_v2_dir_with_optional_sidecar(gen2, include_sidecar=True, seed=402)

    # 1. Tampered backbone shard with verify_checksums=False MUST fail closed when sidecar is declared!
    tampered_bb = tmp_path / "tampered_bb"
    shutil.copytree(gen1, tampered_bb)
    bb_st = tampered_bb / "backbone" / "model.safetensors"
    bb_st.write_bytes(bb_st.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        Weave.from_pretrained(tampered_bb, device="cpu", dtype=torch.float32, local_files_only=True, verify_checksums=False)

    # 2. Tampered head bundle with verify_checksums=False MUST fail closed when sidecar is declared!
    tampered_head = tmp_path / "tampered_head"
    shutil.copytree(gen1, tampered_head)
    hd_st = tampered_head / V02_HEAD_BUNDLE_FILENAME
    hd_st.write_bytes(hd_st.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        Weave.from_pretrained(
            tampered_head, device="cpu", dtype=torch.float32, local_files_only=True, verify_checksums=False
        )

    # 3. Symlink generation swap RIGHT AFTER manifest verification + in-place shard replacement after hash:
    #    both MUST keep the verified gen1 weights (NEVER loading gen2 or the overwritten 12.5 shard)!
    import weave.engine as _eng_mod
    from safetensors.torch import load_file as _st_load_file

    gen1_sd = _st_load_file(str(gen1 / "backbone" / "model.safetensors"))
    ref_emb_00 = float(gen1_sd["embed_tokens.weight"][0, 0].item())

    link_dir = tmp_path / "active_release"
    link_dir.symlink_to(gen1)
    real_validate = _eng_mod._validate_and_capture_v02_export_manifest

    def _swap_and_mutate_after_verify(ckpt_p: Path, *args: Any, **kwargs: Any):
        res = real_validate(ckpt_p, *args, **kwargs)
        # (a) Repoint symlink to gen2 immediately after manifest verification
        tmp_link = tmp_path / "active_release_new"
        tmp_link.symlink_to(gen2)
        os.replace(tmp_link, link_dir)
        # (b) Overwrite gen1/backbone/model.safetensors in-place AFTER hashing with 12.5!
        mutated_sd = {k: v.clone() for k, v in gen1_sd.items()}
        mutated_sd["embed_tokens.weight"].fill_(12.5)
        safetensors_save_file(mutated_sd, str(gen1 / "backbone" / "model.safetensors"))
        return res

    monkeypatch.setattr(_eng_mod, "_validate_and_capture_v02_export_manifest", _swap_and_mutate_after_verify)
    w_pinned = Weave.from_pretrained(link_dir, device="cpu", dtype=torch.float32, local_files_only=True)
    assert link_dir.resolve() == gen2.resolve()
    assert w_pinned.has_role_binder is True
    loaded_emb_00 = float(w_pinned.model.backbone.embed_tokens.weight[0, 0].item())
    assert loaded_emb_00 == pytest.approx(ref_emb_00, abs=1e-6)
    assert loaded_emb_00 != pytest.approx(12.5)
    monkeypatch.setattr(_eng_mod, "_validate_and_capture_v02_export_manifest", real_validate)

    # 4. Unlisted extra file under backbone/ rejected on sidecar export!
    unlisted_bb_dir = tmp_path / "unlisted_bb_tok"
    _build_sdk_v2_dir_with_optional_sidecar(unlisted_bb_dir, include_sidecar=True, seed=403)
    (unlisted_bb_dir / "backbone" / "tokenizer.json").write_text('{"rogue": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="unlisted file"):
        Weave.from_pretrained(unlisted_bb_dir, device="cpu", dtype=torch.float32, local_files_only=True)

    # 5. Missing local tokenizer files under backbone/ rejected on sidecar export (no external fallback)!
    no_tok_dir = tmp_path / "no_local_tok"
    _build_sdk_v2_dir_with_optional_sidecar(no_tok_dir, include_sidecar=False, seed=404)
    (no_tok_dir / "backbone" / "tokenizer_config.json").unlink()
    mp_nt = no_tok_dir / V02_MANIFEST_FILENAME
    md_nt = json.loads(mp_nt.read_text(encoding="utf-8"))
    md_nt["sha256"].pop("backbone/tokenizer_config.json", None)
    # Attach a valid sidecar bound to this tokenizer-less parent
    rb_cfg_nt = _small_cfg(layer_indices=(1, 2, 4, 6), d_model=64)
    rb_mod_nt = EdgeRoleBinder(rb_cfg_nt)
    with torch.no_grad():
        rb_mod_nt.gate_scale.fill_(0.5)
    rb_sd_nt = {k: v.detach().cpu().contiguous().float() for k, v in sorted(rb_mod_nt.state_dict().items())}
    rb_desc_nt = {
        "schema": ROLE_BINDER_SCHEMA_VERSION,
        "dtype": "float32",
        "num_tensors": len(rb_sd_nt),
        "num_elements": sum(int(t.numel()) for t in rb_sd_nt.values()),
        "config": rb_cfg_nt.to_wire_config(),
        "policy": {"activation": "explicit", "profile": "native_dag_v1", "max_item_tokens": 256, "gate_threshold": 0.1},
        "parent_sha256": compute_export_parent_sha256(md_nt),
    }
    rb_p_nt = no_tok_dir / ROLE_BINDER_FILENAME
    safetensors_save_file(
        rb_sd_nt,
        str(rb_p_nt),
        metadata={"format": "pt", "schema": str(ROLE_BINDER_SCHEMA_VERSION), "spec_sha256": compute_role_binder_spec_sha256(rb_desc_nt)},
    )
    md_nt["artifacts"]["role_binder_safetensors"] = ROLE_BINDER_FILENAME
    md_nt["role_binder"] = rb_desc_nt
    md_nt["sha256"][ROLE_BINDER_FILENAME] = hashlib.sha256(rb_p_nt.read_bytes()).hexdigest()
    mp_nt.write_text(json.dumps(md_nt, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="requires verified local tokenizer"):
        Weave.from_pretrained(no_tok_dir, device="cpu", dtype=torch.float32, local_files_only=True)


def test_sdk_v2_rejects_undeclared_calibration_in_sha256_and_dup_json(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _MinimalTok())

    v2_bad_cal = tmp_path / "v2_undeclared_cal_in_sha"
    _build_sdk_v2_dir_with_optional_sidecar(v2_bad_cal, include_sidecar=False, seed=505)
    cal_p = v2_bad_cal / "signed_calibration.json"
    cal_p.write_text('{"default": {"pres_temp": 1.0}}', encoding="utf-8")
    mp = v2_bad_cal / V02_MANIFEST_FILENAME
    md = json.loads(mp.read_text(encoding="utf-8"))
    md["artifacts"]["signed_calibration"] = None
    md["sha256"]["signed_calibration.json"] = hashlib.sha256(cal_p.read_bytes()).hexdigest()
    mp.write_text(json.dumps(md, indent=2, sort_keys=True), encoding="utf-8")

    with pytest.raises(ValueError, match="without declaring artifacts.signed_calibration"):
        Weave.from_pretrained(v2_bad_cal, device="cpu", dtype=torch.float32, local_files_only=True)

    # Duplicate key inside signed_calibration.json rejected cleanly
    v2_dup_cal = tmp_path / "v2_dup_cal_json"
    _build_sdk_v2_dir_with_optional_sidecar(v2_dup_cal, include_sidecar=False, seed=506)
    cal_dup = v2_dup_cal / "signed_calibration.json"
    cal_dup.write_text('{"default": {"pres_temp": 1.0}, "default": {"pres_temp": 2.0}}', encoding="utf-8")
    mp2 = v2_dup_cal / V02_MANIFEST_FILENAME
    md2 = json.loads(mp2.read_text(encoding="utf-8"))
    md2["artifacts"]["signed_calibration"] = "signed_calibration.json"
    md2["sha256"]["signed_calibration.json"] = hashlib.sha256(cal_dup.read_bytes()).hexdigest()
    mp2.write_text(json.dumps(md2, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        Weave.from_pretrained(v2_dup_cal, device="cpu", dtype=torch.float32, local_files_only=True)

    # Redirecting artifacts.signed_calibration to a non-canonical hashed JSON file is rejected AND shifts parent_sha256!
    v2_alt_cal = tmp_path / "v2_alt_cal_path"
    _build_sdk_v2_dir_with_optional_sidecar(v2_alt_cal, include_sidecar=False, seed=507)
    alt_p = v2_alt_cal / "alt_cal.json"
    alt_p.write_text('{"default": {"pres_temp": 2.0}}', encoding="utf-8")
    mp3 = v2_alt_cal / V02_MANIFEST_FILENAME
    md3 = json.loads(mp3.read_text(encoding="utf-8"))
    md3["sha256"]["alt_cal.json"] = hashlib.sha256(alt_p.read_bytes()).hexdigest()
    p_sha_before = compute_export_parent_sha256(md3)
    md3["artifacts"]["signed_calibration"] = "alt_cal.json"
    p_sha_after = compute_export_parent_sha256(md3)
    assert p_sha_after != p_sha_before
    mp3.write_text(json.dumps(md3, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical artifacts.signed_calibration"):
        Weave.from_pretrained(v2_alt_cal, device="cpu", dtype=torch.float32, local_files_only=True)


def test_sdk_eligibility_strategy_token_cap_packed_boundary_and_blocking_lock(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _MinimalTok())

    # Set policy max_item_tokens=4 to test exact-cap vs over-cap boundary cleanly
    v2_cap = tmp_path / "v2_cap4"
    _build_sdk_v2_dir_with_optional_sidecar(
        v2_cap,
        include_sidecar=True,
        activation="automatic",
        gate_scale=0.85,
        gate_bias=2.0,
        gate_threshold=0.05,
        max_item_tokens_policy=4,
        seed=607,
    )
    w_cal = Weave.from_pretrained(v2_cap, device="cpu", dtype=torch.float32, local_files_only=True)
    w_off = Weave.from_pretrained(
        v2_cap, device="cpu", dtype=torch.float32, local_files_only=True, role_binder_mode="off"
    )

    crit = "Match entity A to B"
    # 1. Exact content cap (4 words -> 4 content tokens + 1 pool token = 5 segment tokens) MUST be eligible!
    items_exact_4 = ["w1 w2 w3 w4", "a1 a2 a3 a4", "b1 b2 b3 b4"]
    r_exact_cal = w_cal.edge(items_exact_4, crit, is_dag=True, calibrated=False)
    r_exact_off = w_off.edge(items_exact_4, crit, is_dag=True, calibrated=False)
    assert not np.array_equal(r_exact_cal.matrix, r_exact_off.matrix, equal_nan=True)
    assert w_cal._last_role_binder_bypass_reason is None

    # 2. 5 words (> max_item_tokens=4) MUST bypass and equal off!
    items_over_5 = ["w1 w2 w3 w4 w5", "a1 a2", "b1 b2"]
    r_over_cal = w_cal.edge(items_over_5, crit, is_dag=True, calibrated=False)
    r_over_off = w_off.edge(items_over_5, crit, is_dag=True, calibrated=False)
    assert np.array_equal(r_over_cal.matrix, r_over_off.matrix, equal_nan=True)
    assert w_cal._last_role_binder_bypass_reason == "item_exceeds_policy_token_cap"

    # 3. Over-budget single-room `exact` strategy MUST bypass!
    monkeypatch.setattr("weave.engine._build_rooms", lambda *a, **kw: ([[0, 1, 2]], "exact"))
    r_strat_cal = w_cal.edge(items_exact_4, crit, is_dag=True, calibrated=False)
    assert np.array_equal(r_strat_cal.matrix, r_exact_off.matrix, equal_nan=True)
    assert (w_cal._last_role_binder_bypass_reason or "").startswith("non_native_strategy:")

    # 4. Direct packed-boundary guard with real binder invocation spy:
    #    eligible invokes binder; hinted, truncated, over-policy-cap (5 > 4), and non-certified recycles bypass!
    assert w_cal._v02_runtime is not None
    assert w_cal._v02_runtime.role_binder is not None
    rb_invocations: list[int] = []
    orig_apply = w_cal._v02_runtime.role_binder.apply_to_edge_logits

    def _spy_apply(*args: Any, **kwargs: Any):
        rb_invocations.append(1)
        return orig_apply(*args, **kwargs)

    monkeypatch.setattr(w_cal._v02_runtime.role_binder, "apply_to_edge_logits", _spy_apply)
    tok = _MinimalTok()

    # Positive control: eligible exact-cap packed batch DOES invoke binder!
    rb_invocations.clear()
    ok_batch = pack_relational_blocks(
        tok,
        [{"mode": "edge", "criterion": crit, "items": items_exact_4, "hints": []}],
        max_header_tokens=32,
        max_item_tokens=16,
    )
    with torch.no_grad():
        w_cal._v02_runtime.forward_packed_v02(
            ok_batch,
            is_dag_flags=torch.tensor([True]),
            k_bb=1,
            active_verb="edge",
            role_binding=True,
            role_binder_mode="calibrated",
        )
    assert len(rb_invocations) == 1

    # Direct packed batch with 5 content tokens under 4-token policy MUST bypass!
    rb_invocations.clear()
    overcap_batch = pack_relational_blocks(
        tok,
        [{"mode": "edge", "criterion": crit, "items": items_over_5, "hints": []}],
        max_header_tokens=32,
        max_item_tokens=16,
    )
    assert overcap_batch.n_truncated_items == 0
    with torch.no_grad():
        w_cal._v02_runtime.forward_packed_v02(
            overcap_batch,
            is_dag_flags=torch.tensor([True]),
            k_bb=1,
            active_verb="edge",
            role_binding=True,
            role_binder_mode="calibrated",
        )
    assert rb_invocations == []

    # Hinted packed row MUST bypass!
    rb_invocations.clear()
    hinted_batch = pack_relational_blocks(
        tok,
        [{"mode": "edge", "criterion": crit, "items": items_exact_4, "hints": [(0, 1, 1)]}],
        max_header_tokens=32,
        max_item_tokens=16,
    )
    with torch.no_grad():
        w_cal._v02_runtime.forward_packed_v02(
            hinted_batch,
            is_dag_flags=torch.tensor([True]),
            k_bb=1,
            active_verb="edge",
            role_binding=True,
            role_binder_mode="calibrated",
        )
    assert rb_invocations == []

    # Truncated packed batch MUST bypass!
    rb_invocations.clear()
    trunc_batch = pack_relational_blocks(
        tok,
        [{"mode": "edge", "criterion": crit, "items": ["t1 t2 t3 t4 t5 t6", "a1 a2", "b1 b2"], "hints": []}],
        max_header_tokens=32,
        max_item_tokens=3,
    )
    assert trunc_batch.n_truncated_items > 0
    with torch.no_grad():
        w_cal._v02_runtime.forward_packed_v02(
            trunc_batch,
            is_dag_flags=torch.tensor([True]),
            k_bb=1,
            active_verb="edge",
            role_binding=True,
            role_binder_mode="calibrated",
        )
    assert rb_invocations == []

    # Non-certified recycle path (enable_matrix_recycle=False when certified pair_recycles=2, or explicit override=3) MUST bypass!
    orig_ref_flag = w_cal._v02_runtime.use_refinement
    orig_rec_cert = w_cal._v02_runtime.pair_recycles
    # Explicit override away from certified count=1 bypasses
    rb_invocations.clear()
    with torch.no_grad():
        w_cal._v02_runtime.forward_packed_v02(
            ok_batch,
            is_dag_flags=torch.tensor([True]),
            k_bb=1,
            pair_recycles=3,
            active_verb="edge",
            role_binding=True,
            role_binder_mode="calibrated",
        )
    assert rb_invocations == []
    # When certified count=2 and pair_recycler module is present, enable_matrix_recycle=False executes 1 recycle -> MUST bypass!
    w_cal._v02_runtime.use_refinement = True
    w_cal._v02_runtime.pair_recycles = 2
    monkeypatch.setattr(w_cal.model, "refinement", {"pair_recycler": None}, raising=False)
    # Only test eligibility resolution (we spy on _PackedRoleCapture or verify via binder spy without invoking None pair_recycler)
    orig_cap_cls = __import__("weave.v02_modules", fromlist=["_PackedRoleCapture"])._PackedRoleCapture
    cap_calls: list[int] = []

    def _spy_cap(*a: Any, **kw: Any):
        cap_calls.append(1)
        return orig_cap_cls(*a, **kw)

    monkeypatch.setattr("weave.v02_modules._PackedRoleCapture", _spy_cap)
    with contextlib.suppress(TypeError, AttributeError):
        with torch.no_grad():
            w_cal._v02_runtime.forward_packed_v02(
                ok_batch,
                is_dag_flags=torch.tensor([True]),
                k_bb=1,
                enable_matrix_recycle=False,
                pair_recycles=None,
                active_verb="edge",
                role_binding=True,
                role_binder_mode="calibrated",
            )
    assert cap_calls == []
    w_cal._v02_runtime.use_refinement = orig_ref_flag
    w_cal._v02_runtime.pair_recycles = orig_rec_cert

    # 5. encode_for_blocking() MUST serialize under _v02_runtime._forward_lock!
    started = threading.Event()
    finished = threading.Event()
    err_box: list[BaseException] = []

    def _run_blocking() -> None:
        started.set()
        try:
            w_cal.encode_for_blocking(["alpha", "beta"])
        except BaseException as exc:  # pragma: no cover
            err_box.append(exc)
        finally:
            finished.set()

    with w_cal._v02_runtime._forward_lock:
        t = threading.Thread(target=_run_blocking)
        t.start()
        assert started.wait(timeout=2.0)
        # While lock is held, encode_for_blocking MUST NOT complete!
        assert not finished.wait(timeout=0.15)
    t.join(timeout=5.0)
    assert finished.is_set()
    assert not err_box

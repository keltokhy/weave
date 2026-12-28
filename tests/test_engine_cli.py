from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3Model

import weave
from weave import Index, Plan, Relation, Weave, cli
from weave.engine import _validate_calibration, calibrated_precision_threshold
from weave.model import WeaveConfig, WeaveModel
from weave.relation import parse_label


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    vocab_size = 128

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = [10 + (abs(hash(w)) % 100) for w in str(text).split()]
        return toks or [10]

    def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
        seqs = [self.encode(t)[:max_length] for t in texts]
        m = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), m), dtype=torch.long)
        mask = torch.zeros((len(seqs), m), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def _tiny_engine(*, bf16_backbone: bool = False) -> Weave:
    torch.manual_seed(11)
    qcfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    backbone = Qwen3Model(qcfg).to(torch.bfloat16 if bf16_backbone else torch.float32)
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
    model = WeaveModel(backbone, wcfg, patch_backbone=True).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not name.startswith("backbone.") or "weave_" in name:
                p.data = p.data.float()
            if any(k in name for k in ("sign", "link", "edge", "same", "order", "unmatched")):
                p.uniform_(-0.2, 0.2)
    return Weave(model=model, tokenizer=_DummyTokenizer(), device="cpu", max_item_tokens=64)


def test_clean_public_exports():
    assert set(weave.__all__) == {"__version__", "Weave", "Relation", "Plan", "Index"}


def test_tie_safe_and_empty_calibrated_precision_threshold():
    thr_empty, prec_empty = calibrated_precision_threshold([0.1, 0.2, 0.3], target_precision=0.95, min_threshold=0.50)
    assert thr_empty >= 0.50 and prec_empty is None

    thr_tie, prec_tie = calibrated_precision_threshold([1.0, 0.9, 0.9], target_precision=0.95, min_threshold=0.50)
    assert thr_tie == pytest.approx(1.0)
    assert prec_tie == pytest.approx(1.0)


def test_bf16_backbone_with_fp32_heads_runs_all_five_verbs_fast_and_deep():
    eng = _tiny_engine(bf16_backbone=True)
    items = ["Alpha policy text", "Beta policy text", "Gamma policy text", "Delta policy text"]
    for mode in ("fast", "deep"):
        assert eng.same(items, "Same", mode=mode).verb == "same"
        assert eng.link(items[:2], items[2:], "Match", mode=mode).verb == "link"
        assert eng.order(items, "Higher", mode=mode).verb == "order"
        assert eng.edge(items, "Points to", mode=mode).verb == "edge"
        assert eng.stance(items, "Supports or opposes", mode=mode).verb == "stance"


def test_blocking_runs_positively_on_all_five_verbs():
    eng = _tiny_engine()
    items = [f"item text number {i}" for i in range(6)]
    r_same = eng.same(items, "Same", strategy="blocking", block_size=4)
    r_link = eng.link(items[:4], items[2:], "Match", strategy="blocking", block_size=4)
    r_ord = eng.order(items, "Higher", strategy="blocking", block_size=4)
    r_edge = eng.edge(items, "Points to", strategy="blocking", block_size=4)
    r_st = eng.stance(items, "Supports or opposes", strategy="blocking", block_size=4)
    for r in (r_same, r_link, r_ord, r_edge, r_st):
        assert r.strategy == "blocking" and r.rooms >= 1 and r.coverage > 0.0


def test_strict_checkpoint_loader_and_calibration_validation(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="meta.json"):
        Weave.from_pretrained(tmp_path)
    (tmp_path / "meta.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="weave_head.safetensors"):
        Weave.from_pretrained(tmp_path)
    with pytest.raises(ValueError, match="must be finite and > 0"):
        _validate_calibration({"graph": {"pres_temp": 0.0, "sign_temp": 1.0}})


def test_input_id_label_empty_and_forced_link_edge_cases():
    eng = _tiny_engine()
    with pytest.raises(TypeError):
        eng.same("hello world", "Same")
    with pytest.raises(KeyError):
        eng.same([{"name": "A"}, {"name": "B"}], "Same", on="typo_col")
    with pytest.raises(ValueError, match="Duplicate ID"):
        eng.same([{"id": "X", "text": "A"}, {"id": "X", "text": "B"}], "Same", id="id")
    with pytest.raises(ValueError, match="Unknown strategy"):
        eng.same(["A", "B"], "Same", strategy="bogus")
    assert parse_label(1) == parse_label("1") == parse_label(1.0) == parse_label("yes")
    assert parse_label(0) == parse_label("0") == parse_label(0.0) == parse_label("no")
    assert parse_label(-1) == parse_label("-1") == parse_label(-1.0) == parse_label("oppose")
    assert parse_label(float("nan")) is None and parse_label("") is None
    with pytest.raises(ValueError):
        parse_label(2)
    with pytest.raises(ValueError):
        parse_label("2")
    res_nan = eng.same([{"id": "1", "text": float("nan")}, {"id": "2", "text": "Real text"}], "Same", on="text", id="id")
    assert res_nan.items[0] == ""
    lk_empty = eng.link(["A", "B"], [], "Match")
    assert lk_empty.matches == [] and lk_empty.unmatched_left == [0, 1] and lk_empty.matrix.shape == (2, 0)
    items = [f"ent {i}" for i in range(6)]
    lk_forced = eng.link(items, items, "Match", strategy="interlaced", block_size=4, n_passes=1, examples=[(0, 5, "yes")], hard_clamp=True)
    m05 = [m for m in lk_forced.matches if m["a"] == 0 and m["b"] == 5]
    assert len(m05) == 1 and m05[0]["p"] == pytest.approx(1.0)
    assert lk_forced.at(0, 5) == pytest.approx(1.0)
    rows = [{"id": "001", "text": "First"}, {"id": "002", "text": "Second"}, {"id": "003", "text": "Third"}]
    s_id = eng.same(rows, "Same", on="text", id="id", examples=[("001", "002", "yes")], hard_clamp=True)
    assert s_id.at("001", "002") == pytest.approx(1.0)
    s_noop = s_id.refine([{"a": "001", "b": "003", "label": ""}])
    assert s_noop is s_id
    s_flip = s_id.refine([("002", "001", "no")])
    assert s_flip.at("001", "002") == pytest.approx(0.0)


def test_all_five_verbs_at_select_joined_df_and_composition():
    eng = _tiny_engine()
    rows = [
        {"rid": "R0", "title": "Apple Inc", "city": "Cupertino"},
        {"rid": "R1", "title": "Apple Incorporated", "city": "Cupertino"},
        {"rid": "R2", "title": "Microsoft Corp", "city": "Redmond"},
        {"rid": "R3", "title": "Google LLC", "city": "Mountain View"},
    ]

    s = eng.same(rows, "Same company", on=["title", "city"], id="rid", threshold=0.0)
    assert isinstance(s, Relation) and "Relation(same" in repr(s)
    assert s.at("R0", "R1") is not None
    s_strict = s.select(threshold=0.9999)
    assert len(s_strict.pairs) <= len(s.pairs)
    assert len(s.representatives()) == len(s.clusters)

    right = [{"fid": "F0", "name": "Apple"}, {"fid": "F1", "name": "Microsoft"}]
    lk = eng.link(rows, right, "Same firm", left_on="title", right_on="name", left_id="rid", right_id="fid", examples=[("R0", "F0", "yes")], hard_clamp=True, threshold=0.0)
    assert lk.at("R0", "F0") == pytest.approx(1.0)
    joined_left = lk.to_records(kind="joined", how="left")
    assert len(joined_left) == 4 and any(r["rid"] == "R0" and r["fid"] == "F0" for r in joined_left)
    joined_outer = lk.to_records(kind="joined", how="outer")
    assert len(joined_outer) >= 4
    lk_df = lk.to_df(how="outer") if importlib.util.find_spec("pandas") else None
    if lk_df is not None:
        assert "match_p" in lk_df.columns and "rid" in lk_df.columns and "fid" in lk_df.columns

    free_row_sum = float(lk.matrix[1].sum() + lk.p_unmatched_left[1])
    assert free_row_sum == pytest.approx(1.0, abs=1e-4)

    s_sel_ref = s.select(threshold=0.95).refine([("R0", "R1", "yes")])
    assert s_sel_ref.threshold == pytest.approx(0.95)

    ed_neg = eng.edge(rows, "Points", on="title", id="rid", examples=[("R0", "R1", "no")], hard_clamp=True, threshold=0.0)
    assert not any(e["a"] == "R0" and e["b"] == "R1" for e in ed_neg.edges)
    st_neg = eng.stance(rows, "Stance", on="title", id="rid", examples=[("R0", "R1", "no")], hard_clamp=True, threshold=0.0)
    assert not any(e["a"] == "R0" and e["b"] == "R1" for e in st_neg.edges)
    assert st_neg.at("R0", "R1")["relation"] == "neither"

    pl_big = eng.plan("same", [f"x {i}" for i in range(605)], "Same")
    assert pl_big.strategy == "blocking"

    od = eng.order(rows, on="title", id="rid", examples=[("R0", "R2", "yes")])
    assert od.curl_ratio is not None and np.isfinite(od.curl_ratio)
    assert eng.order(rows[:2], "Higher", on="title", id="rid").curl_ratio is None

    ed = eng.edge(rows, "A depends on B", on="title", id="rid", mode="deep", threshold=0.0)
    assert len(ed.edges) == 12 and ed.at("R0", "R1") is not None

    st = eng.stance(rows, "Supports or opposes", on="title", id="rid", mode="deep", threshold=0.0)
    assert len(st.edges) > 0 and all("relation" in e and "p_neither" in e for e in st.edges)
    assert len(st.camps) >= 1 and isinstance(st.at("R0", "R1"), dict)


def test_exact_and_interlaced_never_call_embeddings_on_all_five_verbs(monkeypatch):
    eng = _tiny_engine()

    def _boom(*args, **kwargs):
        raise AssertionError("encode_for_blocking must NOT be called for exact/interlaced!")

    monkeypatch.setattr(eng, "encode_for_blocking", _boom)
    items = [f"item text {i}" for i in range(6)]
    for strat in ("exact", "interlaced"):
        for r in (
            eng.same(items, "Same", strategy=strat, block_size=4),
            eng.link(items[:4], items[2:], "Match", strategy=strat, block_size=4),
            eng.order(items, "Higher", strategy=strat, block_size=4),
            eng.edge(items, "Points to", strategy=strat, block_size=4),
            eng.stance(items, "Supports or opposes", strategy=strat, block_size=4),
        ):
            assert r.rooms >= 2
            if strat == "exact":
                assert r.coverage == pytest.approx(1.0)


def test_plan_matches_execution_and_index_returns_complete_relations():
    eng = _tiny_engine()
    items = [f"sample policy statement number {i}" for i in range(6)]
    pl = eng.plan("same", items, "Same topic", strategy="exact", block_size=4)
    res = eng.same(items, "Same topic", strategy="exact", block_size=4)
    assert isinstance(pl, Plan) and pl.rooms == res.rooms and pl.pair_coverage == pytest.approx(res.coverage)

    for verb in ("same", "order", "edge", "stance"):
        idx = eng.index(items[:4], "Compare items", verb=verb)
        assert isinstance(idx, Index)
        out = idx.add([items[4]], threshold=0.0)
        recs = out.to_records()
        assert len(recs) > 0
        if verb == "same":
            assert len(out.clusters) >= 1
        elif verb == "order":
            assert len(out.ranking) == 5
        elif verb == "stance":
            assert len(out.camps) >= 1


def test_cli_main_all_five_verbs_doctor_dryrun_and_upfront_validation(tmp_path: Path, monkeypatch, capsys):
    eng = _tiny_engine()
    load_calls = {"n": 0}

    def _fake_load(args, model_id):
        load_calls["n"] += 1
        return eng

    monkeypatch.setattr(cli, "_load_engine", _fake_load)
    monkeypatch.setenv("WEAVE_MODEL", "dummy-model")

    assert cli.main(["doctor"]) == 0
    assert "device" in json.loads(capsys.readouterr().out) and load_calls["n"] == 0

    inp = tmp_path / "items.jsonl"
    inp.write_text(
        "\n".join(json.dumps({"uid": f"00{i}", "title": f"Item {i}", "note": f"Detail {i}"}) for i in range(4)) + "\n",
        encoding="utf-8",
    )
    right = tmp_path / "right.csv"
    right.write_text("\ufeffrid,name\nR0,Alpha\nR1,Beta\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        cli.main(["same", str(tmp_path / "nope.jsonl"), "-c", "Same"])
    with pytest.raises(KeyError):
        cli.main(["same", str(inp), "--on", "bad_col", "-c", "Same"])
    with pytest.raises(KeyError):
        cli.main(["same", str(inp), "--id", "bad_id", "-c", "Same"])
    with pytest.raises(KeyError):
        cli.main(["same", str(inp), "--on", "title", "--id", "uid", "-c", "Same", "--yes", "999,001"])
    assert load_calls["n"] == 0

    monkeypatch.setattr(
        Weave,
        "plan_with_tokenizer",
        classmethod(lambda cls, *a, **kw: eng._build_plan_from_tokenizer(eng.tokenizer, a[1], a[2], a[3] or "", right_items=kw.get("right_items"))),
    )
    assert cli.main(["same", str(inp), "--on", "title,note", "--id", "uid", "-c", "Same", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["n_items"] == 4 and load_calls["n"] == 0

    rev_file = tmp_path / "review.jsonl"
    assert cli.main(["same", str(inp), "--on", "title,note", "--id", "uid", "-c", "Same", "--yes", "000,001", "--hard-clamp", "--review-out", str(rev_file), "--format", "jsonl"]) == 0
    same_lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(same_lines) == 4 and same_lines[0]["uid"] == "000" and same_lines[0]["cluster_id"] == same_lines[1]["cluster_id"]

    rev_file.write_text(json.dumps({"a": "000", "b": "002", "p": 0.45, "label": ""}) + "\n", encoding="utf-8")
    assert cli.load_examples(str(rev_file)) == []

    assert cli.main(["link", str(inp), str(right), "--left-on", "title", "--right-on", "name", "--left-id", "uid", "--right-id", "rid", "-c", "Match", "--yes", "000,R0", "--hard-clamp", "--threshold", "0.0", "--format", "jsonl"]) == 0
    link_lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(link_lines) >= 1 and link_lines[0]["a"] == "000" and link_lines[0]["b"] == "R0"

    assert cli.main(["order", str(inp), "--on", "title", "--id", "uid", "-c", "Higher", "--format", "jsonl"]) == 0
    assert len([ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]) == 4

    assert cli.main(["edge", str(inp), "--on", "title", "--id", "uid", "-c", "Points to", "--threshold", "0.0", "--format", "jsonl"]) == 0
    assert len([ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]) == 12

    assert cli.main(["stance", str(inp), "--on", "title", "--id", "uid", "-c", "Supports or opposes", "--threshold", "0.0", "--format", "jsonl"]) == 0
    st_lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(st_lines) > 0 and "relation" in st_lines[0] and "p_neither" in st_lines[0]

    monkeypatch.setattr("sys.stdin", io.StringIO("Hello, world, how are you.\nGood, thanks, see you soon.\n"))
    prose = cli.load_table("-")
    assert isinstance(prose[0], str) and len(prose) == 2

    monkeypatch.setattr("sys.stdin", io.StringIO("id,name\n1,Alpha\n2,Beta\n"))
    tbl_csv = cli.load_table("-")
    assert isinstance(tbl_csv[0], dict) and tbl_csv[1]["name"] == "Beta"


def test_all_five_example_scripts_execute_cleanly():
    eng = _tiny_engine()
    ex_dir = Path(__file__).resolve().parents[1] / "examples"
    scripts = sorted(ex_dir.glob("*.py"))
    assert len(scripts) == 5
    for path in scripts:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.run(eng)


def test_verb_calibration_same_edge_link_nm_and_order():
    eng = _tiny_engine()
    items = ["Alpha corp", "Beta inc", "Gamma llc", "Delta ltd"]

    r_same_raw = eng.same(items, criterion="Same entity", calibrated=False)
    r_edge_raw = eng.edge(items, criterion="Causes", calibrated=False)
    r_ord_raw = eng.order(items, criterion="Larger")

    eng.verb_calibration = {
        "same": {"temp": 1.0, "bias": 2.0},
        "edge": {"temp": 1.0, "bias": -2.0},
        "link_nm": {"temp": 1.0, "bias": 1.5},
        "order": {"temp": 2.0, "bias": 0.0},
    }
    r_same_cal = eng.same(items, criterion="Same entity", calibrated=True)
    r_edge_cal = eng.edge(items, criterion="Causes", calibrated=True)
    r_ord_cal = eng.order(items, criterion="Larger")
    r_lnk_cal = eng.link(items[:2], items[2:], criterion="Match", cardinality="n:m", calibrated=True)
    r_lnk_raw = eng.link(items[:2], items[2:], criterion="Match", cardinality="n:m", calibrated=False)

    mask = ~np.eye(4, dtype=bool)
    assert float(r_same_cal.matrix[mask].mean()) > float(r_same_raw.matrix[mask].mean())
    assert float(r_edge_cal.matrix[mask].mean()) < float(r_edge_raw.matrix[mask].mean())
    assert float(r_lnk_cal.matrix.mean()) > float(r_lnk_raw.matrix.mean())
    ord_sum = r_ord_cal.matrix + r_ord_cal.matrix.T
    assert np.allclose(ord_sum[mask], 1.0, atol=1e-5)
    assert float(np.abs(r_ord_cal.matrix[mask] - 0.5).mean()) <= float(np.abs(r_ord_raw.matrix[mask] - 0.5).mean()) + 1e-6


def test_merged_standalone_checkpoint_from_pretrained_roundtrip(tmp_path: Path, monkeypatch):
    from dataclasses import asdict
    from safetensors.torch import save_file as safetensors_save
    from weave.engine import _default_max_native_tokens

    assert _default_max_native_tokens("cpu") == 16000

    torch.manual_seed(19)
    qcfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    raw_backbone = Qwen3Model(qcfg).float()
    bb_dir = tmp_path / "backbone"
    raw_backbone.save_pretrained(bb_dir)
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
    src_model = WeaveModel(raw_backbone, wcfg, patch_backbone=True).eval()
    head_state = {
        name: p.detach().cpu().contiguous()
        for name, p in src_model.named_parameters()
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
    safetensors_save(head_state, str(tmp_path / "weave_head.safetensors"))
    meta = {**asdict(wcfg), "merged_lora": True, "lora_r": 0, "model_id": "Qwen/Qwen3-Embedding-8B"}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    monkeypatch.setattr("weave.engine.AutoTokenizer.from_pretrained", lambda *a, **kw: _DummyTokenizer())
    loaded = Weave.from_pretrained(tmp_path, device="cpu", local_files_only=True)
    items = ["Alpha policy text", "Beta policy text", "Gamma policy text", "Delta policy text"]
    assert loaded.same(items, "Same").verb == "same"
    assert loaded.link(items[:2], items[2:], "Match").verb == "link"
    assert loaded.link(items[:2], items[2:], "Match", bidirectional=True).verb == "link"
    assert loaded.order(items, "Higher", examples=[(0, 1, "yes")]).verb == "order"
    assert loaded.edge(items, "Points to").verb == "edge"
    assert loaded.edge(items, "Points to", reverse_ensemble=True).verb == "edge"
    assert loaded.stance(items, "Supports or opposes").verb == "stance"
    assert loaded.stance(items, "Supports or opposes", focus_topics=True).verb == "stance"


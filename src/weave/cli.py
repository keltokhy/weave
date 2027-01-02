from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import re
import sys
from pathlib import Path
from typing import Any

from .engine import (
    Weave,
    _validate_prob_param,
    _validate_strategy,
    _validate_v02_export_manifest,
    _validate_v02_manifest_relpath,
)
from .relation import extract_records, parse_label, resolve_examples
from .v02_modules import (
    V02_EXPORT_FORMAT_VERSION_V2,
    V02_HEAD_BUNDLE_FILENAME,
    V02_MANIFEST_FILENAME,
)

_HEADER_COL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,40}$")


def _diag(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _looks_like_csv(lines: list[str]) -> bool:
    if len(lines) < 2 or "," not in lines[0]:
        return False
    try:
        rows = list(csv.reader(io.StringIO("\n".join(lines[:5]))))
    except csv.Error:
        return False
    if len(rows) < 2 or len(rows[0]) < 2:
        return False
    if not all(_HEADER_COL_RE.match(col.strip()) for col in rows[0]):
        return False
    return all(len(r) == len(rows[0]) for r in rows[1:])


def load_table(path_str: str, input_format: str | None = None) -> list[dict[str, Any]] | list[str]:
    """Load rows from `.csv`, `.tsv`, `.jsonl`, `.txt`, or `-` (stdin)."""
    if path_str == "-":
        raw = sys.stdin.read().lstrip("\ufeff")
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        if not lines:
            return []
        fmt = input_format
        if fmt is None:
            if lines[0].lstrip().startswith("{"):
                fmt = "jsonl"
            elif _looks_like_csv(lines):
                fmt = "csv"
            else:
                fmt = "txt"
        if fmt == "jsonl":
            return [json.loads(ln) for ln in lines]
        if fmt == "json":
            parsed = json.loads(raw)
            if not isinstance(parsed, list):
                raise ValueError(f"Expected JSON array on stdin, got {type(parsed).__name__}.")
            return parsed
        if fmt == "csv":
            return list(csv.DictReader(io.StringIO(raw)))
        if fmt == "tsv":
            return list(csv.DictReader(io.StringIO(raw), delimiter="\t"))
        return [ln.strip() for ln in lines]

    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    suffix = path.suffix.lower()
    fmt = input_format or (
        "csv"
        if suffix == ".csv"
        else ("tsv" if suffix == ".tsv" else ("jsonl" if suffix in (".jsonl", ".ndjson") else ("json" if suffix == ".json" else "txt")))
    )

    if fmt in ("csv", "tsv"):
        delim = "\t" if fmt == "tsv" else ","
        with path.open(newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f, delimiter=delim))
    if fmt == "jsonl":
        return [json.loads(ln) for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if fmt == "json":
        parsed = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON array in {path}, got {type(parsed).__name__}.")
        return parsed
    return [ln.strip() for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]


def load_examples(
    examples_path: str | None,
    yes_pairs: list[str] | None = None,
    no_pairs: list[str] | None = None,
    oppose_pairs: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Load pair examples from JSON/JSONL/CSV and/or inline `--yes a,b` / `--no a,b` / `--oppose a,b`.

    Blank/missing labels are skipped cleanly. String IDs (such as `'001'`) are preserved verbatim.
    """
    out: list[dict[str, Any]] = []
    if examples_path:
        path = Path(examples_path)
        if not path.is_file():
            raise FileNotFoundError(f"Examples file not found: {path}")
        raw = path.read_text(encoding="utf-8-sig").strip()
        if raw:
            if path.suffix.lower() == ".csv":
                entries: list[Any] = list(csv.DictReader(io.StringIO(raw)))
            elif raw.startswith("["):
                entries = json.loads(raw)
            else:
                entries = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
            for entry in entries:
                if isinstance(entry, (list, tuple)) and len(entry) >= 3:
                    if parse_label(entry[2]) is None:
                        continue
                    out.append({"a": entry[0], "b": entry[1], "label": entry[2]})
                elif isinstance(entry, dict):
                    raw_label = entry.get("label", entry.get("hint"))
                    if parse_label(raw_label) is None:
                        continue
                    raw_a = entry.get("a", entry.get("i", entry.get("left_idx", entry.get("src"))))
                    raw_b = entry.get("b", entry.get("j", entry.get("right_idx", entry.get("dst"))))
                    if raw_a is None or raw_b is None:
                        raise ValueError(f"Example row missing pair endpoints ('a', 'b'): {entry!r}")
                    out.append({"a": raw_a, "b": raw_b, "label": raw_label})

    def _parse_ab(s: str) -> tuple[str, str]:
        parts = s.replace(":", ",").split(",")
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(f"Expected 'a,b', got {s!r}")
        return parts[0].strip(), parts[1].strip()

    for s in yes_pairs or []:
        a, b = _parse_ab(s)
        out.append({"a": a, "b": b, "label": "yes"})
    for s in no_pairs or []:
        a, b = _parse_ab(s)
        out.append({"a": a, "b": b, "label": "no"})
    for s in oppose_pairs or []:
        a, b = _parse_ab(s)
        out.append({"a": a, "b": b, "label": "oppose"})
    return out


def _union_columns(records: list[dict[str, Any]]) -> list[str]:
    cols: list[str] = []
    seen: set[str] = set()
    for r in records:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                cols.append(k)
    return cols


def _format_table(records: list[dict[str, Any]], max_col_width: int = 48) -> str:
    if not records:
        return "(no results)\n"
    cols = _union_columns(records)

    def _cell(v: Any) -> str:
        if isinstance(v, float):
            s = f"{v:.4f}"
        else:
            s = "" if v is None else str(v).replace("\n", " ")
        return s if len(s) <= max_col_width else s[: max_col_width - 1] + "…"

    rows_str = [[_cell(r.get(c, "")) for c in cols] for r in records]
    widths = [max(len(c), max(len(r[i]) for r in rows_str)) for i, c in enumerate(cols)]
    header = "  ".join(c.ljust(widths[i]) for i, c in enumerate(cols))
    sep = "  ".join("-" * widths[i] for i in range(len(cols)))
    body = ["  ".join(r[i].ljust(widths[i]) for i in range(len(cols))) for r in rows_str]
    return "\n".join([header, sep, *body]) + "\n"


def _emit_records(records: list[dict[str, Any]], fmt: str | None, out_path: str | None) -> None:
    eff_fmt = fmt
    if eff_fmt is None:
        eff_fmt = "table" if (out_path is None and sys.stdout.isatty()) else "jsonl"
    stream = Path(out_path).open("w", encoding="utf-8", newline="") if out_path else sys.stdout
    try:
        if eff_fmt == "table":
            stream.write(_format_table(records))
        elif eff_fmt == "json":
            stream.write(json.dumps(records, indent=2, ensure_ascii=False) + "\n")
        elif eff_fmt == "csv":
            if records:
                cols = _union_columns(records)
                writer = csv.DictWriter(stream, fieldnames=cols, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(records)
        else:
            for rec in records:
                stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        if out_path:
            stream.close()


def _write_review(review: list[dict[str, Any]], path_str: str) -> None:
    path = Path(path_str)
    if path.suffix.lower() == ".csv":
        with path.open("w", encoding="utf-8", newline="") as f:
            if review:
                cols = _union_columns(review)
                w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                w.writerows(review)
    else:
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in review),
            encoding="utf-8",
        )


def _run_doctor() -> int:
    import torch

    dev = (
        f"cuda ({torch.cuda.get_device_name(0)})"
        if torch.cuda.is_available()
        else ("mps (Apple Silicon)" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    )
    mem_gb: str = "unknown"
    if torch.cuda.is_available():
        mem_gb = f"{torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB VRAM"
    elif platform.system() == "Darwin":
        try:
            import subprocess

            raw = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            mem_gb = f"{int(raw) / (1024**3):.0f} GB unified RAM"
        except Exception:
            pass
    model_env = os.environ.get("WEAVE_MODEL")
    ckpt_status = "not set"
    doctor_exit_code = 0
    if model_env:
        p = Path(model_env)
        if p.is_dir():
            manifest_path = p / V02_MANIFEST_FILENAME
            has_cal = (p / "signed_calibration.json").is_file()
            if manifest_path.is_file():
                try:
                    manifest = _validate_v02_export_manifest(p, verify_checksums=False)
                    sha_map = manifest.get("sha256")
                    if not isinstance(sha_map, dict) or not sha_map:
                        raise ValueError(f"{V02_MANIFEST_FILENAME} missing non-empty 'sha256' checksum table.")
                    artifacts = manifest["artifacts"]
                    is_v2_man = manifest.get("format_version") == V02_EXPORT_FORMAT_VERSION_V2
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
                            cal_rel_raw,
                            label=f"{V02_MANIFEST_FILENAME}.artifacts.signed_calibration",
                        )
                        if cal_rel_raw is not None
                        else None
                    )
                    has_bb = (p / bb_rel / "config.json").is_file()
                    has_head = (p / head_rel).is_file()
                    has_v02_cal = (p / cal_rel).is_file() if cal_rel else (False if is_v2_man else has_cal)
                    rb_rel_raw = artifacts.get("role_binder_safetensors")
                    if rb_rel_raw is not None:
                        rb_rel = _validate_v02_manifest_relpath(
                            rb_rel_raw,
                            label=f"{V02_MANIFEST_FILENAME}.artifacts.role_binder_safetensors",
                        )
                        has_rb = (p / rb_rel).is_file()
                        ckpt_status = (
                            f"local v0.2 dir (manifest=True, verification=full, backbone={has_bb}, "
                            f"head={has_head}, calibration={has_v02_cal}, role_binder={has_rb})"
                        )
                        if not (has_bb and has_head and has_rb):
                            doctor_exit_code = 1
                    else:
                        ckpt_status = (
                            f"local v0.2 dir (manifest=True, verification=structural, backbone={has_bb}, "
                            f"head={has_head}, calibration={has_v02_cal})"
                        )
                        if not (has_bb and has_head):
                            doctor_exit_code = 1
                except Exception as exc:
                    ckpt_status = f"local v0.2 dir (manifest=invalid: {type(exc).__name__})"
                    doctor_exit_code = 1
            else:
                has_meta = (p / "meta.json").is_file()
                has_head = (p / "weave_head.safetensors").is_file()
                ckpt_status = f"local dir (meta={has_meta}, head={has_head}, calibration={has_cal})"
                if not (has_meta and has_head):
                    doctor_exit_code = 1
        else:
            ckpt_status = f"remote repo ({model_env})"
    from . import __version__

    info = {
        "weave": __version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": dev,
        "memory": mem_gb,
        "WEAVE_MODEL": ckpt_status,
    }
    print(json.dumps(info, indent=2))
    return doctor_exit_code


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--criterion", default=None, help="Plain-English rule (optional if --examples/--yes/--no given)")
    p.add_argument("-m", "--model", default=None, help="Local checkpoint path or HF repo ID (defaults to $WEAVE_MODEL)")
    p.add_argument("--mode", choices=["fast", "deep"], default="fast", help="Compute mode: fast (1 pass) or deep (2-pass)")
    p.add_argument("--strategy", choices=["auto", "exact", "interlaced", "blocking"], default="auto", help="Scaling strategy past 200 items")
    p.add_argument("--device", default=None, help="Device override (cuda, mps, cpu; default auto)")
    p.add_argument("--max-item-tokens", type=int, default=2048, help="Max tokens per item (default 2048)")
    p.add_argument("--input-format", choices=["csv", "tsv", "jsonl", "json", "txt"], default=None, help="Override input format detection")
    p.add_argument("--examples", default=None, help="JSON/JSONL/CSV file of confirmed examples (blank labels skipped)")
    p.add_argument("--yes", action="append", default=[], help="Confirmed positive pair 'a,b' (repeatable)")
    p.add_argument("--no", action="append", default=[], help="Confirmed negative/neutral pair 'a,b' (repeatable)")
    p.add_argument("--oppose", action="append", default=[], help="Confirmed opposing pair 'a,b' for stance mode (repeatable)")
    p.add_argument("--format", choices=["jsonl", "csv", "json", "table"], default=None, help="Output format (default: table on TTY, jsonl in pipe)")
    p.add_argument("-o", "--out", default=None, help="Write output to file instead of stdout")
    p.add_argument("--dry-run", action="store_true", help="Estimate rooms, coverage, and truncations without loading weights")
    p.add_argument("--local-only", action="store_true", help="Disable HuggingFace Hub downloads")


def _resolve_model_arg(args: argparse.Namespace) -> str:
    model = args.model or os.environ.get("WEAVE_MODEL")
    if not model:
        raise SystemExit("error: pass --model / -m or set the WEAVE_MODEL environment variable.")
    return model


def _load_engine(args: argparse.Namespace, model_id: str) -> Weave:
    return Weave.from_pretrained(
        model_id,
        device=args.device,
        max_item_tokens=args.max_item_tokens,
        local_files_only=args.local_only,
    )


def _make_progress(verb: str):
    def _cb(done: int, total: int) -> None:
        if total > 1:
            _diag(f"[weave {verb}] room {done}/{total}")

    return _cb


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="weave",
        description="Weave — Open-weights System-1 relational AI (same | link | order | edge | stance | doctor).",
    )
    sub = parser.add_subparsers(dest="verb", required=True)

    p_same = sub.add_parser("same", help="Group items that mean the same thing")
    p_same.add_argument("input", help="Input file (.csv/.tsv/.jsonl/.json/.txt) or '-' for stdin")
    p_same.add_argument("--col", "--on", dest="col", default=None, help="Column name(s), comma-separated")
    p_same.add_argument("--id", dest="id_col", default=None, help="ID column name to carry into output")
    p_same.add_argument("--threshold", type=float, default=0.50)
    p_same.add_argument("--precision", type=float, default=None, help="Target expected precision (e.g. 0.95)")
    p_same.add_argument("--review-out", default=None, help="Write uncertain review pairs (with blank label column)")
    p_same.add_argument("--hard-clamp", action="store_true", help="Hard-clamp confirmed example pairs")
    _add_common_args(p_same)

    p_link = sub.add_parser("link", help="Match rows between two tables (1:1 | n:1 | n:m)")
    p_link.add_argument("left", help="Left input file")
    p_link.add_argument("right", help="Right input file")
    p_link.add_argument("--left-col", "--left-on", dest="left_col", default=None)
    p_link.add_argument("--right-col", "--right-on", dest="right_col", default=None)
    p_link.add_argument("--left-id", default=None)
    p_link.add_argument("--right-id", default=None)
    p_link.add_argument("--cardinality", choices=["1:1", "n:1", "n:m"], default="1:1")
    p_link.add_argument("--threshold", type=float, default=0.50)
    p_link.add_argument("--precision", type=float, default=None, help="Target expected precision (e.g. 0.95)")
    p_link.add_argument("--review-out", default=None, help="Write uncertain review pairs (with blank label column)")
    p_link.add_argument("--hard-clamp", action="store_true")
    _add_common_args(p_link)

    p_order = sub.add_parser("order", help="Rank items from highest to lowest with Hodge curl diagnostics")
    p_order.add_argument("input", help="Input file or '-' for stdin")
    p_order.add_argument("--col", "--on", dest="col", default=None)
    p_order.add_argument("--id", dest="id_col", default=None)
    _add_common_args(p_order)

    p_edge = sub.add_parser("edge", help="Map directed links (A -> B)")
    p_edge.add_argument("input", help="Input file or '-' for stdin")
    p_edge.add_argument("--col", "--on", dest="col", default=None)
    p_edge.add_argument("--id", dest="id_col", default=None)
    p_edge.add_argument("--threshold", type=float, default=0.50)
    p_edge.add_argument("--precision", type=float, default=None)
    p_edge.add_argument("--review-out", default=None)
    p_edge.add_argument("--hard-clamp", action="store_true")
    p_edge.add_argument("--is-dag", action="store_true", help="Enforce 3-way mutual exclusion on DAG edge graphs")
    p_edge.add_argument(
        "--role-binding",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly enable (--role-binding) or disable (--no-role-binding) the edge role binder sidecar",
    )
    _add_common_args(p_edge)

    p_stance = sub.add_parser("stance", help="Map support/oppose graphs and opposing camps")
    p_stance.add_argument("input", help="Input file or '-' for stdin")
    p_stance.add_argument("--col", "--on", dest="col", default=None)
    p_stance.add_argument("--id", dest="id_col", default=None)
    p_stance.add_argument("--threshold", type=float, default=0.50)
    p_stance.add_argument("--precision", type=float, default=None)
    p_stance.add_argument("--review-out", default=None)
    p_stance.add_argument("--hard-clamp", action="store_true")
    p_stance.add_argument("--directed", action="store_true", help="Keep signed edges directed")
    _add_common_args(p_stance)

    sub.add_parser("doctor", help="Check device, memory, and checkpoint status")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.verb == "doctor":
        return _run_doctor()

    _validate_strategy(args.strategy)
    if hasattr(args, "threshold"):
        _validate_prob_param("threshold", args.threshold)
    if hasattr(args, "precision"):
        _validate_prob_param("precision", args.precision, strict_lo=True)

    examples = load_examples(args.examples, args.yes, args.no, args.oppose)
    if args.verb == "link":
        left_data = load_table(args.left, input_format=args.input_format)
        right_data = load_table(args.right, input_format=args.input_format)
        l_txt, l_ids, _, l_id_col = extract_records(left_data, on=args.left_col, id=args.left_id)
        r_txt, r_ids, _, r_id_col = extract_records(right_data, on=args.right_col, id=args.right_id)
        resolve_examples(
            examples,
            l_ids,
            r_ids,
            explicit_left_ids=(l_id_col is not None),
            explicit_right_ids=(r_id_col is not None),
            same_side=False,
        )
        data = None
        txt = None
    else:
        data = load_table(args.input, input_format=args.input_format)
        txt, ids, _, id_col = extract_records(data, on=args.col, id=args.id_col)
        resolve_examples(examples, ids, explicit_left_ids=(id_col is not None), same_side=True)
        left_data = right_data = None
        l_txt = r_txt = None

    if not (args.criterion and args.criterion.strip()) and not examples:
        raise SystemExit(f"error: weave {args.verb} requires --criterion / -c or at least one example (--examples/--yes/--no).")

    model_id = _resolve_model_arg(args)

    if args.dry_run:
        plan = Weave.plan_with_tokenizer(
            model_id,
            args.verb,
            l_txt if args.verb == "link" else txt,
            args.criterion,
            right_items=r_txt if args.verb == "link" else None,
            mode=args.mode,
            strategy=args.strategy,
            max_item_tokens=args.max_item_tokens,
            local_files_only=args.local_only,
        )
        print(json.dumps(plan.to_dict(), indent=2))
        return 0

    eng = _load_engine(args, model_id)
    prog = _make_progress(args.verb)

    if args.verb == "same":
        res = eng.same(
            data,
            criterion=args.criterion,
            on=args.col,
            id=args.id_col,
            examples=examples,
            mode=args.mode,
            strategy=args.strategy,
            threshold=args.threshold,
            precision=args.precision,
            hard_clamp=args.hard_clamp,
            progress=prog,
        )
    elif args.verb == "link":
        res = eng.link(
            left_data,
            right_data,
            criterion=args.criterion,
            left_on=args.left_col,
            right_on=args.right_col,
            left_id=args.left_id,
            right_id=args.right_id,
            cardinality=args.cardinality,
            examples=examples,
            mode=args.mode,
            strategy=args.strategy,
            threshold=args.threshold,
            precision=args.precision,
            hard_clamp=args.hard_clamp,
            progress=prog,
        )
    elif args.verb == "order":
        res = eng.order(
            data,
            criterion=args.criterion,
            on=args.col,
            id=args.id_col,
            examples=examples,
            mode=args.mode,
            strategy=args.strategy,
            progress=prog,
        )
    elif args.verb == "edge":
        res = eng.edge(
            data,
            criterion=args.criterion,
            on=args.col,
            id=args.id_col,
            examples=examples,
            mode=args.mode,
            strategy=args.strategy,
            threshold=args.threshold,
            precision=args.precision,
            hard_clamp=args.hard_clamp,
            is_dag=args.is_dag,
            role_binding=args.role_binding,
            progress=prog,
        )
    elif args.verb == "stance":
        res = eng.stance(
            data,
            criterion=args.criterion,
            on=args.col,
            id=args.id_col,
            examples=examples,
            mode=args.mode,
            strategy=args.strategy,
            threshold=args.threshold,
            precision=args.precision,
            hard_clamp=args.hard_clamp,
            symmetric=not args.directed,
            progress=prog,
        )
    else:
        return 1

    if getattr(args, "review_out", None):
        _write_review(res.review, args.review_out)

    _emit_records(res.to_records(), args.format, args.out)
    _diag(f"[weave {args.verb}] {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

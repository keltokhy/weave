from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .packing import HINT_NO, HINT_OPPOSE, HINT_YES

HINT_TO_LABEL: dict[int, str] = {
    HINT_YES: "yes",
    HINT_NO: "no",
    HINT_OPPOSE: "oppose",
}

_STR_LABEL_MAP: dict[str, int] = {
    "yes": HINT_YES,
    "y": HINT_YES,
    "support": HINT_YES,
    "agree": HINT_YES,
    "same": HINT_YES,
    "match": HINT_YES,
    "true": HINT_YES,
    "1": HINT_YES,
    "no": HINT_NO,
    "n": HINT_NO,
    "neither": HINT_NO,
    "neutral": HINT_NO,
    "false": HINT_NO,
    "0": HINT_NO,
    "oppose": HINT_OPPOSE,
    "disagree": HINT_OPPOSE,
    "contradict": HINT_OPPOSE,
    "-1": HINT_OPPOSE,
}


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)) and math.isnan(float(val)):
        return True
    return False


def _clean_text(val: Any) -> str:
    if _is_missing(val):
        return ""
    return str(val)


def parse_label(val: Any) -> int | None:
    """Parse a user/review label into a hint constant, returning `None` for blank/missing values.

    Accepted values (consistent across Python, CSV, JSONL, and pandas):
      - positive: `'yes'`, `'support'`, `'same'`, `'match'`, `True`, `1`, `1.0`
      - negative/neutral: `'no'`, `'neither'`, `'neutral'`, `False`, `0`, `0.0`
      - opposing (stance): `'oppose'`, `'disagree'`, `-1`, `-1.0`
      - blank/skip: `None`, `NaN`, `''`, `'skip'`, `'?'`
    """
    if _is_missing(val):
        return None
    if isinstance(val, bool):
        return HINT_YES if val else HINT_NO
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv == 1:
            return HINT_YES
        if iv == 0:
            return HINT_NO
        if iv == -1:
            return HINT_OPPOSE
        raise ValueError(f"Unsupported numeric label {iv!r}; use 'yes', 'no', 'oppose' (or 1, 0, -1).")
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if fv == 1.0:
            return HINT_YES
        if fv == 0.0:
            return HINT_NO
        if fv == -1.0:
            return HINT_OPPOSE
        raise ValueError(f"Unsupported float label {fv!r}; use 'yes', 'no', 'oppose' (or 1, 0, -1).")
    s = str(val).strip().lower()
    if not s or s in ("nan", "none", "null", "skip", "?"):
        return None
    if s not in _STR_LABEL_MAP:
        raise ValueError(f"Unsupported label {val!r}; expected 'yes', 'no', or 'oppose'.")
    return _STR_LABEL_MAP[s]


def extract_records(
    data: Any,
    on: str | Sequence[str] | None = None,
    id: str | None = None,
    sep: str = " | ",
) -> tuple[list[str], list[Any], list[dict[str, Any]] | None, str | None]:
    """Normalize `list[str]`, `list[dict]`, or a duck-typed pandas/polars DataFrame into `(texts, ids, rows, id_col)`."""
    if isinstance(data, (str, bytes)):
        raise TypeError("Expected a collection of texts or records (list/DataFrame), not a single string.")

    rows: list[dict[str, Any]] | None = None
    if hasattr(data, "to_dicts") and callable(data.to_dicts):
        rows = list(data.to_dicts())
    elif hasattr(data, "to_dict") and hasattr(data, "columns") and callable(data.to_dict):
        rows = list(data.to_dict(orient="records"))
    else:
        seq = list(data)
        if not seq:
            return [], [], None, id
        if isinstance(seq[0], dict):
            rows = [dict(r) for r in seq]
        else:
            if on is not None:
                raise ValueError(f"`on={on!r}` requires dict or DataFrame inputs, not plain strings.")
            if id is not None:
                raise ValueError(f"`id={id!r}` requires dict or DataFrame inputs, not plain strings.")
            texts = [_clean_text(x) for x in seq]
            return texts, list(range(len(texts))), None, None

    assert rows is not None
    if not rows:
        return [], [], [], id

    all_keys: set[str] = set()
    for r in rows:
        all_keys.update(r.keys())

    cols: list[str] | None = None
    if isinstance(on, str):
        cols = [c.strip() for c in on.split(",") if c.strip()]
    elif on is not None:
        cols = [str(c) for c in on]

    if cols:
        missing_cols = [c for c in cols if c not in all_keys]
        if missing_cols:
            raise KeyError(f"Column(s) {missing_cols} not found in input columns {sorted(all_keys)}.")

    if id is not None:
        if id not in all_keys:
            raise KeyError(f"ID column {id!r} not found in input columns {sorted(all_keys)}.")
        ids: list[Any] = []
        seen_ids: set[Any] = set()
        for row_i, r in enumerate(rows):
            val = r.get(id)
            if _is_missing(val):
                raise ValueError(f"Missing ID in column {id!r} at row {row_i}.")
            try:
                hash(val)
            except TypeError as exc:
                raise TypeError(f"Unhashable ID {val!r} in column {id!r} at row {row_i}.") from exc
            if val in seen_ids:
                raise ValueError(f"Duplicate ID {val!r} in column {id!r} at row {row_i}.")
            seen_ids.add(val)
            ids.append(val)
    else:
        ids = list(range(len(rows)))

    texts = []
    for r in rows:
        if cols:
            if len(cols) == 1:
                texts.append(_clean_text(r.get(cols[0])))
            else:
                parts = [f"{c}: {_clean_text(r.get(c))}" for c in cols if _clean_text(r.get(c)).strip()]
                texts.append(sep.join(parts))
        elif "text" in r:
            texts.append(_clean_text(r.get("text")))
        else:
            parts = [
                f"{k}: {_clean_text(v)}"
                for k, v in r.items()
                if k != id and _clean_text(v).strip()
            ]
            texts.append(sep.join(parts))

    return texts, ids, rows, id


def resolve_examples(
    examples: Any,
    left_ids: list[Any],
    right_ids: list[Any] | None = None,
    *,
    explicit_left_ids: bool = False,
    explicit_right_ids: bool | None = None,
    same_side: bool = True,
) -> list[tuple[int, int, int]]:
    """Resolve `examples` (tuples, dicts, or DataFrame) into `[(i, j, hint)]`.

    Blank/missing labels are skipped cleanly. When explicit IDs are in use, endpoints must match
    those IDs (preventing silent misdirection of numeric-looking IDs like `'001'`).
    """
    if examples is None:
        return []
    if hasattr(examples, "to_dicts") and callable(examples.to_dicts):
        entries: Any = examples.to_dicts()
    elif hasattr(examples, "to_dict") and hasattr(examples, "columns") and callable(examples.to_dict):
        entries = examples.to_dict(orient="records")
    else:
        entries = examples

    r_ids = left_ids if right_ids is None else right_ids
    exp_r = explicit_left_ids if explicit_right_ids is None else explicit_right_ids
    l_map = {v: idx for idx, v in enumerate(left_ids)}
    r_map = {v: idx for idx, v in enumerate(r_ids)}
    l_str_map = {str(v): idx for idx, v in enumerate(left_ids)} if len({str(v) for v in left_ids}) == len(left_ids) else {}
    r_str_map = {str(v): idx for idx, v in enumerate(r_ids)} if len({str(v) for v in r_ids}) == len(r_ids) else {}

    def _to_idx(val: Any, id_map: dict[Any, int], str_map: dict[str, int], explicit: bool, n: int) -> int:
        if val in id_map:
            return id_map[val]
        if isinstance(val, str) and val in str_map:
            return str_map[val]
        if not explicit:
            if isinstance(val, (int, np.integer)) and 0 <= int(val) < n:
                return int(val)
            if isinstance(val, str):
                try:
                    iv = int(val)
                    if 0 <= iv < n:
                        return iv
                except ValueError:
                    pass
        raise KeyError(f"Example endpoint {val!r} not found in item IDs.")

    out: list[tuple[int, int, int]] = []
    for entry in entries:
        if isinstance(entry, dict):
            if "label" not in entry and "hint" not in entry:
                continue
            hv = parse_label(entry.get("label", entry.get("hint")))
            if hv is None:
                continue
            raw_a = entry.get("a", entry.get("i", entry.get("left_idx", entry.get("src"))))
            raw_b = entry.get("b", entry.get("j", entry.get("right_idx", entry.get("dst"))))
            if raw_a is None or raw_b is None:
                raise KeyError(f"Example dict missing pair endpoints ('a', 'b'): {entry!r}")
            ai = _to_idx(raw_a, l_map, l_str_map, explicit_left_ids, len(left_ids))
            bi = _to_idx(raw_b, r_map, r_str_map, exp_r, len(r_ids))
        elif isinstance(entry, (list, tuple)) and len(entry) >= 3:
            hv = parse_label(entry[2])
            if hv is None:
                continue
            ai = _to_idx(entry[0], l_map, l_str_map, explicit_left_ids, len(left_ids))
            bi = _to_idx(entry[1], r_map, r_str_map, exp_r, len(r_ids))
        else:
            raise TypeError(f"Unsupported example entry {entry!r}; expected (a, b, label) or dict.")
        if same_side and ai == bi:
            raise ValueError(f"Self-pair example ({entry!r}) is invalid for single-set operations.")
        out.append((ai, bi, hv))
    return out


@dataclass
class Plan:
    """Execution plan produced by the exact same room builder used during inference."""

    verb: str
    n_items: int
    n_right: int | None
    strategy: str
    mode: str
    rooms: int
    pair_coverage: float
    total_tokens: int
    max_item_tokens: int
    truncated_items: int

    def __repr__(self) -> str:
        size = f"L={self.n_items}, R={self.n_right}" if self.n_right is not None else f"N={self.n_items}"
        return (
            f"Plan({self.verb}, {size}, mode={self.mode}, strategy={self.strategy}, "
            f"rooms={self.rooms}, coverage={self.pair_coverage:.0%}, "
            f"tokens={self.total_tokens}, truncated={self.truncated_items})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "verb": self.verb,
            "n_items": self.n_items,
            "n_right": self.n_right,
            "strategy": self.strategy,
            "mode": self.mode,
            "rooms": self.rooms,
            "pair_coverage": self.pair_coverage,
            "total_tokens": self.total_tokens,
            "max_item_tokens": self.max_item_tokens,
            "truncated_items": self.truncated_items,
        }


@dataclass
class Relation:
    """Unified, ID-aware result returned by all five Weave operations (`same`, `link`, `order`, `edge`, `stance`)."""

    verb: str
    criterion: str
    items: list[str]
    ids: list[Any]
    pairs: list[dict[str, Any]]
    review: list[dict[str, Any]] = field(default_factory=list)
    matrix: np.ndarray | None = None
    threshold: float | None = None
    expected_precision: float | None = None
    rooms: int = 1
    coverage: float = 1.0
    truncated: int = 0
    latency_ms: float = 0.0
    mode: str = "fast"
    strategy: str = "auto"
    symmetric: bool = True

    left: list[str] | None = None
    right: list[str] | None = None
    left_ids: list[Any] | None = None
    right_ids: list[Any] | None = None
    cardinality: str | None = None
    unmatched_left: list[Any] = field(default_factory=list)
    unmatched_right: list[Any] = field(default_factory=list)
    p_unmatched_left: np.ndarray | None = None
    p_unmatched_right: np.ndarray | None = None
    choo_siow_residual: float | None = None

    clusters: list[list[Any]] = field(default_factory=list)

    scores: np.ndarray | None = None
    ranking: list[dict[str, Any]] = field(default_factory=list)
    curl_ratio: float | None = None
    comparable_matrix: np.ndarray | None = None
    inconsistent_triples: list[dict[str, Any]] = field(default_factory=list)

    camps: list[list[Any]] = field(default_factory=list)
    bridges: list[dict[str, Any]] = field(default_factory=list)

    _rows: list[dict[str, Any]] | None = field(default=None, repr=False)
    _right_rows: list[dict[str, Any]] | None = field(default=None, repr=False)
    _id_col: str | None = field(default=None, repr=False)
    _right_id_col: str | None = field(default=None, repr=False)
    _refine_fn: Callable[[list[tuple[int, int, int]]], "Relation"] | None = field(default=None, repr=False)
    _select_fn: Callable[[float | None, float | None], "Relation"] | None = field(default=None, repr=False)
    _prior_hints: list[tuple[int, int, int]] = field(default_factory=list, repr=False)

    @property
    def matches(self) -> list[dict[str, Any]]:
        return self.pairs

    @property
    def edges(self) -> list[dict[str, Any]]:
        return self.pairs

    def __repr__(self) -> str:
        parts = [f"Relation({self.verb}"]
        if self.verb == "link" and self.left is not None and self.right is not None:
            parts.append(f"L={len(self.left)}, R={len(self.right)}")
            parts.append(f"matches={len(self.pairs)}, unmatched_L={len(self.unmatched_left)}")
        else:
            parts.append(f"N={len(self.items)}")
            if self.verb == "same":
                parts.append(f"clusters={len(self.clusters)}, pairs={len(self.pairs)}")
            elif self.verb == "order" and self.curl_ratio is not None:
                parts.append(f"curl={self.curl_ratio:.3f}")
            elif self.verb == "edge":
                parts.append(f"edges={len(self.pairs)}")
            elif self.verb == "stance":
                parts.append(f"edges={len(self.pairs)}, camps={len(self.camps)}")
        if self.threshold is not None:
            parts.append(f"thr={self.threshold:.3f}")
        if self.expected_precision is not None:
            parts.append(f"exp_prec={self.expected_precision:.3f}")
        if self.review:
            parts.append(f"review={len(self.review)}")
        parts.append(f"rooms={self.rooms}, cov={self.coverage:.0%}")
        if self.truncated:
            parts.append(f"truncated={self.truncated}")
        parts.append(f"{self.latency_ms:.0f}ms)")
        return ", ".join(parts[:-1]) + ", " + parts[-1] if len(parts) > 1 else parts[0] + ")"

    def at(self, a: Any, b: Any) -> float | dict[str, Any] | None:
        """Look up the predicted score for pair `(a, b)` by caller ID, returning `None` if unscored."""
        l_ids = self.left_ids if self.verb == "link" and self.left_ids is not None else self.ids
        r_ids = self.right_ids if self.verb == "link" and self.right_ids is not None else self.ids
        l_map = {v: i for i, v in enumerate(l_ids)}
        r_map = {v: j for j, v in enumerate(r_ids)}
        if a not in l_map or b not in r_map:
            raise KeyError(f"Pair ({a!r}, {b!r}) not found in result IDs.")
        i, j = l_map[a], r_map[b]
        if self.matrix is not None:
            if self.verb == "stance":
                v = self.matrix[i, j]
                if not np.isfinite(v).all():
                    return None
                p_sup, p_opp, p_neu = float(v[0]), float(v[1]), float(v[2])
                if p_neu >= p_sup and p_neu >= p_opp:
                    rel_lbl = "neither"
                else:
                    rel_lbl = "support" if p_sup >= p_opp else "oppose"
                return {
                    "p": p_sup + p_opp,
                    "p_support": p_sup,
                    "p_oppose": p_opp,
                    "p_neither": p_neu,
                    "relation": rel_lbl,
                }
            val = float(self.matrix[i, j])
            return None if math.isnan(val) else val
        for p in (*self.pairs, *self.review):
            if p["a"] == a and p["b"] == b:
                return dict(p) if self.verb == "stance" else float(p["p"])
            if p["a"] == b and p["b"] == a:
                if self.verb == "order":
                    return 1.0 - float(p["p"])
                if self.symmetric and self.verb != "link":
                    return dict(p) if self.verb == "stance" else float(p["p"])
        return None

    def select(self, *, threshold: float | None = None, precision: float | None = None) -> "Relation":
        """Re-decode decisions and `.review` at a new `threshold` or `precision` without re-running inference."""
        if self._select_fn is None:
            raise RuntimeError(f"select() is not supported on {self.verb!r} results.")
        return self._select_fn(threshold, precision)

    def representatives(self) -> list[Any]:
        """Return one medoid representative item (or input row) per cluster for `same` results."""
        if self.verb != "same":
            raise ValueError("representatives() is only defined on `same` results.")
        id_to_pos = {val: idx for idx, val in enumerate(self.ids)}
        out: list[Any] = []
        for grp in self.clusters:
            if not grp:
                continue
            positions = [id_to_pos[g] for g in grp]
            if len(positions) == 1 or self.matrix is None:
                best = positions[0]
            else:
                sub = self.matrix[np.ix_(positions, positions)].astype(np.float64)
                obs_m = np.isfinite(sub)
                cnts = np.maximum(1, obs_m.sum(axis=1))
                means = np.where(obs_m, sub, 0.0).sum(axis=1) / cnts
                best = positions[int(np.argmax(means))]
            out.append(dict(self._rows[best]) if self._rows is not None else self.items[best])
        return out

    def refine(self, labels: Any) -> "Relation":
        """Re-run with human-reviewed labels (blank labels skipped; empty update is a no-op)."""
        if self._refine_fn is None:
            raise RuntimeError("This Relation cannot be refined because no engine callback is attached.")
        l_ids = self.left_ids if self.verb == "link" and self.left_ids is not None else self.ids
        r_ids = self.right_ids if self.verb == "link" else None
        new_hints = resolve_examples(
            labels,
            l_ids,
            r_ids,
            explicit_left_ids=(self._id_col is not None),
            explicit_right_ids=(self._right_id_col is not None) if self.verb == "link" else None,
            same_side=(self.verb != "link"),
        )
        if not new_hints:
            return self

        def _canon(i: int, j: int, h: int) -> tuple[tuple[int, int], int]:
            if self.verb in ("same", "stance") and self.symmetric and j < i:
                return (j, i), h
            if self.verb == "order" and j < i:
                inv = HINT_NO if h == HINT_YES else (HINT_YES if h == HINT_NO else h)
                return (j, i), inv
            return (i, j), h

        merged: dict[tuple[int, int], int] = {}
        for i, j, h in self._prior_hints:
            k, v = _canon(i, j, h)
            merged[k] = v
        for i, j, h in new_hints:
            k, v = _canon(i, j, h)
            merged[k] = v
        combined = [(i, j, h) for (i, j), h in merged.items()]
        return self._refine_fn(combined)

    def _link_joined_records(self, how: str = "matched") -> list[dict[str, Any]]:
        if how not in ("matched", "left", "outer"):
            raise ValueError(f"how must be 'matched', 'left', or 'outer'; got {how!r}.")
        l_ids = self.left_ids or []
        r_ids = self.right_ids or []
        l_items = self.left or []
        r_items = self.right or []
        l_map = {v: i for i, v in enumerate(l_ids)}
        r_map = {v: j for j, v in enumerate(r_ids)}

        def _row_dict(rows: list[dict[str, Any]] | None, items: list[str], ids: list[Any], idx: int, prefix: str) -> dict[str, Any]:
            if rows is not None:
                return {f"{prefix}{k}": v for k, v in rows[idx].items()}
            return {f"{prefix}id": ids[idx], f"{prefix}text": items[idx]}

        def _all_keys(rows: list[dict[str, Any]] | None) -> list[str]:
            if not rows:
                return ["id", "text"]
            keys: list[str] = []
            seen: set[str] = set()
            for r in rows:
                for k in r.keys():
                    if k not in seen:
                        seen.add(k)
                        keys.append(k)
            return keys

        l_key_list = _all_keys(self._rows)
        r_key_list = _all_keys(self._right_rows)
        collide = bool(set(l_key_list) & set(r_key_list))
        lp = "left_" if collide else ""
        rp = "right_" if collide else ""
        all_r_keys = [f"{rp}{k}" for k in r_key_list]
        all_l_keys = [f"{lp}{k}" for k in l_key_list]
        p_col = "weave_match_p" if "match_p" in set(all_l_keys) | set(all_r_keys) else "match_p"

        recs: list[dict[str, Any]] = []
        matched_l: set[Any] = set()
        matched_r: set[Any] = set()
        for m in self.pairs:
            li, rj = l_map[m["a"]], r_map[m["b"]]
            matched_l.add(m["a"])
            matched_r.add(m["b"])
            rec = _row_dict(self._rows, l_items, l_ids, li, lp)
            rec.update(_row_dict(self._right_rows, r_items, r_ids, rj, rp))
            rec[p_col] = float(m["p"])
            recs.append(rec)

        if how in ("left", "outer"):
            for lid in self.unmatched_left:
                if lid in matched_l:
                    continue
                li = l_map[lid]
                rec = _row_dict(self._rows, l_items, l_ids, li, lp)
                for rk in all_r_keys:
                    rec[rk] = None
                rec[p_col] = None
                recs.append(rec)
        if how == "outer":
            for rid in self.unmatched_right:
                if rid in matched_r:
                    continue
                rj = r_map[rid]
                rec = {lk: None for lk in all_l_keys}
                rec.update(_row_dict(self._right_rows, r_items, r_ids, rj, rp))
                rec[p_col] = None
                recs.append(rec)
        return recs

    def to_records(self, kind: str = "default", *, how: str = "matched") -> list[dict[str, Any]]:
        """Serialize to list of dicts (`default`, `pairs`, `review`, or `joined` for `link`)."""
        if kind == "pairs":
            return [dict(p) for p in self.pairs]
        if kind == "review":
            return [dict(r) for r in self.review]
        if kind == "joined":
            if self.verb != "link":
                raise ValueError("kind='joined' is only defined on `link` results.")
            return self._link_joined_records(how=how)

        if self.verb == "same":
            cid_of: dict[Any, int] = {}
            for cid, members in enumerate(self.clusters):
                for m in members:
                    cid_of[m] = cid
            recs: list[dict[str, Any]] = []
            for idx, item_id in enumerate(self.ids):
                base = dict(self._rows[idx]) if self._rows is not None else {"id": item_id, "text": self.items[idx]}
                col = "weave_cluster_id" if "cluster_id" in base else "cluster_id"
                base[col] = cid_of.get(item_id, idx)
                recs.append(base)
            return recs

        if self.verb == "order":
            id_to_pos = {val: idx for idx, val in enumerate(self.ids)}
            recs = []
            for row in self.ranking:
                pos = id_to_pos[row["id"]]
                base = dict(self._rows[pos]) if self._rows is not None else {"id": row["id"], "text": row["text"]}
                base["weave_rank" if "rank" in base else "rank"] = row["rank"]
                base["weave_score" if "score" in base else "score"] = row["score"]
                recs.append(base)
            return recs

        if self.verb == "link" and how != "matched":
            return self._link_joined_records(how=how)

        return [dict(p) for p in self.pairs]

    def to_df(self, kind: str = "default", *, how: str = "matched") -> Any:
        """Convert results to a `pandas.DataFrame` (lazy import; zero hard dependency).

        For `link`, pass `how='matched'|'left'|'outer'` (or `kind='joined'`) for a full two-table crosswalk.
        """
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("to_df() requires pandas (`uv add pandas`).") from exc
        if self.verb == "link" and kind == "default" and (self._rows is not None or self._right_rows is not None or how != "matched"):
            return pd.DataFrame(self._link_joined_records(how=how))
        return pd.DataFrame(self.to_records(kind=kind, how=how))

    def to_networkx(self) -> Any:
        """Convert predicted relationships into a `networkx.Graph` or `DiGraph` (lazy import)."""
        try:
            import networkx as nx
        except ImportError as exc:
            raise ImportError("to_networkx() requires networkx (`uv add networkx`).") from exc

        directed = self.verb in ("edge", "order") or (self.verb == "stance" and not self.symmetric)
        g = nx.DiGraph() if directed else nx.Graph()
        if self.verb == "link" and self.left is not None and self.right is not None:
            l_ids = self.left_ids or list(range(len(self.left)))
            r_ids = self.right_ids or list(range(len(self.right)))
            for lid, txt in zip(l_ids, self.left):
                g.add_node(("left", lid), side="left", id=lid, text=txt)
            for rid, txt in zip(r_ids, self.right):
                g.add_node(("right", rid), side="right", id=rid, text=txt)
            for p in self.pairs:
                g.add_edge(("left", p["a"]), ("right", p["b"]), p=p["p"])
            return g

        for item_id, txt in zip(self.ids, self.items):
            g.add_node(item_id, text=txt)
        for p in self.pairs:
            attrs = {k: v for k, v in p.items() if k not in ("a", "b", "a_text", "b_text")}
            g.add_edge(p["a"], p["b"], **attrs)
        return g


class Index:
    """Stateful cached-crowd index for incremental onboarding (`w.index(items, criterion).add(new_items)`)."""

    def __init__(
        self,
        engine: Any,
        cache: dict[str, Any],
        verb: str,
        criterion: str,
        items: list[str],
        ids: list[Any],
        *,
        on: str | Sequence[str] | None = None,
        id_col: str | None = None,
        mode: str = "fast",
        threshold: float = 0.50,
    ) -> None:
        self._engine = engine
        self._cache = cache
        self.verb = verb
        self.criterion = criterion
        self.items = list(items)
        self.ids = list(ids)
        self._on = on
        self._id_col = id_col
        self.mode = mode
        self.threshold = threshold

    def __repr__(self) -> str:
        return f"Index({self.verb}, N={len(self.items)}, mode={self.mode})"

    def add(
        self,
        new_data: Any,
        *,
        on: str | Sequence[str] | None = None,
        id: str | None = None,
        mode: str | None = None,
        threshold: float | None = None,
    ) -> Relation:
        """Score `new_data` against the cached reference set without recomputing lower layers of existing items."""
        use_on = self._on if on is None else on
        use_id = self._id_col if id is None else id
        new_texts, new_ids, _, _ = extract_records(new_data, on=use_on, id=use_id)
        if not new_texts:
            raise ValueError("add() requires at least one new item.")
        existing_set = set(self.ids)
        if use_id is None:
            next_i = len(self.items)
            gen_ids: list[Any] = []
            for _ in new_texts:
                while next_i in existing_set:
                    next_i += 1
                gen_ids.append(next_i)
                existing_set.add(next_i)
                next_i += 1
            new_ids = gen_ids
        else:
            clash = [x for x in new_ids if x in existing_set]
            if clash:
                raise ValueError(f"New item IDs collide with indexed IDs: {clash[:5]}")
        return self._engine._score_against_index(
            self,
            new_texts=new_texts,
            new_ids=new_ids,
            mode=mode or self.mode,
            threshold=self.threshold if threshold is None else threshold,
        )

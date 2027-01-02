"""Label-blind, deterministic evidence-preserving window packing for Weave v0.2.

When a room's items overflow their per-item token caps, naive prefix truncation discards
late-appearing relational evidence (recording references, book/page pairs, instrument
numbers, statutory citations, exact fractional interests, and operative action/exclusion
cues).

This module preserves that evidence strictly from raw input text without mutating any
non-overflowing item.
"""

from __future__ import annotations

import bisect
from contextlib import contextmanager
import re
import threading
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Compiled Identifier & Governing Cue Patterns (lowercase ASCII)
# ---------------------------------------------------------------------------

_VOL_PAGE_LOW_RE = re.compile(
    r"\b(?:vol(?:ume)?\.?|book|bk\.?|liber|lib\.?|v\.)\s*"
    r"([a-z]?\d+[a-z]?|[a-z])\s*"
    r"(?:[,;/\-]\s*|\s+)"
    r"(?:pp?\.?|pgs?\.?|pages?|fol(?:io)?\.?)\s*"
    r"(\d+(?:\s*[-\u2013]\s*\d+)?)",
    re.ASCII,
)

_SLASH_LEFT_REF_LOW_RE = re.compile(
    r"\b([a-z]{2,8}\.?)\s+([a-z]?\d+[a-z]?|[a-z])\s*$",
    re.ASCII,
)
_SLASH_RIGHT_NUM_RE = re.compile(
    r"^\s*(\d+)\b(?!/\d)",
    re.ASCII,
)
_FRAC_LEFT_RE = re.compile(r"(?<![\d/])(\d{1,4})$", re.ASCII)
_FRAC_RIGHT_RE = re.compile(r"^(\d{1,4})(?![\d/])", re.ASCII)

_SLASH_RECORD_PREFIXES_LOW: frozenset[str] = frozenset(
    {
        "dr",
        "dt",
        "tr",
        "opr",
        "mr",
        "or",
        "pr",
        "lr",
        "cr",
        "wd",
        "md",
        "rd",
        "qd",
        "ogml",
        "asgn",
        "deed",
        "plat",
        "rec",
        "record",
        "recorded",
    }
)

_YEAR_SERIAL_RE = re.compile(
    r"\b((?:18|19|20)\d{2}-\d{4,})\b",
    re.ASCII,
)

_INST_LABELED_LOW_RE = re.compile(
    r"\b(?:inst(?:rument)?\.?|doc(?:ument)?\.?|file|filing|entry|reception)\s*"
    r"(?:no\.?\s*|#\s*)?(?!(?:18|19|20)\d{2}-\d{4,}\b)([a-z0-9][a-z0-9-]{2,20})\b",
    re.ASCII,
)

_STATUTE_SYM_LOW_RE = re.compile(
    r"§§?\s*([a-z0-9]+(?:[.\-][a-z0-9]+)*(?:\([a-z0-9]+\))*)",
    re.ASCII,
)
_STATUTE_WORD_LOW_RE = re.compile(
    r"\b(?:sec(?:tion)?s?\.?|art(?:icle)?s?\.?|para(?:graph)?\.?|clause|rule|reg(?:ulation)?\.?)\s+"
    r"([a-z0-9]+(?:[.\-][a-z0-9]+)*(?:\([a-z0-9]+\))*)",
    re.ASCII,
)
_SURVEY_SEC_FOLLOW_LOW_RE = re.compile(
    r"^\s*,?\s*(?:blk\.?|block|twp\.?|township|t\d+[ns]|r\d+[ew])\b",
    re.ASCII,
)
_STATUTE_LAW_LOW_RE = re.compile(
    r"\b(?:pub\.?\s*l\.?|public\s+law|law|decree|act|statute|ordinance|directive)\s+"
    r"(?:no\.?\s*|#\s*)?(\d+(?:[-/]\d+)*[a-z]?(?:\([a-z0-9]+\))*)",
    re.ASCII,
)

_HASH_TAG_RE = re.compile(r"(?<![A-Za-z0-9])#(\d{2,6})(?![\d-])\b", re.ASCII)
_ID_TAG_RE = re.compile(r"\bID\s*[:#]\s*(\d+)\b", re.ASCII)
_ALPHA_CODE_RE = re.compile(r"\b([A-Z]{2,5}[-\s]\d{2,5}[A-Z]?)\b", re.ASCII)

_CUE_LOW_RE = re.compile(
    r"\b(?:"
    r"save\s+and\s+except|"
    r"subject\s+to|"
    r"do\s+not\s+confuse|"
    r"distinct\s+from|"
    r"subsequently\s+affected\s+by|"
    r"clerk\s+margin\s+note|"
    r"except(?:ing|ed)?|"
    r"exclud(?:ing|es|ed)|"
    r"unrelated|"
    r"distinguishing|"
    r"amend(?:ing|s|ed)?|"
    r"assign(?:ing|s|ed)?|"
    r"releas(?:ing|es|ed)|"
    r"modif(?:ying|ies|ied)|"
    r"repeal(?:ing|s|ed)?|"
    r"supersed(?:ing|es|ed)|"
    r"deriv(?:ing|es|ed)|"
    r"ratif(?:ying|ies|ed)|"
    r"correct(?:ing|s|ed)|"
    r"surrender(?:ing|s|ed)|"
    r"harmoniz(?:ing|es|ed)|"
    r"renumber(?:ing|ed)|"
    r"heir(?:ship|s)?|"
    r"merger|"
    r"successor(?:s)?|"
    r"convey(?:ing|s|ed|ance)?|"
    r"carv(?:ing|ed)"
    r")\b",
    re.ASCII,
)

_CODE_STOP_PREFIXES: frozenset[str] = frozenset(
    {
        "JAN",
        "FEB",
        "MAR",
        "APR",
        "MAY",
        "JUN",
        "JUL",
        "AUG",
        "SEP",
        "OCT",
        "NOV",
        "DEC",
        "VOL",
        "SEC",
        "BLK",
        "TWP",
        "RNG",
        "REC",
        "DOC",
        "PG",
        "PP",
        "NO",
        "DR",
        "DT",
        "TR",
        "OPR",
        "MR",
        "OR",
        "PR",
        "WD",
        "MD",
        "RD",
        "QD",
        "CFR",
        "USC",
    }
)


@dataclass(frozen=True, slots=True)
class IdentifierSpan:
    """A character span extracted from raw item text with its normalized room-local key."""

    start: int
    end: int
    key: str
    kind: str  # "bp" | "inst" | "statute" | "fraction" | "code" | "cue"


# ---------------------------------------------------------------------------
# Normalization & Identifier Extraction
# ---------------------------------------------------------------------------


def _norm_num_token(raw: str) -> str:
    s = raw.strip()
    if s.isascii() and s.isdigit():
        return s.lstrip("0") or "0"
    return s


def _spans_overlap(a_start: int, a_end: int, ranges: list[tuple[int, int]]) -> bool:
    for r_s, r_e in ranges:
        if a_start < r_e and r_s < a_end:
            return True
    return False


def _extract_slash_and_fraction_tuples(
    t_low: str,
    occupied: list[tuple[int, int]],
    out: list[tuple[int, int, str, str]],
) -> None:
    """Scan around literal `/` positions to extract slash recording refs and fractions."""
    pos = t_low.find("/")
    text_len = len(t_low)
    while pos != -1:
        win_r = t_low[pos + 1 : min(text_len, pos + 10)]
        mr = _SLASH_RIGHT_NUM_RE.match(win_r)
        if mr is not None:
            pg_str = mr.group(1)
            r_end = pos + 1 + mr.end(1)
            win_l_start = max(0, pos - 20)
            ml = _SLASH_LEFT_REF_LOW_RE.search(t_low[win_l_start:pos])
            matched_slash_ref = False
            if ml is not None and ml.group(1).rstrip(".") in _SLASH_RECORD_PREFIXES_LOW:
                ms = win_l_start + ml.start()
                if not occupied or not _spans_overlap(ms, r_end, occupied):
                    key = f"bp:{_norm_num_token(ml.group(2))}:{_norm_num_token(pg_str)}"
                    out.append((ms, r_end, key, "bp"))
                    occupied.append((ms, r_end))
                    matched_slash_ref = True

            if (
                not matched_slash_ref
                and pos > 0
                and pos + 1 < text_len
                and t_low[pos - 1].isdigit()
                and t_low[pos + 1].isdigit()
            ):
                fl = _FRAC_LEFT_RE.search(t_low[max(0, pos - 5) : pos])
                fr = _FRAC_RIGHT_RE.match(t_low[pos + 1 : min(text_len, pos + 6)])
                if fl is not None and fr is not None:
                    fs = max(0, pos - 5) + fl.start(1)
                    fe = pos + 1 + fr.end(1)
                    if (fs == 0 or t_low[fs - 1] != "/") and (fe >= text_len or t_low[fe] != "/"):
                        num_i, den_i = int(fl.group(1)), int(fr.group(1))
                        if den_i != 0 and not (num_i >= 1800 and den_i >= 1800):
                            if not occupied or not _spans_overlap(fs, fe, occupied):
                                out.append((fs, fe, f"frac:{num_i}/{den_i}", "fraction"))
                                occupied.append((fs, fe))

        pos = t_low.find("/", pos + 1)


def _extract_item_span_tuples(
    text: str,
    *,
    include_cues: bool = False,
    cue_char_offset: int = 0,
) -> list[tuple[int, int, str, str]]:
    """Fast internal span extractor returning `(start, end, key, kind)` tuples."""
    out: list[tuple[int, int, str, str]] = []
    occupied_bp: list[tuple[int, int]] = []
    t_low = text.lower()
    if len(t_low) != len(text):
        t_low = "".join(ch.lower() if len(ch.lower()) == 1 else ch for ch in text)

    for m in _VOL_PAGE_LOW_RE.finditer(t_low):
        vol_raw = m.group(1)
        pg_raw = m.group(2)
        dash_idx = pg_raw.find("-")
        if dash_idx == -1:
            dash_idx = pg_raw.find("\u2013")
        if dash_idx != -1:
            pg_raw = pg_raw[:dash_idx]
        key = f"bp:{_norm_num_token(vol_raw)}:{_norm_num_token(pg_raw)}"
        ms, me = m.start(), m.end()
        out.append((ms, me, key, "bp"))
        occupied_bp.append((ms, me))

    occupied_inst: list[tuple[int, int]] = []
    if "-" in t_low:
        for m in _YEAR_SERIAL_RE.finditer(t_low):
            s1, e1 = m.start(1), m.end(1)
            out.append((s1, e1, f"inst:{m.group(1)}", "inst"))
            occupied_inst.append((s1, e1))

    if (
        "inst" in t_low
        or "doc" in t_low
        or "file" in t_low
        or "filing" in t_low
        or "entry" in t_low
        or "reception" in t_low
    ):
        for m in _INST_LABELED_LOW_RE.finditer(t_low):
            raw_id = m.group(1)
            if not any(ch.isdigit() for ch in raw_id):
                continue
            ms, me = m.start(), m.end()
            if occupied_bp and _spans_overlap(ms, me, occupied_bp):
                continue
            if occupied_inst and _spans_overlap(m.start(1), m.end(1), occupied_inst):
                continue
            out.append((ms, me, f"inst:{raw_id}", "inst"))
            occupied_inst.append((ms, me))

    occupied_all = occupied_bp + occupied_inst

    if "/" in t_low:
        _extract_slash_and_fraction_tuples(t_low, occupied_all, out)

    if "§" in t_low:
        for m in _STATUTE_SYM_LOW_RE.finditer(t_low):
            ms, me = m.start(), m.end()
            if occupied_all and _spans_overlap(ms, me, occupied_all):
                continue
            norm = m.group(1).replace(" ", "")
            out.append((ms, me, f"stat:{norm}", "statute"))
            occupied_all.append((ms, me))

    if (
        "sec" in t_low
        or "art" in t_low
        or "para" in t_low
        or "clause" in t_low
        or "rule" in t_low
        or "reg" in t_low
    ):
        for m in _STATUTE_WORD_LOW_RE.finditer(t_low):
            ms, me = m.start(), m.end()
            if occupied_all and _spans_overlap(ms, me, occupied_all):
                continue
            sec_g = m.group(1)
            if not any(ch.isdigit() for ch in sec_g):
                continue
            if m.group(0)[:3] == "sec" and _SURVEY_SEC_FOLLOW_LOW_RE.match(t_low[me : me + 24]):
                continue
            norm = sec_g.replace(" ", "")
            out.append((ms, me, f"stat:{norm}", "statute"))
            occupied_all.append((ms, me))

    if (
        "law" in t_low
        or "decree" in t_low
        or "pub." in t_low
        or "statute" in t_low
        or "ordinance" in t_low
        or "directive" in t_low
        or "act " in t_low
    ):
        for m in _STATUTE_LAW_LOW_RE.finditer(t_low):
            ms, me = m.start(), m.end()
            if occupied_all and _spans_overlap(ms, me, occupied_all):
                continue
            norm = m.group(1).replace(" ", "")
            out.append((ms, me, f"stat:law:{norm}", "statute"))
            occupied_all.append((ms, me))

    if "#" in text:
        for m in _HASH_TAG_RE.finditer(text):
            ms, me = m.start(), m.end()
            if occupied_all and _spans_overlap(ms, me, occupied_all):
                continue
            out.append((ms, me, f"code:#{m.group(1)}", "code"))
            occupied_all.append((ms, me))
    if "ID" in text:
        for m in _ID_TAG_RE.finditer(text):
            ms, me = m.start(), m.end()
            if occupied_all and _spans_overlap(ms, me, occupied_all):
                continue
            out.append((ms, me, f"code:id:{_norm_num_token(m.group(1))}", "code"))
            occupied_all.append((ms, me))
    for m in _ALPHA_CODE_RE.finditer(text):
        ms, me = m.start(), m.end()
        if occupied_all and _spans_overlap(ms, me, occupied_all):
            continue
        raw_code = m.group(1)
        sep_idx = raw_code.find("-")
        if sep_idx == -1:
            sep_idx = raw_code.find(" ")
        prefix = raw_code[:sep_idx] if sep_idx != -1 else raw_code
        if prefix in _CODE_STOP_PREFIXES:
            continue
        norm = raw_code.strip().replace(" ", "-").lower()
        out.append((ms, me, f"code:{norm}", "code"))

    if include_cues:
        sub = t_low[cue_char_offset:] if cue_char_offset > 0 else t_low
        if sub:
            for m in _CUE_LOW_RE.finditer(sub):
                out.append((cue_char_offset + m.start(), cue_char_offset + m.end(), f"cue:{m.group(0)}", "cue"))

    return out


def extract_item_identifier_spans(
    text: str,
    *,
    include_cues: bool = False,
    cue_char_offset: int = 0,
) -> list[IdentifierSpan]:
    """Extract normalized identifier spans (and optionally governing cues) from raw text."""
    return [
        IdentifierSpan(s, e, k, kind)
        for s, e, k, kind in _extract_item_span_tuples(
            text, include_cues=include_cues, cue_char_offset=cue_char_offset
        )
    ]


# ---------------------------------------------------------------------------
# Tokenizer Helpers (Fast Rust Backend, HF Fast/Slow, and Minimal Tokenizers)
# ---------------------------------------------------------------------------


def _unwrap_token_ids(raw: Any) -> list[int]:
    if isinstance(raw, list):
        return [int(x) for x in raw]
    if isinstance(raw, tuple):
        return [int(x) for x in raw]
    if isinstance(raw, Mapping) and "input_ids" in raw:
        val = raw["input_ids"]
        if isinstance(val, (list, tuple)) and val and isinstance(val[0], (list, tuple)):
            return [int(x) for x in val[0]]
        return [int(x) for x in val]
    if hasattr(raw, "input_ids"):
        val = raw.input_ids
        if hasattr(val, "tolist"):
            val = val.tolist()
        if isinstance(val, (list, tuple)) and val and isinstance(val[0], (list, tuple)):
            return [int(x) for x in val[0]]
        return [int(x) for x in val]
    if hasattr(raw, "ids"):
        return [int(x) for x in raw.ids]
    if hasattr(raw, "tolist"):
        val = raw.tolist()
        if isinstance(val, list) and val and isinstance(val[0], list):
            return [int(x) for x in val[0]]
        return [int(x) for x in val]
    return [int(x) for x in list(raw)]


_BACKEND_TOKENIZER_LOCK = threading.RLock()


@contextmanager
def preserve_backend_tokenizer_state(tokenizer: Any) -> Iterator[None]:
    """Serialize access to a shared fast tokenizer and restore its truncation/padding state."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    with _BACKEND_TOKENIZER_LOCK:
        saved_trunc = getattr(backend, "truncation", None) if backend is not None else None
        saved_pad = getattr(backend, "padding", None) if backend is not None else None
        try:
            yield
        finally:
            if backend is not None:
                try:
                    if saved_trunc is None:
                        if callable(getattr(backend, "no_truncation", None)):
                            backend.no_truncation()
                    elif callable(getattr(backend, "enable_truncation", None)):
                        backend.enable_truncation(**saved_trunc)
                    if saved_pad is None:
                        if callable(getattr(backend, "no_padding", None)):
                            backend.no_padding()
                    elif callable(getattr(backend, "enable_padding", None)):
                        backend.enable_padding(**saved_pad)
                except Exception:
                    pass


def _encode_batch_backend_untruncated(tokenizer: Any, texts: list[str]) -> list[Any] | None:
    """Encode via `backend_tokenizer.encode_batch` without truncation/padding, preserving prior state."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not callable(getattr(backend, "encode_batch", None)):
        return None
    with preserve_backend_tokenizer_state(tokenizer):
        saved_trunc = getattr(backend, "truncation", None)
        saved_pad = getattr(backend, "padding", None)
        if saved_trunc is not None and not callable(getattr(backend, "no_truncation", None)):
            return None
        if saved_pad is not None and not callable(getattr(backend, "no_padding", None)):
            return None
        try:
            if saved_trunc is not None:
                backend.no_truncation()
            if saved_pad is not None:
                backend.no_padding()
            encs = backend.encode_batch(texts, add_special_tokens=False)
            return encs if len(encs) == len(texts) else None
        except Exception:
            return None


def _encode_single(tokenizer: Any, text: str) -> list[int]:
    encs = _encode_batch_backend_untruncated(tokenizer, [text])
    if encs is not None:
        return list(encs[0].ids)
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            return _unwrap_token_ids(encode_fn(text, add_special_tokens=False, truncation=False))
        except TypeError:
            try:
                return _unwrap_token_ids(encode_fn(text, add_special_tokens=False))
            except TypeError:
                return _unwrap_token_ids(encode_fn(text))
    if callable(tokenizer):
        try:
            return _unwrap_token_ids(
                tokenizer(text, add_special_tokens=False, truncation=False, padding=False)
            )
        except TypeError:
            try:
                return _unwrap_token_ids(tokenizer(text, add_special_tokens=False))
            except TypeError:
                return _unwrap_token_ids(tokenizer(text))
    raise TypeError(f"Unsupported tokenizer object without encode() or __call__(): {type(tokenizer)!r}")


def _batch_encode_ids(tokenizer: Any, texts: list[str]) -> list[list[int]]:
    if not texts:
        return []
    encs = _encode_batch_backend_untruncated(tokenizer, texts)
    if encs is not None:
        return [e.ids for e in encs]
    if callable(tokenizer) and bool(getattr(tokenizer, "is_fast", False)):
        try:
            with preserve_backend_tokenizer_state(tokenizer):
                enc = tokenizer(
                    texts,
                    add_special_tokens=False,
                    truncation=False,
                    padding=False,
                )
            raw_ids = enc["input_ids"] if isinstance(enc, Mapping) else getattr(enc, "input_ids", None)
            if raw_ids is not None and len(raw_ids) == len(texts):
                return raw_ids
        except Exception:
            pass
    return [_encode_single(tokenizer, t) for t in texts]


def _batch_encode_lens(tokenizer: Any, texts: list[str]) -> list[int]:
    if not texts:
        return []
    encs = _encode_batch_backend_untruncated(tokenizer, texts)
    if encs is not None:
        return [len(e) for e in encs]
    return [len(ids) for ids in _batch_encode_ids(tokenizer, texts)]


def _decode_single(tokenizer: Any, tok_ids: list[int]) -> str:
    decode_fn = getattr(tokenizer, "decode", None)
    if not callable(decode_fn):
        raise TypeError("Tokenizer has no decode() method")
    try:
        return str(decode_fn(tok_ids, skip_special_tokens=False))
    except TypeError:
        return str(decode_fn(tok_ids))


def _batch_decode_ids(tokenizer: Any, tok_id_seqs: list[list[int]]) -> list[str]:
    if not tok_id_seqs:
        return []
    batch_decode_fn = getattr(tokenizer, "batch_decode", None)
    if callable(batch_decode_fn):
        try:
            return [str(s) for s in batch_decode_fn(tok_id_seqs, skip_special_tokens=False)]
        except TypeError:
            return [str(s) for s in batch_decode_fn(tok_id_seqs)]
    return [_decode_single(tokenizer, seq) for seq in tok_id_seqs]


def _compute_fallback_token_char_spans(
    text: str,
    toks: list[int],
    tokenizer: Any,
) -> list[tuple[int, int]]:
    """Map each token index to `(char_start, char_end)` for slow or custom tokenizers."""
    n_toks = len(toks)
    n_chars = len(text)
    if n_toks == 0:
        return []
    if n_chars == 0:
        return [(0, 0)] * n_toks

    decode_fn = getattr(tokenizer, "decode", None)
    if callable(decode_fn):
        spans: list[tuple[int, int]] = []
        cursor = 0
        for idx, tid in enumerate(toks):
            piece = ""
            try:
                piece = str(decode_fn([tid], skip_special_tokens=False))
            except TypeError:
                try:
                    piece = str(decode_fn([tid]))
                except Exception:
                    piece = ""
            except Exception:
                piece = ""

            if piece:
                pos = text.find(piece, cursor, min(n_chars, cursor + max(32, len(piece) * 4)))
                if pos != -1:
                    end_pos = pos + len(piece)
                    spans.append((pos, end_pos))
                    cursor = end_pos
                    continue
                stripped = piece.lstrip()
                if stripped:
                    pos = text.find(stripped, cursor, min(n_chars, cursor + max(32, len(stripped) * 4)))
                    if pos != -1:
                        end_pos = pos + len(stripped)
                        spans.append((pos, end_pos))
                        cursor = end_pos
                        continue
            approx_end = min(n_chars, max(cursor, int(round((idx + 1) * n_chars / n_toks))))
            spans.append((cursor, approx_end))
            cursor = approx_end
        return spans

    if n_toks == n_chars:
        return [(i, i + 1) for i in range(n_toks)]
    return [
        (int(i * n_chars // n_toks), max(int(i * n_chars // n_toks) + 1, int((i + 1) * n_chars // n_toks)))
        for i in range(n_toks)
    ]


def _char_span_to_token_interval_from_offsets(
    char_start: int,
    char_end: int,
    offsets: list[tuple[int, int]],
) -> tuple[int, int] | None:
    """Map `[char_start, char_end)` to minimal covering token interval `[t_start, t_end)` on sorted offsets."""
    n_toks = len(offsets)
    if n_toks == 0 or char_end <= char_start:
        return None
    idx = bisect.bisect_right(offsets, (char_start, 1 << 30)) - 1
    if idx < 0:
        idx = 0
    while idx < n_toks and offsets[idx][1] <= char_start:
        idx += 1
    if idx >= n_toks:
        return None
    t_start = idx
    t_end = bisect.bisect_left(offsets, (char_end, 0), lo=t_start)
    if t_end <= t_start:
        t_end = min(n_toks, t_start + 1)
    return (t_start, t_end)


def _char_span_to_token_interval_rust(
    char_start: int,
    char_end: int,
    rust_enc: Any,
    n_toks: int,
) -> tuple[int, int] | None:
    """Map `[char_start, char_end)` directly via zero-copy Rust `Encoding.char_to_token`."""
    if n_toks == 0 or char_end <= char_start:
        return None
    t_start = rust_enc.char_to_token(char_start)
    if t_start is None:
        p = char_start + 1
        while p < char_end and t_start is None:
            t_start = rust_enc.char_to_token(p)
            p += 1
        if t_start is None:
            return None
    t_last = rust_enc.char_to_token(char_end - 1)
    if t_last is None:
        p = char_end - 2
        while p >= char_start and t_last is None:
            t_last = rust_enc.char_to_token(p)
            p -= 1
        if t_last is None:
            t_last = t_start
    t_end = t_last + 1 if t_last >= t_start else t_start + 1
    if t_end > n_toks:
        t_end = n_toks
    return (int(t_start), int(t_end))


# ---------------------------------------------------------------------------
# Fast Sorted-Interval Merging & Progressive Radius Expansion
# ---------------------------------------------------------------------------


def _insert_interval_merged(
    selected: list[tuple[int, int]],
    cand_s: int,
    cand_e: int,
    sep_len: int,
) -> tuple[list[tuple[int, int]], int]:
    """Insert `[cand_s, cand_e)` into already-sorted disjoint `selected`, bridging gaps `<= sep_len`."""
    if cand_e <= cand_s:
        cost = sum(e - s for s, e in selected) + max(0, len(selected) - 1) * sep_len
        return selected, cost

    out: list[tuple[int, int]] = []
    inserted = False
    ns, ne = cand_s, cand_e
    for s, e in selected:
        if e + sep_len < ns:
            out.append((s, e))
        elif ne + sep_len < s:
            if not inserted:
                out.append((ns, ne))
                inserted = True
            out.append((s, e))
        else:
            if s < ns:
                ns = s
            if e > ne:
                ne = e
    if not inserted:
        out.append((ns, ne))

    cost = sum(e - s for s, e in out) + max(0, len(out) - 1) * sep_len
    return out, cost


def _cluster_colocated_anchors(
    anchors: list[tuple[int, int, str, str]],
    gap_tokens: int = 6,
) -> list[list[tuple[int, int, str, str]]]:
    """Group complementary `(bp, inst)` alias pairs within `gap_tokens` describing one instrument."""
    if not anchors:
        return []
    ordered = sorted(anchors, key=lambda x: (x[0], x[1]))
    clusters: list[list[tuple[int, int, str, str]]] = [[ordered[0]]]
    for item in ordered[1:]:
        prev_cluster = clusters[-1]
        prev_last = prev_cluster[-1]
        prev_kinds = {a[3] for a in prev_cluster}
        is_complementary_bp_inst = (
            item[3] in ("bp", "inst")
            and prev_last[3] in ("bp", "inst")
            and item[3] not in prev_kinds
            and len(prev_cluster) == 1
            and item[0] <= prev_last[1] + gap_tokens
        )
        if is_complementary_bp_inst:
            prev_cluster.append(item)
        else:
            clusters.append([item])
    return clusters


def _select_intervals_for_overflowing_item(
    *,
    n_toks: int,
    cap: int,
    prefix_tokens: int,
    sep_len: int,
    item_spans: list[tuple[int, int, str, str]],
    doc_freq: Counter[str],
    header_keys: set[str],
    n_items: int,
    offsets: list[tuple[int, int]] | None = None,
    rust_enc: Any = None,
) -> list[tuple[int, int]]:
    """Select strict-order token intervals fitting within `cap` tokens."""
    if cap <= 0:
        return []
    if n_toks <= cap:
        return [(0, n_toks)]

    pref_len = min(cap, min(int(prefix_tokens), max(8, cap // 3)))
    pref_len = max(1, min(pref_len, n_toks, cap))

    primary_anchors: list[tuple[int, int, str, str]] = []
    frac_anchors: list[tuple[int, int, str]] = []
    cue_anchors: list[tuple[int, int]] = []

    if rust_enc is not None:
        for c_s, c_e, key, kind in item_spans:
            iv = _char_span_to_token_interval_rust(c_s, c_e, rust_enc, n_toks)
            if iv is None:
                continue
            t_s, t_e = iv
            if kind == "cue":
                cue_anchors.append((t_s, t_e))
            elif kind == "fraction":
                frac_anchors.append((t_s, t_e, key))
            else:
                primary_anchors.append((t_s, t_e, key, kind))
    else:
        assert offsets is not None
        for c_s, c_e, key, kind in item_spans:
            iv = _char_span_to_token_interval_from_offsets(c_s, c_e, offsets)
            if iv is None:
                continue
            t_s, t_e = iv
            if kind == "cue":
                cue_anchors.append((t_s, t_e))
            elif kind == "fraction":
                frac_anchors.append((t_s, t_e, key))
            else:
                primary_anchors.append((t_s, t_e, key, kind))

    if not primary_anchors and not frac_anchors and not cue_anchors:
        if cap <= sep_len + 2:
            return [(0, cap)]
        body_budget = cap - sep_len
        head_len = max(1, int(round(body_budget * 0.60)))
        tail_len = max(1, body_budget - head_len)
        tail_start = max(head_len, n_toks - tail_len)
        merged, _ = _insert_interval_merged([(0, head_len)], tail_start, n_toks, sep_len)
        return merged

    stat_df_limit = max(12, int(0.60 * n_items))
    code_df_limit = max(12, int(0.40 * n_items))

    clusters = _cluster_colocated_anchors(primary_anchors, gap_tokens=6)

    candidates: list[tuple[int, int, int, int, int]] = []
    seen_key_in_item: set[str] = set()
    id_starts = [t_s for t_s, _, _, _ in primary_anchors]

    for cluster in clusters:
        scored_clause: list[tuple[tuple[int, int, int, int], tuple[int, int, str, str]]] = []
        for anch in cluster:
            t_s, t_e, key, kind = anch
            df = doc_freq[key]
            if kind == "bp" or kind == "inst":
                if df >= 2:
                    base_t, align_r = 0, (0 if key in header_keys else 1)
                else:
                    base_t, align_r = 2, 0
            elif kind == "statute":
                if 2 <= df <= stat_df_limit:
                    base_t, align_r = 0, (0 if key in header_keys else 1)
                elif df == 1:
                    base_t, align_r = 2, 1
                else:
                    base_t, align_r = 4, df
            else:
                if 2 <= df <= code_df_limit:
                    base_t, align_r = 1, (0 if key in header_keys else 1)
                else:
                    base_t, align_r = 4, df
            in_pref_bonus = 0 if t_e <= pref_len else 1
            scored_clause.append(((base_t, align_r, in_pref_bonus, t_e - t_s), anch))
        if len(scored_clause) > 1:
            scored_clause.sort(key=lambda x: x[0])

        for pos_in_clause, ((base_t, align_r, _ipb, span_len), (t_s, t_e, key, _kind)) in enumerate(scored_clause):
            is_dup = key in seen_key_in_item
            seen_key_in_item.add(key)
            if pos_in_clause == 0 and not is_dup:
                tier = base_t
                sub_rank = align_r
            elif pos_in_clause > 0 and not is_dup:
                tier = min(4, base_t + 3)
                sub_rank = align_r
            else:
                tier = 4
                sub_rank = 2
            candidates.append((tier, sub_rank, span_len, t_s, t_e))

    seen_frac: set[str] = set()
    for f_s, f_e, f_key in frac_anchors:
        is_dup = f_key in seen_frac
        seen_frac.add(f_key)
        candidates.append((2 if not is_dup else 4, 1, f_e - f_s, f_s, f_e))

    for c_s, c_e in cue_anchors:
        near_id = any((c_e - 4) <= id_s <= (c_e + 14) for id_s in id_starts)
        candidates.append((2 if near_id else 4, 2 if near_id else 3, c_e - c_s, c_s, c_e))

    candidates.sort()

    selected: list[tuple[int, int]] = [(0, pref_len)]
    cur_cost = pref_len
    accepted_anchors: list[tuple[int, int]] = []

    for _tier, _sub, _slen, a_s, a_e in candidates:
        if cur_cost >= cap:
            break
        covered = False
        for s, e in selected:
            if s <= a_s and a_e <= e:
                covered = True
                break
        if covered:
            if a_e > pref_len:
                accepted_anchors.append((a_s, a_e))
            continue
        trial, trial_cost = _insert_interval_merged(selected, a_s, a_e, sep_len)
        if trial_cost <= cap:
            selected = trial
            cur_cost = trial_cost
            accepted_anchors.append((a_s, a_e))

    if accepted_anchors and cur_cost < cap:
        active_anchors = list(dict.fromkeys(accepted_anchors))
        for radius in (2, 4, 8, 12):
            if cur_cost >= cap or not active_anchors:
                break
            next_active: list[tuple[int, int]] = []
            for a_s, a_e in active_anchors:
                if cur_cost >= cap:
                    break
                cand_s = a_s - radius if a_s > radius else 0
                cand_e = a_e + radius if (a_e + radius) < n_toks else n_toks
                trial, trial_cost = _insert_interval_merged(selected, cand_s, cand_e, sep_len)
                if trial_cost <= cap:
                    selected = trial
                    cur_cost = trial_cost
                    if cand_s > 0 or cand_e < n_toks:
                        next_active.append((a_s, a_e))
                else:
                    trial_l, trial_l_cost = _insert_interval_merged(selected, cand_s, a_e, sep_len)
                    if trial_l_cost <= cap:
                        selected = trial_l
                        cur_cost = trial_l_cost
                        if cand_s > 0:
                            next_active.append((a_s, a_e))
            active_anchors = next_active

    while cur_cost < cap and selected:
        s0, e0 = selected[0]
        if e0 >= n_toks:
            break
        rem = cap - cur_cost
        new_e0 = min(n_toks, e0 + rem)
        trial, trial_cost = _insert_interval_merged(selected, s0, new_e0, sep_len)
        if trial_cost <= cap and trial != selected:
            selected = trial
            cur_cost = trial_cost
        else:
            break

    return selected


def _assemble_token_ids_from_intervals(
    toks: list[int],
    intervals: Sequence[tuple[int, int]],
    sep_toks: list[int],
) -> list[int]:
    out: list[int] = []
    for idx, (s, e) in enumerate(intervals):
        if idx > 0 and sep_toks:
            out.extend(sep_toks)
        out.extend(toks[s:e])
    return out


def _assemble_text_from_char_intervals(
    text: str,
    offsets: list[tuple[int, int]],
    intervals: Sequence[tuple[int, int]],
    separator: str,
) -> str:
    chunks: list[str] = []
    for s, e in intervals:
        if s >= e or s >= len(offsets):
            continue
        c_start = offsets[s][0]
        c_end = offsets[min(e, len(offsets)) - 1][1]
        chunks.append(text[c_start:c_end])
    return separator.join(chunks)


def _enforce_token_cap_preserving_tail(
    *,
    text: str,
    toks: list[int],
    offsets: list[tuple[int, int]] | None,
    intervals: list[tuple[int, int]],
    sep_toks: list[int],
    separator: str,
    cap: int,
    prefix_tokens: int,
    tokenizer: Any,
    has_decode: bool,
) -> str:
    """Trim rare BPE boundary overrun from prefix slack first so late citations stay intact."""
    cur_intervals = list(intervals)
    min_pref = min(cap, max(4, min(prefix_tokens, max(8, cap // 3)) // 2))

    for _ in range(4):
        if has_decode:
            joined = _assemble_token_ids_from_intervals(toks, cur_intervals, sep_toks)
            cand = _decode_single(tokenizer, joined)
        else:
            assert offsets is not None
            cand = _assemble_text_from_char_intervals(text, offsets, cur_intervals, separator)
        re_toks = _encode_single(tokenizer, cand)
        excess = len(re_toks) - cap
        if excess <= 0:
            return cand
        if len(cur_intervals) > 1 and (cur_intervals[0][1] - cur_intervals[0][0]) > min_pref:
            s0, e0 = cur_intervals[0]
            shrink = min(excess, (e0 - s0) - min_pref)
            cur_intervals[0] = (s0, e0 - shrink)
            continue
        widest_idx = max(range(len(cur_intervals)), key=lambda k: cur_intervals[k][1] - cur_intervals[k][0])
        sw, ew = cur_intervals[widest_idx]
        if (ew - sw) > excess + 1:
            cur_intervals[widest_idx] = (sw, ew - excess)
            continue
        break

    if has_decode:
        joined = _assemble_token_ids_from_intervals(toks, cur_intervals, sep_toks)
        cand = _decode_single(tokenizer, joined)
        re_toks = _encode_single(tokenizer, cand)
        while len(re_toks) > cap and re_toks:
            cand = _decode_single(tokenizer, re_toks[:cap])
            new_toks = _encode_single(tokenizer, cand)
            if len(new_toks) >= len(re_toks):
                cand = _decode_single(tokenizer, re_toks[: max(1, cap - 1)])
                break
            re_toks = new_toks
        return cand

    assert offsets is not None
    cand = _assemble_text_from_char_intervals(text, offsets, cur_intervals, separator)
    while len(_encode_single(tokenizer, cand)) > cap and len(cand) > 1:
        cand = cand[:-1]
    return cand


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evidence_preserve_items_for_packing(
    items: Sequence[str],
    tokenizer: Any,
    item_token_caps: Sequence[int] | int,
    *,
    prefix_tokens: int = 24,
    separator: str = " ... ",
    enabled: bool = True,
) -> list[str]:
    """Label-blind, deterministic evidence-preserving window packing for a room of items."""
    if not items:
        return []
    if not enabled:
        return list(items)

    n_items = len(items)
    if isinstance(item_token_caps, int) and not isinstance(item_token_caps, bool):
        caps = [max(1, int(item_token_caps))] * n_items
    else:
        caps = [max(1, int(c)) for c in item_token_caps]
        if len(caps) != n_items:
            raise ValueError(
                f"item_token_caps length ({len(caps)}) must match items length ({n_items})"
            )

    raw_texts = [x if isinstance(x, str) else str(x) for x in items]

    rust_encs: list[Any] | None = None
    all_tok_ids: list[list[int]] | None = None
    all_offsets: list[list[tuple[int, int]]] | None = None

    encs = _encode_batch_backend_untruncated(tokenizer, raw_texts)
    if encs is not None and hasattr(encs[0], "char_to_token") and hasattr(encs[0], "token_to_chars"):
        rust_encs = encs

    if rust_encs is not None:
        overflow_indices = [i for i in range(n_items) if len(rust_encs[i]) > caps[i]]
    else:
        if callable(tokenizer) and bool(getattr(tokenizer, "is_fast", False)):
            try:
                with preserve_backend_tokenizer_state(tokenizer):
                    enc = tokenizer(
                        raw_texts,
                        add_special_tokens=False,
                        return_offsets_mapping=True,
                        truncation=False,
                        padding=False,
                    )
                raw_ids = enc["input_ids"] if isinstance(enc, Mapping) else getattr(enc, "input_ids", None)
                raw_offs = enc["offset_mapping"] if isinstance(enc, Mapping) else getattr(enc, "offset_mapping", None)
                if (
                    raw_ids is not None
                    and raw_offs is not None
                    and len(raw_ids) == n_items
                    and len(raw_offs) == n_items
                ):
                    all_tok_ids = raw_ids
                    all_offsets = raw_offs
            except Exception:
                pass
        if all_tok_ids is None:
            all_tok_ids = [_encode_single(tokenizer, t) for t in raw_texts]
        overflow_indices = [i for i in range(n_items) if len(all_tok_ids[i]) > caps[i]]

    if not overflow_indices:
        return list(items)

    overflow_set = set(overflow_indices)
    item_spans_by_idx: dict[int, list[tuple[int, int, str, str]]] = {}
    doc_freq: Counter[str] = Counter()
    header_keys: set[str] = set()

    for idx, text in enumerate(raw_texts):
        is_ov = idx in overflow_set
        cap = caps[idx]
        pref_len = min(cap, min(int(prefix_tokens), max(8, cap // 3)))
        if not is_ov:
            pref_char_end = len(text)
        elif rust_encs is not None:
            ch_span = rust_encs[idx].token_to_chars(min(pref_len, len(rust_encs[idx])) - 1)
            pref_char_end = int(ch_span[1]) if ch_span is not None else min(len(text), max(40, pref_len * 4))
        elif all_offsets is not None and all_offsets[idx]:
            offs_i = all_offsets[idx]
            pref_char_end = offs_i[min(pref_len, len(offs_i)) - 1][1]
        else:
            pref_char_end = min(len(text), max(40, pref_len * 4))

        spans = _extract_item_span_tuples(
            text,
            include_cues=is_ov,
            cue_char_offset=pref_char_end if is_ov else 0,
        )
        if is_ov:
            item_spans_by_idx[idx] = spans

        seen_keys: set[str] = set()
        for _s, e, key, kind in spans:
            if kind != "cue":
                seen_keys.add(key)
                if kind in ("bp", "inst", "statute", "code") and e <= pref_char_end:
                    header_keys.add(key)
        for k in seen_keys:
            doc_freq[k] += 1

    sep_toks = _encode_single(tokenizer, separator)
    sep_len = max(1, len(sep_toks))
    has_decode = callable(getattr(tokenizer, "decode", None))

    out_items: list[str] = list(items)
    selected_by_idx: dict[int, list[tuple[int, int]]] = {}
    offsets_by_idx: dict[int, list[tuple[int, int]] | None] = {}
    toks_by_idx: dict[int, list[int]] = {}
    decode_seqs: list[list[int]] = []

    for idx in overflow_indices:
        text = raw_texts[idx]
        cap = caps[idx]
        if rust_encs is not None:
            r_enc = rust_encs[idx]
            toks = r_enc.ids
            toks_by_idx[idx] = toks
            offsets_by_idx[idx] = None
            selected = _select_intervals_for_overflowing_item(
                n_toks=len(toks),
                cap=cap,
                prefix_tokens=prefix_tokens,
                sep_len=sep_len,
                item_spans=item_spans_by_idx[idx],
                doc_freq=doc_freq,
                header_keys=header_keys,
                n_items=n_items,
                rust_enc=r_enc,
            )
        else:
            assert all_tok_ids is not None
            toks = all_tok_ids[idx]
            toks_by_idx[idx] = toks
            offsets = (
                all_offsets[idx]
                if all_offsets is not None
                else _compute_fallback_token_char_spans(text, toks, tokenizer)
            )
            offsets_by_idx[idx] = offsets
            selected = _select_intervals_for_overflowing_item(
                n_toks=len(toks),
                cap=cap,
                prefix_tokens=prefix_tokens,
                sep_len=sep_len,
                item_spans=item_spans_by_idx[idx],
                doc_freq=doc_freq,
                header_keys=header_keys,
                n_items=n_items,
                offsets=offsets,
            )
        selected_by_idx[idx] = selected
        if has_decode:
            decode_seqs.append(_assemble_token_ids_from_intervals(toks, selected, sep_toks))

    if has_decode:
        decoded_candidates = _batch_decode_ids(tokenizer, decode_seqs)
    else:
        decoded_candidates = []
        for idx in overflow_indices:
            offs = offsets_by_idx[idx]
            if offs is None:
                offs = rust_encs[idx].offsets if rust_encs is not None else []
                offsets_by_idx[idx] = offs
            decoded_candidates.append(
                _assemble_text_from_char_intervals(raw_texts[idx], offs, selected_by_idx[idx], separator)
            )

    re_lens_batch = _batch_encode_lens(tokenizer, decoded_candidates)
    for pos, idx in enumerate(overflow_indices):
        cap = caps[idx]
        cand = decoded_candidates[pos]
        if re_lens_batch[pos] <= cap:
            out_items[idx] = cand
        else:
            offs = offsets_by_idx[idx]
            if offs is None and not has_decode and rust_encs is not None:
                offs = rust_encs[idx].offsets
            out_items[idx] = _enforce_token_cap_preserving_tail(
                text=raw_texts[idx],
                toks=toks_by_idx[idx],
                offsets=offs,
                intervals=selected_by_idx[idx],
                sep_toks=sep_toks,
                separator=separator,
                cap=cap,
                prefix_tokens=prefix_tokens,
                tokenizer=tokenizer,
                has_decode=has_decode,
            )

    return out_items


def apply_evidence_preservation_to_blocks(
    blocks: Sequence[dict[str, Any]],
    tokenizer: Any,
    max_item_tokens: int,
    *,
    prefix_tokens: int = 24,
    separator: str = " ... ",
    enabled: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Apply `evidence_preserve_items_for_packing` to relational block dicts before packing.

    Respects `pack_relational_blocks`'s 1-token `<POOL>` reserve (`max_item_tokens - 1`),
    as well as optional per-block `item_token_caps` / `max_item_tokens` overrides.
    Returns `(new_blocks, n_compressed_items)` leaving non-overflowing blocks untouched.
    """
    if not enabled or not blocks:
        return list(blocks), 0

    default_cap = max(1, int(max_item_tokens) - 1)
    out_blocks: list[dict[str, Any]] = []
    total_compressed = 0

    for blk in blocks:
        raw_caps = blk.get("item_token_caps")
        if raw_caps is not None:
            if isinstance(raw_caps, int) and not isinstance(raw_caps, bool):
                eff_caps: Sequence[int] | int = min(default_cap, max(1, int(raw_caps)))
            else:
                eff_caps = [min(default_cap, max(1, int(c))) for c in raw_caps]
        elif blk.get("max_item_tokens") is not None:
            eff_caps = min(default_cap, max(1, int(blk["max_item_tokens"]) - 1))
        else:
            eff_caps = default_cap

        if str(blk.get("mode", "")) == "link":
            left_items = list(blk.get("left") or [])
            right_items = list(blk.get("right") or [])
            combined = left_items + right_items
            preserved = evidence_preserve_items_for_packing(
                combined,
                tokenizer,
                eff_caps,
                prefix_tokens=prefix_tokens,
                separator=separator,
                enabled=enabled,
            )
            n_comp = sum(1 for a, b in zip(combined, preserved) if a != b)
            total_compressed += n_comp
            if n_comp == 0:
                out_blocks.append(blk)
            else:
                nl = len(left_items)
                out_blocks.append({**blk, "left": preserved[:nl], "right": preserved[nl:]})
        else:
            items = list(blk.get("items") or [])
            preserved = evidence_preserve_items_for_packing(
                items,
                tokenizer,
                eff_caps,
                prefix_tokens=prefix_tokens,
                separator=separator,
                enabled=enabled,
            )
            n_comp = sum(1 for a, b in zip(items, preserved) if a != b)
            total_compressed += n_comp
            if n_comp == 0:
                out_blocks.append(blk)
            else:
                out_blocks.append({**blk, "items": preserved})

    return out_blocks, total_compressed


def compute_room_evidence_retention_stats(
    original_items: Sequence[str],
    packed_items: Sequence[str],
    edges: Sequence[tuple[int, int]] | None = None,
    *,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Measure explicit identifier and edge citation retention between original and packed items."""
    if len(original_items) != len(packed_items):
        raise ValueError(
            f"original_items ({len(original_items)}) and packed_items ({len(packed_items)}) length mismatch"
        )

    n_items = len(original_items)
    primary_kinds = {"bp", "inst", "statute", "code"}

    orig_keys: list[set[str]] = []
    packed_keys: list[set[str]] = []
    orig_df: Counter[str] = Counter()

    for orig, packed in zip(original_items, packed_items):
        o_set = {k for _s, _e, k, kind in _extract_item_span_tuples(str(orig)) if kind in primary_kinds}
        p_set = {k for _s, _e, k, kind in _extract_item_span_tuples(str(packed)) if kind in primary_kinds}
        orig_keys.append(o_set)
        packed_keys.append(p_set)
        for k in o_set:
            orig_df[k] += 1

    cross_keys = {k for k, cnt in orig_df.items() if cnt >= 2}
    cross_mentions_orig = sum(len(ks & cross_keys) for ks in orig_keys)
    cross_mentions_retained = sum(len(ok & pk & cross_keys) for ok, pk in zip(orig_keys, packed_keys))

    n_edges = 0
    n_cited_orig = 0
    n_cited_retained = 0
    if edges is not None:
        for e in edges:
            u, v = int(e[0]), int(e[1])
            if not (0 <= u < n_items and 0 <= v < n_items) or u == v:
                continue
            n_edges += 1
            shared_orig = orig_keys[u] & orig_keys[v]
            if shared_orig:
                n_cited_orig += 1
                if shared_orig & packed_keys[u] & packed_keys[v]:
                    n_cited_retained += 1

    stats: dict[str, Any] = {
        "n_items": n_items,
        "n_modified_items": sum(1 for a, b in zip(original_items, packed_items) if str(a) != str(b)),
        "n_cross_item_keys": len(cross_keys),
        "n_cross_item_mentions_orig": cross_mentions_orig,
        "n_cross_item_mentions_retained": cross_mentions_retained,
        "cross_item_mention_retention_rate": (
            float(cross_mentions_retained / cross_mentions_orig) if cross_mentions_orig > 0 else 1.0
        ),
        "n_edges": n_edges,
        "n_cited_edges_orig": n_cited_orig,
        "n_cited_edges_retained": n_cited_retained,
        "edge_citation_survival_rate": (
            float(n_cited_retained / n_cited_orig) if n_cited_orig > 0 else 1.0
        ),
    }

    if tokenizer is not None:
        lens = _batch_encode_lens(tokenizer, [str(x) for x in packed_items])
        stats["max_packed_tokens"] = max(lens) if lens else 0
        stats["total_packed_tokens"] = sum(lens)

    return stats

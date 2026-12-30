from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal, Sequence
import warnings

import torch

WeaveMode = Literal["same", "link", "order", "edge", "signed_edge"]
LinkCardinality = Literal["1:1", "n:1", "n:m"]

MODE_TO_ID: dict[str, int] = {
    "same": 0,
    "link": 1,
    "order": 2,
    "edge": 3,
    "signed_edge": 4,
}

HINT_UNKNOWN = 0
HINT_YES = 1
HINT_NO = 2
HINT_OPPOSE = 3

GENERIC_HINT_CRITERIA: dict[str, list[str]] = {
    "same": [
        "Group items according to the exact equivalence rule shown by the confirmed example pairs",
    ],
    "link": [
        "Link left items to right items following the exact matching rule shown by the confirmed pairs",
    ],
    "order": [
        "Order items along the exact ranking dimension demonstrated by the confirmed example pairs",
    ],
    "edge": [
        "Predict directed relationships following the exact relation demonstrated by the confirmed pairs",
    ],
    "signed_edge": [
        "Predict supporting vs opposing relationships following the confirmed example pairs",
    ],
}


@dataclass
class PackedRelationalBatch:
    input_ids: torch.LongTensor
    segment_ids: torch.LongTensor
    position_ids: torch.LongTensor
    cross_key_valid: torch.BoolTensor
    header_pos: torch.LongTensor
    item_positions: torch.LongTensor
    item_mask: torch.BoolTensor
    item_sides: torch.LongTensor
    pair_hints: torch.LongTensor
    mode_ids: torch.LongTensor
    n_left: list[int]
    n_right: list[int]
    link_cardinalities: list[str]
    n_truncated_headers: int = 0
    n_truncated_items: int = 0

    def to(self, device: torch.device | str, non_blocking: bool = False) -> PackedRelationalBatch:
        return PackedRelationalBatch(
            input_ids=self.input_ids.to(device, non_blocking=non_blocking),
            segment_ids=self.segment_ids.to(device, non_blocking=non_blocking),
            position_ids=self.position_ids.to(device, non_blocking=non_blocking),
            cross_key_valid=self.cross_key_valid.to(device, non_blocking=non_blocking),
            header_pos=self.header_pos.to(device, non_blocking=non_blocking),
            item_positions=self.item_positions.to(device, non_blocking=non_blocking),
            item_mask=self.item_mask.to(device, non_blocking=non_blocking),
            item_sides=self.item_sides.to(device, non_blocking=non_blocking),
            pair_hints=self.pair_hints.to(device, non_blocking=non_blocking),
            mode_ids=self.mode_ids.to(device, non_blocking=non_blocking),
            n_left=self.n_left,
            n_right=self.n_right,
            link_cardinalities=self.link_cardinalities,
            n_truncated_headers=self.n_truncated_headers,
            n_truncated_items=self.n_truncated_items,
        )


def detect_pool_token_id(tokenizer) -> int:
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if "<|endoftext|>" in vocab:
        return int(vocab["<|endoftext|>"])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        return int(tokenizer.eos_token_id)
    if getattr(tokenizer, "sep_token_id", None) is not None:
        return int(tokenizer.sep_token_id)
    raise ValueError("Cannot auto-detect pool token ID; pass pool_token_id explicitly.")


def format_shared_prefix(mode: str, criterion: str, use_qwen_instruct_format: bool = True) -> str:
    if use_qwen_instruct_format:
        return f"Instruct: {criterion}\nQuery: "
    return f"Mode: {mode}\nCriterion: {criterion}\n"


def _encode_no_special(tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


_WARNED_TRUNCATED_HEADERS: set[tuple[int, str]] = set()

_SPOOF_FAST_MARKERS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "Instruct",
    "Query",
    "Criterion",
)
_SPECIAL_TAG_RE = re.compile(r"<\|(?:endoftext|im_start|im_end)\|>")
_INSTRUCT_HDR_RE = re.compile(r"\bInstruct(\s*):")
_LINE_QUERY_HDR_RE = re.compile(r"(^|\n)(\s*)Query(\s*):")
_INLINE_QUERY_HDR_RE = re.compile(r"\bQuery(\s*):")
_ALT_MODE_HDR_RE = re.compile(
    r"\bMode(\s*):(\s*(?:same|link|order|edge|signed_edge)\s*\n\s*)Criterion(\s*):"
)


def sanitize_item_delimiters(text: str) -> str:
    """Neutralize spoofed internal Weave header/item boundary markers inside untrusted item text.

    Leaves clean inputs untouched (exact fast-path identity) and only escapes patterns that match
    Weave's internal `<|endoftext|>`/`<|im_*|>` item boundary tags or `Instruct:`/`Query:`/`Mode:...Criterion:`
    shared-header boundary prefixes.
    """
    if not text or not any(m in text for m in _SPOOF_FAST_MARKERS):
        return text
    out = _SPECIAL_TAG_RE.sub(" ", text)
    had_instruct_or_tag = (out != text) or bool(_INSTRUCT_HDR_RE.search(out))
    out = _INSTRUCT_HDR_RE.sub(r"Instruct\1-", out)
    out = _LINE_QUERY_HDR_RE.sub(r"\1\2Query\3-", out)
    if had_instruct_or_tag:
        out = _INLINE_QUERY_HDR_RE.sub(r"Query\1-", out)
    out = _ALT_MODE_HDR_RE.sub(r"Mode\1-\2Criterion\3-", out)
    return out


def _warn_header_truncation(max_header_tokens: int, observed_tokens: int, hdr_key: str) -> None:
    key = (int(max_header_tokens), hdr_key)
    if key in _WARNED_TRUNCATED_HEADERS:
        return
    _WARNED_TRUNCATED_HEADERS.add(key)
    warnings.warn(
        f"Criterion header length ({observed_tokens} tokens) exceeded max_header_tokens={max_header_tokens} "
        f"and was truncated. Pass a larger max_header_tokens to preserve complex rubrics.",
        RuntimeWarning,
        stacklevel=3,
    )


def pack_relational_blocks(
    tokenizer,
    blocks: Sequence[dict],
    max_header_tokens: int = 512,
    max_item_tokens: int = 256,
    pool_token_id: int | None = None,
    use_qwen_instruct_format: bool = True,
    sanitize_delimiters: bool = True,
) -> PackedRelationalBatch:
    if pool_token_id is None:
        pool_token_id = detect_pool_token_id(tokenizer)
    pad_id = (
        int(tokenizer.pad_token_id)
        if getattr(tokenizer, "pad_token_id", None) is not None
        else pool_token_id
    )

    seq_ids_list: list[list[int]] = []
    seg_ids_list: list[list[int]] = []
    pos_ids_list: list[list[int]] = []
    cross_valid_list: list[list[bool]] = []
    hdr_pos_list: list[int] = []
    item_pos_list: list[list[int]] = []
    item_side_list: list[list[int]] = []
    mode_id_list: list[int] = []
    n_left_list: list[int] = []
    n_right_list: list[int] = []
    card_list: list[str] = []
    raw_hints_list: list[list[tuple[int, int, int]]] = []

    n_trunc_hdr = 0
    n_trunc_item = 0
    trunc_hdr_events: list[tuple[int, str]] = []

    for blk in blocks:
        mode = blk["mode"]
        if mode not in MODE_TO_ID:
            raise ValueError(f"Unknown Weave mode: {mode!r}")
        criterion = blk["criterion"]

        hdr_text = format_shared_prefix(mode, criterion, use_qwen_instruct_format)
        hdr_toks = _encode_no_special(tokenizer, hdr_text)
        if not hdr_toks:
            hdr_toks = [pool_token_id]
        if len(hdr_toks) > max_header_tokens:
            trunc_hdr_events.append((len(hdr_toks), hdr_text))
            hdr_toks = hdr_toks[:max_header_tokens]
            n_trunc_hdr += 1

        h_len = len(hdr_toks)
        seq_ids = list(hdr_toks)
        seg_ids = [0] * h_len
        pos_ids = list(range(h_len))
        cross_valid = [False] * h_len
        hdr_pos = h_len - 1

        cur_item_positions: list[int] = []
        cur_item_sides: list[int] = []

        if mode == "link":
            left_items = blk["left"]
            right_items = blk["right"]
            tagged_items = [(x, 0) for x in left_items] + [(x, 1) for x in right_items]
            nl, nr = len(left_items), len(right_items)
            n_left_list.append(nl)
            n_right_list.append(nr)
            card_list.append(blk.get("cardinality", "1:1"))
        else:
            items = blk["items"]
            tagged_items = [(x, 0) for x in items]
            nl, nr = len(items), 0
            n_left_list.append(nl)
            n_right_list.append(0)
            card_list.append("1:1")

        for seg_idx, (text, side) in enumerate(tagged_items, start=1):
            clean_text = sanitize_item_delimiters(text) if sanitize_delimiters else text
            toks = _encode_no_special(tokenizer, clean_text)
            if sanitize_delimiters and pool_token_id in toks:
                toks = [t for t in toks if t != pool_token_id]
            if len(toks) > max_item_tokens - 1:
                toks = toks[: max_item_tokens - 1]
                n_trunc_item += 1
            toks.append(pool_token_id)

            item_len = len(toks)
            seq_ids.extend(toks)
            seg_ids.extend([seg_idx] * item_len)
            pos_ids.extend(range(h_len, h_len + item_len))
            cross_valid.extend([True] * item_len)
            cur_item_positions.append(len(seq_ids) - 1)
            cur_item_sides.append(side)

        is_sym_signed = True
        if mode == "signed_edge":
            if blk.get("symmetric_signed") is False:
                is_sym_signed = False
            else:
                labs_raw = blk.get("labels")
                if labs_raw is not None:
                    for r_i in range(min(nl, len(labs_raw))):
                        row_r = labs_raw[r_i]
                        for c_j in range(r_i + 1, min(nl, len(row_r))):
                            if (
                                c_j < len(labs_raw)
                                and r_i < len(labs_raw[c_j])
                                and row_r[c_j] >= 0
                                and labs_raw[c_j][r_i] >= 0
                                and row_r[c_j] != labs_raw[c_j][r_i]
                            ):
                                is_sym_signed = False
                                break
                        if not is_sym_signed:
                            break
                if is_sym_signed:
                    seen_dir_hints: dict[tuple[int, int], int] = {}
                    for h in blk.get("hints", ()):
                        hi_c, hj_c, hv_c = int(h[0]), int(h[1]), int(h[2])
                        if (hj_c, hi_c) in seen_dir_hints and seen_dir_hints[(hj_c, hi_c)] != hv_c:
                            is_sym_signed = False
                            break
                        seen_dir_hints[(hi_c, hj_c)] = hv_c

        hints_norm: list[tuple[int, int, int]] = []
        for h in blk.get("hints", ()):
            hi, hj, hval = int(h[0]), int(h[1]), int(h[2])
            if mode == "link":
                if 0 <= hi < nl and 0 <= hj < nr:
                    jj = nl + hj
                    hints_norm.append((hi, jj, hval))
                    hints_norm.append((jj, hi, hval))
            elif 0 <= hi < nl and 0 <= hj < nl and hi != hj:
                if mode == "same":
                    hints_norm.append((hi, hj, hval))
                    hints_norm.append((hj, hi, hval))
                elif mode == "order":
                    hints_norm.append((hi, hj, hval))
                    if hval == HINT_YES:
                        hints_norm.append((hj, hi, HINT_NO))
                    elif hval == HINT_NO:
                        hints_norm.append((hj, hi, HINT_YES))
                elif mode == "signed_edge" and is_sym_signed:
                    hints_norm.append((hi, hj, hval))
                    hints_norm.append((hj, hi, hval))
                else:
                    hints_norm.append((hi, hj, hval))

        seq_ids_list.append(seq_ids)
        seg_ids_list.append(seg_ids)
        pos_ids_list.append(pos_ids)
        cross_valid_list.append(cross_valid)
        hdr_pos_list.append(hdr_pos)
        item_pos_list.append(cur_item_positions)
        item_side_list.append(cur_item_sides)
        mode_id_list.append(MODE_TO_ID[mode])
        raw_hints_list.append(hints_norm)

    for obs_len, h_key in trunc_hdr_events:
        _warn_header_truncation(max_header_tokens, obs_len, h_key)

    bsz = len(blocks)
    max_t = max(len(s) for s in seq_ids_list)
    max_n = max(len(p) for p in item_pos_list)

    input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    segment_ids = torch.full((bsz, max_t), -1, dtype=torch.long)
    position_ids = torch.zeros((bsz, max_t), dtype=torch.long)
    cross_key_valid = torch.zeros((bsz, max_t), dtype=torch.bool)
    item_positions = torch.zeros((bsz, max_n), dtype=torch.long)
    item_mask = torch.zeros((bsz, max_n), dtype=torch.bool)
    item_sides = torch.zeros((bsz, max_n), dtype=torch.long)
    pair_hints = torch.full((bsz, max_n, max_n), HINT_UNKNOWN, dtype=torch.long)

    for b in range(bsz):
        t_len = len(seq_ids_list[b])
        n_len = len(item_pos_list[b])
        input_ids[b, :t_len] = torch.tensor(seq_ids_list[b], dtype=torch.long)
        segment_ids[b, :t_len] = torch.tensor(seg_ids_list[b], dtype=torch.long)
        position_ids[b, :t_len] = torch.tensor(pos_ids_list[b], dtype=torch.long)
        cross_key_valid[b, :t_len] = torch.tensor(cross_valid_list[b], dtype=torch.bool)
        item_positions[b, :n_len] = torch.tensor(item_pos_list[b], dtype=torch.long)
        item_mask[b, :n_len] = True
        item_sides[b, :n_len] = torch.tensor(item_side_list[b], dtype=torch.long)
        for hi, hj, hval in raw_hints_list[b]:
            if 0 <= hi < n_len and 0 <= hj < n_len:
                pair_hints[b, hi, hj] = hval

    return PackedRelationalBatch(
        input_ids=input_ids,
        segment_ids=segment_ids,
        position_ids=position_ids,
        cross_key_valid=cross_key_valid,
        header_pos=torch.tensor(hdr_pos_list, dtype=torch.long),
        item_positions=item_positions,
        item_mask=item_mask,
        item_sides=item_sides,
        pair_hints=pair_hints,
        mode_ids=torch.tensor(mode_id_list, dtype=torch.long),
        n_left=n_left_list,
        n_right=n_right_list,
        link_cardinalities=card_list,
        n_truncated_headers=n_trunc_hdr,
        n_truncated_items=n_trunc_item,
    )

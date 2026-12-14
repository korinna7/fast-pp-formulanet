"""LaTeX compare helpers for formula benchmarks.

Used by the no-KV, KV, OpenVINO and C++ benchmark runs. Do not use ExpRate or
En-BLEU alone; the metric columns are defined in eval/runner.py, `aggregate`.
"""
from __future__ import annotations

import re

from .latex_bleu import _TOKENIZER, compute_bleu, compute_bleu_score, compute_edit_distance

_LEFT_RIGHT = re.compile(r"\\(left|right)\b")
_SPACE = re.compile(r"\s+")


def strip_left_right_space(s: str) -> str:
    s = _LEFT_RIGHT.sub("", s or "")
    return _SPACE.sub("", s)


def exact_match(pred: str, gt: str) -> bool:
    return (pred or "") == (gt or "")


def exact_match_norm(pred: str, gt: str) -> bool:
    return strip_left_right_space(pred) == strip_left_right_space(gt)


def normalized_char_distance(pred: str, gt: str) -> float:
    """Levenshtein on raw strings, divided by max length (0 = identical)."""
    a, b = pred or "", gt or ""
    if not a and not b:
        return 0.0
    from .latex_bleu import cal_distance

    return cal_distance(list(a), list(b)) / max(len(a), len(b))


def pair_scores(pred: str, gt: str) -> dict:
    """Scores of one prediction against GT (after UniMER post_process)."""
    pred = pred or ""
    gt = gt or ""
    edit = compute_edit_distance(pred, gt)
    return {
        "exact": exact_match(pred, gt),
        "exact_norm": exact_match_norm(pred, gt),
        "bleu": round(compute_bleu_score(pred, gt), 6),
        "edit_distance": edit,
        "exprate_le1": edit <= 1,
        "exprate_le3": edit <= 3,
        "norm_char_edit": round(normalized_char_distance(pred, gt), 4),
    }


def corpus_bleu(preds: list[str], gts: list[str]) -> float:
    """BLEU-4 over a whole set (n-gram counts summed over all pairs, one brevity penalty), as papers
    report it. The per-image `bleu` of pair_scores is 0 for every string under 4 tokens, even when exact."""
    return compute_bleu([[_TOKENIZER(g or "")] for g in gts], [_TOKENIZER(p or "") for p in preds], 4, False)


def token_agreement(pred: str, baseline: str) -> bool:
    """KV / INT8 / C++ vs FP32 no-KV string equality (same post_process)."""
    return (pred or "") == (baseline or "")

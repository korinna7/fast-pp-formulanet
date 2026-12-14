"""PaddleOCR LaTeXOCRMetric BLEU-4 + token edit distance (on LaTeX tokens, see `latex_tokens`).

Copied from ppocr/metrics/bleu.py so scoring does not import the FahNos clone.
"""
from __future__ import annotations

import collections
import math
import re
from functools import lru_cache


def _get_ngrams(segment, max_order):
    ngram_counts = collections.Counter()
    for order in range(1, max_order + 1):
        for i in range(0, len(segment) - order + 1):
            ngram_counts[tuple(segment[i : i + order])] += 1
    return ngram_counts


def compute_bleu(reference_corpus, translation_corpus, max_order=4, smooth=False):
    matches_by_order = [0] * max_order
    possible_matches_by_order = [0] * max_order
    reference_length = 0
    translation_length = 0
    for references, translation in zip(reference_corpus, translation_corpus):
        reference_length += min(len(r) for r in references)
        translation_length += len(translation)
        merged_ref_ngram_counts = collections.Counter()
        for reference in references:
            merged_ref_ngram_counts |= _get_ngrams(reference, max_order)
        translation_ngram_counts = _get_ngrams(translation, max_order)
        overlap = translation_ngram_counts & merged_ref_ngram_counts
        for ngram in overlap:
            matches_by_order[len(ngram) - 1] += overlap[ngram]
        for order in range(1, max_order + 1):
            possible_matches = len(translation) - order + 1
            if possible_matches > 0:
                possible_matches_by_order[order - 1] += possible_matches

    precisions = [0] * max_order
    for i in range(max_order):
        if smooth:
            precisions[i] = (matches_by_order[i] + 1.0) / (
                possible_matches_by_order[i] + 1.0
            )
        elif possible_matches_by_order[i] > 0:
            precisions[i] = float(matches_by_order[i]) / possible_matches_by_order[i]
        else:
            precisions[i] = 0.0

    if min(precisions) > 0:
        geo_mean = math.exp(sum((1.0 / max_order) * math.log(p) for p in precisions))
    else:
        geo_mean = 0

    if translation_length == 0 or reference_length == 0:
        ratio = 1e-5
    else:
        ratio = float(translation_length) / reference_length
    bp = 1.0 if ratio > 1.0 else math.exp(1 - 1.0 / ratio)
    return geo_mean * bp


class TokenizerRegexp:
    def __init__(self):
        self._re = [
            (re.compile(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])"), r" \1 "),
            (re.compile(r"([^0-9])([\.,])"), r"\1 \2 "),
            (re.compile(r"([\.,])([^0-9])"), r" \1 \2"),
            (re.compile(r"([0-9])(-)"), r"\1 \2 "),
        ]

    @lru_cache(maxsize=2**16)
    def __call__(self, line):
        for _re, repl in self._re:
            line = _re.sub(repl, line)
        return line.split()


class Tokenizer13a:
    def __init__(self):
        self._post_tokenizer = TokenizerRegexp()

    @lru_cache(maxsize=2**16)
    def __call__(self, line):
        line = line.replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
        if "&" in line:
            line = (
                line.replace("&quot;", '"')
                .replace("&amp;", "&")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
            )
        return self._post_tokenizer(f" {line} ")


_TOKENIZER = Tokenizer13a()


def compute_bleu_score(pred: str, gt: str) -> float:
    return compute_bleu(
        reference_corpus=[[_TOKENIZER(gt)]],
        translation_corpus=[_TOKENIZER(pred)],
        max_order=4,
        smooth=False,
    )


def cal_distance(word1, word2):
    m, n = len(word1), len(word2)
    if m * n == 0:
        return m + n
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            c = dp[i - 1][j - 1] + (0 if word1[i - 1] == word2[j - 1] else 1)
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, c)
    return dp[m][n]


# One LaTeX token: an environment boundary (`\begin{array}`), a sized delimiter (`\left(`, `\right\}`), a
# command (`\frac`, `\operatorname*`), an escaped character (`\{`, `\,`; backslash-space becomes `\`) or any
# other single non-space character. PaddleOCR splits on spaces because its strings are token-spaced
# (`a _ { 1 }`); ours are UniMER post-processed (`a_{1}`, spaces mostly removed), where a space split gives
# about 1.8 "tokens" per formula. On post-processed UniMER-Test labels these tokens equal the token-spaced
# labels for 98-100 % of the lines (2026-12-11); on token-spaced input they equal the space split.
_LATEX_TOKEN = re.compile(
    r"\\(?:begin|end)\{[^}]*\}|\\(?:left|right)(?![A-Za-z])(?:\\[A-Za-z]+|\\.|[^\s\\])|\\[A-Za-z]+\*?|\\.|\S"
)


def latex_tokens(s: str) -> list[str]:
    return [t.strip() for t in _LATEX_TOKEN.findall(s or "")]


def compute_edit_distance(pred: str, gt: str) -> int:
    """Token edit distance on LaTeX tokens (`latex_tokens`); ExpRate <=1 / <=3 count these edits."""
    return cal_distance(latex_tokens(pred), latex_tokens(gt))

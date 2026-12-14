"""plus-M vocabulary, token decoding and the UniMER LaTeX post-process.

Mirrors src/core/latex.cpp (LoadVocab, DecodeRaw, UnimerPostProcess), which ports PaddleX 3.7.2
UniMERNetDecode.remove_chinese_text_wrapping and the original UniMER normalize_text
(LaTeXOCRDecode.post_process). ftfy.fix_text is a no-op on plus-M output and is omitted.
The original-model benchmark in the README ran PaddleX 3.8.0.
"""
from __future__ import annotations

import re


def load_vocab(path: str) -> list[str]:
    """vocab.tsv: `id<TAB>token` per line, `#` comments; \\n, \\t and \\x escapes."""
    vocab: list[str] = []
    with open(path, "rb") as f:
        for raw in f.read().split(b"\n"):
            line = raw.decode("utf-8")
            if not line or line[0] == "#" or "\t" not in line:
                continue
            id_s, tok = line.split("\t", 1)
            i = int(id_s)
            if i < 0:
                continue
            if i >= len(vocab):
                vocab.extend([""] * (i + 1 - len(vocab)))
            vocab[i] = _unescape(tok)
    return vocab


def _unescape(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            i += 1
            out.append({"n": "\n", "t": "\t"}.get(s[i], s[i]))
        else:
            out.append(s[i])
        i += 1
    return "".join(out)


def _byte_table() -> dict[int, int]:
    """GPT-2 ByteLevel: unicode codepoint -> raw byte (unmapped codepoints below 512 give 0)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = {c: 0 for c in range(512)}
    table.update(zip(cs, bs))
    return table


_TABLE = _byte_table()


def _lenient_utf8(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    # the C++ decoder takes a stray byte as its own codepoint
    out, i, n = [], 0, len(data)
    while i < n:
        c = data[i]
        if c < 0x80:
            cp, k = c, 1
        elif (c >> 5) == 0x6 and i + 1 < n:
            cp, k = ((c & 0x1F) << 6) | (data[i + 1] & 0x3F), 2
        elif (c >> 4) == 0xE and i + 2 < n:
            cp, k = ((c & 0x0F) << 12) | ((data[i + 1] & 0x3F) << 6) | (data[i + 2] & 0x3F), 3
        elif (c >> 3) == 0x1E and i + 3 < n:
            cp, k = (((c & 0x07) << 18) | ((data[i + 1] & 0x3F) << 12)
                     | ((data[i + 2] & 0x3F) << 6) | (data[i + 3] & 0x3F)), 4
        else:
            cp, k = c, 1
        out.append(chr(cp))
        i += k
    return "".join(out)


def decode_raw(vocab: list[str], tokens: list[int], special_max_id: int) -> str:
    """Token ids -> text as the tokenizer decodes it (no space clean-up)."""
    cat = "".join(vocab[t] for t in tokens if t > special_max_id and 0 <= t < len(vocab))
    data = bytes(_TABLE[ord(ch)] if ord(ch) < 512 else ord(ch) & 0xFF for ch in cat)
    return _lenient_utf8(data)


def unimer_post(s: str) -> str:
    """UniMER / PaddleX LaTeX post-process (PaddleX `UniMERNetDecode`)."""
    # UniMERNetDecode.remove_chinese_text_wrapping, then drop every `"`
    s = re.sub(r"\\text\s*{([^{}]*[\u4e00-\u9fff]+[^{}]*)}", r"\1", s)
    s = s.replace('"', "")
    # LaTeXOCRDecode.post_process / original UniMER normalize_text
    text_reg = r"(\\(operatorname|mathrm|text|mathbf)\s?\*? {.*?})"
    letter = r"[a-zA-Z]"
    noletter = r"[\W_^\d]"
    names = [x[0].replace(" ", "") for x in re.findall(text_reg, s)]
    s = re.sub(text_reg, lambda m: str(names.pop(0)), s)
    news = s
    while True:
        s = news
        news = re.sub(r"(?!\\ )(%s)\s+?(%s)" % (noletter, noletter), r"\1\2", s)
        news = re.sub(r"(?!\\ )(%s)\s+?(%s)" % (noletter, letter), r"\1\2", news)
        news = re.sub(r"(%s)\s+?(%s)" % (letter, noletter), r"\1\2", news)
        if news == s:
            break
    return s


def one_line(s: str) -> str:
    """--formula-list prints a newline inside a prediction as a space."""
    return s.replace("\n", " ").replace("\r", " ")

"""Symmetric LaTeX canonicalizer for comparing formula recognizers.

canon(latex, off=()) -> str     token-spaced canonical string (one LaTeX token per space-separated field)
canon_compact(latex, off=())    same canonical form, spaces only where LaTeX needs them (readable)

Every rewrite is a named rule that renders the same (or practically the same) and can be switched off,
e.g. canon(s, off={"spacing"}). Rules not listed in RULES do not exist; the base step (always on) is the
tokenization: whitespace is insignificant in math mode and dropped, every letter, digit and symbol is a
token of its own, so token-spaced ("a _ { 1 }") and unspaced ("a_{1}") input give the same output.
Whitespace is kept (as `\\space`) only inside \\text-like groups until the `text` rule removes it.

The canonical scoring of evaluate.py applies CORE, the safe rules (the RULES entries not marked extra), to
both the prediction and the label. Each safe rule renders the same, except `size`, which changes only the
delimiter height. The extra rules go further and are off there.

Deterministic, no state, standard library only.
"""
import re

RULES = [
    "unicode",      # Unicode symbols -> LaTeX (x - +- deg <= ... Greek, full-width punctuation)
    "percent",      # unescaped % -> \%
    "mathdelim",    # drop \( \) and $ delimiters left inside the text
    "font",         # old switches \rm \bf \it \sf \tt \cal ({\rm x} form too) -> \mathrm{} ...
    "text",         # \text{..} \textrm \mbox ... -> \mathrm{..} (spaces inside are dropped, as UniMER labels do)
    "operatorname", # \operatorname{sin} / \operatorname*{max} -> \sin / \max for the standard operators
    "spacing",      # \, \; \: \! \quad \qquad ~ and backslash-space removed
    "size",         # \left \right \big.. \Big.. \bigg.. \Bigg.. (+ l/r/m variants), \middle removed; \left. dropped
    "style",        # \displaystyle \textstyle \scriptstyle \scriptscriptstyle removed
    "frac",         # \dfrac \tfrac -> \frac
    "cfrac",        # \cfrac -> \frac (extra)
    "synonyms",     # \le \ge \ne \to \lbrace \rbrace \vert \lvert \rvert \Vert \lVert \rVert \dots ...
    "braces",       # drop braces around one token after ^ _ and in \frac/\sqrt arguments (adds none)
    "group",        # drop redundant standalone {..} around one unit ({\frac{a}{b}}, {{x}}, {a})  (extra)
    "cellbrace",    # drop {..} around a whole array cell: {a}&{b} -> a&b (extra, UniMER style)
    "rowend",       # drop a trailing \\ before \end{array/matrix/aligned} (extra)
    "merge_font",   # \mathrm{g}\mathrm{cm} -> \mathrm{gcm}, also across / - + , . : = (extra)
    "font_scripts", # \mathrm{CDCl_3} -> \mathrm{CDCl}_3: scripts leave a font group (extra, borderline)
    "scripts",      # x^a_b -> x_b^a: one canonical order of sub- and superscript (extra)
    "emptygroup",   # drop {} (not next to a relation/binary operator; not a pre-script base) (extra)
    "trailing",     # drop sentence . or , at the very end
]
ALL = frozenset(RULES)
# the safe rules (the canonical scoring of evaluate.py uses these); the extras go further and are borderline
CORE = frozenset(RULES) - {"mathdelim", "cfrac", "group", "cellbrace", "rowend", "merge_font", "font_scripts",
                           "scripts", "emptygroup"}
EXTRA = ALL - CORE

# ----------------------------------------------------------------------------------------------
# data tables

GREEK = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "varepsilon", "ϵ": "epsilon", "ζ": "zeta",
    "η": "eta", "θ": "theta", "ϑ": "vartheta", "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu",
    "µ": "mu", "ν": "nu", "ξ": "xi", "π": "pi", "ϖ": "varpi", "ρ": "rho", "ϱ": "varrho", "σ": "sigma",
    "ς": "varsigma", "τ": "tau", "υ": "upsilon", "φ": "varphi", "ϕ": "phi", "χ": "chi", "ψ": "psi",
    "ω": "omega", "Γ": "Gamma", "Δ": "Delta", "Θ": "Theta", "Λ": "Lambda", "Ξ": "Xi", "Π": "Pi",
    "Σ": "Sigma", "Υ": "Upsilon", "Φ": "Phi", "Ψ": "Psi", "Ω": "Omega",
}
# value is LaTeX text; spaces are harmless (whitespace is dropped by the tokenizer)
UNICODE = {
    "×": r"\times", "−": "-", "–": "-", "—": "-", "‐": "-", "‑": "-", "±": r"\pm", "∓": r"\mp",
    "°": r"^{\circ}", "′": r"^{\prime}", "’": r"^{\prime}", "″": r"^{\prime\prime}",
    "≤": r"\leq", "≥": r"\geq", "≠": r"\neq", "≈": r"\approx", "∼": r"\sim", "～": "~", "→": r"\rightarrow",
    "←": r"\leftarrow", "↔": r"\leftrightarrow", "⇒": r"\Rightarrow", "⇔": r"\Leftrightarrow",
    "∞": r"\infty", "·": r"\cdot", "⋅": r"\cdot", "∑": r"\sum", "∏": r"\prod", "∫": r"\int", "∂": r"\partial",
    "∇": r"\nabla", "∈": r"\in", "∉": r"\notin", "⊂": r"\subset", "⊃": r"\supset", "∪": r"\cup", "∩": r"\cap",
    "∀": r"\forall", "∃": r"\exists", "∅": r"\emptyset", "√": r"\surd", "÷": r"\div", "§": r"\S", "†": r"\dagger",
    "‡": r"\ddagger", "…": r"\ldots", "⋯": r"\cdots", "∝": r"\propto", "∥": r"\|", "⊥": r"\perp",
    "（": "(", "）": ")", "［": "[", "］": "]", "｛": r"\{", "｝": r"\}", "：": ":", "，": ",", "、": ",",
    "。": ".", "；": ";", "！": "!", "？": "?", "＝": "=", "＋": "+", "－": "-", "％": r"\%",
    " ": " ", " ": " ", "​": "",
}
for _k, _v in GREEK.items():
    UNICODE[_k] = "\\" + _v + " "
_UNI_RE = re.compile("|".join(re.escape(k) for k in sorted(UNICODE, key=len, reverse=True)))

OLD_FONTS = {"rm": "mathrm", "bf": "mathbf", "it": "mathit", "sf": "mathsf", "tt": "mathtt", "cal": "mathcal"}
TEXT_CMDS = {"text": "mathrm", "textrm": "mathrm", "textnormal": "mathrm", "mbox": "mathrm", "hbox": "mathrm",
             "textbf": "mathbf", "textit": "mathit", "textsf": "mathsf", "texttt": "mathtt", "textup": "mathrm"}
OPERATORS = {"sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
             "coth", "log", "ln", "lg", "exp", "lim", "liminf", "limsup", "max", "min", "sup", "inf", "det",
             "arg", "dim", "ker", "gcd", "Pr", "deg", "hom"}
SPACING = {r"\,", r"\;", r"\:", r"\!", r"\>", r"\quad", r"\qquad", r"\space", "~", r"\enspace", r"\thinspace",
           r"\medspace", r"\thickspace", r"\negthinspace", r"\negmedspace", r"\negthickspace"}
SIZE = {"left", "right", "middle"} | {b + s for b in ("big", "Big", "bigg", "Bigg") for s in ("", "l", "r", "m")}
STYLE = {r"\displaystyle", r"\textstyle", r"\scriptstyle", r"\scriptscriptstyle"}
SYNONYMS = {r"\le": r"\leq", r"\ge": r"\geq", r"\ne": r"\neq", r"\to": r"\rightarrow", r"\lbrace": r"\{",
            r"\rbrace": r"\}", r"\vert": "|", r"\lvert": "|", r"\rvert": "|", r"\Vert": r"\|", r"\lVert": r"\|",
            r"\rVert": r"\|", r"\dots": r"\ldots", r"\lbrack": "[", r"\rbrack": "]", r"\land": r"\wedge",
            r"\lor": r"\vee", r"\lnot": r"\neg", r"\gets": r"\leftarrow"}
FRAC_CMDS = {"frac", "dfrac", "tfrac", "cfrac"}
BRACE_ARG_CMDS = FRAC_CMDS | {"sqrt"}
MATH_FONTS = {"mathrm", "mathbf", "mathit", "mathsf", "mathtt", "mathcal", "mathbb", "mathfrak", "mathscr"}
ONE_ARG = MATH_FONTS | {
    "boldsymbol", "bm", "pmb", "hat", "widehat", "tilde", "widetilde", "bar", "overline", "underline", "vec",
    "dot", "ddot", "dddot", "check", "breve", "acute", "grave", "overbrace", "underbrace", "overrightarrow",
    "overleftarrow", "operatorname", "phantom", "vphantom", "hphantom", "boxed", "cancel", "mathop", "mathrel",
    "mathbin", "mathord", "mathpunct", "mathopen", "mathclose", "substack", "hspace", "vspace", "mathnormal",
    "sqrt", "xrightarrow", "xleftarrow"} | set(TEXT_CMDS)
TWO_ARG = FRAC_CMDS | {"binom", "dbinom", "tbinom", "overset", "underset", "stackrel"}
OPT_CMDS = {"sqrt", "xrightarrow", "xleftarrow"}
# control words known to take no argument: a following {..} is then a standalone group
NOARG = set(GREEK.values()) | {
    "sum", "prod", "int", "iint", "iiint", "oint", "infty", "partial", "nabla", "cdot", "cdots", "ldots",
    "times", "pm", "mp", "leq", "geq", "neq", "approx", "sim", "in", "rightarrow", "leftarrow", "circ",
    "prime", "ell", "hbar", "wedge", "vee", "cap", "cup", "otimes", "oplus", "equiv", "angle", "div",
    "sin", "cos", "tan", "log", "ln", "exp", "lim", "max", "min", "sup", "inf", "det"}
MERGE_SEP = {"/", "-", "+", ",", ".", ":", "="}
SCRIPT_FONTS = {"mathrm", "mathbf", "mathit", "mathsf", "mathtt"}
BINREL = {"+", "-", "=", "<", ">", "*", ":", r"\pm", r"\mp", r"\times", r"\cdot", r"\div", r"\leq", r"\geq",
          r"\neq", r"\approx", r"\sim", r"\equiv", r"\in", r"\rightarrow", r"\leftarrow", r"\cup", r"\cap",
          r"\wedge", r"\vee", r"\subset", r"\supset", r"\propto"}
ARRAYS_WITH_SPEC = {"array", "tabular", "subarray"}
SPACE = " "  # text-mode space token

# ----------------------------------------------------------------------------------------------
# tree


class G:
    """{...} group. implicit: no braces in the source (single token argument). verbatim: never touched."""
    __slots__ = ("kids", "implicit", "text", "verbatim")

    def __init__(self, kids, implicit=False, text=False, verbatim=False):
        self.kids, self.implicit, self.text, self.verbatim = kids, implicit, text, verbatim


class Cmd:
    __slots__ = ("name", "star", "opt", "args")

    def __init__(self, name, star=False, opt=None, args=()):
        self.name, self.star, self.opt, self.args = name, star, opt, list(args)


class Env:
    __slots__ = ("name", "spec", "body")

    def __init__(self, name, spec, body):
        self.name, self.spec, self.body = name, spec, body


class Parser:
    def __init__(self, s):
        self.s, self.i, self.n = s, 0, len(s)

    def ws(self):
        while self.i < self.n and self.s[self.i].isspace():
            self.i += 1

    def control(self):
        """At a backslash: return the control sequence string (\\name or \\c)."""
        s, i = self.s, self.i
        if i + 1 >= self.n:
            self.i += 1
            return "\\"
        c = s[i + 1]
        if c.isascii() and c.isalpha():
            j = i + 1
            while j < self.n and s[j].isascii() and s[j].isalpha():
                j += 1
            self.i = j
            return s[i:j]
        self.i = i + 2
        return s[i:i + 2]

    def seq(self, text, stop=None, env=None):
        """Parse nodes until an unmatched '}' (stop='}'), ']' (stop=']'), or \\end{env}."""
        out = []
        s = self.s
        while self.i < self.n:
            c = s[self.i]
            if c.isspace():
                self.i += 1
                if text and out and out[-1] != SPACE:
                    out.append(SPACE)
                continue
            if c == "}":
                if stop == "}":
                    self.i += 1
                    return out
                self.i += 1  # stray close brace: dropped
                continue
            if c == "]" and stop == "]":
                self.i += 1
                return out
            if c == "{":
                self.i += 1
                out.append(G(self.seq(text, "}"), text=text))
                continue
            if c == "\\":
                tok = self.control()
                name = tok[1:]
                if name == "end":
                    nm = self.env_name()
                    if env is not None:
                        return out
                    continue  # stray \end
                if name == "begin":
                    out.append(self.environment())
                    continue
                if tok in ("\\ ", r"\space"):
                    out.append(SPACE if text else r"\space")
                    continue
                if name in ONE_ARG or name in TWO_ARG:
                    out.append(self.command(name, text))
                    continue
                out.append(tok)
                continue
            self.i += 1
            if c == "~" and text:
                out.append(SPACE)
            else:
                out.append(c)
        return out

    def env_name(self):
        self.ws()
        if self.i < self.n and self.s[self.i] == "{":
            j = self.s.find("}", self.i)
            if j < 0:
                j = self.n
            name = re.sub(r"\s+", "", self.s[self.i + 1:j])
            self.i = min(j + 1, self.n)
            return name
        return ""

    def environment(self):
        name = self.env_name()
        spec = None
        if name in ARRAYS_WITH_SPEC:
            self.ws()
            if self.i < self.n and self.s[self.i] == "{":
                self.i += 1
                spec = G([c for c in self.read_raw_group() if not c.isspace()], verbatim=True)
        body = self.seq(False, env=name)
        return Env(name, spec, body)

    def read_raw_group(self):
        depth, j, s = 1, self.i, self.s
        while j < self.n and depth:
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
            j += 1
        raw = s[self.i:j - 1] if depth == 0 else s[self.i:j]
        self.i = j
        return raw

    def arg(self, text):
        self.ws()
        if self.i >= self.n:
            return G([], implicit=True, text=text)
        c = self.s[self.i]
        if c == "{":
            self.i += 1
            return G(self.seq(text, "}"), text=text)
        if c == "}":
            return G([], implicit=True, text=text)
        if c == "\\":
            return G([self.control()], implicit=True, text=text)
        self.i += 1
        return G([c], implicit=True, text=text)

    def command(self, name, text):
        star = False
        if name == "operatorname":
            j = self.i
            while j < self.n and self.s[j].isspace():
                j += 1
            if j < self.n and self.s[j] == "*":
                star, self.i = True, j + 1
        opt = None
        if name in OPT_CMDS:
            j = self.i
            while j < self.n and self.s[j].isspace():
                j += 1
            if j < self.n and self.s[j] == "[":
                self.i = j + 1
                opt = self.seq(False, "]")
        n_args = 2 if name in TWO_ARG else 1
        targ = name in TEXT_CMDS
        return Cmd(name, star, opt, [self.arg(targ) for _ in range(n_args)])


# ----------------------------------------------------------------------------------------------
# generic traversal


def children_seqs(node):
    """Yield (owner, attr/index) is overkill; instead return list of sequences held by a container node."""
    if isinstance(node, G):
        return [node.kids]
    if isinstance(node, Cmd):
        seqs = [a.kids for a in node.args]
        if node.opt is not None:
            seqs.append(node.opt)
        return seqs
    if isinstance(node, Env):
        return [node.body]
    return []


def walk(seq, fn):
    """Bottom-up: rebuild each sequence with fn(seq) -> new seq."""
    for node in seq:
        if isinstance(node, G):
            if not node.verbatim:
                node.kids[:] = walk(node.kids, fn)
        elif isinstance(node, Cmd):
            for a in node.args:
                a.kids[:] = walk(a.kids, fn)
            if node.opt is not None:
                node.opt[:] = walk(node.opt, fn)
        elif isinstance(node, Env):
            node.body[:] = walk(node.body, fn)
    return fn(seq)


def split_cells(body):
    cells, cur, seps = [], [], []
    for n in body:
        if n == "&" or n == r"\\":
            cells.append(cur)
            seps.append(n)
            cur = []
        else:
            cur.append(n)
    cells.append(cur)
    return cells, seps


def join_cells(cells, seps):
    out = list(cells[0])
    for sp, c in zip(seps, cells[1:]):
        out.append(sp)
        out.extend(c)
    return out


# ----------------------------------------------------------------------------------------------
# passes


def p_font(root):
    def fix(seq):
        for k, n in enumerate(seq):
            if isinstance(n, str) and n[:1] == "\\" and n[1:] in OLD_FONTS:
                rest = fix(seq[k + 1:])
                return seq[:k] + [Cmd(OLD_FONTS[n[1:]], args=[G(rest)])]
        return seq

    def fn(seq):
        return fix(seq)

    def visit(seq):
        # cell-wise inside environments, plain elsewhere
        for node in seq:
            if isinstance(node, G):
                node.kids[:] = visit(node.kids)
            elif isinstance(node, Cmd):
                for a in node.args:
                    a.kids[:] = visit(a.kids)
                if node.opt is not None:
                    node.opt[:] = visit(node.opt)
            elif isinstance(node, Env):
                cells, seps = split_cells(node.body)
                cells = [visit(c) for c in cells]
                node.body[:] = join_cells(cells, seps)
        return fn(seq)

    return visit(root)


def p_text(root):
    def drop_space(seq):
        out = []
        for n in seq:
            if n == SPACE:
                continue
            if isinstance(n, G):
                n.kids[:] = drop_space(n.kids)
                n.text = False
            elif isinstance(n, Cmd):
                for a in n.args:
                    a.kids[:] = drop_space(a.kids)
                    a.text = False
            out.append(n)
        return out

    def fn(seq):
        for n in seq:
            if isinstance(n, Cmd) and n.name in TEXT_CMDS:
                n.name = TEXT_CMDS[n.name]
                for a in n.args:
                    a.kids[:] = drop_space(a.kids)
                    a.text = False
        return seq

    return walk(root, fn)


def p_operatorname(root):
    def fn(seq):
        out = []
        for n in seq:
            if isinstance(n, Cmd) and n.name == "operatorname":
                kids = n.args[0].kids
                word = "".join(kids) if all(isinstance(k, str) and len(k) == 1 and k.isascii() and k.isalpha()
                                            for k in kids) else None
                if word in OPERATORS:
                    out.append("\\" + word)
                    continue
            out.append(n)
        return out

    return walk(root, fn)


def make_p_tokens(rules):
    def fn(seq):
        out = []
        k = 0
        while k < len(seq):
            n = seq[k]
            if isinstance(n, str):
                if "spacing" in rules and n in SPACING:
                    k += 1
                    continue
                if "style" in rules and n in STYLE:
                    k += 1
                    continue
                if "size" in rules and n[:1] == "\\" and n[1:] in SIZE:
                    k += 1
                    if k < len(seq):
                        nxt = seq[k]
                        if nxt == ".":
                            k += 1
                        elif isinstance(nxt, G) and not nxt.implicit and len(nxt.kids) == 1 \
                                and isinstance(nxt.kids[0], str) and nxt.kids[0] != SPACE:
                            seq[k] = nxt.kids[0]
                    continue
                if "synonyms" in rules and n in SYNONYMS:
                    n = SYNONYMS[n]
            elif isinstance(n, Cmd):
                if "frac" in rules and n.name in ("dfrac", "tfrac"):
                    n.name = "frac"
                if "cfrac" in rules and n.name == "cfrac":
                    n.name = "frac"
            out.append(n)
            k += 1
        return out

    return fn


def is_unit(n):
    return isinstance(n, (Cmd, Env)) or (isinstance(n, G) and not n.verbatim) or \
        (isinstance(n, str) and len(n) == 1 and n.isascii() and n.isalnum())


def make_p_struct(rules):
    def standalone_ok(seq, k):
        if k == 0:
            return True
        p = seq[k - 1]
        if p in ("^", "_"):
            return False
        if isinstance(p, str) and p[:1] == "\\" and p[1:].isalpha() and p[1:] not in NOARG:
            return False
        return True

    def fn(seq):
        out = []
        for k, n in enumerate(seq):
            if "group" in rules and isinstance(n, G) and not n.implicit and not n.verbatim and not n.text:
                while isinstance(n, G) and not n.implicit and len(n.kids) == 1 and is_unit(n.kids[0]) \
                        and standalone_ok(seq, k):
                    n = n.kids[0]
            out.append(n)
        seq = out
        if "braces" in rules:
            for k in range(len(seq) - 1):
                if seq[k] in ("^", "_"):
                    g = seq[k + 1]
                    if isinstance(g, G) and not g.implicit and not g.verbatim and len(g.kids) == 1 \
                            and isinstance(g.kids[0], str) and g.kids[0] not in (SPACE, "^", "_", "&"):
                        seq[k + 1] = g.kids[0]
        for n in seq:
            if "braces" in rules and isinstance(n, Cmd) and n.name in BRACE_ARG_CMDS:
                for a in n.args:
                    if not a.implicit and len(a.kids) == 1 and isinstance(a.kids[0], str) \
                            and a.kids[0] not in (SPACE, "^", "_", "&", "}", "{"):
                        a.implicit = True
        if "font_scripts" in rules:
            out = []
            for n in seq:
                if isinstance(n, Cmd) and n.name in SCRIPT_FONTS:
                    out.extend(split_font_scripts(n))
                else:
                    out.append(n)
            seq = out
        if "merge_font" in rules:
            out = []
            for k, n in enumerate(seq):
                if isinstance(n, Cmd) and n.name in MATH_FONTS and simple_text(n.args[0]):
                    if out and isinstance(out[-1], Cmd) and out[-1].name == n.name and simple_text(out[-1].args[0]):
                        out[-1].args[0].kids.extend(n.args[0].kids)
                        out[-1].args[0].implicit = False
                        continue
                    nxt = seq[k + 1] if k + 1 < len(seq) else None
                    if len(out) >= 2 and isinstance(out[-1], str) and out[-1] in MERGE_SEP \
                            and isinstance(out[-2], Cmd) and out[-2].name == n.name and simple_text(out[-2].args[0]) \
                            and nxt not in ("^", "_"):
                        sep = out.pop()
                        out[-1].args[0].kids.append(sep)
                        out[-1].args[0].kids.extend(n.args[0].kids)
                        out[-1].args[0].implicit = False
                        continue
                out.append(n)
            seq = out
        if "scripts" in rules:
            k = 0
            while k + 3 < len(seq):
                if seq[k] == "^" and seq[k + 2] == "_" and seq[k + 1] not in ("^", "_") \
                        and seq[k + 3] not in ("^", "_"):
                    seq[k:k + 4] = ["_", seq[k + 3], "^", seq[k + 1]]
                    k += 4
                else:
                    k += 1
        if "emptygroup" in rules:
            out = []
            for k, n in enumerate(seq):
                if isinstance(n, G) and not n.kids and not n.implicit and not n.verbatim and not n.text:
                    prev = out[-1] if out else None
                    nxt = seq[k + 1] if k + 1 < len(seq) else None
                    if nxt in ("^", "_"):
                        prev2 = out[-2] if len(out) >= 2 else None
                        if prev is not None and prev not in BINREL and prev not in ("^", "_", "&", "\\\\", "(", "[", ",") \
                                and prev2 not in ("^", "_"):
                            continue
                    elif prev not in BINREL and nxt not in BINREL:
                        continue
                out.append(n)
            seq = out
        return seq

    return fn


def simple_text(g):
    return all(isinstance(k, str) and len(k) == 1 and k.isascii() and (k.isalnum() or k in MERGE_SEP) for k in g.kids)


def split_font_scripts(cmd):
    """\\mathrm{ab_c d} -> [\\mathrm{ab}, _, c, \\mathrm{d}]; unchanged when the group starts with a script."""
    kids = cmd.args[0].kids
    if not any(k in ("^", "_") for k in kids) or kids[0] in ("^", "_"):
        return [cmd]
    out, seg, k = [], [], 0
    last_script = False
    while k < len(kids):
        n = kids[k]
        if n in ("^", "_") and k + 1 < len(kids):
            if seg:
                out.append(Cmd(cmd.name, args=[G(seg)]))
                seg = []
            elif not last_script:
                return [cmd]
            out.extend([n, kids[k + 1]])
            last_script = True
            k += 2
            continue
        seg.append(n)
        last_script = False
        k += 1
    if seg:
        out.append(Cmd(cmd.name, args=[G(seg)]))
    return out


def p_env(root, rules):
    def visit(seq):
        for node in seq:
            if isinstance(node, G) and not node.verbatim:
                visit(node.kids)
            elif isinstance(node, Cmd):
                for a in node.args:
                    visit(a.kids)
                if node.opt is not None:
                    visit(node.opt)
            elif isinstance(node, Env):
                visit(node.body)
                body = node.body
                if "rowend" in rules:
                    while body and body[-1] == r"\\":
                        body.pop()
                if "cellbrace" in rules:
                    cells, seps = split_cells(body)
                    for c in cells:
                        while len(c) == 1 and isinstance(c[0], G) and not c[0].implicit and not c[0].verbatim \
                                and not c[0].text:
                            c[:] = c[0].kids
                    body[:] = join_cells(cells, seps)
        return seq

    return visit(root)


def p_trailing(root):
    while root and isinstance(root[-1], str) and root[-1] in (".", ","):
        root.pop()
    return root


# ----------------------------------------------------------------------------------------------
# render


def emit(nodes, out):
    for n in nodes:
        if isinstance(n, str):
            out.append(r"\space" if n == SPACE else n)
        elif isinstance(n, G):
            if n.implicit:
                emit(n.kids, out)
            else:
                out.append("{")
                if n.verbatim:
                    out.extend(n.kids)
                else:
                    emit(n.kids, out)
                out.append("}")
        elif isinstance(n, Cmd):
            out.append("\\" + n.name)
            if n.star:
                out.append("*")
            if n.opt is not None:
                out.append("[")
                emit(n.opt, out)
                out.append("]")
            for a in n.args:
                emit([a], out)
        elif isinstance(n, Env):
            out.extend(["\\begin", "{", n.name, "}"])
            if n.spec is not None:
                emit([n.spec], out)
            emit(n.body, out)
            out.extend(["\\end", "{", n.name, "}"])


def render_compact(tokens):
    out = []
    for t in tokens:
        if out and re.search(r"\\[A-Za-z]+$", out[-1]) and t[:1].isascii() and t[:1].isalpha():
            out.append(" ")
        out.append(t)
    return "".join(out)


# ----------------------------------------------------------------------------------------------
# pre-string rules


def _pre(s, rules):
    if "mathdelim" in rules:
        s = re.sub(r"(?<!\\)\\[()]", " ", s)
        s = re.sub(r"(?<!\\)\$+", " ", s)
    if "unicode" in rules:
        s = _UNI_RE.sub(lambda m: " " + UNICODE[m.group(0)] + " ", s)
    if "percent" in rules:
        s = re.sub(r"(?<!\\)%", r"\\%", s)
    return s


def _tokens(latex, off):
    rules = ALL - set(off)
    s = _pre(latex or "", rules)
    root = Parser(s).seq(False)
    if "font" in rules:
        root = p_font(root)
    if "text" in rules:
        root = p_text(root)
    if "operatorname" in rules:
        root = p_operatorname(root)
    f_tok, f_struct = make_p_tokens(rules), make_p_struct(rules)
    prev = None
    for _ in range(8):
        root = walk(root, f_tok)
        root = walk(root, f_struct)
        root = p_env(root, rules)
        cur = []
        emit(root, cur)
        if cur == prev:
            break
        prev = cur
    if "trailing" in rules:
        root = p_trailing(root)
    out = []
    emit(root, out)
    return out


def canon_tokens(latex, off=()):
    return _tokens(latex, off)


def canon(latex, off=()):
    """Token-spaced canonical string."""
    return " ".join(_tokens(latex, off))


def canon_compact(latex, off=()):
    return render_compact(_tokens(latex, off))


if __name__ == "__main__":
    import sys
    for line in sys.stdin:
        print(canon_compact(line.rstrip("\n")))

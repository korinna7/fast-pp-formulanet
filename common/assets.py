"""vocab.tsv and model.json of an installed model folder, from the Paddle model's inference.yml.

Both files are part of the model-file contract (MODEL_FILES.md); `decode.py` and snipocr read them.
The functions give the same files as snipocr-formula's src/tools/make_assets.py (formula part).
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

CONTRACT = 1  # version of the model-file contract that these files and the installed IRs follow

# inference.yml names -> the implementation names the contract defines (MODEL_FILES.md, model.json).
PREPROCESS = {"UniMERNetImgDecode": "unimernet"}
POSTPROCESS = {"UniMERNetDecode": "unimer_latex"}


def _escape(tok: str) -> str:
    return tok.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t")


def make_vocab(yml: Path) -> str:
    """vocab.tsv: `# n=<size>`, then `id<TAB>token` per line (\\\\, \\n, \\t escaped)."""
    tok = yaml.safe_load(yml.read_text(encoding="utf-8"))["PostProcess"]["character_dict"]["fast_tokenizer_file"]
    by_id = {i: t for t, i in tok["model"]["vocab"].items()}
    for t in tok.get("added_tokens", []):
        by_id[t["id"]] = t["content"]
    n = max(by_id) + 1
    lines = [f"# n={n}"] + [f"{i}\t{_escape(by_id[i])}" for i in sorted(by_id)]
    return "\n".join(lines) + "\n"


def make_model_json(yml: Path) -> str:
    """model.json: flat model facts (model-file contract); raises ValueError on an unknown model type."""
    cfg = yaml.safe_load(yml.read_text(encoding="utf-8"))
    ops = {}
    for op in cfg["PreProcess"]["transform_ops"]:
        ops.update(op if isinstance(op, dict) else {op: None})
    pre = [n for n in ops if n in PREPROCESS]
    if len(pre) != 1:
        raise ValueError(f"{yml}: no known image preprocess op (found {sorted(ops)}; known {sorted(PREPROCESS)})")
    post = cfg["PostProcess"]["name"]
    if post not in POSTPROCESS:
        raise ValueError(f"{yml}: unknown PostProcess.name {post!r} (known {sorted(POSTPROCESS)})")
    added = cfg["PostProcess"]["character_dict"]["fast_tokenizer_file"]["added_tokens"]
    by_content = {t["content"]: t["id"] for t in added}
    ids = {}
    for key, content in (("bos_id", "<s>"), ("eos_id", "</s>"), ("pad_id", "<pad>")):
        if content not in by_content:
            raise ValueError(f"{yml}: added_tokens has no {content!r}")
        ids[key] = by_content[content]
    h, w = ops[pre[0]]["input_size"]
    out = {
        "model": cfg["Global"]["model_name"],
        "contract": CONTRACT,
        "input_size": [h, w],
        **ids,
        "special_max_id": max(t["id"] for t in added),
        "max_new": ops["UniMERNetLabelEncode"]["max_seq_len"],
        "preprocess": PREPROCESS[pre[0]],
        "postprocess": POSTPROCESS[post],
    }
    # One key per line (input_size stays on one line).
    return "{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in out.items()) + "\n}\n"


def write_assets(yml: Path, out_dir: Path) -> None:
    """Write vocab.tsv and model.json into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vocab.tsv").write_bytes(make_vocab(yml).encode("utf-8"))
    (out_dir / "model.json").write_bytes(make_model_json(yml).encode("utf-8"))

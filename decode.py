#!/usr/bin/env python3
"""Reference decoder for the shipped PP-FormulaNet plus-M OpenVINO IRs (FP16 or --fast INT8).

One post-processed LaTeX string per image, the same as `snipocr --formula-list` (the whole image
is the formula crop, no detection). Needs only numpy, openvino and pillow (13.x, see README.md).

    python decode.py MODEL_DIR a.png b.png
    python decode.py MODEL_DIR --list images.txt -o out.txt
    python decode.py MODEL_DIR --int8-dir INT8_DIR --list images.txt --json out.json

MODEL_DIR is the FP16 plus-M folder (backbone, cross_kv, head_step .xml/.bin, model.json,
vocab.tsv). With --int8-dir the INT8 backbone and head_step replace the FP16 ones (cross_kv has no
INT8 copy), which is what `snipocr --fast` loads.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # repository root (python -I drops the script folder)

from infer import latex  # noqa: E402
from infer.recognize import load_images, make_tuning, recognize  # noqa: E402


def read_list(path: Path) -> list[Path]:
    """One image path per line; relative paths resolve against the list file's directory."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.rstrip("\r ")
        if line:
            p = Path(line)
            out.append(p if p.is_absolute() else path.parent / p)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", help="FP16 plus-M folder (backbone/cross_kv/head_step IRs, model.json, vocab.tsv)")
    ap.add_argument("images", nargs="*", help="image files")
    ap.add_argument("--list", type=Path, help="text file with one image path per line")
    ap.add_argument("--int8-dir", help="INT8 folder (backbone, head_step): the `snipocr --fast` combination")
    ap.add_argument("-o", "--output", help="write the LaTeX lines here (default: stdout)")
    ap.add_argument("--json", help="also write a JSON list (image, latex, raw, tokens, steps, stop)")
    ap.add_argument("--batch", type=int, default=1,
                    help="rows decoded together (1 = exact comparison with SNIPOCR_PLUSM_BATCH=1; "
                         "the C++ default is 64)")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads (SNIPOCR_PLUSM_THREADS, default 8)")
    ap.add_argument("--tail-threads", type=int, default=4,
                    help="head threads once at most --tail-rows rows run; 0 = off")
    ap.add_argument("--tail-rows", type=int, default=8)
    ap.add_argument("--cap-ratio", type=float, default=1.5, help="step cap = max(cap-min, ceil(ratio * width)); 0 = off")
    ap.add_argument("--cap-min", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=16, help="n-gram repeat stop; 0 = off")
    ap.add_argument("--lowdiv", default="256,5", help="low-diversity stop W,D; 0 = off")
    args = ap.parse_args(argv)

    paths = [Path(p) for p in args.images]
    if args.list:
        paths += read_list(args.list)
    if not paths:
        ap.error("no images (give files or --list)")
    tuning = make_tuning(cap_ratio=args.cap_ratio, cap_min=args.cap_min, repeat=args.repeat, lowdiv=args.lowdiv,
                         tail_threads=args.tail_threads, tail_rows=args.tail_rows)

    images = load_images(paths)
    rec = recognize(images, args.model_dir, args.int8_dir, threads=args.threads, batch=args.batch, tuning=tuning)
    lines, rows = [], []
    for p, r in zip(paths, rec.rows):
        lines.append(latex.one_line(r["latex"]))
        rows.append({"image": str(p), **r})
    out = "".join(l + "\n" for l in lines)
    if args.output:
        Path(args.output).write_text(out, encoding="utf-8", newline="")
    else:
        sys.stdout.write(out)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"decode.py: {len(images)} images, load {rec.seconds_load:.1f} s, encode+decode {rec.seconds_decode:.1f} s "
          f"({1000 * rec.seconds_decode / len(images):.0f} ms/image), batch {args.batch}, "
          f"no EOS {sum(r['stop'] != 'eos' for r in rec.rows)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Skip interpreter teardown: once (2026-12-11) a finished run hung there with its output written.
    # Not reproduced since; the deadlock during runs found on 2026-12-12 is fixed by engine._OV_LOCK.
    os._exit(rc)

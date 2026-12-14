#!/usr/bin/env python3
"""Decode a UniMER-Test `sce` selection with the original PP-FormulaNet_plus-M (Paddle model run through PaddleX).

    python evaluate_paddlex.py --model-dir PP-FormulaNet_plus-M_DIR --unimer-test UNIMER_TEST_DIR --out OUT_DIR
        [--set holdout285|set2_191|all|FILE]... [--threads 8] [--batch 1]

Needs a separate environment with `paddlex` (with the `ocr` extra), `paddlepaddle` and
`opencv-contrib-python`; no OpenVINO. PaddleX defaults apart from the CPU thread count. One warmup
image runs before timing. Load and decode are timed separately; decode includes reading the image
files. Writes `<set>_paddlex.json` (meta and per image `id`, `text`: PaddleX's own text, no
unimer_post). Score it with `evaluate.py --preds <set>_paddlex.json --config paddlex` (same sets, same order).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # repository root (python -I drops the script folder)
from eval.runner import SETS, decode_paddlex  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True,
                    help="folder with inference.json, inference.pdiparams, inference.yml")
    ap.add_argument("--unimer-test", type=Path, required=True, help="folder with sce/ (and sce.txt)")
    ap.add_argument("--out", type=Path, required=True, help="output folder (created)")
    ap.add_argument("--set", action="append", dest="sets", metavar="NAME|FILE",
                    help=f"set to run, repeatable: {', '.join(SETS)} (default: both), all or a set JSON file")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads (default 8)")
    ap.add_argument("--batch", type=int, default=1, help="images per Paddle call (default 1)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images of each set (smoke test)")
    args = ap.parse_args(argv)
    return decode_paddlex(args)


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)

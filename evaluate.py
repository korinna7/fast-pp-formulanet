#!/usr/bin/env python3
"""Public evaluation: decode a UniMER-Test `sce` selection with the reference decoder and score it.

    python evaluate.py --model-dir PLUS_M_OV_DIR --unimer-test UNIMER_TEST_DIR --out OUT_DIR
    python evaluate.py --model-dir PLUS_M_OV_DIR --int8-dir PLUS_M_OV_INT8_DIR --unimer-test ... --out ...

UNIMER_TEST_DIR holds `sce/NNNNNNN.png` and `sce.txt` (as unzipped from UniMER-Test.zip). Ground
truth is `unimer_post(label)`. Every image is scored twice: raw, and canonical (both strings through
canon.canon_compact with the safe rules of eval/canon.py). Per set and configuration
it writes `<set>_<config>.json` (predictions and per-row scores) and `<set>_<config>.txt` (one line
per image, the format of `snipocr --formula-list`), plus `summary_<config>.md` with the metric table
of the run. The configuration is `fp16`, or `fast` when --int8-dir is given (INT8 backbone and
head_step, FP16 cross_kv: what `snipocr --fast` loads). `--set all` decodes every image in sce/.

Another decoder's predictions are scored without decoding by `--preds FILE --config NAME` (one --preds
per --set, in order; FILE is JSON with `rows` of `id` and `text`, as evaluate_paddlex.py writes; --out must
be another folder). The text goes through latex.unimer_post first, like our own decoder's.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # repository root (python -I drops the script folder)
from eval.runner import SETS, evaluate  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path,
                    help="FP16 plus-M folder (backbone/cross_kv/head_step IRs, model.json, vocab.tsv); "
                         "not needed with --preds or --rescore")
    ap.add_argument("--int8-dir", type=Path, help="INT8 folder: runs the `--fast` combination instead of FP16")
    ap.add_argument("--unimer-test", type=Path, required=True,
                    help="folder with sce/ and sce.txt, as unzipped from UniMER-Test.zip")
    ap.add_argument("--out", type=Path, required=True, help="output folder (created)")
    ap.add_argument("--set", action="append", dest="sets", metavar="NAME|FILE",
                    help=f"set to run, repeatable: {', '.join(SETS)} (default: both), all (every image in sce/) "
                         "or a set JSON file")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads (default 8)")
    ap.add_argument("--batch", type=int, default=64, help="rows decoded together (default 64, as snipocr)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images of each set (smoke test)")
    ap.add_argument("--preds", type=Path, action="append",
                    help="score another decoder's predictions (JSON, rows of id and text) instead of decoding; "
                         "one per --set, in order; needs --config")
    ap.add_argument("--config", help="configuration name of --preds (names the output files)")
    ap.add_argument("--rescore", action="store_true",
                    help="no decoding: score the predictions in --out/<set>_<config>.json again")
    args = ap.parse_args(argv)

    if args.preds and (not args.config or args.rescore or len(args.preds) != len(args.sets or SETS)):
        ap.error("--preds needs --config, one file per set, and no --rescore")
    if not (args.preds or args.rescore or args.model_dir):
        ap.error("--model-dir is required")
    if args.preds and any(p.resolve().parent == args.out.resolve() for p in args.preds):
        ap.error("--out must not be the folder of the --preds files (their names would clash)")
    md = evaluate(args)
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Skip interpreter teardown: once (2026-12-11) a finished run hung there with its output written.
    # Not reproduced since; the deadlock during runs found on 2026-12-12 is fixed by engine._OV_LOCK.
    os._exit(rc)


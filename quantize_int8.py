#!/usr/bin/env python3
"""INT8 of the plus-M IRs: three subcommands, each with the options of the step it runs.

  head        weight-only INT8 of head_step / cross_kv / head_kv (NNCF, no calibration data)
  calib-data  Paddle-preprocessed sce tensors for the calibration, validation and error sets
  backbone    full INT8 (weights + activations) NNCF quantization of the FP16 backbone

Run in the conversion venv (DEVELOPMENT.md, Setup; requirements-dev.txt); `quantize_int8.py SUBCOMMAND --help`
lists the options. Logic: ir/int8_head.py, ir/calib_data.py, ir/int8_backbone.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # repository root (python -I drops the script folder)
from common.paths import WORK  # noqa: E402

PLUS_M = WORK / "plus-M"


def _cmd_head(a: argparse.Namespace) -> int:
    from ir.int8_head import compress_variants

    compress_variants(a.ir_dir, a.out_dir, a.modes, a.variants)
    return 0


def _cmd_calib_data(a: argparse.Namespace) -> int:
    from ir.calib_data import dump_sets

    return dump_sets(a.sce_dir, a.out, a.n_calib, a.n_val, a.n_err, a.seed, a.exclude, a.ids)


def _cmd_backbone(a: argparse.Namespace, p: argparse.ArgumentParser) -> int:
    from ir import int8_backbone as bb

    if a.list_ops:
        return bb.list_ops(a.ir)
    if a.measure:
        return bb.measure(a)
    if not a.variant:
        p.error("--variant or --measure required")
    return bb.run(a)


def main() -> int:
    top = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = top.add_subparsers(dest="cmd", required=True, metavar="{head,calib-data,backbone}")
    raw = argparse.RawDescriptionHelpFormatter

    # head: weight-only INT8 (ir/int8_head.py); the descriptions are the module docstrings
    h = sub.add_parser("head", help="weight-only INT8 of the head IRs", formatter_class=raw,
                       description=_doc("int8_head"))
    h.add_argument("--ir-dir", type=Path, default=PLUS_M / "ir_fp16")
    h.add_argument("--out-dir", type=Path, default=PLUS_M / "ir_int8w")
    h.add_argument("--modes", default="asym,sym")
    h.add_argument("--variants", default="head,both", help="head and/or both (see above); the shipped files need only head")
    h.set_defaults(func=lambda a: _cmd_head(a))

    # calib-data: preprocessed sce tensors (ir/calib_data.py)
    c = sub.add_parser("calib-data", help="preprocessed sce tensors for the INT8 backbone", formatter_class=raw,
                       description=_doc("calib_data"))
    c.add_argument("--sce-dir", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--n-calib", type=int, default=300)
    c.add_argument("--n-val", type=int, default=100)
    c.add_argument("--n-err", type=int, default=50)
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--exclude", type=Path, nargs="*", default=[], help="JSON id lists to keep out of all sets")
    c.add_argument("--ids", type=Path, default=None,
                   help="JSON file with the calib / val / err id lists (e.g. configs/plus-m-calib.json); "
                        "used instead of sampling, --n-*, --seed and --exclude are ignored")
    c.set_defaults(func=lambda a: _cmd_calib_data(a))

    # backbone: full INT8 (ir/int8_backbone.py)
    b = sub.add_parser("backbone", help="full INT8 NNCF quantization of the FP16 backbone", formatter_class=raw,
                       description=_doc("int8_backbone"))
    b.add_argument("--variant", choices=("plain", "ignore", "acc"))
    b.add_argument("--ir", type=Path, default=PLUS_M / "ir_fp16" / "backbone.xml")
    b.add_argument("--data", type=Path, default=PLUS_M / "q8data")
    b.add_argument("--out", type=Path, default=PLUS_M / "ir_int8full")
    b.add_argument("--suffix", default="")
    b.add_argument("--preset", choices=("mixed", "performance"), default="mixed")
    b.add_argument("--subset", type=int, default=300)
    b.add_argument("--no-fast-bc", action="store_true")
    b.add_argument("--range", choices=("default", "outlier"), default="default")
    b.add_argument("--ignore-stem", type=int, default=3, help="first N convolutions kept FP16")
    b.add_argument("--ignore-tail", type=int, default=2, help="last N convolutions (+ final Add) kept FP16")
    b.add_argument("--max-drop", type=float, default=0.01, help="acc: absolute drop of mean cosine vs FP16 (1.0)")
    b.add_argument("--n-val", type=int, default=100)
    b.add_argument("--ranking-subset", type=int, default=50, help="acc: samples used to rank quantizers")
    b.add_argument("--max-iter", type=int, default=30, help="acc: max revert iterations")
    b.add_argument("--n-err", type=int, default=50)
    b.add_argument("--measure", nargs="+", help="IR dirs: report error vs the FP16 IR on data/err")
    b.add_argument("--list-ops", action="store_true")
    b.set_defaults(func=lambda a: _cmd_backbone(a, b))

    args = top.parse_args()
    return args.func(args)


def _doc(module: str) -> str:
    """Docstring of ir/<module>.py, read from the source so that --help needs no OpenVINO / NNCF import."""
    import ast

    src = (Path(__file__).resolve().parent / "ir" / f"{module}.py").read_text(encoding="utf-8")
    return ast.get_docstring(ast.parse(src)) or ""


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""OpenVINO IR passes on the plus-M head_step: split the KV inputs, then mask, argmax or prune the LM head.

Run in the conversion venv (DEVELOPMENT.md, Setup; requirements-dev.txt). One run does the selected passes in this
order (the order convert.py uses):

  --split-kv          Replace the stacked cross_kv / past_kv inputs with per-layer K/V inputs
                      (cross_k_{0..L-1}, cross_v_..., past_k_..., past_v_...); exact.
                      --split-new-kv also splits the new_kv output into per-layer outputs.

and one of these (mutually exclusive):

  --mask KEEP.json    Add 0 / -1e9 constant mask to logits (output shape unchanged; accuracy eval).
  --argmax            Append TopK(k=1, max, sort='index', i64) -> output 0 token ids [B]; exact.
  --prune KEEP.json   Slice LM-head weights (and bias, if any) to KEEP, take TopK(k=1),
                      and Gather back to original token ids -> output 0 token ids [B]; INT8 only, lossy.

Existing constant dtypes (FP16, INT8, FP32) are preserved. With two passes the first writes an
intermediate IR to a scratch folder next to --out-dir (removed afterwards) and the second pass reads it in
a fresh process, so the result is the same, byte for byte, as running the two passes one after the other. Logic: ir/split_kv.py, ir/prune_head.py.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # repository root (python -I drops the script folder)
from common.paths import FORMULA_ROOT  # noqa: E402
from ir.prune_head import DEFAULT_KEEP_JSON, prune_head_dir  # noqa: E402
from ir.split_kv import split_kv_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", type=Path, required=True, help="Input IR directory with head_step.xml/.bin")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output IR directory")
    ap.add_argument("--split-kv", action="store_true", help="Pass 1: per-layer K/V inputs instead of the stacked ones")
    ap.add_argument("--split-new-kv", action="store_true",
                    help="With --split-kv: also split new_kv output into 12 [?,H,1,D] outputs")
    mode_grp = ap.add_mutually_exclusive_group(required=False)
    mode_grp.add_argument(
        "--mask",
        nargs="?",
        const=DEFAULT_KEEP_JSON,
        default=None,
        type=Path,
        help=f"Kept-ids JSON for logit masking (-1e9) (default path if flag given without value: {DEFAULT_KEEP_JSON.relative_to(FORMULA_ROOT)})",
    )
    mode_grp.add_argument("--argmax", action="store_true", help="Append exact in-graph TopK argmax")
    mode_grp.add_argument(
        "--prune",
        nargs="?",
        const=DEFAULT_KEEP_JSON,
        default=None,
        type=Path,
        help=f"Kept-ids JSON for LM-head weight pruning + argmax (default path if flag given without value: {DEFAULT_KEEP_JSON.relative_to(FORMULA_ROOT)})",
    )
    ap.add_argument(
        "--require-ids",
        default="",
        help="Comma-separated token ids that --mask / --prune must keep (convert.py passes the EOS id)",
    )
    ap.add_argument("--copy-others", action="store_true", help="Copy non-head_step files instead of symlinking")
    args = ap.parse_args()

    head_mode = "mask" if args.mask is not None else "argmax" if args.argmax else "prune" if args.prune is not None else None
    if not args.split_kv and head_mode is None:
        ap.error("select a pass: --split-kv and/or one of --mask, --argmax, --prune")
    if args.split_new_kv and not args.split_kv:
        ap.error("--split-new-kv needs --split-kv")

    in_dir = args.in_dir.resolve()
    out_dir = args.out_dir.resolve()
    if out_dir == in_dir:
        ap.error(f"--out-dir must differ from --in-dir ({in_dir})")
    if not (in_dir / "head_step.xml").is_file():
        ap.error(f"Missing {in_dir / 'head_step.xml'}")
    try:
        require = tuple(int(x) for x in args.require_ids.split(",") if x.strip())
    except ValueError:
        ap.error(f"--require-ids must be comma-separated integers, got {args.require_ids!r}")

    keep = args.mask if head_mode == "mask" else args.prune
    if args.split_kv and head_mode is None:
        split_kv_dir(in_dir, out_dir, copy_others=args.copy_others, split_new_kv=args.split_new_kv)
    elif head_mode is not None and not args.split_kv:
        prune_head_dir(in_dir, out_dir, mode=head_mode, keep_path=keep, require=require, copy_others=args.copy_others)
    else:
        # Split first, reload from disk, then the head pass in a fresh interpreter: OpenVINO numbers
        # auto-named nodes (Result_N) with a process-wide counter, so a second pass in this process would
        # write other names than the same pass run alone. The intermediate IR is written like a stand-alone
        # run's (other files are symlinks to the originals; the head pass copies or links the resolved
        # files), so the output equals the two-step result byte for byte.
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"{out_dir.name}.split_kv-", dir=out_dir.parent) as tmp:
            mid = Path(tmp)
            split_kv_dir(in_dir, mid, copy_others=False, split_new_kv=args.split_new_kv)
            sys.stdout.flush()
            cmd = [sys.executable, str(Path(__file__).resolve()), "--in-dir", str(mid), "--out-dir", str(out_dir)]
            if head_mode == "argmax":
                cmd.append("--argmax")
            else:
                cmd += [f"--{head_mode}", str(keep or DEFAULT_KEEP_JSON)]
            if args.require_ids:
                cmd += ["--require-ids", args.require_ids]
            if args.copy_others:
                cmd.append("--copy-others")
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

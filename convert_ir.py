"""Convert exported PP-FormulaNet_plus-{S,M,L} ONNX graphs to OpenVINO IR.

Reads the graph filenames and output tensor names from a model spec YAML
(`configs/plus-{s,m,l}.yaml`). Output goes to `work/<name>/ir_fp16/`
(or `ir_fp32/` without `--fp16`), or to `--out`. The logic is in ir/onnx_to_ir.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # repository root (python -I drops the script folder)
from common.config import load_model_config, parse_parts  # noqa: E402
from common.paths import ir_dir, onnx_dir  # noqa: E402
from ir.onnx_to_ir import convert_parts  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Convert PP-FormulaNet ONNX graphs to OpenVINO IR.")
    p.add_argument("--config", type=Path, required=True, help="Model spec YAML (e.g. configs/plus-m.yaml)")
    p.add_argument(
        "--part",
        required=True,
        help="Part or comma-separated parts to convert in this process (e.g. backbone, crosskv, backbone,kv)",
    )
    p.add_argument("--onnx-dir", type=Path, default=None, help="Directory with exported ONNX graphs")
    p.add_argument("--out", type=Path, default=None, help="IR output directory")
    p.add_argument("--fp16", action="store_true", help="Compress weights to FP16")
    args = p.parse_args()

    cfg, _ = load_model_config(args.config)
    try:
        parts = parse_parts(args.part, cfg["parts"])
    except ValueError as e:
        p.error(str(e))

    src_dir = args.onnx_dir.resolve() if args.onnx_dir else onnx_dir(cfg["name"])
    out_dir = args.out.resolve() if args.out else ir_dir(cfg["name"], fp16=args.fp16)
    convert_parts(cfg, parts, src_dir, out_dir, args.fp16)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

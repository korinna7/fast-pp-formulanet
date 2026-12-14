"""Config-driven ONNX exporter for PP-FormulaNet_plus-{S,M,L} (PaddleOCR checkout + export/fahnos/).

One part per run (each in its own process, for deterministic node names); the logic is in export/parts.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # repository root (python -I drops the script folder)
from common.config import load_model_config  # noqa: E402
from export.parts import export_part  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Export PP-FormulaNet S/M/L ONNX graphs from a model config.")
    p.add_argument("--config", type=Path, required=True, help="Model spec YAML (e.g. configs/plus-m.yaml)")
    p.add_argument(
        "--part",
        required=True,
        choices=["backbone", "kv", "crosskv"],
        help="Graph group to export in this process",
    )
    p.add_argument("--weights", type=Path, default=None, help="Override pretrained.pdparams path")
    p.add_argument("--out", type=Path, default=None, help="Override ONNX output directory")
    args = p.parse_args()

    cfg, _ = load_model_config(args.config)
    if args.part not in cfg["parts"]:
        p.error(f"part '{args.part}' is not supported by {cfg['name']} (supported: {cfg['parts']})")
    return export_part(cfg, args.part, args.weights, args.out)


if __name__ == "__main__":
    raise SystemExit(main())

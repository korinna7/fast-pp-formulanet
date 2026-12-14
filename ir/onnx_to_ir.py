"""Convert exported PP-FormulaNet_plus-{S,M,L} ONNX graphs to OpenVINO IR.

Reads the graph filenames and output tensor names from a model spec YAML
(`configs/plus-{s,m,l}.yaml`). Output goes to `work/<name>/ir_fp16/`
(or `ir_fp32/` without `--fp16`), or to `--out`. convert_ir.py is the CLI.
"""
from __future__ import annotations

from pathlib import Path

import openvino as ov


def convert_one(onnx_path: Path, xml_path: Path, fp16: bool, output_names=None) -> None:
    print("convert", onnx_path, "->", xml_path, "fp16", fp16, flush=True)
    model = ov.convert_model(str(onnx_path))
    for out, name in zip(model.outputs, output_names or []):
        out.get_tensor().set_names({name})  # paddle2onnx names them fetch_name_N
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, str(xml_path), compress_to_fp16=fp16)
    bin_path = xml_path.with_suffix(".bin")
    mb = bin_path.stat().st_size / (1024 * 1024) if bin_path.is_file() else 0
    print(
        "saved",
        xml_path,
        f"bin={mb:.1f}MB",
        "inputs",
        [i.get_any_name() for i in model.inputs],
        flush=True,
    )


def convert_parts(cfg: dict, parts: list[str], src_dir: Path, out_dir: Path, fp16: bool) -> None:
    """Convert every graph of `parts` (spec `cfg`) from src_dir/<onnx> to out_dir/<ir>.xml."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for part in parts:
        for graph in cfg["ir"][part]["graphs"]:
            convert_one(
                src_dir / graph["onnx"],
                out_dir / f"{graph['ir']}.xml",
                fp16,
                output_names=graph.get("output_names"),
            )

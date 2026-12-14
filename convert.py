"""Thin end-to-end runner: ONNX export -> OpenVINO IR -> head_step passes -> optional INT8 & install."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

FORMULA_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(FORMULA_ROOT))
from common.assets import write_assets  # noqa: E402
from common.config import load_model_config, parse_parts  # noqa: E402
from common.paths import ir_dir, work_dir  # noqa: E402


def _run(cmd: list[str]) -> int:
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    return r.returncode


def _copy_ir_files(src_dir: Path, dst_dir: Path, names: list[str]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        for ext in (".xml", ".bin"):
            shutil.copyfile(src_dir / f"{name}{ext}", dst_dir / f"{name}{ext}")


_PASS_FLAGS = {
    "split_kv": ["--split-kv"],
    "argmax": ["--argmax"],
    "prune": ["--prune"],  # + the keep file from head_passes.keep
}


def _head_passes(cfg: dict, cfg_path: Path, kind: str, src_dir: Path, dst_dir: Path) -> tuple[int, Path]:
    """Run the config's head_passes.<kind> on src_dir/head_step; return (rc, dir to install from).

    Each pass writes a stand-alone IR dir (--copy-others); the last one is dst_dir. Without
    configured passes the source dir is returned unchanged.
    """
    hp = cfg.get("head_passes") or {}
    passes = list(hp.get(kind) or [])
    if not passes:
        return 0, src_dir
    cur = src_dir
    for i, name in enumerate(passes):
        if name not in _PASS_FLAGS:
            print(f"error: unknown head pass {name!r} (known: {sorted(_PASS_FLAGS)})", flush=True)
            return 2, src_dir
        flags = list(_PASS_FLAGS[name])
        if name == "prune":
            flags.append(str((cfg_path.parent / hp["keep"]).resolve()))
            flags += ["--require-ids", str(cfg["eos_token_id"])]
        out = dst_dir if i == len(passes) - 1 else dst_dir.parent / f"{dst_dir.name}.{i}-{name}"
        cmd = [sys.executable, str(FORMULA_ROOT / "head_passes.py"), *flags,
               "--in-dir", str(cur), "--out-dir", str(out), "--copy-others"]
        rc = _run(cmd)
        if rc != 0:
            return rc, src_dir
        cur = out
    return 0, cur


def main() -> int:
    p = argparse.ArgumentParser(description="Run PP-FormulaNet ONNX export, IR conversion, and optional INT8.")
    p.add_argument("--config", type=Path, required=True, help="Model spec YAML (e.g. configs/plus-m.yaml)")
    p.add_argument(
        "--parts",
        default=None,
        help="Comma-separated parts to convert (default: config's default_parts)",
    )
    p.add_argument("--weights", type=Path, default=None, help="Override pretrained.pdparams path")
    p.add_argument("--fp16", action="store_true", help="Compress IR weights to FP16")
    p.add_argument("--int8", action="store_true", help="Run INT8 head weight compression + backbone PTQ")
    p.add_argument("--sce-dir", type=Path, default=None, help="UniMER-Test sce PNG folder (required with --int8)")
    p.add_argument("--install", type=Path, default=None,
                   help="Copy finished IR files into DIR, plus vocab.tsv and model.json (model-file contract, MODEL_FILES.md)")
    p.add_argument("--inference-yml", type=Path, default=None,
                   help="Paddle inference.yml for vocab.tsv / model.json (default: next to the weights)")
    p.add_argument("--install-int8", type=Path, default=None, help="Copy finished INT8 IR files into DIR")
    args = p.parse_args()

    cfg, cfg_path = load_model_config(args.config)
    try:
        parts = parse_parts(args.parts, cfg["parts"]) if args.parts else list(cfg.get("default_parts", cfg["parts"]))
    except ValueError as e:
        p.error(str(e))

    if args.int8:
        if "int8" not in cfg:
            p.error(f"--int8 is not configured for {cfg['name']}")
        if not args.sce_dir:
            p.error("--int8 requires --sce-dir")

    weights = args.weights.resolve() if args.weights else None
    sce_dir = args.sce_dir.resolve() if args.sce_dir else None
    install_dir = args.install.resolve() if args.install else None
    install_int8_dir = args.install_int8.resolve() if args.install_int8 else None

    yml = (args.inference_yml or (weights or cfg["_weights_path"]).parent / "inference.yml").resolve()
    if install_dir and not yml.is_file():
        p.error(f"--install needs the model's inference.yml for vocab.tsv / model.json: {yml} (see --inference-yml)")

    # Phase 1: ONNX export (one part per process for deterministic node names).
    export_script = str(FORMULA_ROOT / "export_onnx.py")
    for part in parts:
        cmd = [sys.executable, export_script, "--config", str(cfg_path), "--part", part]
        if weights:
            cmd += ["--weights", str(weights)]
        rc = _run(cmd)
        if rc != 0:
            return rc

    # Phase 2: OpenVINO IR conversion.
    convert_script = str(FORMULA_ROOT / "convert_ir.py")
    non_cross = [pt for pt in parts if pt != "crosskv"]
    ir_groups = []
    if non_cross:
        ir_groups.append(",".join(non_cross))
    if "crosskv" in parts:
        ir_groups.append("crosskv")
    for grp in ir_groups:
        cmd = [sys.executable, convert_script, "--config", str(cfg_path), "--part", grp]
        if args.fp16:
            cmd.append("--fp16")
        rc = _run(cmd)
        if rc != 0:
            return rc

    ir_out = ir_dir(cfg["name"], fp16=args.fp16)

    # Phase 2b: head_step passes (configs/<size>.yaml head_passes; plus-M: split KV inputs and
    # in-graph argmax). They write a separate dir, so the INT8 step below still reads the converter output.
    install_from = ir_out
    if "crosskv" in parts:
        rc, install_from = _head_passes(cfg, cfg_path, "fp16", ir_out, ir_out.parent / (ir_out.name + "_final"))
        if rc != 0:
            return rc

    # Phase 3: Optional INT8 quantization (head weight-only + backbone full PTQ), only for the
    # parts converted in this run: the head (head_step) with crosskv, the backbone with backbone.
    # Otherwise a stale head_step or backbone from an earlier run would be quantized and installed
    # (a head_step without the head passes runs, but silently loses the --fast speed-up).
    if args.int8:
        int8_cfg = cfg["int8"]
        wdir = work_dir(cfg["name"])
        int8w_dir = wdir / "ir_int8w"
        q8data_dir = wdir / "q8data"
        int8full_dir = wdir / "ir_int8full"
        head_cfg = int8_cfg["head"]
        bb_cfg = int8_cfg["backbone"]
        do_head = "crosskv" in parts
        do_backbone = "backbone" in parts
        if not do_head and not do_backbone:
            print("note: --int8 does nothing for parts", parts, "(INT8 covers backbone and crosskv)", flush=True)

        if do_head:
            rc = _run(
                [
                    sys.executable,
                    str(FORMULA_ROOT / "quantize_int8.py"),
                    "head",
                    "--ir-dir",
                    str(ir_out),
                    "--out-dir",
                    str(int8w_dir),
                    "--modes",
                    str(head_cfg["modes"]),
                    "--variants",
                    str(head_cfg["variants"]),
                ]
            )
            if rc != 0:
                return rc

        if do_backbone:
            calib_cmd = [
                sys.executable,
                str(FORMULA_ROOT / "quantize_int8.py"),
                "calib-data",
                "--sce-dir",
                str(sce_dir),
                "--out",
                str(q8data_dir),
            ]
            if bb_cfg.get("calib_ids"):
                calib_cmd += ["--ids", str((cfg_path.parent / bb_cfg["calib_ids"]).resolve())]
            rc = _run(calib_cmd)
            if rc != 0:
                return rc

            rc = _run(
                [
                    sys.executable,
                    str(FORMULA_ROOT / "quantize_int8.py"),
                    "backbone",
                    "--ir",
                    str(ir_out / "backbone.xml"),
                    "--data",
                    str(q8data_dir),
                    "--out",
                    str(int8full_dir),
                    "--variant",
                    str(bb_cfg["variant"]),
                    "--preset",
                    str(bb_cfg["preset"]),
                    "--suffix",
                    str(bb_cfg["suffix"]),
                ]
            )
            if rc != 0:
                return rc

        head_int8_dir = int8w_dir / head_cfg["subdir"]
        if do_head:
            rc, head_int8_dir = _head_passes(cfg, cfg_path, "int8", head_int8_dir, wdir / "ir_int8_head_final")
            if rc != 0:
                return rc

        if install_int8_dir and (do_head or do_backbone):
            if do_head:
                _copy_ir_files(head_int8_dir, install_int8_dir, list(head_cfg["files"]))
            if do_backbone:
                _copy_ir_files(int8full_dir / bb_cfg["suffix"], install_int8_dir, list(bb_cfg["files"]))
            print("installed int8 IR ->", install_int8_dir, flush=True)

    # Phase 4: Optional install of FP16/FP32 IR.
    if install_dir:
        ir_names = [g["ir"] for part in parts for g in cfg["ir"][part]["graphs"]]
        _copy_ir_files(install_from, install_dir, ir_names)
        write_assets(yml, install_dir)
        print("installed IR, vocab.tsv, model.json ->", install_dir, flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

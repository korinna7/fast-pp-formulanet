"""Shared paths for FormulaNet conversion. Everything is relative to this folder; the Paddle weights
folder can be set with PPF_WEIGHTS_DIR."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

FORMULA_ROOT = Path(__file__).resolve().parents[1]
# Unmodified PaddleOCR checkout at PADDLEOCR_TAG (DEVELOPMENT.md, Setup); PPF_PADDLEOCR_DIR points elsewhere.
PADDLEOCR_TAG = "v3.2.0"
PADDLEOCR_DIR = Path(os.environ.get("PPF_PADDLEOCR_DIR", FORMULA_ROOT / "PaddleOCR"))
CONFIGS = FORMULA_ROOT / "configs"
# Git-ignored scratch: work/onnx (ONNX graphs), work/static (Paddle static graphs), work/plus-*/ (IR, INT8).
WORK = FORMULA_ROOT / "work"

# Paddle originals: a folder holding PP-FormulaNet_plus-{S,M,L}/ (pretrained.pdparams, inference.yml).
# Default weights/ here (git-ignored); PPF_WEIGHTS_DIR points elsewhere, e.g. at the official_models/
# folder of a PaddleX model store, or at snipocr-formula's models/formula-rec/ (../snipocr-formula/models/formula-rec here).
WEIGHTS_DIR = Path(os.environ.get("PPF_WEIGHTS_DIR", FORMULA_ROOT / "weights"))


def check_paddleocr_dir() -> None:
    """Fail if PADDLEOCR_DIR is missing; warn when it is not at PADDLEOCR_TAG."""
    import subprocess

    if not (PADDLEOCR_DIR / "ppocr").is_dir():
        raise FileNotFoundError(
            f"PaddleOCR checkout not found at {PADDLEOCR_DIR}; run: git clone --depth 1 -b {PADDLEOCR_TAG} "
            f"https://github.com/PaddlePaddle/PaddleOCR {PADDLEOCR_DIR} (or set PPF_PADDLEOCR_DIR)"
        )
    try:
        found = subprocess.run(
            ["git", "-C", str(PADDLEOCR_DIR), "describe", "--tags", "--exact-match"],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        found = ""
    if not found:
        found = "unknown (no git metadata or not on a tag)"
    if found != PADDLEOCR_TAG:
        print(
            f"warning: PaddleOCR at {PADDLEOCR_DIR} is {found}, not {PADDLEOCR_TAG}; the exported graphs "
            "were only checked against " + PADDLEOCR_TAG,
            file=sys.stderr,
            flush=True,
        )


def _find_paddle2onnx() -> Path:
    """paddle2onnx next to the running interpreter (the conversion venv), else on PATH."""
    exe = "paddle2onnx.exe" if sys.platform == "win32" else "paddle2onnx"
    beside = Path(sys.executable).parent / exe
    if beside.is_file():
        return beside
    found = shutil.which("paddle2onnx")
    return Path(found) if found else beside


PADDLE2ONNX_BIN = _find_paddle2onnx()
ONNX_OFFICIAL_LOOP = WORK / "onnx" / "official-loop"


def onnx_dir(name: str) -> Path:
    """Default ONNX output directory for a model config name (e.g. plus-M)."""
    return WORK / "onnx" / name


def static_dir(name: str) -> Path:
    """Default Paddle static graph directory for a model config name (e.g. plus-M)."""
    return WORK / "static" / name


def work_dir(name: str) -> Path:
    """Default per-model scratch directory for IR and INT8 outputs."""
    return WORK / name


def ir_dir(name: str, fp16: bool = True) -> Path:
    """Default OpenVINO IR output directory for a model config name."""
    return work_dir(name) / ("ir_fp16" if fp16 else "ir_fp32")

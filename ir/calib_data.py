"""Dump Paddle-preprocessed sce tensors for INT8 calibration and validation (plus-M, 384x384).

Calibration data = images of the public UniMER-Test `sce` subset (screen-captured formula
images, Hugging Face `wanderkid/UniMER_Dataset`, file UniMER-Test.zip, Apache-2.0; 4742 PNGs).
Extract them into one folder (--sce-dir). Three disjoint sets are drawn at random (seeded):

  calib/  --n-calib images (default 300; calibration of nncf.quantize)
  val/    --n-val images (default 100; validation function of nncf.quantize_with_accuracy_control)
  err/    --n-err images (default 50; reported encoder error, never seen by NNCF)

--ids FILE takes the three lists from a JSON file instead ({"calib": [...], "val": [...], "err": [...]},
optional "seed" and "pool"). configs/plus-m-calib.json holds the ids the shipped INT8 backbone was
calibrated on (disjoint from eval/sets/); convert.py passes it. Without --ids, --exclude drops the ids
of JSON files before sampling (eval/sets/*.json, or {"items": [{"id": ...}]}); another sample or seed
gives a different quantisation than the shipped files.

Preprocessing is the PaddleX/Paddle pipeline of the PP-FormulaNet config (not snipocr's C++
Preprocess). Needs the Paddle env (paddlepaddle, paddle2onnx) and the PaddleOCR v3.2.0
checkout (DEVELOPMENT.md, Setup; PPF_PADDLEOCR_DIR):

  python quantize_int8.py calib-data --sce-dir <sce> --out work/plus-M/q8data
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

from common.paths import CONFIGS, PADDLEOCR_DIR, check_paddleocr_dir

YAML = CONFIGS / "PP-FormulaNet_plus-M_ONNX.yaml"


def setup_paddle(yaml_path: Path):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["FLAGS_use_gpu"] = "0"
    check_paddleocr_dir()
    sys.path.insert(0, str(PADDLEOCR_DIR))
    os.chdir(PADDLEOCR_DIR)
    sys.argv = [sys.argv[0], "-c", str(yaml_path)]

    import logging

    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("ppocr").setLevel(logging.WARNING)

    import paddle  # noqa: F401
    import tools.program as program
    from ppocr.data import create_operators, transform

    config, _device, _logger, _ = program.preprocess()
    if _logger is not None:
        _logger.setLevel(logging.WARNING)
    transforms = []
    for op in config["Eval"]["dataset"]["transforms"]:
        name = list(op)[0]
        if "Label" in name:
            continue
        if name == "KeepKeys":
            op[name]["keep_keys"] = ["image"]
        transforms.append(op)
    return create_operators(transforms, config["Global"]), transform


def preprocess_image(img_path: Path, ops, transform):
    import numpy as np

    with open(img_path, "rb") as f:
        batch = transform({"image": f.read(), "filename": str(img_path)}, ops)
    image = np.expand_dims(batch[0], axis=0).astype(np.float32)
    if image.shape[1] == 1:
        image = np.repeat(image, 3, axis=1)
    return image


def load_ids(path: Path | None) -> set[str]:
    if path is None or not path.is_file():
        return set()
    doc = json.loads(path.read_text())
    if "ids" in doc:  # eval/sets/*.json
        return set(doc["ids"])
    return {it["id"] for it in doc["items"]}  # older {"items": [{"id": ...}]} lists


def load_fixed_sets(path: Path) -> tuple[dict[str, list[str]], int | None, int | None]:
    """Read the calib / val / err id lists (plus optional seed and pool size) from a JSON file."""
    d = json.loads(path.read_text())
    sets = {k: [str(i) for i in d[k]] for k in ("calib", "val", "err")}
    return sets, d.get("seed"), d.get("pool")


def dump_sets(sce_dir: Path, out: Path, n_calib: int, n_val: int, n_err: int, seed: int,
              exclude: list[Path], ids_file: Path | None = None) -> int:
    """Write the preprocessed tensors of the calib / val / err sets under out.

    The sets are drawn at random from sce_dir (seeded), or taken from ids_file when given."""
    sce_dir, out = sce_dir.resolve(), out.resolve()
    if ids_file is not None:
        sets, seed, pool_n = load_fixed_sets(ids_file)
        missing = [i for v in sets.values() for i in v if not (sce_dir / f"{i}.png").is_file()]
        if missing:
            print("error: ids missing in", sce_dir, missing[:5], flush=True)
            return 1
        pool = range(pool_n or 0)
    else:
        excluded = set().union(*(load_ids(f) for f in exclude))
        ids = sorted(f.stem for f in sce_dir.glob("*.png"))
        pool = [i for i in ids if i not in excluded]
        rng = random.Random(seed)
        rng.shuffle(pool)
        sets = {
            "calib": pool[:n_calib],
            "val": pool[n_calib : n_calib + n_val],
            "err": pool[n_calib + n_val : n_calib + n_val + n_err],
        }
    ops, transform = setup_paddle(YAML)
    for name, sel in sets.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        for k, i in enumerate(sel):
            img = preprocess_image(sce_dir / f"{i}.png", ops, transform)
            assert img.shape == (1, 3, 384, 384), img.shape
            img.astype("float32").tofile(d / f"{i}.f32")
            if k % 50 == 0:
                print(name, k, flush=True)
    (out / "manifest.json").write_text(json.dumps({"seed": seed, "pool": len(pool), **sets}, indent=1))
    print("done", {k: len(v) for k, v in sets.items()}, flush=True)
    return 0

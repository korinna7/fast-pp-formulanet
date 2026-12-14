"""Images -> LaTeX with the reference decoder: the glue shared by decode.py and the evaluation.

Largest crops first (a stable sort by area, like RunFormulaJobs), the step cap per crop width, the
ReadyQueue that feeds the encoders, the batched decode, then the token -> text step (`latex.decode_raw`,
`latex.unimer_post`, TrimRight like the C++).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from . import engine, latex


@dataclass
class Recognition:
    rows: list[dict]  # per image, in input order: latex, raw, tokens, steps, stop
    seconds_load: float  # model load (compile)
    seconds_decode: float  # encode + decode


def load_images(paths: list[Path]) -> list[Image.Image]:
    """Open every file and convert to RGB."""
    images = []
    for p in paths:
        with Image.open(p) as im:
            images.append(im.convert("RGB"))
    return images


def make_tuning(cap_ratio: float = 1.5, cap_min: int = 256, repeat: int = 16, lowdiv: str = "256,5",
                tail_threads: int = 4, tail_rows: int = 8) -> engine.Tuning:
    """engine.Tuning from the CLI-style values (`lowdiv` is "W,D" or "0")."""
    lw, ld = (0, 0) if lowdiv == "0" else (int(v) for v in lowdiv.split(","))
    return engine.Tuning(cap_ratio=cap_ratio, cap_min=cap_min, repeat=repeat, lowdiv_w=lw, lowdiv_d=ld,
                         tail_threads=tail_threads, tail_rows=tail_rows)


def recognize(images: list[Image.Image], model_dir, int8_dir=None, *, threads: int = 8, batch: int = 1,
              tuning: engine.Tuning | None = None) -> Recognition:
    """Decode RGB images (each one is the whole formula crop) with the plus-M folder `model_dir`
    (and `int8_dir`: its INT8 backbone and head_step replace the FP16 ones)."""
    tuning = tuning or make_tuning()
    t0 = time.perf_counter()
    pm = engine.PlusM(model_dir, int8_dir, threads=threads, n_images=len(images), tuning=tuning)
    t_load = time.perf_counter() - t0

    # Largest crops first, like RunFormulaJobs (stable sort by area).
    order = sorted(range(len(images)), key=lambda i: -(images[i].width * images[i].height))
    caps = [engine.step_cap(tuning, pm.facts, images[i].width) for i in order]
    rq = engine.ReadyQueue(pm, images, order)
    t1 = time.perf_counter()
    try:
        res_by_order = pm.decode(rq, caps, batch)
    finally:
        rq.close()
    t_dec = time.perf_counter() - t1

    results = [None] * len(images)
    for k, i in enumerate(order):
        results[i] = res_by_order[k]
    rows = []
    for r in results:
        raw = latex.decode_raw(pm.vocab, r.tokens, pm.facts.special_max_id)
        text = latex.unimer_post(raw).rstrip("\n\r ")  # TrimRight of the C++
        rows.append({"latex": text, "raw": raw, "tokens": r.tokens[1:], "steps": r.steps, "stop": r.stop})
    return Recognition(rows, t_load, t_dec)

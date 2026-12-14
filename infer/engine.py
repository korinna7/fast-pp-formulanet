"""PP-FormulaNet plus-M OpenVINO engine: encoder (backbone + cross_kv) and the greedy cross-KV decode.

Mirrors src/core/formula_rec.cpp (RunFormulaCross: IR compile settings, encoder streams) and
src/core/formula_decode.cpp (DecodeCrossBatch: slots, padded left-aligned past, self_mask,
row compaction, stop rules). Written for clarity and exactness, not speed.

IR contract (MODEL_FILES.md; DEVELOPMENT.md, "Head passes"): head_step takes decoder_input_ids [R,1],
position_ids [R,1], self_mask [R,Sb+1] and per layer l cross_{k,v}_l [R,H,N,D] and
past_{k,v}_l [R,H,Sb,D]; output 0 is the next token id [R] (argmax is inside the graph),
output 1 is new_kv [R,L,2,H,1,D]. backbone: image [1,3,H,W] -> encoder_outputs [1,N,E];
cross_kv: encoder_outputs -> [1,L,2,H,N,D].
"""
from __future__ import annotations

import json
import math
import queue
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import openvino as ov
from PIL import Image

from . import pre

HIDDEN = np.float32(-1e9)  # kHidden: self_mask value of padded past positions
PAST_STEP = 32  # the past is padded to a multiple of this (Sb), like the C++

# Every OpenVINO call from Python (input copy + start_async, output reads) holds this lock; only the
# wait for an inference runs outside it. The encoder threads and the decode loop call OpenVINO at the
# same time, and without the lock a run deadlocked about once in eight (2026-12-12: every thread in a
# futex wait, two of them inside InferRequest.infer's input copy). Inputs and outputs are copied as
# before, so the results do not change.
_OV_LOCK = threading.Lock()


def run_request(req: ov.InferRequest, feed: dict) -> None:
    """req.infer(feed) with the Python-side OpenVINO work under _OV_LOCK."""
    with _OV_LOCK:
        req.start_async(feed)
    req.wait()


def output_copy(req: ov.InferRequest, i: int) -> np.ndarray:
    with _OV_LOCK:
        return req.get_output_tensor(i).data.copy()


@dataclass
class Tuning:
    """src/config/formula.tuning.json values that change the decoded text."""
    cap_ratio: float = 1.5
    cap_min: int = 256
    repeat: int = 16
    repeat_max_period: int = 8
    lowdiv_w: int = 256
    lowdiv_d: int = 5
    pre_max_mb: float = 32.0
    tail_threads: int = 4  # head threads once few rows run (0 = off)
    tail_rows: int = 8


@dataclass
class ModelFacts:
    input_h: int = 384
    input_w: int = 384
    bos_id: int = 0
    eos_id: int = 2
    pad_id: int = 1
    special_max_id: int = 22
    max_new: int = 2560


def load_facts(model_json: Path) -> ModelFacts:
    f = ModelFacts()
    if model_json.exists():
        j = json.loads(model_json.read_text(encoding="utf-8"))
        if "input_size" in j:
            f.input_h, f.input_w = (int(v) for v in j["input_size"])
        for k in ("bos_id", "eos_id", "pad_id", "special_max_id", "max_new"):
            if k in j:
                setattr(f, k, int(j[k]))
    return f


@dataclass
class DecodeResult:
    tokens: list[int]  # BOS + generated ids (EOS included when it ended the row)
    stop: str  # eos | max | cap | repeat | lowdiv
    steps: int = 0


# ---------------------------------------------------------------- stop rules (formula_decode.cpp)

def step_cap(t: Tuning, facts: ModelFacts, crop_w: int) -> int:
    if t.cap_ratio <= 0:
        return facts.max_new
    return min(facts.max_new, max(t.cap_min, math.ceil(float(np.float32(t.cap_ratio) * np.float32(crop_w)))))


def repeat_period(t: list[int], reps: int, max_period: int) -> int:
    """Length p of the n-gram the tail of `t` repeats `reps` times in a row, or 0."""
    if reps <= 1:
        return 0
    n = len(t)
    for p in range(1, max_period + 1):
        span = p * reps
        if n < span + 1:
            break
        if all(t[n - 1 - i] == t[n - 1 - i - p] for i in range(span - p)):
            return p
    return 0


def lowdiv_cut(t: list[int], w: int, d: int) -> int:
    """Length to cut `t` back to when its last `w` tokens use at most `d` distinct ids, else 0."""
    if w <= 0 or d <= 0 or len(t) < w + 1:
        return 0
    ids = set(t[len(t) - w:])
    if len(ids) > d:
        return 0
    start = len(t) - w
    while start > 1 and t[start - 1] in ids:
        start -= 1
    return start


# ---------------------------------------------------------------- engine

class PlusM:
    def __init__(self, fp16_dir: str, int8_dir: str | None = None, threads: int = 8,
                 n_images: int = 1, tuning: Tuning | None = None):
        self.t = tuning or Tuning()
        fp16 = Path(fp16_dir)
        i8 = Path(int8_dir) if int8_dir else None
        self.facts = load_facts(fp16 / "model.json")
        self.files = {}
        for name in ("backbone", "cross_kv", "head_step"):
            f = fp16 / f"{name}.xml"
            if i8 is not None and (i8 / f"{name}.xml").exists():
                f = i8 / f"{name}.xml"  # cross_kv has no INT8 copy: stays FP16
            if not f.exists():
                raise FileNotFoundError(f)
            self.files[name] = f
        from .latex import load_vocab
        self.vocab = load_vocab(str(fp16 / "vocab.tsv"))

        core = ov.Core()

        def compile_(path, streams, nthreads):
            return core.compile_model(str(path), "CPU", {
                "PERFORMANCE_HINT": "LATENCY",
                "INFERENCE_NUM_THREADS": nthreads,
                "NUM_STREAMS": streams,
                "ENABLE_CPU_PINNING": False,
            })

        # RunFormulaCross: E encoder streams on Te threads, the head on T threads.
        T = max(1, threads)
        self.E = max(1, min(T, n_images))
        Te = self.E * max(1, T // self.E)
        self.bb = compile_(self.files["backbone"], self.E, Te)
        self.xkv = compile_(self.files["cross_kv"], self.E, Te)
        self.head = compile_(self.files["head_step"], 1, T)
        self.head_tail = None
        if 0 < self.t.tail_threads < T:
            self.head_tail = compile_(self.files["head_step"], 1, self.t.tail_threads)
        self.enc_req = [self.bb.create_infer_request() for _ in range(self.E)]
        self.xkv_req = [self.xkv.create_infer_request() for _ in range(self.E)]
        self.step_req = self.head.create_infer_request()
        self.tail_req = self.head_tail.create_infer_request() if self.head_tail else None
        self._free: queue.Queue[int] = queue.Queue()
        for i in range(self.E):
            self._free.put(i)

        out = self.xkv.output(0).get_partial_shape()
        self.L, self.H, self.D = out[1].get_length(), out[3].get_length(), out[5].get_length()
        self.P = self.L * 2
        self.cross_names = [f"cross_{tag}_{l}" for l in range(self.L) for tag in "kv"]
        self.past_names = [f"past_{tag}_{l}" for l in range(self.L) for tag in "kv"]

    # ------------------------------------------------------------ encoder
    def encode(self, img: Image.Image):
        """Image -> cross K/V planes [P][H, N, D] (float32)."""
        f = self.facts
        x = pre.preprocess(img, f.input_h, f.input_w, self.t.pre_max_mb)
        wi = self._free.get()
        try:
            rb, rx = self.enc_req[wi], self.xkv_req[wi]
            run_request(rb, {0: x})
            enc = output_copy(rb, 0)
            run_request(rx, {0: enc})
            kv = output_copy(rx, 0)  # [1, L, 2, H, N, D]
            return np.ascontiguousarray(kv[0].reshape(self.P, self.H, kv.shape[4], self.D))
        finally:
            self._free.put(wi)

    # ------------------------------------------------------------ decode
    def decode(self, xkvs: "ReadyQueue", caps: list[int], batch: int = 1) -> list[DecodeResult]:
        """Greedy decode of every row of `xkvs`, at most `batch` rows at a time."""
        facts, t = self.facts, self.t
        P, H, D = self.P, self.H, self.D
        n_total = xkvs.total
        alloc = max(1, min(batch, n_total))
        results: list[DecodeResult | None] = [None] * n_total
        tokens = [[facts.bos_id] for _ in range(n_total)]
        cross: list[np.ndarray] | None = None
        past: list[np.ndarray] | None = None
        N = 0
        Sb = 0
        R = 0
        act = [0] * alloc  # slot -> row index
        own = np.zeros(alloc, dtype=np.int64)  # slot -> tokens in its own cache
        ids = np.full(alloc, facts.bos_id, dtype=np.int64)

        def load_row(slot: int, k: int, kv: np.ndarray):
            nonlocal cross, N
            if cross is None:
                N = kv.shape[2]
                cross = [np.zeros((alloc, H, N, D), np.float32) for _ in range(P)]
            if kv.shape[2] != N:
                raise RuntimeError("cross_kv rows of different length")
            for p in range(P):
                cross[p][slot] = kv[p]
            act[slot] = k
            own[slot] = 0
            ids[slot] = facts.bos_id

        def grow_past(need: int):
            nonlocal past, Sb
            if need <= Sb:
                return
            nS = max(PAST_STEP, (need + PAST_STEP - 1) // PAST_STEP * PAST_STEP)
            npast = [np.zeros((alloc, H, nS, D), np.float32) for _ in range(P)]
            if past is not None:
                for p in range(P):
                    for r in range(R):
                        npast[p][r, :, :own[r]] = past[p][r, :, :own[r]]
            past, Sb = npast, nS

        while True:
            while R < alloc:
                item = xkvs.pop(block=(R == 0))
                if item is None:
                    break
                load_row(R, *item)
                R += 1
            if R == 0:
                break
            grow_past(int(own[:R].max()) + 1)

            pos = own[:R].reshape(R, 1).copy()
            mask = np.zeros((R, Sb + 1), np.float32)
            for r in range(R):
                mask[r, own[r]:Sb] = HIDDEN
            req = self.tail_req if (self.tail_req is not None and R <= t.tail_rows) else self.step_req
            feed = {"decoder_input_ids": ids[:R].reshape(R, 1).copy(), "position_ids": pos,
                    "self_mask": mask}
            for p in range(P):
                feed[self.cross_names[p]] = cross[p][:R]
                feed[self.past_names[p]] = past[p][:R]
            run_request(req, feed)
            out_ids = output_copy(req, 0)
            new_kv = output_copy(req, 1).reshape(R, P, H, D)
            rows = np.arange(R)
            for p in range(P):  # each row's new K/V goes to its own index of its own cache
                past[p][rows, :, own[:R], :] = new_kv[:, p]

            finished: list[int] = []
            for r in range(R):
                k = act[r]
                tok = int(out_ids[r])
                if not 0 <= tok < len(self.vocab):
                    raise RuntimeError(f"head_step returned token id {tok} outside the vocabulary")
                tk = tokens[k]
                tk.append(tok)
                own[r] += 1
                ids[r] = tok
                stop = None
                if tok == facts.eos_id:
                    stop = "eos"
                elif len(tk) - 1 >= caps[k]:
                    stop = "max" if caps[k] >= facts.max_new else "cap"
                else:
                    rp = repeat_period(tk, t.repeat, t.repeat_max_period) if t.repeat > 0 else 0
                    if rp:
                        del tk[len(tk) - rp * (t.repeat - 1):]
                        stop = "repeat"
                    else:
                        cut = lowdiv_cut(tk, t.lowdiv_w, t.lowdiv_d)
                        if cut:
                            del tk[cut:]
                            stop = "lowdiv"
                if stop is not None:
                    results[k] = DecodeResult(tk, stop, len(tk) - 1)
                    finished.append(r)

            # Finished slots: a waiting row takes the slot, else the last row moves into it.
            # Highest slot first, so the last row is never one that is itself about to leave.
            for j in reversed(finished):
                item = xkvs.pop(block=False)
                if item is not None:
                    load_row(j, *item)
                    continue
                last = R - 1
                if j != last:
                    for p in range(P):
                        cross[p][j] = cross[p][last]
                        past[p][j, :, :own[last]] = past[p][last, :, :own[last]]
                    act[j], own[j], ids[j] = act[last], own[last], ids[last]
                R -= 1
        for k, r in enumerate(results):
            if r is None:  # a row that never ran (should not happen)
                raise RuntimeError(f"row {k} not decoded")
        return results  # type: ignore[return-value]


class ReadyQueue:
    """Encoded rows in submission order; encoders run ahead in a thread pool, bounded window."""

    def __init__(self, engine: PlusM, images: list[Image.Image], order: list[int],
                 window: int | None = None):
        self.engine = engine
        self.images = images
        self.order = order
        self.total = len(order)
        self.window = window or max(2, 2 * engine.E)
        self.pool = ThreadPoolExecutor(max_workers=engine.E)
        self.pending: deque[tuple[int, Future]] = deque()
        self.next_i = 0
        self.errors = None

    def _fill(self):
        while self.next_i < self.total and len(self.pending) < self.window:
            k = self.next_i
            self.pending.append((k, self.pool.submit(self.engine.encode, self.images[self.order[k]])))
            self.next_i += 1

    def pop(self, block: bool):
        """(row index in `order`, cross K/V) of the next encoded row; None when none is ready
        (block=False) or none is left."""
        self._fill()
        if not self.pending:
            return None
        k, fut = self.pending[0]
        if not block and not fut.done():
            return None
        self.pending.popleft()
        kv = fut.result()
        self._fill()
        return k, kv

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

"""Evaluation of the plus-M reference decoder (and of other decoders' predictions) on the UniMER-Test
`sce` sets: decode, score raw and canonical, write the per-set JSON / text and the summary table.
evaluate.py at the root is the CLI (its docstring has the usage); evaluate_paddlex.py runs the original
model through PaddleX (`decode_paddlex`). OpenVINO is imported only when images are decoded or the run
meta is written, never at module level.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from infer import latex
from .canon import EXTRA, canon_compact
from .latex_norm import corpus_bleu, pair_scores

HERE = Path(__file__).resolve().parent
SETS = {"holdout285": HERE / "sets" / "holdout285.json", "set2_191": HERE / "sets" / "set2_191.json"}


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def pct(xs: list[bool]) -> float:
    return 100.0 * sum(1 for x in xs if x) / len(xs) if xs else 0.0


def aggregate(rows: list[dict]) -> dict:
    """Table row of one group of scored rows. Each row holds the compared strings (`pred`, `gt`, both after
    `unimer_post`) and pair_scores of them.

    exprate        prediction equals the label (percent of images)
    exprate_norm   equal after removing all whitespace and \\left / \\right
    exprate_le1/3  at most 1 or 3 token edits (LaTeX tokens, `latex_tokens`, not space-separated fields)
    bleu           BLEU-4 of PaddleOCR over the whole group (n-gram counts summed, one brevity penalty), as
                   papers report it; bleu_image_mean is the mean of the per-image values (0 under 4 tokens)
    norm_char_edit character Levenshtein distance divided by the longer string's length, mean over images
    token_edit     mean token edit distance
    """
    return {
        "n": len(rows),
        "exprate": round(pct([r["exact"] for r in rows]), 1),
        "exprate_norm": round(pct([r["exact_norm"] for r in rows]), 1),
        "exprate_le1": round(pct([r["exprate_le1"] for r in rows]), 1),
        "exprate_le3": round(pct([r["exprate_le3"] for r in rows]), 1),
        "bleu": round(corpus_bleu([r["pred"] for r in rows], [r["gt"] for r in rows]), 3),
        "bleu_image_mean": round(mean([r["bleu"] for r in rows]), 3),
        "norm_char_edit": round(mean([r["norm_char_edit"] for r in rows]), 3),
        "token_edit": round(mean([r["edit_distance"] for r in rows]), 2),
    }


def load_set(name_or_path: str, unimer_test: Path) -> dict:
    if name_or_path == "all":  # every image of the subset, no tiers
        ids = sorted(p.stem for p in (unimer_test / "sce").glob("*.png"))
        return {"name": "sce_all", "ids": ids}
    path = SETS.get(name_or_path, Path(name_or_path))
    doc = json.loads(path.read_text(encoding="utf-8"))
    if "tier" in doc and len(doc["ids"]) != len(doc["tier"]):
        raise SystemExit(f"{path}: ids and tier differ in length")
    return doc


def canonical(s: str, errors: list[int]) -> str:
    """canon_compact with the safe rules; on a parse error the string itself (counted in `errors`)."""
    try:
        return canon_compact(s, off=EXTRA)
    except Exception:  # noqa: BLE001  one odd string must not stop a run
        errors[0] += 1
        return s


def groups(rows: list[dict], doc: dict, key: str | None) -> dict:
    """Table rows: all images, then one per tier (if the set has tiers). key=None: raw scores."""
    pick = (lambda r: r) if key is None else (lambda r: r[key])
    out = {"all": aggregate([pick(r) for r in rows])}
    for t in sorted({r["tier"] for r in rows if r["tier"] is not None}):
        out[doc["tiers"][str(t)]["name"]] = aggregate([pick(r) for r in rows if r["tier"] == t])
    return out


def read_labels(unimer_test: Path) -> list[str]:
    # split on "\n" only: a label never contains one, and str.splitlines would also split on other separators
    return (unimer_test / "sce.txt").read_text(encoding="utf-8").split("\n")


def run_set(doc: dict, labels: list[str], unimer_test: Path, config: str, args, preds: Path | None = None) -> dict:
    ids = doc["ids"][: args.limit or None]
    tiers = doc["tier"][: len(ids)] if "tier" in doc else [None] * len(ids)
    images_paths = [unimer_test / "sce" / f"{i}.png" for i in ids]
    missing = [] if args.rescore else [str(p.name) for p in images_paths if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} images missing under {unimer_test / 'sce'}, first: {missing[0]}")

    stem = f"{doc['name']}_{config}"
    out = args.out
    post_changed = None
    threads, batch = args.threads, args.batch
    if preds:  # predictions of another decoder: normalize like our own decoder, no decoding
        doc_p = json.loads(preds.read_text(encoding="utf-8"))
        if [r["id"] for r in doc_p["rows"]] != list(ids):
            raise SystemExit(f"{preds}: other images than this set")
        texts = [r["text"] for r in doc_p["rows"]]
        raw_rows = [{"latex": latex.unimer_post(t).rstrip("\n\r "), "stop": None} for t in texts]
        post_changed = sum(1 for t, r in zip(texts, raw_rows) if t != r["latex"])
        seconds = doc_p.get("meta", {}).get("seconds", 0.0)
        threads, batch = doc_p.get("meta", {}).get("threads", args.threads), doc_p.get("meta", {}).get("batch", args.batch)
        (out / f"{stem}.txt").write_text("".join(latex.one_line(r["latex"]) + "\n" for r in raw_rows),
                                         encoding="utf-8", newline="")
    elif args.rescore:  # score the predictions of an earlier run again (after a scorer change)
        old = json.loads((out / f"{stem}.json").read_text(encoding="utf-8"))
        if [r["id"] for r in old["rows"]] != list(ids):
            raise SystemExit(f"{out / (stem + '.json')}: other images than this set")
        raw_rows = [{"latex": r["pred"], "stop": r["stop"]} for r in old["rows"]]
        seconds = old["meta"]["seconds"]
    else:
        from infer.recognize import load_images, recognize  # OpenVINO is imported here, not at module level

        t0 = time.perf_counter()
        images = load_images(images_paths)
        rec = recognize(images, args.model_dir, args.int8_dir, threads=args.threads, batch=args.batch)
        seconds = time.perf_counter() - t0
        raw_rows = rec.rows
        (out / f"{stem}.txt").write_text("".join(latex.one_line(r["latex"]) + "\n" for r in raw_rows),
                                         encoding="utf-8", newline="")
        print(f"evaluate.py: {doc['name']}: {len(images)} images, load {rec.seconds_load:.1f} s, "
              f"encode+decode {rec.seconds_decode:.1f} s ({1000 * rec.seconds_decode / len(images):.0f} ms/image), "
              f"batch {args.batch}, no EOS {sum(r['stop'] != 'eos' for r in raw_rows)}", file=sys.stderr)

    rows = []
    canon_errors = [0]
    for i, tier, r in zip(ids, tiers, raw_rows):
        gt = latex.unimer_post(labels[int(i)])
        cp, cg = canonical(r["latex"], canon_errors), canonical(gt, canon_errors)
        rows.append({"id": i, "tier": tier, "pred": r["latex"], "gt": gt, "stop": r["stop"],
                     **pair_scores(r["latex"], gt), "canonical": {"pred": cp, "gt": cg, **pair_scores(cp, cg)}})
    summary = {"raw": groups(rows, doc, None), "canonical": groups(rows, doc, "canonical")}

    import numpy
    import openvino
    import PIL
    meta = {"set": doc["name"], "config": config, "n": len(rows), "threads": threads,
            "batch": batch, "seconds": round(seconds, 1), "canon_errors": canon_errors[0],
            "openvino": openvino.get_version(), "pillow": PIL.__version__, "numpy": numpy.__version__}
    if preds:
        meta["unimer_post_changed"] = post_changed
    (out / f"{stem}.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "rows": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    return {"meta": meta, "summary": summary}


def markdown(config: str, results: list[dict]) -> str:
    head = ("| set | scoring | group | n | ExpRate | ExpRate_norm | <=1 | <=3 | BLEU | norm. edit | token edit |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|\n")
    lines = [f"# plus-M, {config}\n", head]
    for res in results:
        for scoring, groups_ in res["summary"].items():
            for group, s in groups_.items():
                lines.append(f"| {res['meta']['set']} | {scoring} | {group} | {s['n']} | {s['exprate']:.1f} | "
                             f"{s['exprate_norm']:.1f} | {s['exprate_le1']:.1f} | {s['exprate_le3']:.1f} | "
                             f"{s['bleu']:.3f} | {s['norm_char_edit']:.3f} | {s['token_edit']:.2f} |\n")
    m = results[0]["meta"]
    errs = sum(r["meta"]["canon_errors"] for r in results)
    lines.append(f"\nOpenVINO {m['openvino']}, Pillow {m['pillow']}, {m['threads']} threads, batch {m['batch']}. "
                 "ExpRate, ExpRate_norm, <=1 and <=3 in percent; BLEU is one corpus BLEU-4 per group; norm. edit and token edit are means over images. "
                 "canonical: both strings after the safe rewrites of canon.py"
                 + (f" ({errs} strings could not be parsed and were scored as they are)" if errs else "") + ".\n")
    return "".join(lines)




def evaluate(args) -> str:
    """Run (or rescore) every set of `args` (see evaluate.py), write summary_<config>.md and return it."""
    args.out.mkdir(parents=True, exist_ok=True)
    labels = read_labels(args.unimer_test)
    config = args.config if args.preds else "fast" if args.int8_dir else "fp16"
    results = []
    for k, name in enumerate(args.sets or list(SETS)):
        results.append(run_set(load_set(name, args.unimer_test), labels, args.unimer_test, config, args,
                               args.preds[k] if args.preds else None))
    md = markdown(config, results)
    (args.out / f"summary_{config}.md").write_text(md, encoding="utf-8")
    return md


def decode_paddlex(args) -> int:
    """Decode the sets of `args` (see evaluate_paddlex.py) with the original model through PaddleX and
    write <set>_paddlex.json. Needs paddlex / paddle (the PaddleX venv), not OpenVINO."""
    import os
    import resource

    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    import paddle
    import paddlex

    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model = paddlex.create_model(model_name="PP-FormulaNet_plus-M", model_dir=str(args.model_dir), device="cpu",
                                 engine_config={"cpu_threads": args.threads}, batch_size=args.batch)
    load_s = time.perf_counter() - t0
    cfg = model._predictor.runner._config
    run_mode = cfg.get("run_mode")

    for name in args.sets or list(SETS):
        set_name, ids = load_ids(name, args.unimer_test)
        ids = ids[: args.limit or None]
        paths = [str(args.unimer_test / "sce" / f"{i}.png") for i in ids]
        missing = [p for p in paths if not Path(p).is_file()]
        if missing:
            raise SystemExit(f"{len(missing)} images missing, first: {missing[0]}")
        list(model.predict(paths[:1], batch_size=1))  # warmup
        t1 = time.perf_counter()
        res = [r["rec_formula"] for r in model.predict(paths, batch_size=args.batch)]
        dec_s = time.perf_counter() - t1
        if len(res) != len(ids):
            raise SystemExit(f"{len(res)} results for {len(ids)} images")
        meta = {"set": set_name, "n": len(ids), "threads": args.threads, "batch": args.batch,
                "paddlex": paddlex.__version__, "paddlepaddle": paddle.__version__, "run_mode": run_mode,
                "enable_new_ir": cfg.get("enable_new_ir"), "load_seconds": round(load_s, 2),
                "seconds": round(dec_s, 1), "ms_per_image": round(1000 * dec_s / len(ids), 1),
                "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
        (args.out / f"{set_name}_paddlex.json").write_text(
            json.dumps({"meta": meta, "rows": [{"id": i, "text": t} for i, t in zip(ids, res)]},
                       ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"evaluate_paddlex.py: {set_name}: {json.dumps(meta)}", flush=True)
    return 0


def load_ids(name_or_path: str, unimer_test: Path) -> tuple[str, list[str]]:
    """(set name, ids) of a set name, `all` (every image of sce/) or a set JSON file."""
    if name_or_path == "all":
        return "sce_all", sorted(p.stem for p in (unimer_test / "sce").glob("*.png"))
    doc = json.loads(SETS.get(name_or_path, Path(name_or_path)).read_text(encoding="utf-8"))
    return doc["name"], doc["ids"]

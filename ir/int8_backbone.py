"""Full INT8 (weights + activations) NNCF quantization of the plus-M FP16 backbone.

Inputs: the FP16 IR (--ir, default work/plus-M/ir_fp16/backbone.xml) and the
Paddle-preprocessed tensors of `quantize_int8.py calib-data` (--data, default work/plus-M/q8data:
calib/ val/ err/, 384x384 NCHW f32 of UniMER-Test sce images). Output: <out>/<name>/backbone.xml/.bin + meta.json (INT8 weights and
activation FakeQuantize nodes; the CPU plugin turns them into INT8 convolutions; the parts left in FP
keep FP16 constants). The model keeps its dynamic image shape [?,3,?,?].

Variants:
  plain    nncf.quantize, defaults (the baseline)
  ignore   nncf.quantize with an ignored_scope: first --ignore-stem convs (the HGNetV2 stem) and the
           last --ignore-tail convs + the final residual Add stay FP16 (see --list-ops)
  acc      nncf.quantize_with_accuracy_control (also with the ignored_scope above; --ignore-stem 0
           --ignore-tail 0 turns that off): validation metric = mean cosine similarity of the
           backbone output vs the FP16 backbone on the val set; --max-drop absolute drop allowed
           (the FP16 reference has metric 1.0); layers that cost the most are reverted to FP16

Other options: --preset mixed|performance, --subset N (calibration images), --no-fast-bc (full
bias correction instead of fast_bias_correction), --range outlier (MEAN_NO_OUTLIERS min/max
estimator), --suffix NAME (output dir name), --tag.
SmoothQuant does not apply: the backbone is a pure conv net (no MatMul/attention).

The shipped INT8 backbone (plus-M-ov-int8/backbone.*) is --variant ignore --preset performance
--suffix ignore_perf (output: <out>/ignore_perf/, default <out> = work/plus-M/ir_int8full):

  python quantize_int8.py backbone --variant ignore --preset performance --suffix ignore_perf
  python quantize_int8.py backbone --measure DIR [DIR ...]
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import nncf
import openvino as ov

S = 384


def load_set(folder: Path, limit: int | None = None):
    files = sorted(folder.glob("*.f32"))[:limit]
    return [(f.stem, np.fromfile(f, dtype=np.float32).reshape(1, 3, S, S)) for f in files]


def conv_nodes(model: ov.Model):
    return [o for o in model.get_ordered_ops() if o.get_type_name() in ("Convolution", "GroupConvolution")]


def ignored_scope(model: ov.Model, n_stem: int, n_tail: int) -> nncf.IgnoredScope:
    convs = conv_nodes(model)
    names = [c.get_friendly_name() for c in convs[:n_stem]]
    if n_tail:
        names += [c.get_friendly_name() for c in convs[-n_tail:]]
        # the final residual Add feeding the output reshape/transpose
        adds = [o for o in model.get_ordered_ops() if o.get_type_name() == "Add" and o.get_friendly_name().startswith("Add.")]
        names.append(adds[-1].get_friendly_name())
    return nncf.IgnoredScope(names=names)


def adv_params(range_mode: str):
    from nncf.quantization.advanced_parameters import AdvancedQuantizationParameters

    if range_mode == "default":
        return None
    from nncf.quantization.range_estimator import AggregatorType, RangeEstimatorParameters, StatisticsCollectorParameters, StatisticsType

    est = RangeEstimatorParameters(
        min=StatisticsCollectorParameters(statistics_type=StatisticsType.MIN, aggregator_type=AggregatorType.MEAN_NO_OUTLIERS),
        max=StatisticsCollectorParameters(statistics_type=StatisticsType.MAX, aggregator_type=AggregatorType.MEAN_NO_OUTLIERS),
    )
    return AdvancedQuantizationParameters(activations_range_estimator_params=est)


def cos_rel(a: np.ndarray, b: np.ndarray):
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
    return cos, rel


def run(args) -> int:
    core = ov.Core()
    model = core.read_model(str(args.ir))
    calib = load_set(args.data / "calib", args.subset)
    print("nncf", nncf.__version__, "openvino", ov.__version__, "calib", len(calib), flush=True)
    calib_ds = nncf.Dataset(calib, lambda it: it[1])
    preset = nncf.QuantizationPreset.MIXED if args.preset == "mixed" else nncf.QuantizationPreset.PERFORMANCE
    kw = dict(
        preset=preset,
        subset_size=len(calib),
        fast_bias_correction=not args.no_fast_bc,
        model_type=None,
        advanced_parameters=adv_params(args.range),
    )
    scope = None
    if args.variant in ("ignore", "acc") and (args.ignore_stem or args.ignore_tail):
        scope = ignored_scope(model, args.ignore_stem, args.ignore_tail)
        kw["ignored_scope"] = scope
        print("ignored (kept FP16):", scope.names, flush=True)
    t0 = time.time()
    if args.variant == "acc":
        val = load_set(args.data / "val", args.n_val)
        compiled_ref = core.compile_model(model, "CPU")
        ref = {n: compiled_ref(x)[0].copy() for n, x in val}
        del compiled_ref
        val_ds = nncf.Dataset(val, lambda it: it[1])

        def validate(compiled, items):
            req = compiled.create_infer_request()
            vals = []
            for n, x in items:
                req.infer([x])
                vals.append(cos_rel(req.get_output_tensor(0).data, ref[n])[0])
            return float(np.mean(vals)), vals

        # items given to validate() are the raw (name, array) tuples
        from nncf.quantization.advanced_parameters import AdvancedAccuracyRestorerParameters

        akw = dict(kw)
        akw["advanced_quantization_parameters"] = akw.pop("advanced_parameters")
        q = nncf.quantize_with_accuracy_control(
            model,
            calibration_dataset=calib_ds,
            validation_dataset=nncf.Dataset(val),
            validation_fn=validate,
            max_drop=args.max_drop,
            drop_type=nncf.DropType.ABSOLUTE,
            advanced_accuracy_restorer_parameters=AdvancedAccuracyRestorerParameters(
                max_num_iterations=args.max_iter,
                ranking_subset_size=min(args.ranking_subset, len(val)),
                num_ranking_workers=1,
            ),
            **akw,
        )
    else:
        q = nncf.quantize(model, calib_ds, **kw)
    dt = time.time() - t0
    name = args.suffix or args.variant
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    ov.save_model(q, str(out / "backbone.xml"))  # compress_to_fp16 default: non-INT8 constants FP16
    n_fq = sum(1 for o in q.get_ordered_ops() if o.get_type_name() == "FakeQuantize")
    meta = {
        "variant": args.variant, "nncf": nncf.__version__, "openvino": ov.__version__, "preset": args.preset,
        "subset": len(calib), "fast_bias_correction": not args.no_fast_bc, "range": args.range,
        "ignored": scope.names if scope else [], "max_drop": args.max_drop if args.variant == "acc" else None,
        "n_val": args.n_val if args.variant == "acc" else None, "ranking_subset": args.ranking_subset if args.variant == "acc" else None, "seconds": round(dt, 1), "fake_quantize_nodes": n_fq,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("saved", out, meta, flush=True)
    return 0


def measure(args) -> int:
    core = ov.Core()
    err = load_set(args.data / "err", args.n_err)
    ref_model = core.compile_model(core.read_model(str(args.ir)), "CPU")
    ref = {n: ref_model(x)[0].copy() for n, x in err}
    del ref_model
    for d in args.measure:
        d = Path(d)
        cm = core.compile_model(core.read_model(str(d / "backbone.xml")), "CPU")
        cs, rs = [], []
        for n, x in err:
            c, r = cos_rel(cm(x)[0], ref[n])
            cs.append(c)
            rs.append(r)
        size = (d / "backbone.bin").stat().st_size / 1e6
        res = {"dir": str(d.name), "n": len(err), "rel_mean": round(float(np.mean(rs)), 4), "rel_max": round(float(np.max(rs)), 4),
               "cos_mean": round(float(np.mean(cs)), 5), "cos_min": round(float(np.min(cs)), 5), "bin_MB": round(size, 1)}
        print(json.dumps(res), flush=True)
    return 0


def list_ops(ir: Path) -> int:
    """Print index, type, name and output shape of every (group) convolution of the IR."""
    for i, c in enumerate(conv_nodes(ov.Core().read_model(str(ir)))):
        print(i, c.get_type_name(), c.get_friendly_name(), c.get_output_partial_shape(0))
    return 0

"""Per-part ONNX export of PP-FormulaNet_plus-{S,M,L} (PaddleOCR checkout + export/fahnos/); export_onnx.py is the CLI."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from common.paths import PADDLE2ONNX_BIN, PADDLEOCR_DIR, check_paddleocr_dir, onnx_dir, static_dir


def _jit_save(paddle, layer, specs, path: str) -> str:
    static = paddle.jit.to_static(layer, input_spec=specs, full_graph=True)
    paddle.jit.save(static, path)
    return path


def _export_backbone_single(ex, fix_onnx_model_recursively, model, sdir: Path, out_dir: Path, cfg: dict) -> int:
    backbone = model.backbone
    head = ex.convert_head_to_single_step(model.head)
    bb, hd = ex.export_and_convert_to_onnx_workflow(
        backbone,
        head,
        static_save_dir=str(sdir),
        onnx_save_dir=str(out_dir),
        enc_seq=int(cfg.get("trace_enc_seq", ex.DEFAULT_ENC_SEQ)),
        paddle2onnx_bin=PADDLE2ONNX_BIN,
    )
    print("backbone_onnx", bb, flush=True)
    print("head_onnx", hd, flush=True)
    if not hd:
        return 2
    fixed = str(out_dir / "head_fixed.onnx")
    if not fix_onnx_model_recursively(hd, fixed):
        return 3
    print("head_fixed", fixed, flush=True)
    return 0


def _export_backbone_parallel(
    paddle, ex, fix_onnx_model_recursively, logger, model, sdir: Path, out_dir: Path, cfg: dict
) -> int:
    from .parallel_head import ParallelStaticHead, patch_s_masks

    parallel = int(cfg["parallel"])
    enc_seq = int(cfg["enc_seq"])
    originals = ex.patch_attention_mask_for_export()
    patch_s_masks(kv=False)
    try:
        bb_wrap = ex.StaticBackboneWrapper(model.backbone)
        bb_wrap.eval()
        bb_wrap = ex.deep_convert_to_float32(bb_wrap)
        bb_path = str(sdir / "backbone_static")
        _jit_save(
            paddle,
            bb_wrap,
            [paddle.static.InputSpec(shape=[None, 3, None, None], dtype="float32", name="image")],
            bb_path,
        )
        logger.info("backbone static %s", bb_path)

        head = ParallelStaticHead(model.head, parallel_step=parallel)
        head = ex.deep_convert_to_float32(head)
        dummy_ids = paddle.zeros([1, parallel], dtype="int64")
        dummy_enc = paddle.randn([1, enc_seq, head.encoder_hidden_size], dtype="float32")
        with paddle.no_grad():
            y = head(dummy_ids, dummy_enc)
        logger.info("parallel dummy logits %s", tuple(y.shape))

        hd_path = str(sdir / "head_simplified_static")
        _jit_save(
            paddle,
            head,
            [
                paddle.static.InputSpec(shape=[None, None], dtype="int64", name="decoder_input_ids"),
                paddle.static.InputSpec(
                    shape=[None, None, head.encoder_hidden_size],
                    dtype="float32",
                    name="encoder_outputs",
                ),
            ],
            hd_path,
        )
        logger.info("head static %s", hd_path)
    finally:
        import ppocr.modeling.heads.rec_unimernet_head as unimernet_module

        unimernet_module.AttentionMaskConverter.to_4d = originals[0]
        unimernet_module.AttentionMaskConverter._expand_mask = originals[1]
        unimernet_module.AttentionMaskConverter._make_causal_mask = originals[2]

    bb_onnx = str(out_dir / "backbone.onnx")
    hd_onnx = str(out_dir / "head.onnx")
    if not ex.convert_paddle_to_onnx(bb_path, bb_onnx, paddle2onnx_bin=PADDLE2ONNX_BIN):
        return 2
    if not ex.convert_paddle_to_onnx(hd_path, hd_onnx, paddle2onnx_bin=PADDLE2ONNX_BIN):
        return 3
    fixed = str(out_dir / "head_fixed.onnx")
    if not fix_onnx_model_recursively(hd_onnx, fixed):
        return 4
    print("backbone_onnx", bb_onnx, flush=True)
    print("head_fixed", fixed, flush=True)
    return 0


def _export_kv_single(
    paddle, ex, fix_onnx_model_recursively, model, sdir: Path, out_dir: Path, cfg: dict
) -> int:
    from .kv_head import KvStaticHead, empty_past, paddle2onnx_convert, patch_ignore_cross_cache
    from .checks import decode_kv, decode_nokv_same_decoder, ort_decode_kv

    enc_seq = int(cfg["enc_seq"])
    n_probe = int(cfg["n_probe"])
    eos = int(cfg["eos_token_id"])

    single = ex.convert_head_to_single_step(model.head)
    single = ex.deep_convert_to_float32(single)
    ex.patch_attention_mask_for_export()
    import ppocr.modeling.heads.rec_unimernet_head as _u

    _u.AttentionMaskConverter._make_causal_mask = staticmethod(ex.make_causal_mask_safe_for_export)
    patch_ignore_cross_cache()

    kv = KvStaticHead(single)
    kv = ex.deep_convert_to_float32(kv)
    kv.eval()

    enc = paddle.randn([1, enc_seq, kv.encoder_hidden_size], dtype="float32")
    with paddle.no_grad():
        t_nokv = decode_nokv_same_decoder(kv, enc, n_probe, eos=eos)
        t_kv = decode_kv(kv, enc, n_probe, eos=eos)
    print("dygraph nokv", t_nokv, flush=True)
    print("dygraph kv  ", t_kv, flush=True)
    if t_nokv != t_kv:
        print("FAIL dygraph KV != no-KV", flush=True)
        return 2
    print("dygraph KV matches no-KV for", len(t_kv), "tokens", flush=True)

    dummy_ids = paddle.zeros([1, 1], dtype="int64")
    dummy_enc = paddle.randn([1, enc_seq, kv.encoder_hidden_size], dtype="float32")
    dummy_past = empty_past(kv, past_len=2)
    with paddle.no_grad():
        lg, pr = kv(dummy_ids, dummy_enc, dummy_past)
    print("dummy logits", tuple(lg.shape), "present", tuple(pr.shape), flush=True)

    specs = [
        paddle.static.InputSpec(shape=[None, None], dtype="int64", name="decoder_input_ids"),
        paddle.static.InputSpec(
            shape=[None, None, kv.encoder_hidden_size], dtype="float32", name="encoder_outputs"
        ),
        paddle.static.InputSpec(
            shape=[None, kv.n_layers, 2, kv.n_heads, None, kv.head_dim],
            dtype="float32",
            name="past_kv",
        ),
    ]
    hd_static = sdir / "head_kv_static"
    static = paddle.jit.to_static(kv, input_spec=specs, full_graph=True)
    paddle.jit.save(static, str(hd_static))
    print("static", hd_static, flush=True)

    raw_onnx = out_dir / "head_kv.onnx"
    if not paddle2onnx_convert(hd_static, raw_onnx, PADDLE2ONNX_BIN):
        return 3
    fixed = out_dir / "head_kv_fixed.onnx"
    if not fix_onnx_model_recursively(str(raw_onnx), str(fixed)):
        return 4
    print("head_kv_fixed", fixed, flush=True)

    ort_toks = ort_decode_kv(fixed, kv, enc, n_probe, eos=eos)
    print("ort kv     ", ort_toks, flush=True)
    if ort_toks != t_kv:
        print("FAIL ORT KV != dygraph KV", flush=True)
        return 5
    print("ORT KV matches dygraph", flush=True)
    bb = out_dir / "backbone.onnx"
    print("reuse backbone", bb, "exists", bb.is_file(), flush=True)
    return 0


def _export_kv_parallel(
    paddle, ex, fix_onnx_model_recursively, model, sdir: Path, out_dir: Path, cfg: dict
) -> int:
    from .kv_head import (
        KvParallelStaticHead,
        empty_past,
        paddle2onnx_convert,
        patch_ignore_cross_cache,
    )
    from .parallel_head import ParallelStaticHead, patch_s_masks
    from .checks import decode_kv_parallel, decode_nokv_parallel, ort_decode_kv_parallel

    parallel = int(cfg["parallel"])
    enc_seq = int(cfg["enc_seq"])
    n_probe = int(cfg["n_probe"])
    eos = int(cfg["eos_token_id"])

    ex.patch_attention_mask_for_export()
    patch_s_masks(kv=True)
    patch_ignore_cross_cache()

    orig = ex.deep_convert_to_float32(model.head)
    nokv_head = ParallelStaticHead(orig, parallel)
    kv = ex.deep_convert_to_float32(KvParallelStaticHead(orig, parallel))
    kv.eval()
    print(
        "kv layers", kv.n_layers, "heads", kv.n_heads, "head_dim", kv.head_dim, flush=True
    )

    enc = paddle.randn([1, enc_seq, kv.encoder_hidden_size], dtype="float32")
    with paddle.no_grad():
        t_nokv = decode_nokv_parallel(nokv_head, enc, n_probe, parallel=parallel, eos=eos)
        t_kv = decode_kv_parallel(kv, enc, n_probe, parallel=parallel, eos=eos)
    print("dygraph nokv", t_nokv, flush=True)
    print("dygraph kv  ", t_kv, flush=True)
    if t_nokv != t_kv:
        print("FAIL dygraph KV != no-KV", flush=True)
        return 2
    print("dygraph match", len(t_kv), flush=True)

    dummy_past = empty_past(kv, past_len=parallel)
    dummy_enc = paddle.randn([1, enc_seq, kv.encoder_hidden_size], dtype="float32")
    dummy_ids = paddle.zeros([1, parallel], dtype="int64")
    with paddle.no_grad():
        lg, pr = kv(dummy_ids, dummy_enc, dummy_past)
    print("dummy logits", tuple(lg.shape), "present", tuple(pr.shape), flush=True)

    specs = [
        paddle.static.InputSpec(shape=[None, None], dtype="int64", name="decoder_input_ids"),
        paddle.static.InputSpec(
            shape=[None, None, kv.encoder_hidden_size], dtype="float32", name="encoder_outputs"
        ),
        paddle.static.InputSpec(
            shape=[None, kv.n_layers, 2, kv.n_heads, None, kv.head_dim],
            dtype="float32",
            name="past_kv",
        ),
    ]
    hd_static = sdir / "head_kv_static"
    paddle.jit.save(paddle.jit.to_static(kv, input_spec=specs, full_graph=True), str(hd_static))
    raw = out_dir / "head_kv.onnx"
    if not paddle2onnx_convert(hd_static, raw, PADDLE2ONNX_BIN):
        return 3
    fixed = out_dir / "head_kv_fixed.onnx"
    if not fix_onnx_model_recursively(str(raw), str(fixed)):
        return 4

    ort_toks = ort_decode_kv_parallel(fixed, kv, enc, n_probe, parallel=parallel, eos=eos)
    print("ort kv", ort_toks, flush=True)
    if ort_toks != t_kv:
        print("FAIL ORT != dygraph", flush=True)
        return 5
    print("ORT match; backbone", out_dir / "backbone.onnx", flush=True)
    return 0


def _export_crosskv(
    paddle, ex, fix_onnx_model_recursively, model, sdir: Path, out_dir: Path, cfg: dict
) -> int:
    import numpy as np
    from .kv_cross_head import CrossKvNet, StepNet
    from .kv_head import KvStaticHead, paddle2onnx_convert, patch_ignore_cross_cache
    from .checks import single_graph_decode, step_decode_rows

    enc_seq = int(cfg["enc_seq"])
    n_steps = int(cfg.get("n_probe_crosskv", cfg.get("n_probe", 40)))
    eos = int(cfg["eos_token_id"])

    single = ex.deep_convert_to_float32(ex.convert_head_to_single_step(model.head))
    ex.patch_attention_mask_for_export()
    import ppocr.modeling.heads.rec_unimernet_head as _u

    _u.AttentionMaskConverter._make_causal_mask = staticmethod(ex.make_causal_mask_safe_for_export)
    patch_ignore_cross_cache()
    whole = ex.deep_convert_to_float32(KvStaticHead(single))
    whole.eval()
    cross = ex.deep_convert_to_float32(CrossKvNet(single))
    step = ex.deep_convert_to_float32(StepNet(single))
    cross.eval()
    step.eval()
    E = single.encoder_hidden_size

    rng = np.random.default_rng(0)
    encs = [rng.standard_normal((1, enc_seq, E)).astype(np.float32) for _ in range(3)]

    def run_cross_pd(e):
        with paddle.no_grad():
            return cross(paddle.to_tensor(e)).numpy()

    def run_step_pd(ids, pos, ck, past, mask):
        with paddle.no_grad():
            lg, nk = step(*(paddle.to_tensor(a) for a in (ids, pos, ck, past, mask)))
        return lg.numpy(), nk.numpy()

    with paddle.no_grad():
        ref = [single_graph_decode(whole, paddle.to_tensor(e), n_steps, eos=eos) for e in encs]
    starts = [0, 3, 7]
    toks, logs = step_decode_rows(
        cross, step, encs, starts, n_steps, rng, run_cross_pd, run_step_pd, eos=eos
    )
    worst = 0.0
    for i in range(3):
        n = min(len(logs[i]), len(ref[i][1]))
        d = max(float(np.abs(logs[i][k] - ref[i][1][k]).max()) for k in range(n))
        worst = max(worst, d)
        same = toks[i][: n + 1] == ref[i][0][: n + 1]
        print(f"row {i} start {starts[i]}: {n} steps, tokens equal={same}, max |dlogit|={d:.2e}", flush=True)
        if not same:
            print("FAIL dygraph tokens differ", flush=True)
            return 2
    print(f"dygraph split matches single-graph head (max |dlogit| {worst:.2e})", flush=True)

    L, H, D = step.n_layers, step.n_heads, step.head_dim
    spec = paddle.static.InputSpec
    jobs = {
        "cross_kv": (cross, [spec([None, None, E], "float32", "encoder_outputs")]),
        "head_step": (
            step,
            [
                spec([None, 1], "int64", "decoder_input_ids"),
                spec([None, 1], "int64", "position_ids"),
                spec([None, L, 2, H, None, D], "float32", "cross_kv"),
                spec([None, L, 2, H, None, D], "float32", "past_kv"),
                spec([None, None], "float32", "self_mask"),
            ],
        ),
    }
    fixed = {}
    for name, (net, specs) in jobs.items():
        net_sdir = sdir / f"{name}_static"
        paddle.jit.save(paddle.jit.to_static(net, input_spec=specs, full_graph=True), str(net_sdir))
        raw = out_dir / f"{name}_raw.onnx"
        if not paddle2onnx_convert(net_sdir, raw, PADDLE2ONNX_BIN):
            return 3
        fixed[name] = out_dir / f"{name}.onnx"
        if not fix_onnx_model_recursively(str(raw), str(fixed[name])):
            return 4
        print("onnx", fixed[name], flush=True)

    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    s_cross = ort.InferenceSession(str(fixed["cross_kv"]), providers=["CPUExecutionProvider"])
    s_step = ort.InferenceSession(str(fixed["head_step"]), providers=["CPUExecutionProvider"])
    for s in (s_cross, s_step):
        print("ort inputs", [(i.name, i.shape) for i in s.get_inputs()], flush=True)
        print("ort outputs", [(o.name, o.shape) for o in s.get_outputs()], flush=True)

    def run_cross_ort(e):
        return s_cross.run(None, {"encoder_outputs": e})[0]

    def run_step_ort(ids, pos, ck, past, mask):
        o = s_step.run(
            None,
            {
                "decoder_input_ids": ids,
                "position_ids": pos,
                "cross_kv": ck,
                "past_kv": past,
                "self_mask": mask,
            },
        )
        return o[0], o[1]

    toks2, logs2 = step_decode_rows(
        cross,
        step,
        encs,
        starts,
        n_steps,
        np.random.default_rng(0),
        run_cross_ort,
        run_step_ort,
        eos=eos,
    )
    for i in range(3):
        n = min(len(logs2[i]), len(ref[i][1]))
        d = max(float(np.abs(logs2[i][k] - ref[i][1][k]).max()) for k in range(n))
        same = toks2[i][: n + 1] == ref[i][0][: n + 1]
        print(f"ort row {i}: {n} steps, tokens equal={same}, max |dlogit|={d:.2e}", flush=True)
        if not same:
            print("FAIL ORT tokens differ from single-graph dygraph", flush=True)
            return 5
    print("ORT split matches single-graph head", flush=True)
    return 0


def export_part(cfg: dict, part: str, weights: Path | None = None, out: Path | None = None) -> int:
    """Export one part (`backbone`, `kv`, `crosskv`) of the model spec `cfg` (common.config.load_model_config).

    weights: override of the pretrained.pdparams path; out: override of the ONNX output directory.
    """
    weights_path = weights.resolve() if weights else cfg["_weights_path"]
    out_dir = out.resolve() if out else onnx_dir(cfg["name"])
    sdir = static_dir(cfg["name"])
    overlay_path = cfg["_overlay_path"]

    if not weights_path.is_file():
        raise FileNotFoundError(
            f"missing {weights_path}; put the dygraph weights under weights/ (or set PPF_WEIGHTS_DIR, or pass --weights)"
        )

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["FLAGS_use_gpu"] = "0"
    os.environ["FLAGS_allocator_strategy"] = "auto_growth"
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

    check_paddleocr_dir()
    sys.path.insert(0, str(PADDLEOCR_DIR))
    os.chdir(PADDLEOCR_DIR)

    import paddle
    from ppocr.modeling.architectures import build_model
    from ppocr.utils.save_load import load_model
    import tools.program as program
    from export.fahnos import export_tools as ex  # vendored FahNos export code; installs the mask patch
    from export.fahnos.fix_head_onnx import fix_onnx_model_recursively

    print("paddle", paddle.__version__, "cuda", paddle.is_compiled_with_cuda(), flush=True)
    print("pretrained", weights_path, flush=True)
    sdir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.argv = [sys.argv[0], "-c", str(overlay_path)]
    config, device, logger, _ = program.preprocess()
    config["Global"]["pretrained_model"] = str(weights_path)
    ex.logger = logger
    model = build_model(config["Architecture"])
    load_model(config, model)
    model.eval()

    parallel = int(cfg["parallel"])
    if part == "backbone":
        if parallel > 1:
            return _export_backbone_parallel(
                paddle, ex, fix_onnx_model_recursively, logger, model, sdir, out_dir, cfg
            )
        return _export_backbone_single(ex, fix_onnx_model_recursively, model, sdir, out_dir, cfg)
    if part == "kv":
        if parallel > 1:
            return _export_kv_parallel(
                paddle, ex, fix_onnx_model_recursively, model, sdir, out_dir, cfg
            )
        return _export_kv_single(
            paddle, ex, fix_onnx_model_recursively, model, sdir, out_dir, cfg
        )
    return _export_crosskv(
        paddle, ex, fix_onnx_model_recursively, model, sdir, out_dir, cfg
    )

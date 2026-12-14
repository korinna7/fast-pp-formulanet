"""INT8 weight-only compression of the plus-M FP16 IR (NNCF, no calibration data).

Reads backbone.xml/.bin and the head IRs (head_kv, and the cross-KV pair cross_kv + head_step
when present) from --ir-dir (default: work/plus-M/ir_fp16, the FP16 IR) and writes
variants under --out-dir (default: work/plus-M/ir_int8w, git-ignored):

  head_asym/     head INT8_ASYM, backbone copied unchanged (FP16)
  head_sym/      head INT8_SYM,  backbone copied unchanged
  both_asym/     backbone + head INT8_ASYM
  both_sym/      backbone + head INT8_SYM

Activations stay floating point; only the weight constants are stored as INT8 with a
scale (and zero point for ASYM) and decompressed on the fly by the CPU plugin.
Run in the conversion venv (DEVELOPMENT.md, Setup; requirements-dev.txt):

  python quantize_int8.py head --modes asym --variants head
  # the shipped INT8 heads are the head_asym variant (convert.py then runs the head passes on it):
  work/plus-M/ir_int8w/head_asym/head_{step,kv}.{xml,bin}

Do not use the both_* variants (INT8 weight-only backbone): the decoder never reaches EOS.
"""
import shutil
from pathlib import Path

import nncf
import openvino as ov

HEADS = ("head_kv", "head_step", "cross_kv")
MODES = {"asym": nncf.CompressWeightsMode.INT8_ASYM, "sym": nncf.CompressWeightsMode.INT8_SYM}


def compress(core, src_xml, dst_xml, mode):
    model = core.read_model(str(src_xml))
    comp = nncf.compress_weights(model, mode=MODES[mode])
    ov.save_model(comp, str(dst_xml))  # default compress_to_fp16 keeps non-INT8 constants FP16


def copy_ir(src_dir, dst_dir, name):
    for ext in (".xml", ".bin"):
        shutil.copyfile(src_dir / (name + ext), dst_dir / (name + ext))


def compress_variants(ir_dir: Path, out_dir: Path, modes: str, variants: str) -> None:
    """Write <variant>_<mode>/ under out_dir for every mode (asym,sym) and variant (head,both)."""
    core = ov.Core()
    for mode in modes.split(","):
        for variant in variants.split(","):
            out = out_dir / f"{variant}_{mode}"
            out.mkdir(parents=True, exist_ok=True)
            for head in HEADS:
                if (ir_dir / (head + ".xml")).is_file():
                    compress(core, ir_dir / (head + ".xml"), out / (head + ".xml"), mode)
            if variant == "both":
                compress(core, ir_dir / "backbone.xml", out / "backbone.xml", mode)
            else:
                copy_ir(ir_dir, out, "backbone")
            sizes = {p.name: p.stat().st_size / 2**20 for p in sorted(out.glob("*.bin"))}
            print(variant, mode, {k: round(v, 1) for k, v in sizes.items()}, flush=True)

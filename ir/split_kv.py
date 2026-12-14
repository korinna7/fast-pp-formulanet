"""Replace stacked KV inputs in plus-M head_step IR with per-layer K/V inputs.

Transforms:
  cross_kv [?, L, 2, H, N, D] -> cross_k_{0..L-1}, cross_v_{0..L-1} [?, H, N, D]
  past_kv  [?, L, 2, H, S, D] -> past_k_{0..L-1},  past_v_{0..L-1}  [?, H, S, D]

by wiring each per-layer Parameter directly where the 24 Slice -> Squeeze nodes
used to feed the attention MatMuls. Preserves existing constant dtypes (FP16,
INT8, FP32) via compress_to_fp16=False. head_passes.py (--split-kv) is the CLI.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
from typing import Any

import openvino as ov
from openvino import opset11 as opset


def _const_ints(node: ov.Node) -> list[int]:
    if node.get_type_name() != "Constant":
        raise ValueError(f"Expected Constant node, got {node.get_type_name()} ({node.get_friendly_name()})")
    return [int(x) for x in node.get_data().tolist()]


def _extract_kv_dims(param: ov.Node, pname: str) -> tuple[int, int, int]:
    ps = param.get_partial_shape()
    if not ps.rank.is_static or ps.rank.get_length() != 6:
        raise ValueError(f"Expected rank-6 PartialShape for {pname}, got {ps}")
    for idx, label in ((1, "n_layers"), (2, "kv_pair"), (3, "n_heads"), (5, "head_dim")):
        if not ps[idx].is_static:
            raise ValueError(f"Expected static {label} at dim {idx} of {pname}, got {ps}")
    if ps[2].get_length() != 2:
        raise ValueError(f"Expected dim 2 == 2 (K/V) for {pname}, got {ps}")
    return ps[1].get_length(), ps[3].get_length(), ps[5].get_length()


def split_kv_inputs(model: ov.Model, split_new_kv: bool = False) -> tuple[ov.Model, dict[str, Any]]:
    """Replace stacked cross_kv/past_kv inputs with per-layer K/V inputs."""
    cross_param = model.input("cross_kv").get_node()
    past_param = model.input("past_kv").get_node()

    l_c, h_c, d_c = _extract_kv_dims(cross_param, "cross_kv")
    l_p, h_p, d_p = _extract_kv_dims(past_param, "past_kv")
    if (l_c, h_c, d_c) != (l_p, h_p, d_p):
        raise ValueError(f"Mismatched cross_kv {(l_c, h_c, d_c)} vs past_kv {(l_p, h_p, d_p)}")
    L, H, D = l_c, h_c, d_c

    # The stacked inputs are found by tensor name; drop them by their own friendly names, which
    # need not equal the tensor names (e.g. "Parameter_3").
    stacked = {cross_param.get_friendly_name(), past_param.get_friendly_name()}
    new_params: list[ov.op.Parameter] = [p for p in model.get_parameters() if p.get_friendly_name() not in stacked]

    removed_slices = 0
    for param, pname, prefix in ((cross_param, "cross_kv", "cross"), (past_param, "past_kv", "past")):
        targets = list(param.output(0).get_target_inputs())
        if len(targets) != 2 * L:
            raise ValueError(f"Expected {2 * L} Slice consumers on {pname}, found {len(targets)}")

        entries: list[tuple[int, int, ov.Node]] = []
        for ti in targets:
            sl = ti.get_node()
            if sl.get_type_name() != "Slice":
                raise ValueError(f"Expected Slice consumer on {pname}, got {sl.get_type_name()} ({sl.get_friendly_name()})")
            if len(sl.inputs()) < 5:
                raise ValueError(f"Expected 5-input Slice on {pname}, got {len(sl.inputs())} ({sl.get_friendly_name()})")
            start = _const_ints(sl.input(1).get_source_output().get_node())
            stop = _const_ints(sl.input(2).get_source_output().get_node())
            step = _const_ints(sl.input(3).get_source_output().get_node())
            axes = _const_ints(sl.input(4).get_source_output().get_node())
            if axes != [1, 2] or step != [1, 1] or stop != [start[0] + 1, start[1] + 1]:
                raise ValueError(
                    f"Unexpected Slice args on {sl.get_friendly_name()}: "
                    f"start={start}, stop={stop}, step={step}, axes={axes}"
                )
            layer, kv = start[0], start[1]
            if not (0 <= layer < L and kv in (0, 1)):
                raise ValueError(f"Out-of-range Slice indices {(layer, kv)} on {sl.get_friendly_name()}")

            sl_outs = list(sl.output(0).get_target_inputs())
            if len(sl_outs) != 1 or sl_outs[0].get_node().get_type_name() != "Squeeze":
                raise ValueError(
                    f"Expected single Squeeze consumer after {sl.get_friendly_name()}, "
                    f"got {[o.get_node().get_type_name() for o in sl_outs]}"
                )
            sq = sl_outs[0].get_node()
            sq_ps = sq.output(0).get_partial_shape()
            if (
                not sq_ps.rank.is_static
                or sq_ps.rank.get_length() != 4
                or not sq_ps[1].is_static
                or sq_ps[1].get_length() != H
                or not sq_ps[3].is_static
                or sq_ps[3].get_length() != D
            ):
                raise ValueError(f"Unexpected Squeeze output shape {sq_ps} on {sq.get_friendly_name()}")
            entries.append((layer, kv, sq))
            removed_slices += 1

        entries.sort(key=lambda x: (x[0], x[1]))
        expected_keys = [(l, k) for l in range(L) for k in (0, 1)]
        actual_keys = [(l, k) for l, k, _ in entries]
        if actual_keys != expected_keys:
            raise ValueError(f"Missing or duplicate (layer, kv) pairs on {pname}: {actual_keys}")

        et = param.get_element_type()
        for layer, kv, sq in entries:
            kv_tag = "k" if kv == 0 else "v"
            name = f"{prefix}_{kv_tag}_{layer}"
            p_node = opset.parameter(ov.PartialShape([-1, H, -1, D]), et, name=name)
            p_node.output(0).set_names({name})
            for consumer in list(sq.output(0).get_target_inputs()):
                consumer.replace_source_output(p_node.output(0))
            new_params.append(p_node)

    out0 = model.outputs[0].get_node().input_value(0)
    if not split_new_kv:
        out1 = model.outputs[1].get_node().input_value(0)
        outputs = [out0, out1]
    else:
        nk_concat = model.outputs[1].get_node().input(0).get_source_output().get_node()
        if nk_concat.get_type_name() != "Concat" or len(nk_concat.inputs()) != L:
            raise ValueError(
                f"Expected {L}-input Concat feeding new_kv, got {nk_concat.get_type_name()} ({len(nk_concat.inputs())})"
            )
        outputs = [out0]
        for li, u_layer in enumerate(nk_concat.inputs()):
            unsq_layer = u_layer.get_source_output().get_node()
            if unsq_layer.get_type_name() != "Unsqueeze":
                raise ValueError(f"Expected Unsqueeze for new_kv layer {li}, got {unsq_layer.get_type_name()}")
            c_kv = unsq_layer.input(0).get_source_output().get_node()
            if c_kv.get_type_name() != "Concat" or len(c_kv.inputs()) != 2:
                raise ValueError(f"Expected 2-input Concat for new_kv layer {li}, got {c_kv.get_type_name()}")
            for kvi, tag in enumerate(("k", "v")):
                u_kv = c_kv.input(kvi).get_source_output().get_node()
                if u_kv.get_type_name() != "Unsqueeze":
                    raise ValueError(f"Expected Unsqueeze for new_kv[{li}][{kvi}], got {u_kv.get_type_name()}")
                src = u_kv.input(0).get_source_output()
                src_ps = src.get_partial_shape()
                if (
                    not src_ps.rank.is_static
                    or src_ps.rank.get_length() != 4
                    or not src_ps[1].is_static
                    or src_ps[1].get_length() != H
                    or not src_ps[2].is_static
                    or src_ps[2].get_length() != 1
                    or not src_ps[3].is_static
                    or src_ps[3].get_length() != D
                ):
                    raise ValueError(f"Unexpected new_kv source shape {src_ps} at layer {li} {tag}")
                src.set_names({f"new_{tag}_{li}"})
                outputs.append(src)

    new_model = ov.Model(outputs, new_params, model.get_friendly_name())
    new_model.outputs[0].get_tensor().set_names({"logits"})
    if not split_new_kv:
        new_model.outputs[1].get_tensor().set_names({"new_kv"})
    new_model.validate_nodes_and_infer_types()

    info = {
        "n_layers": L,
        "n_heads": H,
        "head_dim": D,
        "removed_slices": removed_slices,
        "n_inputs": len(new_model.inputs),
        "n_outputs": len(new_model.outputs),
    }
    return new_model, info


def _link_or_copy_others(in_dir: Path, out_dir: Path, copy_others: bool) -> list[str]:
    transferred: list[str] = []
    for p in sorted(in_dir.iterdir()):
        name = p.name
        if name in ("head_step.xml", "head_step.bin"):
            continue
        if not (name.endswith(".xml") or name.endswith(".bin") or name in ("vocab.tsv", "model.json")):
            continue
        src_real = p.resolve()
        if not src_real.is_file():
            continue
        dst = out_dir / name
        if copy_others:
            shutil.copyfile(src_real, dst)
            transferred.append(f"copied {name}")
        else:
            if not os.path.lexists(dst):
                os.symlink(src_real, dst)
                transferred.append(f"symlinked {name}")
            elif dst.is_symlink() and dst.resolve() == src_real:
                transferred.append(f"kept symlink {name}")
            else:
                raise FileExistsError(
                    f"Destination {dst} already exists and is not a symlink to {src_real}"
                )
    return transferred


def split_kv_dir(in_dir: Path, out_dir: Path, *, copy_others: bool = False, split_new_kv: bool = False) -> None:
    """Read in_dir/head_step.xml, split its KV inputs, write out_dir/head_step.xml/.bin and print a report."""
    src_xml = in_dir / "head_step.xml"
    src_bin = in_dir / "head_step.bin"
    core = ov.Core()
    model = core.read_model(str(src_xml))
    new_model, info = split_kv_inputs(model, split_new_kv=split_new_kv)

    out_dir.mkdir(parents=True, exist_ok=True)
    dst_xml = out_dir / "head_step.xml"
    dst_bin = out_dir / "head_step.bin"
    ov.save_model(new_model, str(dst_xml), compress_to_fp16=False)
    transferred = _link_or_copy_others(in_dir, out_dir, copy_others=copy_others)

    src_mb = src_bin.resolve().stat().st_size / (1024 * 1024) if src_bin.exists() else 0.0
    dst_mb = dst_bin.stat().st_size / (1024 * 1024) if dst_bin.exists() else 0.0
    print(f"Input IR:  {in_dir} (head_step.bin={src_mb:.2f} MiB)")
    print(f"Output IR: {out_dir} (head_step.bin={dst_mb:.2f} MiB)")
    print(
        f"Structure: L={info['n_layers']}, H={info['n_heads']}, D={info['head_dim']}, "
        f"removed_slices={info['removed_slices']}, inputs={info['n_inputs']}, outputs={info['n_outputs']}"
    )
    print("Inputs:", [i.get_any_name() for i in new_model.inputs])
    print("Outputs:", [o.get_any_name() for o in new_model.outputs])
    print("Other files:", transferred)

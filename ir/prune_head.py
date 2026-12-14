"""OpenVINO IR pass for plus-M head_step: logit masking, in-graph argmax, and LM-head pruning.

Modes (mutually exclusive):
  --mask KEEP.json    Add 0 / -1e9 constant mask to logits (output shape unchanged; accuracy eval).
  --argmax            Append TopK(k=1, max, sort='index', i64) -> output 0 token ids [B].
  --prune KEEP.json   Slice LM-head weights (and bias, if any) to KEEP, take TopK(k=1),
                      and Gather back to original token ids -> output 0 token ids [B].

Preserves existing constant dtypes (FP16, INT8 u8/f16, FP32) via compress_to_fp16=False.
head_passes.py (--mask, --argmax, --prune) is the CLI.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import openvino as ov
from openvino import opset11 as opset

from common.paths import FORMULA_ROOT

DEFAULT_KEEP_JSON = FORMULA_ROOT / "configs" / "plus-m-vocab-keep.json"


def load_keep_ids(path: Path, vocab_size: int, require: tuple[int, ...] = ()) -> list[int]:
    """Load, validate, deduplicate, and sort kept token ids from JSON.

    Fails when the file records a different vocab_size than the model, or when an id in
    `require` (e.g. the EOS id: without it the pruned head can never stop) is not kept.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and data.get("vocab_size") is not None and data["vocab_size"] != vocab_size:
        raise ValueError(f"{path}: made for vocab_size {data['vocab_size']}, but the model has {vocab_size} logits")
    raw = data["ids"] if isinstance(data, dict) else data
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: expected non-empty list or dict with 'ids'")
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, int) or isinstance(item, bool):
            raise ValueError(f"{path}: non-integer token id {item!r}")
        if not (0 <= item < vocab_size):
            raise ValueError(f"{path}: token id {item} out of range [0, {vocab_size})")
        seen.add(item)
    missing = sorted(set(require) - seen)
    if missing:
        raise ValueError(f"{path}: required token id(s) {missing} are not in the kept set")
    return sorted(seen)


def _logits_vocab_size(model: ov.Model) -> int:
    ps = model.outputs[0].get_partial_shape()
    if not ps.rank.is_static or ps.rank.get_length() != 2 or not ps[1].is_static:
        raise ValueError(f"Expected output 0 shape [?, V], got {ps}")
    return int(ps[1].get_length())


def find_lm_head_matmul(model: ov.Model) -> tuple[ov.Node, ov.Node | None, int]:
    """Walk backward from logits output to locate the LM-head MatMul and optional bias Add."""
    vocab_size = _logits_vocab_size(model)
    cur = model.outputs[0].get_node().input_value(0).get_node()
    bias_add: ov.Node | None = None
    for _ in range(8):
        tname = cur.get_type_name()
        if tname == "MatMul":
            if not cur.get_transpose_b():
                raise ValueError(f"Expected transpose_b=True on LM-head {cur.get_friendly_name()}")
            ps = cur.output(0).get_partial_shape()
            if not ps[-1].is_static or int(ps[-1].get_length()) != vocab_size:
                raise ValueError(
                    f"LM-head {cur.get_friendly_name()} last dim {ps} != vocab_size {vocab_size}"
                )
            return cur, bias_add, vocab_size
        if tname in ("Squeeze", "Slice", "Reshape"):
            cur = cur.input(0).get_source_output().get_node()
            continue
        if tname == "Add" and bias_add is None:
            bias_add = cur
            in0 = cur.input(0).get_source_output().get_node()
            in1 = cur.input(1).get_source_output().get_node()
            if in1.get_type_name() == "Constant":
                cur = in0
            elif in0.get_type_name() == "Constant":
                cur = in1
            else:
                raise ValueError(f"Unexpected non-constant Add inputs on {cur.get_friendly_name()}")
            continue
        raise ValueError(
            f"Unexpected op {tname} ({cur.get_friendly_name()}) while walking to LM-head MatMul"
        )
    raise ValueError("Exceeded hop limit walking backward to LM-head MatMul")


def _collect_subtree(root: ov.Node) -> list[ov.Node]:
    """Collect all upstream nodes in a DAG subtree rooted at `root`."""
    visited: dict[int, ov.Node] = {}

    def dfs(node: ov.Node) -> None:
        nid = id(node)
        # OpenVINO Python wrappers can create distinct proxy objects for the same C++ node;
        # deduplicate by friendly name + type when walking small weight subtrees.
        key = (node.get_friendly_name(), node.get_type_name())
        if key in seen_keys:
            return
        seen_keys.add(key)
        visited[nid] = node
        for inp in node.inputs():
            dfs(inp.get_source_output().get_node())

    seen_keys: set[tuple[str, str]] = set()
    dfs(root)
    return list(visited.values())


def apply_mask(model: ov.Model, keep_ids: list[int]) -> tuple[ov.Model, dict[str, Any]]:
    """Add 0 for kept ids and -1e9 for the rest to output 0 logits."""
    vocab_size = _logits_vocab_size(model)
    logits_src = model.outputs[0].get_node().input_value(0)
    new_kv_src = model.outputs[1].get_node().input_value(0)

    mask = np.full((1, vocab_size), -1e9, dtype=np.float32)
    mask[0, np.array(keep_ids, dtype=np.int64)] = 0.0
    mask_const = opset.constant(mask, name="lm_head_vocab_mask")
    masked = opset.add(logits_src, mask_const, name="masked_logits")
    masked.output(0).set_names({"logits"})

    new_model = ov.Model(
        [masked.output(0), new_kv_src],
        model.get_parameters(),
        model.get_friendly_name() + f"_mask{len(keep_ids)}",
    )
    new_model.outputs[0].get_tensor().set_names({"logits"})
    new_model.outputs[1].get_tensor().set_names({"new_kv"})
    new_model.validate_nodes_and_infer_types()
    return new_model, {
        "mode": "mask",
        "vocab_size": vocab_size,
        "kept_count": len(keep_ids),
        "outputs": [str(o.get_partial_shape()) for o in new_model.outputs],
    }


def apply_argmax(model: ov.Model) -> tuple[ov.Model, dict[str, Any]]:
    """Append TopK(k=1, max, sort='index', i64) to logits -> output 0 token ids [B]."""
    vocab_size = _logits_vocab_size(model)
    logits_src = model.outputs[0].get_node().input_value(0)
    new_kv_src = model.outputs[1].get_node().input_value(0)

    k_const = opset.constant(1, ov.Type.i64, name="argmax_k")
    topk = opset.topk(
        logits_src,
        k_const,
        axis=-1,
        mode="max",
        sort="index",
        index_element_type=ov.Type.i64,
        stable=True,
        name="lm_head_topk",
    )
    axis_const = opset.constant([1], ov.Type.i64, name="argmax_squeeze_axis")
    tok_ids = opset.squeeze(topk.output(1), axis_const, name="next_token_ids")
    tok_ids.output(0).set_names({"next_token_ids"})

    new_model = ov.Model(
        [tok_ids.output(0), new_kv_src],
        model.get_parameters(),
        model.get_friendly_name() + "_argmax",
    )
    new_model.outputs[0].get_tensor().set_names({"next_token_ids"})
    new_model.outputs[1].get_tensor().set_names({"new_kv"})
    new_model.validate_nodes_and_infer_types()
    out0_ps = new_model.outputs[0].get_partial_shape()
    if not out0_ps.rank.is_static or out0_ps.rank.get_length() != 1:
        raise ValueError(f"Expected rank-1 output 0 after argmax, got {out0_ps}")
    if new_model.outputs[0].get_element_type() != ov.Type.i64:
        raise ValueError(f"Expected i64 output 0, got {new_model.outputs[0].get_element_type()}")
    return new_model, {
        "mode": "argmax",
        "vocab_size": vocab_size,
        "outputs": [str(o.get_partial_shape()) for o in new_model.outputs],
    }


def apply_prune(
    model: ov.Model, keep_ids: list[int], logits_only: bool = False
) -> tuple[ov.Model, dict[str, Any]]:
    """Slice LM-head weights (and bias, if any) to keep_ids, argmax, and Gather back."""
    mm, bias_add, vocab_size = find_lm_head_matmul(model)
    weight_root = mm.input(1).get_source_output().get_node()
    subtree = _collect_subtree(weight_root)
    subtree_keys = {(n.get_friendly_name(), n.get_type_name()) for n in subtree}
    mm_key = (mm.get_friendly_name(), mm.get_type_name())

    # Safety check: ensure no node in the LM-head weight subtree is shared elsewhere (e.g. tied embeddings).
    for node in subtree:
        for out in node.outputs():
            for ti in out.get_target_inputs():
                consumer = ti.get_node()
                ckey = (consumer.get_friendly_name(), consumer.get_type_name())
                if node.get_friendly_name() == weight_root.get_friendly_name():
                    if ckey != mm_key or ti.get_index() != 1:
                        raise ValueError(
                            f"LM-head weight root {node.get_friendly_name()} has unexpected consumer "
                            f"{consumer.get_friendly_name()} input {ti.get_index()}"
                        )
                elif ckey not in subtree_keys:
                    raise ValueError(
                        f"LM-head weight subtree node {node.get_friendly_name()} is shared with "
                        f"outside consumer {consumer.get_friendly_name()}"
                    )

    keep_arr = np.array(keep_ids, dtype=np.int64)
    k_len = len(keep_ids)
    sliced_constants: list[dict[str, Any]] = []

    for node in subtree:
        if node.get_type_name() != "Constant":
            continue
        arr = node.get_data()
        if arr.ndim >= 1 and arr.shape[0] == vocab_size:
            sliced = np.ascontiguousarray(arr[keep_arr])
            new_c = opset.constant(sliced, name=node.get_friendly_name() + f"_keep{k_len}")
            if new_c.get_element_type() != node.get_element_type():
                raise ValueError(
                    f"Dtype changed on {node.get_friendly_name()}: "
                    f"{node.get_element_type()} -> {new_c.get_element_type()}"
                )
            for out in node.outputs():
                for ti in list(out.get_target_inputs()):
                    ti.replace_source_output(new_c.output(0))
            sliced_constants.append(
                {
                    "name": node.get_friendly_name(),
                    "dtype": str(node.get_element_type()),
                    "old_shape": list(arr.shape),
                    "new_shape": list(sliced.shape),
                }
            )

    if not sliced_constants:
        raise ValueError(f"Found no vocab-sized ({vocab_size}) constants in LM-head weight subtree")

    if bias_add is not None:
        for inp in bias_add.inputs():
            src = inp.get_source_output().get_node()
            if src.get_type_name() == "Constant":
                barr = src.get_data()
                if barr.ndim >= 1 and barr.shape[-1] == vocab_size:
                    bsliced = np.ascontiguousarray(np.take(barr, keep_arr, axis=-1))
                    new_bc = opset.constant(bsliced, name=src.get_friendly_name() + f"_keep{k_len}")
                    if new_bc.get_element_type() != src.get_element_type():
                        raise ValueError(f"Bias dtype changed on {src.get_friendly_name()}")
                    for ti in list(src.output(0).get_target_inputs()):
                        ti.replace_source_output(new_bc.output(0))
                    sliced_constants.append(
                        {
                            "name": src.get_friendly_name(),
                            "dtype": str(src.get_element_type()),
                            "old_shape": list(barr.shape),
                            "new_shape": list(bsliced.shape),
                        }
                    )

    model.validate_nodes_and_infer_types()
    logits_src = model.outputs[0].get_node().input_value(0)
    new_kv_src = model.outputs[1].get_node().input_value(0)
    l_ps = logits_src.get_partial_shape()
    if not l_ps[-1].is_static or int(l_ps[-1].get_length()) != k_len:
        raise ValueError(f"Expected pruned logits last dim {k_len}, got {l_ps}")

    if logits_only:
        out_model = ov.Model(
            [logits_src, new_kv_src],
            model.get_parameters(),
            model.get_friendly_name() + f"_prune{k_len}_logits",
        )
        out_model.outputs[0].get_tensor().set_names({"logits"})
        out_model.outputs[1].get_tensor().set_names({"new_kv"})
        out_model.validate_nodes_and_infer_types()
        return out_model, {
            "mode": "prune_logits",
            "vocab_size": vocab_size,
            "kept_count": k_len,
            "sliced_constants": sliced_constants,
            "outputs": [str(o.get_partial_shape()) for o in out_model.outputs],
        }

    k_const = opset.constant(1, ov.Type.i64, name="argmax_k")
    topk = opset.topk(
        logits_src,
        k_const,
        axis=-1,
        mode="max",
        sort="index",
        index_element_type=ov.Type.i64,
        stable=True,
        name="lm_head_topk",
    )
    pruned_idx = opset.squeeze(
        topk.output(1),
        opset.constant([1], ov.Type.i64, name="argmax_squeeze_axis"),
        name="pruned_token_ids",
    )
    keep_table = opset.constant(keep_arr, ov.Type.i64, name="lm_head_keep_ids")
    gather_axis = opset.constant(0, ov.Type.i64, name="lm_head_gather_axis")
    tok_ids = opset.gather(keep_table, pruned_idx.output(0), gather_axis, name="next_token_ids")
    tok_ids.output(0).set_names({"next_token_ids"})

    out_model = ov.Model(
        [tok_ids.output(0), new_kv_src],
        model.get_parameters(),
        model.get_friendly_name() + f"_prune{k_len}",
    )
    out_model.outputs[0].get_tensor().set_names({"next_token_ids"})
    out_model.outputs[1].get_tensor().set_names({"new_kv"})
    out_model.validate_nodes_and_infer_types()
    return out_model, {
        "mode": "prune",
        "vocab_size": vocab_size,
        "kept_count": k_len,
        "sliced_constants": sliced_constants,
        "outputs": [str(o.get_partial_shape()) for o in out_model.outputs],
    }


def _link_or_copy_others(in_dir: Path, out_dir: Path, copy_others: bool) -> list[str]:
    transferred: list[str] = []
    for p in sorted(in_dir.iterdir()):
        name = p.name
        if name in ("head_step.xml", "head_step.bin"):
            continue
        if not (
            name.endswith(".xml")
            or name.endswith(".bin")
            or name in ("vocab.tsv", "model.json", "tuning.json")
        ):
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


def prune_head_dir(
    in_dir: Path,
    out_dir: Path,
    *,
    mode: str,
    keep_path: Path | None = None,
    require: tuple[int, ...] = (),
    copy_others: bool = False,
) -> None:
    """Read in_dir/head_step.xml, apply `mode` ("mask", "argmax" or "prune"), write out_dir/head_step.xml/.bin
    and print a report. mask / prune read the kept ids from keep_path (default DEFAULT_KEEP_JSON) and fail
    when an id in `require` is not kept."""
    src_xml = in_dir / "head_step.xml"
    src_bin = in_dir / "head_step.bin"
    core = ov.Core()
    model = core.read_model(str(src_xml))
    vocab_size = _logits_vocab_size(model)

    if mode == "mask":
        keep_ids = load_keep_ids(keep_path or DEFAULT_KEEP_JSON, vocab_size, require)
        new_model, info = apply_mask(model, keep_ids)
    elif mode == "argmax":
        new_model, info = apply_argmax(model)
    elif mode == "prune":
        keep_ids = load_keep_ids(keep_path or DEFAULT_KEEP_JSON, vocab_size, require)
        new_model, info = apply_prune(model, keep_ids)
    else:
        raise ValueError(f"unknown head mode {mode!r} (mask, argmax, prune)")

    out_dir.mkdir(parents=True, exist_ok=True)
    dst_xml = out_dir / "head_step.xml"
    dst_bin = out_dir / "head_step.bin"
    ov.save_model(new_model, str(dst_xml), compress_to_fp16=False)
    transferred = _link_or_copy_others(in_dir, out_dir, copy_others=copy_others)

    src_mb = src_bin.resolve().stat().st_size / (1024 * 1024) if src_bin.exists() else 0.0
    dst_mb = dst_bin.stat().st_size / (1024 * 1024) if dst_bin.exists() else 0.0
    print(f"Input IR:  {in_dir} (head_step.bin={src_mb:.2f} MiB)")
    print(f"Output IR: {out_dir} (head_step.bin={dst_mb:.2f} MiB)")
    print("Info:", json.dumps(info))
    print("Outputs:", [(o.get_any_name(), str(o.get_partial_shape()), str(o.get_element_type())) for o in new_model.outputs])
    print("Other files:", transferred)

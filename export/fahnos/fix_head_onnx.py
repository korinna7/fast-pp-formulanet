# Vendored from https://github.com/FahNos/pp_formula_to_onnx (Apache-2.0), commit 2b02514, path
# tools/fix_head_onnx.py (the original file has no copyright header; the repository is a fork of
# PaddlePaddle/PaddleOCR, Copyright (c) PaddlePaddle Authors, Apache License 2.0, see ../../LICENSE).
# Our changes: messages translated from Vietnamese to English, the test_fixed_model helper and the
# __main__ block removed; the conversion logic is unchanged.
"""Rewrite float64 tensors, Cast targets and graph value types of an ONNX model to float32, recursively."""
import os

import numpy as np
import onnx
from onnx import TensorProto


def _fix_graph_recursively(graph):
    fixes_count = 0

    for init in graph.initializer:
        if init.data_type == TensorProto.DOUBLE:
            if init.HasField("raw_data"):
                data = np.frombuffer(init.raw_data, dtype=np.float64)
            else:
                data = np.array(init.double_data, dtype=np.float64)
            data_float32 = data.astype(np.float32)
            init.data_type = TensorProto.FLOAT
            init.ClearField("double_data")
            init.raw_data = data_float32.tobytes()
            fixes_count += 1

    for node in graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.DOUBLE:
                    attr.i = TensorProto.FLOAT
                    fixes_count += 1
        elif node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    tensor = attr.t
                    if tensor.data_type == TensorProto.DOUBLE:
                        if tensor.HasField("raw_data"):
                            data = np.frombuffer(tensor.raw_data, dtype=np.float64)
                        else:
                            data = np.array(tensor.double_data, dtype=np.float64)
                        data_float32 = data.astype(np.float32)
                        new_tensor = onnx.helper.make_tensor(
                            name=tensor.name,
                            data_type=TensorProto.FLOAT,
                            dims=tensor.dims,
                            vals=data_float32.tobytes(),
                            raw=True,
                        )
                        attr.t.CopyFrom(new_tensor)
                        fixes_count += 1

        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                fixes_count += _fix_graph_recursively(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    fixes_count += _fix_graph_recursively(subgraph)

    all_tensor_definitions = list(graph.input) + list(graph.output) + list(graph.value_info)
    for tensor in all_tensor_definitions:
        if tensor.type.tensor_type.elem_type == TensorProto.DOUBLE:
            tensor.type.tensor_type.elem_type = TensorProto.FLOAT
            fixes_count += 1

    return fixes_count


def fix_onnx_model_recursively(onnx_path, output_path):
    print(f"\n=== RECURSIVE FIX: {onnx_path} ===")
    if not os.path.exists(onnx_path):
        print(f"ERROR: file not found: {onnx_path}")
        return False

    try:
        model = onnx.load(onnx_path)

        total_fixes = _fix_graph_recursively(model.graph)

        print(f"\nTotal fixes over all graphs: {total_fixes}")

        print(f"Saving the fixed model to: {output_path}")
        onnx.save(model, output_path)

        print("Validating the fixed model...")
        onnx.checker.check_model(output_path)
        print("Validation OK")
        return True

    except Exception as e:
        print(f"An error occurred while fixing the model: {e}")
        import traceback

        traceback.print_exc()
        return False

"""Quantize constant CANINE projection matrices with the classifier protected."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.onnx_model import ONNXModel


def classifier(graph):
    nodes = {
        node.name: (node.op_type, list(node.input), list(node.output))
        for node in graph.graph.node
        if "/classifier/" in node.name
    }
    inputs = {name for _, names, _ in nodes.values() for name in names}
    weights = {
        tensor.name: {
            "shape": list(tensor.dims),
            "sha256": hashlib.sha256(
                onnx.numpy_helper.to_array(tensor).tobytes()
            ).hexdigest(),
        }
        for tensor in graph.graph.initializer
        if tensor.name in inputs and tensor.data_type == onnx.TensorProto.FLOAT
    }
    if not nodes or not weights:
        raise ValueError(
            "The classifier has no identifiable float operations and parameters"
        )
    return nodes, weights


source = Path("onnx/model.onnx")
candidate = Path("onnx/int8.onnx")
normalized = ONNXModel(onnx.load(source, load_external_data=False))
# ORT does this rewrite before matching node names. Collect the exclusion
# names after the rewrite so the classifier's MatMul stays in float.
normalized.replace_gemm_with_matmul()
protected, weights = classifier(normalized.model)
quantize_dynamic(
    normalized.model,
    candidate,
    per_channel=True,
    weight_type=QuantType.QInt8,
    op_types_to_quantize=["MatMul"],
    nodes_to_exclude=list(protected),
    extra_options={"MatMulConstBOnly": True},
)
result = onnx.load(candidate, load_external_data=False)
kinds = Counter(node.op_type for node in result.graph.node)
if not kinds["MatMulInteger"]:
    raise ValueError("No constant matrix multiplication was quantized")
if classifier(result) != (protected, weights):
    raise ValueError("Classifier operations or float parameters changed")
print(
    json.dumps(
        {
            "per_channel": True,
            "weight_type": "signed INT8",
            "protected_nodes": protected,
            "protected_parameter_hashes": weights,
            "matrix_integer_ops": kinds["MatMulInteger"],
        },
        indent=2,
    )
)

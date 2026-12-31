# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy", "onnx==1.19.1"]
# ///
import numpy
import onnx

from pathlib import Path

from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator


root = Path(__file__).resolve().parent.parent
target = root / 'examples' / 'classify.onnx'


def main() -> None:
    model = classifier()

    onnx.checker.check_model(model)

    sample = [[1.0, 2.0, 3.0, 4.0]]
    features = numpy.array(sample, dtype=numpy.float32)
    feeds = {'features': features}
    (expected,) = ReferenceEvaluator(model).run(None, feeds)

    assert expected.shape == (1, 3)
    assert numpy.isclose(expected.sum(), 1)

    print(expected.tolist())

    target.write_bytes(model.SerializeToString())


def classifier() -> onnx.ModelProto:
    rows = [
        [0.5, -0.2, 0.1],
        [0.3, 0.8, -0.5],
        [-0.6, 0.1, 0.9],
        [0.2, -0.4, 0.3],
    ]

    offsets = [0.1, 0.0, -0.1]
    weights = numpy.array(rows, dtype=numpy.float32)
    bias = numpy.array(offsets, dtype=numpy.float32)
    gemm_inputs = ['features', 'weights', 'bias']
    gemm_outputs = ['logits']
    softmax_outputs = ['probabilities']
    gemm = helper.make_node('Gemm', gemm_inputs, gemm_outputs)
    softmax = helper.make_node('Softmax', gemm_outputs, softmax_outputs, axis=-1)
    nodes = [gemm, softmax]
    feature_shape = [1, 4]
    probability_shape = [1, 3]

    assert weights.shape[0] == feature_shape[1]
    assert weights.shape[1] == probability_shape[1]

    features = helper.make_tensor_value_info('features', onnx.TensorProto.FLOAT, feature_shape)

    probabilities = helper.make_tensor_value_info(
        'probabilities',
        onnx.TensorProto.FLOAT,
        probability_shape,
    )

    weights_tensor = numpy_helper.from_array(weights, 'weights')
    bias_tensor = numpy_helper.from_array(bias, 'bias')
    graph_inputs = [features]
    graph_outputs = [probabilities]
    initializers = [weights_tensor, bias_tensor]

    graph = helper.make_graph(
        nodes,
        'classify',
        graph_inputs,
        graph_outputs,
        initializers,
    )

    opset = helper.make_opsetid('', 18)
    opsets = [opset]

    return helper.make_model(graph, opset_imports=opsets)


if __name__ == '__main__':
    main()

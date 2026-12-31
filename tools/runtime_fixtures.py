# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy", "onnx==1.19.1"]
# ///
from pathlib import Path

import numpy
import onnx
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

root = Path(__file__).resolve().parent.parent
fixtures = root / "src" / "fixtures"
corpus_models_max = 512
model_bytes_max = 16384


def main() -> None:
    call = helper.make_node("ScaleAdd", ["input"], ["output"], domain="custom", amount=3.0)

    graph = helper.make_graph(
        [call],
        "function_call",
        [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [4])],
        [helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [4])],
    )

    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("custom", 1)],
        functions=[scale_function(), twice_function()],
    )

    onnx.checker.check_model(model)

    data = numpy.array([1, 2, -3, 0.5], dtype=numpy.float32)
    encoded = model.SerializeToString()
    (expected,) = ReferenceEvaluator(model).run(None, {"input": data})

    assert numpy.array_equal(expected, data * 4)
    assert len(encoded) <= model_bytes_max

    print(expected)

    fixtures.mkdir(parents=True, exist_ok=True)
    (fixtures / "function_call.onnx").write_bytes(encoded)

    external_model()
    fuzz_corpus()
    map_models()


def scale_function() -> onnx.FunctionProto:
    factor = helper.make_attribute_ref("value_float", onnx.AttributeProto.FLOAT)
    factor.ref_attr_name = "factor"
    constant = helper.make_node("Constant", [], ["c"])
    constant.attribute.append(factor)
    multiply = helper.make_node("Mul", ["x", "c"], ["y"])

    result = helper.make_function(
        "custom",
        "Scale",
        ["x"],
        ["y"],
        [constant, multiply],
        [helper.make_opsetid("", 18)],
        ["factor"],
    )

    assert factor.ref_attr_name in result.attribute
    assert multiply.output == result.output

    return result


def twice_function() -> onnx.FunctionProto:
    inner = helper.make_node("Scale", ["x"], ["scaled"], domain="custom")
    forwarded = helper.make_attribute_ref("factor", onnx.AttributeProto.FLOAT)
    forwarded.ref_attr_name = "amount"
    inner.attribute.append(forwarded)
    add = helper.make_node("Add", ["scaled", "x"], ["y"])

    result = helper.make_function(
        "custom",
        "ScaleAdd",
        ["x"],
        ["y"],
        [inner, add],
        [helper.make_opsetid("", 18), helper.make_opsetid("custom", 1)],
        ["amount"],
    )

    assert forwarded.ref_attr_name in result.attribute
    assert add.output == result.output

    return result


def external_model() -> None:
    weights = numpy.arange(12, dtype=numpy.float32).reshape(4, 3) * 0.5
    packed = numpy.array([[1, -2, 3], [-8, 7, 0]], dtype=numpy.int8)

    nodes = [
        helper.make_node("MatMul", ["input", "weights"], ["product"]),
        helper.make_node("DequantizeLinear", ["packed", "scale"], ["offsets"]),
        helper.make_node("ReduceSum", ["offsets"], ["offset"], keepdims=0),
        helper.make_node("Add", ["product", "offset"], ["output"]),
    ]

    initializers = [
        numpy_helper.from_array(weights, "weights"),
        helper.make_tensor("packed", onnx.TensorProto.INT4, [2, 3], packed.flatten().tolist()),
        numpy_helper.from_array(numpy.array(0.25, dtype=numpy.float32), "scale"),
    ]

    graph = helper.make_graph(
        nodes,
        "external",
        [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [2, 3])],
        initializers,
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    directory = fixtures / "external"

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "weights.bin").unlink(missing_ok=True)

    onnx.save_model(
        model,
        directory / "model.onnx",
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="weights.bin",
        size_threshold=0,
    )

    reloaded = onnx.load(directory / "model.onnx")
    data = numpy.array([[1, 0, -1, 2], [0.5, 0.5, 0.5, 0.5]], dtype=numpy.float32)
    (expected,) = ReferenceEvaluator(reloaded).run(None, {"input": data})
    product = data @ weights + packed.sum() * 0.25
    external_bytes = (directory / "weights.bin").stat().st_size

    assert numpy.allclose(expected, product)
    assert external_bytes >= weights.nbytes

    print(expected.tolist())


def fuzz_corpus() -> None:
    node = root / "models" / "onnx" / "node"
    directories = sorted(node.iterdir())
    chosen = {}

    for directory in directories:
        if directory.name.endswith("_expanded"):
            continue

        file = directory / "model.onnx"
        model = onnx.load(file)
        size = file.stat().st_size

        dynamic = any(
            entry.type.WhichOneof("value") != "tensor_type"
            or any(
                dimension.dim_param or dimension.dim_value == 0
                for dimension in entry.type.tensor_type.shape.dim
            )
            for entry in model.graph.input
        )

        if dynamic:
            continue

        for entry in model.graph.node:
            if entry.op_type in chosen:
                if size >= chosen[entry.op_type][1]:
                    continue

            chosen[entry.op_type] = (file, size)

    selection = sorted(chosen.values())
    blob = bytearray()

    assert len(selection) < corpus_models_max

    for file, size in selection:
        assert size <= model_bytes_max

        data = file.read_bytes()
        blob += len(data).to_bytes(4, "little") + data

    (fixtures / "corpus.bin").write_bytes(bytes(blob))
    print("corpus", len(chosen), "models", len(blob), "bytes")


def map_models() -> None:
    float_tensor = helper.make_tensor_type_proto(onnx.TensorProto.FLOAT, [])
    float_map = helper.make_map_type_proto(onnx.TensorProto.INT64, float_tensor)
    float_maps = helper.make_sequence_type_proto(float_map)

    zip_node = helper.make_node(
        "ZipMap",
        ["scores"],
        ["maps"],
        domain="ai.onnx.ml",
        classlabels_int64s=[10, 20, 30],
    )

    zip_map = helper.make_graph(
        [zip_node],
        "zip_map",
        [helper.make_tensor_value_info("scores", onnx.TensorProto.FLOAT, [2, 3])],
        [helper.make_value_info("maps", float_maps)],
    )

    vectorizer_node = helper.make_node(
        "DictVectorizer",
        ["map"],
        ["dense"],
        domain="ai.onnx.ml",
        int64_vocabulary=[7, 3, 5],
    )

    vectorizer = helper.make_graph(
        [vectorizer_node],
        "dictionary_vectorizer",
        [helper.make_value_info("map", float_map)],
        [helper.make_tensor_value_info("dense", onnx.TensorProto.FLOAT, [3])],
    )

    cast_node = helper.make_node(
        "CastMap",
        ["map"],
        ["dense"],
        domain="ai.onnx.ml",
        map_form="SPARSE",
        max_map=6,
    )

    cast_map = helper.make_graph(
        [cast_node],
        "cast_map",
        [helper.make_value_info("map", float_map)],
        [helper.make_tensor_value_info("dense", onnx.TensorProto.FLOAT, [1, 6])],
    )

    opsets = [helper.make_opsetid("", 18), helper.make_opsetid("ai.onnx.ml", 3)]

    graphs = (
        ("zip_map.onnx", zip_map),
        ("dictionary_vectorizer.onnx", vectorizer),
        ("cast_map.onnx", cast_map),
    )

    for name, graph in graphs:
        assert graph.node[0].input[0] == graph.input[0].name
        assert graph.node[0].output[0] == graph.output[0].name

        model = helper.make_model(graph, opset_imports=opsets)

        (fixtures / name).write_bytes(model.SerializeToString())


if __name__ == "__main__":
    main()

# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["numpy", "onnx==1.19.1", "onnxruntime"]
# ///
from pathlib import Path

import numpy
import onnx
import onnxruntime
from onnx import numpy_helper

root = Path(__file__).resolve().parent.parent
models = root / "models"
output = models / "onnx" / "models"

cases = (
    (
        "rvm",
        "rvm_mobilenetv3_fp32.onnx",
        (
            ("src", "float32", (1, 3, 256, 256)),
            ("r1i", "zeros", (1, 1, 1, 1)),
            ("r2i", "zeros", (1, 1, 1, 1)),
            ("r3i", "zeros", (1, 1, 1, 1)),
            ("r4i", "zeros", (1, 1, 1, 1)),
            ("downsample_ratio", "constant", (0.25,)),
        ),
    ),
    (
        "depth_anything",
        "depth_anything_v2_small.onnx",
        (("pixel_values", "float32", (1, 3, 266, 266)),),
    ),
    (
        "deepfilter_encoder",
        "deepfilternet3/enc.onnx",
        (("feat_erb", "float32", (1, 1, 8, 32)), ("feat_spec", "float32", (1, 2, 8, 96))),
    ),
    (
        "deepfilter_erb_decoder",
        "deepfilternet3/erb_dec.onnx",
        (
            ("emb", "float32", (1, 8, 512)),
            ("e3", "float32", (1, 64, 8, 8)),
            ("e2", "float32", (1, 64, 8, 8)),
            ("e1", "float32", (1, 64, 8, 16)),
            ("e0", "float32", (1, 64, 8, 32)),
        ),
    ),
    (
        "deepfilter_df_decoder",
        "deepfilternet3/df_dec.onnx",
        (("emb", "float32", (1, 8, 512)), ("c0", "float32", (1, 64, 8, 96))),
    ),
    ("voxlock_enroll", "voxlock/enroll.onnx", (("enroll", "float32", (1, 48000)),)),
)

kinds = ("constant", "float32", "zeros")
providers = ("CPUExecutionProvider",)
values_max = 16
input_files = tuple(f"input_{index}.pb" for index in range(values_max))
output_files = tuple(f"output_{index}.pb" for index in range(values_max))


def main() -> None:
    generator = numpy.random.default_rng(7)

    feeds = {
        name: {key: tensor(kind, shape, generator) for key, kind, shape in inputs}
        for name, path, inputs in cases
        if (models / path).exists()
    }

    for name, path, _ in cases:
        source = models / path

        if name in feeds:
            write_case(name, source, feeds[name])
        else:
            print("missing", source)

    voxlock_chunk(generator)


def voxlock_chunk(generator: numpy.random.Generator) -> None:
    assert isinstance(generator, numpy.random.Generator)

    source = models / "voxlock" / "chunk.onnx"
    enroll = onnxruntime.InferenceSession(str(models / "voxlock" / "enroll.onnx"))
    voice = generator.standard_normal([1, 48000]).astype(numpy.float32) * 0.1
    enroll_n, keys, values = enroll.run(None, {"enroll": voice})
    keys_transposed = keys.swapaxes(2, 3)

    assert keys_transposed.shape == values.shape

    feeds = {
        "wav": generator.standard_normal([1, 3200]).astype(numpy.float32) * 0.1,
        "enroll_n": enroll_n,
        "k": keys,
        "v": values,
        "h": numpy.zeros([6, 32, 256], dtype=numpy.float32),
        "c": numpy.zeros([6, 32, 256], dtype=numpy.float32),
    }

    write_case("voxlock_chunk", source, feeds)


def write_case(name: str, source: Path, feeds: dict) -> None:
    assert Path(name).name == name
    assert source.suffix == ".onnx"
    assert len(feeds) > 0
    assert len(feeds) <= values_max

    target = output / name
    data = target / "test_data_set_0"

    data.mkdir(parents=True, exist_ok=True)

    model_link = target / "model.onnx"

    if model_link.is_symlink():
        model_link.unlink()

    model_link.symlink_to(source.relative_to(target, walk_up=True))

    session = onnxruntime.InferenceSession(source, providers=providers)
    inputs = session.get_inputs()
    outputs = session.get_outputs()

    assert len(inputs) == len(feeds)
    assert len(outputs) <= values_max

    results = session.run(None, feeds)
    shapes = (value.shape for value in results)

    for file, entry in zip(input_files, inputs):
        proto = numpy_helper.from_array(feeds[entry.name], entry.name)
        (data / file).write_bytes(proto.SerializeToString())

    for file, entry, value in zip(output_files, outputs, results):
        proto = numpy_helper.from_array(value, entry.name)
        (data / file).write_bytes(proto.SerializeToString())

    print(name, end=" [")
    print(*shapes, sep=", ", end="]\n")


def tensor(kind: str, shape: tuple, generator: numpy.random.Generator) -> numpy.ndarray:
    assert kind in kinds
    assert len(shape) > 0
    assert isinstance(generator, numpy.random.Generator)

    if kind == "zeros":
        return numpy.zeros(shape, dtype=numpy.float32)

    if kind == "constant":
        return numpy.array(shape, dtype=numpy.float32)

    return generator.standard_normal(shape).astype(numpy.float32) * 0.5


if __name__ == "__main__":
    main()

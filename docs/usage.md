# Usage

This page describes how to run inference with an ONNX model.

Load the model, create a session, copy the input and call `run`:

```zig
var model: onnx.Model = undefined;

try model.init(gpa, model_bytes, .embedded);
defer model.deinit();

var session: onnx.Session = undefined;

try session.init(gpa, &model, &.default);
defer session.deinit();

@memcpy(session.input(0).items(f32), &features);

try session.run();

const output = session.output(0).tensor_of() orelse return error.OutputMissing;
const probabilities = output.items(f32);
```

`examples/classify.zig` is a complete program that runs a small classifier.

The bytes of the model must remain valid until `model.deinit` is called. Several sessions can share a model, but a session can only run one inference at a time. Deinitialize the sessions before the model.

If the weights are stored as external data, use `.{ .directory = directory, .io = io }` instead of `.embedded`. `directory` is the directory that contains the files.

## Options

The third argument of `session.init` sets the memory limits of the session:

| Option | Default | Description |
|---|---|---|
| `constant_bytes` | 64 MiB | The memory for the results of constant folding, which do not depend on the input. |
| `dynamic_bytes` | 64 MiB | The memory for the values whose shape is only known at runtime. |
| `inputs` | None | The shapes of the inputs, if the model does not define them. |
| `scratch_bytes` | 16 MiB | The working memory of the operators. It is increased if an operator requires more. |
| `steps_max` | 2^32 | The maximum number of operators in one run. |

If `init` or `run` returns an error, `session.diagnostic` contains the operator that failed.

## Operators

The runtime supports operators from the `ai.onnx`, `ai.onnx.ml` and `ai.onnx.preview.training` domains. The tests for `Bernoulli` and for `Adam` with several tensors do not pass. `ImageDecoder` supports BMP, JPEG, JPEG 2000, PNG, PNM, TIFF and WebP.

## Tests

The conformance tests require `uv`, which generates the models and the expected outputs:

| Command | Description |
|---|---|
| `just node-tests` | The ONNX node tests are generated. |
| `zig build conformance` | The node tests are run. The command fails if a test in `src/conformance.txt` does not pass. |
| `zig build conformance -- --update` | The passing tests are written to `src/conformance.txt`. |
| `zig build conformance -- --filter <text>` | The tests with a matching name are run. |
| `just references` | The pretrained models are downloaded, and their outputs are generated with ONNX Runtime. |
| `zig build conformance:models` | The outputs of the pretrained models are compared with ONNX Runtime. |

const std = @import("std");

const onnx = @import("onnx");

const assert = std.debug.assert;

const model_bytes = @embedFile("classify.onnx");
const features = [_]f32{ 1, 2, 3, 4 };
const region_bytes: u64 = 1 << 16;

comptime {
    assert(model_bytes.len <= onnx.Model.model_bytes_max);
    assert(region_bytes <= onnx.Tensor.bytes_max);
}

pub fn main(init: std.process.Init) !void {
    assert(init.minimal.args.vector.len < std.math.maxInt(u32));
    assert(features.len == 4);

    var model: onnx.Model = undefined;

    try model.init(init.gpa, model_bytes, .embedded);
    defer model.deinit();

    const options: onnx.Session.Options = .{
        .constant_bytes = region_bytes,
        .dynamic_bytes = region_bytes,
        .inputs = &.{},
        .scratch_bytes = region_bytes,
        .steps_max = 1 << 16,
    };

    var session: onnx.Session = undefined;

    try session.init(init.gpa, &model, &options);
    defer session.deinit();

    const input = session.input(0);

    if (input.data_type != .float) return error.InputTypeUnexpected;
    if (input.count() != features.len) return error.InputShapeUnexpected;

    @memcpy(input.items(f32), &features);

    try session.run();

    const output = session.output(0).tensor_of() orelse return error.OutputMissing;

    if (output.data_type != .float) return error.OutputTypeUnexpected;

    const probabilities = output.items(f32);

    for (probabilities, 0..) |probability, class| {
        std.debug.print("class {d}: {d:.4}\n", .{ class, probability });
    }

    const best = std.mem.findMax(f32, probabilities);

    std.debug.print("predicted class: {d}\n", .{best});
}

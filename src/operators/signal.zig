const std = @import("std");

const cast = @import("cast.zig");
const context_module = @import("context.zig");
const data_type_module = @import("../data_type.zig");
const Operator = @import("../operator.zig").Operator;
const Shape = @import("../shape.zig");
const Tensor = @import("../tensor.zig");
const Value = @import("../value.zig").Value;

const Context = context_module.Context;
const DataType = data_type_module.DataType;
const Error = context_module.Error;
const Operand = context_module.Operand;
const Output = context_module.Output;
const assert = std.debug.assert;

pub const operators = [_]Operator{
    .blackman_window,
    .discrete_fourier_transform,
    .hamming_window,
    .hann_window,
    .mel_weight_matrix,
    .short_time_fourier_transform,
};

const Transform = struct {
    axis: u8,
    inverse: bool,
    length: u64,
    onesided: bool,

    fn bins(transform: *const Transform) u64 {
        assert(transform.length > 0);

        const half = @divFloor(transform.length, 2) + 1;
        const result = if (transform.onesided) half else transform.length;

        assert(result <= transform.length);

        return result;
    }
};

const FourierInputs = struct {
    axis: ?*const Tensor,
    length: ?*const Tensor,
};

const Framing = struct {
    frame_length: u64,
    frame_step: u64,
    frames: u64,
    onesided: bool,
    window_length: u64,

    fn bins(framing: *const Framing) u64 {
        assert(framing.frame_length > 0);

        const result = if (framing.onesided)
            @divFloor(framing.frame_length, 2) + 1
        else
            framing.frame_length;

        assert(result <= framing.frame_length);

        return result;
    }
};

const FramingInputs = struct {
    frame_length: ?*const Tensor,
    frame_step: *const Tensor,
    window_length: ?u64,
};

const Mel = struct {
    dft_length: i64,
    edge_low: f32,
    mel_bins: u64,
    sample_rate: f64,
    step: f32,

    fn frequency_bin(mel: *const Mel, index: u64) Error!i64 {
        assert(mel.dft_length > 0);
        assert(mel.sample_rate != 0);
        assert(index <= mel.mel_bins + 1);

        const position: f64 = @floatFromInt(index);
        const level = position * @as(f64, mel.step) + @as(f64, mel.edge_low);
        const hertz = 700 * (std.math.pow(f64, 10, level / 2595.0) - 1);
        const length: f64 = @floatFromInt(mel.dft_length + 1);
        const scaled = @floor(length * hertz / mel.sample_rate);

        if (!std.math.isFinite(scaled)) return error.ValueInvalid;

        const result: i64 = @intFromFloat(scaled);

        assert(@as(f64, @floatFromInt(result)) == scaled);

        return result;
    }
};

pub fn infer(
    operator: Operator,
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);
    assert(std.mem.findScalar(Operator, &operators, operator) != null);

    switch (operator) {
        .blackman_window, .hamming_window, .hann_window => {
            try infer_window(context, inputs, outputs);
        },
        .discrete_fourier_transform => try infer_fourier(context, inputs, outputs),
        .mel_weight_matrix => try infer_mel(context, inputs, outputs),
        .short_time_fourier_transform => try infer_short_time(context, inputs, outputs),
        else => unreachable,
    }
}

pub fn execute(
    operator: Operator,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);
    assert(std.mem.findScalar(Operator, &operators, operator) != null);

    switch (operator) {
        .blackman_window, .hamming_window, .hann_window => {
            try execute_window(operator, context, try context_module.tensor_output(outputs, 0));
        },
        .discrete_fourier_transform => {
            try execute_fourier(context, inputs, try context_module.tensor_output(outputs, 0));
        },
        .mel_weight_matrix => try execute_mel(inputs, try context_module.tensor_output(outputs, 0)),
        .short_time_fourier_transform => {
            try execute_short_time(context, inputs, try context_module.tensor_output(outputs, 0));
        },
        else => unreachable,
    }
}

fn output_type(context: *const Context) Error!DataType {
    assert(context.opset >= 0);

    const code = try context.int("output_datatype", @backingInt(DataType.float));
    const result = DataType.from_proto(code) orelse return error.AttributeInvalid;

    if (!data_type_module.contains(&data_type_module.numeric, result)) return error.TypeUnsupported;

    assert(result != .undefined);

    return result;
}

fn float_check(data_type: DataType) Error!void {
    assert(data_type != .undefined);

    if (!data_type_module.contains(&data_type_module.floats, data_type)) {
        return error.TypeUnsupported;
    }
}

fn infer_window(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const size_tensor = try (try context_module.input(inputs, 0)).known();
    const size = size_tensor.integer_scalar() orelse return error.InputInvalid;

    if (size < 0) return error.ValueInvalid;

    outputs[0].set(try output_type(context), try Shape.init(&.{@intCast(size)}));
}

fn window_value(operator: Operator, ratio: f64) f64 {
    assert(!std.math.isInf(ratio));

    const turn = 2 * std.math.pi * ratio;
    const hamming_alpha: f64 = 25.0 / 46.0;

    const result = switch (operator) {
        .blackman_window => 0.42 - 0.5 * @cos(turn) + 0.08 * @cos(2 * turn),
        .hamming_window => hamming_alpha - (1 - hamming_alpha) * @cos(turn),
        .hann_window => std.math.pow(f64, @sin(std.math.pi * ratio), 2),
        else => unreachable,
    };

    assert(!(result > 1 + 1e-12));
    assert(!(result < -1e-12));

    return result;
}

fn execute_window(operator: Operator, context: *const Context, output: *Tensor) Error!void {
    assert(output.shape.rank == 1);
    assert(context.opset >= 0);

    const size = output.count();

    if (size == 0) return;

    const periodic = try context.int("periodic", 1) != 0;
    const denominator: f64 = @floatFromInt(if (periodic) size else size - 1);

    for (0..@intCast(size)) |index| {
        const position: f64 = @floatFromInt(index);

        try cast.store_float(output, .{
            .index = index,
            .value = window_value(operator, position / denominator),
        });
    }
}

fn fourier_axis(context: *const Context, rank: u8, axis_tensor: ?*const Tensor) Error!u8 {
    assert(rank >= 2);
    assert(rank <= Shape.rank_max);

    if (axis_tensor) |tensor| assert(tensor.data_type != .undefined);

    const axis_raw: i64 = if (context.opset < 20)
        try context.int("axis", 1)
    else if (axis_tensor) |tensor|
        (tensor.integer_scalar() orelse return error.InputInvalid)
    else
        -2;

    if (axis_raw == std.math.minInt(i64)) return error.InputInvalid;

    const result = Shape.axis_normalize(rank, axis_raw) orelse return error.InputInvalid;

    if (result == rank - 1) return error.InputInvalid;

    assert(result < rank - 1);

    return result;
}

fn fourier_transform(
    context: *const Context,
    shape: *const Shape,
    inputs: FourierInputs,
) Error!Transform {
    assert(shape.rank <= Shape.rank_max);
    assert(context.opset >= 0);

    if (inputs.length) |tensor| assert(tensor.data_type != .undefined);

    if (shape.rank < 2) return error.ShapeInvalid;

    const channels = shape.dimensions[shape.rank - 1];

    if (channels != 1) {
        if (channels != 2) return error.ShapeInvalid;
    }

    const axis = try fourier_axis(context, shape.rank, inputs.axis);

    const length = if (inputs.length) |tensor| length: {
        break :length tensor.integer_scalar() orelse return error.InputInvalid;
    } else blk: {
        break :blk @as(i64, @intCast(shape.dimensions[axis]));
    };

    if (length <= 0) return error.ValueInvalid;

    const result: Transform = .{
        .axis = axis,
        .inverse = try context.int("inverse", 0) != 0,
        .length = @intCast(length),
        .onesided = try context.int("onesided", 0) != 0,
    };

    assert(result.length > 0);

    return result;
}

fn infer_fourier(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const signal = try context_module.input(inputs, 0);

    try float_check(signal.data_type);

    const axis_operand = if (context.opset < 20) null else context_module.input_optional(inputs, 2);
    const operand_length = context_module.input_optional(inputs, 1);
    const axis = if (axis_operand) |operand| try operand.known() else null;
    const length = if (operand_length) |operand| try operand.known() else null;

    const transform = try fourier_transform(context, &signal.shape, .{
        .axis = axis,
        .length = length,
    });

    var shape = signal.shape;

    shape.dimensions[transform.axis] = transform.bins();
    shape.dimensions[shape.rank - 1] = 2;

    const precision: Precision = .{ .data_type = signal.data_type, .inverse = transform.inverse };

    context.scratch_request(scratch_bytes_of(precision, transform.length));
    outputs[0].set(signal.data_type, try Shape.init(shape.slice()));
}

fn ComputeType(comptime data_type: DataType) type {
    return switch (data_type) {
        .double => f64,
        else => f32,
    };
}

const Precision = struct {
    data_type: DataType,
    inverse: bool,
};

fn scratch_bytes_of(precision: Precision, length: u64) u64 {
    assert(precision.data_type != .undefined);
    assert(length > 0);

    const wide = precision.data_type == .double or !precision.inverse;
    const element_bytes: u64 = if (wide) 8 else 4;
    const result = length * 4 * element_bytes;

    assert(result >= length);

    return result;
}

const Lines = struct {
    channels: u64,
    extent: u64,
    inner: u64,
    outer: u64,
};

fn lines_of(shape: *const Shape, axis: u8) Lines {
    assert(shape.rank >= 2);
    assert(axis < shape.rank - 1);

    const dimensions = shape.slice();

    var result: Lines = .{
        .channels = dimensions[dimensions.len - 1],
        .extent = dimensions[axis],
        .inner = 1,
        .outer = 1,
    };

    for (dimensions[0..axis]) |dimension| result.outer *= dimension;
    for (dimensions[axis + 1 .. dimensions.len - 1]) |dimension| result.inner *= dimension;

    assert(result.channels > 0);

    return result;
}

fn execute_fourier(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(output.shape.rank >= 2);
    assert(inputs.len > 0);

    const signal = try context_module.tensor_input(inputs, 0);
    const axis = if (context.opset < 20) null else context_module.tensor_input_optional(inputs, 2);

    const transform = try fourier_transform(context, &signal.shape, .{
        .axis = axis,
        .length = context_module.tensor_input_optional(inputs, 1),
    });

    const execution: FourierExecution = .{
        .output = output,
        .signal = signal,
        .transform = transform,
    };

    if (!transform.inverse) return execute_fourier_typed(f64, context, &execution);

    switch (signal.data_type) {
        inline .float, .double, .float16 => |data_type| {
            try execute_fourier_typed(ComputeType(data_type), context, &execution);
        },
        else => return error.TypeUnsupported,
    }
}

const FourierExecution = struct {
    output: *Tensor,
    signal: *const Tensor,
    transform: Transform,
};

fn execute_fourier_typed(
    comptime T: type,
    context: *const Context,
    execution: *const FourierExecution,
) Error!void {
    assert(execution.transform.length > 0);
    assert(context.opset >= 0);

    const transform = execution.transform;
    const lines = lines_of(&execution.signal.shape, transform.axis);
    const bins = transform.bins();
    const scratch = try context.scratch_take([2]T, 2 * transform.length);

    const line: LineType(T) = .{
        .inverse = transform.inverse,
        .values = scratch[0..@intCast(transform.length)],
        .work = scratch[@intCast(transform.length)..],
    };

    assert(execution.output.count() == lines.outer * bins * lines.inner * 2);

    for (0..@intCast(lines.outer)) |outer| {
        for (0..@intCast(lines.inner)) |inner| {
            for (line.values, 0..) |*value, sample| {
                value.* = .{ 0, 0 };

                if (sample >= lines.extent) continue;

                const row = outer * lines.extent + sample;
                const position = (row * lines.inner + inner) * lines.channels;

                value.* = try load_complex(T, &.{
                    .channels = lines.channels,
                    .index = position,
                    .tensor = execution.signal,
                });
            }

            line_transform(T, &line);

            for (line.values[0..@intCast(bins)], 0..) |value, bin| {
                const target = ((outer * bins + bin) * lines.inner + inner) * 2;

                try cast.store_float(execution.output, .{ .index = target, .value = value[0] });
                try cast.store_float(execution.output, .{ .index = target + 1, .value = value[1] });
            }
        }
    }
}

const Sample = struct {
    channels: u64,
    index: u64,
    tensor: *const Tensor,
};

fn load_complex(comptime T: type, sample: *const Sample) Error![2]T {
    assert(sample.channels > 0);
    assert(sample.index < sample.tensor.count());

    const real: T = @floatCast(try cast.load_float(sample.tensor, sample.index));

    if (sample.channels == 1) return .{ real, 0 };

    const imaginary: T = @floatCast(try cast.load_float(sample.tensor, sample.index + 1));

    return .{ real, imaginary };
}

fn execute_short_time(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(output.shape.rank == 4);
    assert(inputs.len > 1);

    const signal = try context_module.tensor_input(inputs, 0);
    const window = context_module.tensor_input_optional(inputs, 2);

    const framing = try framing_of(context, &signal.shape, &.{
        .frame_length = context_module.tensor_input_optional(inputs, 3),
        .frame_step = try context_module.tensor_input(inputs, 1),
        .window_length = if (window) |tensor| tensor.shape.dimensions[0] else null,
    });

    try float_check(signal.data_type);

    try execute_short_time_typed(f64, context, &.{
        .framing = framing,
        .output = output,
        .signal = signal,
        .window = window,
    });
}

const ShortTimeExecution = struct {
    framing: Framing,
    output: *Tensor,
    signal: *const Tensor,
    window: ?*const Tensor,
};

fn execute_short_time_typed(
    comptime T: type,
    context: *const Context,
    execution: *const ShortTimeExecution,
) Error!void {
    assert(execution.framing.frames > 0);
    assert(context.opset >= 0);

    const framing = execution.framing;
    const batch = execution.signal.shape.dimensions[0];
    const bins = framing.bins();
    const scratch = try context.scratch_take([2]T, 2 * framing.frame_length);

    const line: LineType(T) = .{
        .inverse = false,
        .values = scratch[0..@intCast(framing.frame_length)],
        .work = scratch[@intCast(framing.frame_length)..],
    };

    assert(execution.output.count() == batch * framing.frames * bins * 2);

    for (0..@intCast(batch)) |batch_index| {
        for (0..@intCast(framing.frames)) |frame| {
            try frame_load(T, execution, &.{
                .batch = batch_index,
                .frame = frame,
                .values = line.values,
            });

            line_transform(T, &line);

            for (line.values[0..@intCast(bins)], 0..) |value, bin| {
                const target = ((batch_index * framing.frames + frame) * bins + bin) * 2;

                try cast.store_float(execution.output, .{ .index = target, .value = value[0] });
                try cast.store_float(execution.output, .{ .index = target + 1, .value = value[1] });
            }
        }
    }
}

fn FrameTargetType(comptime T: type) type {
    return struct {
        batch: u64,
        frame: u64,
        values: [][2]T,
    };
}

fn frame_load(
    comptime T: type,
    execution: *const ShortTimeExecution,
    frame: *const FrameTargetType(T),
) Error!void {
    assert(frame.frame < execution.framing.frames);
    assert(frame.values.len == execution.framing.frame_length);

    const signal_length = execution.signal.shape.dimensions[1];
    const channels = execution.signal.shape.dimensions[2];
    const begin = frame.frame * execution.framing.frame_step;

    for (frame.values, 0..) |*value, sample| {
        value.* = .{ 0, 0 };

        if (sample >= execution.framing.window_length) continue;
        if (begin + sample >= signal_length) continue;

        const position = (frame.batch * signal_length + begin + sample) * channels;

        const loaded = try load_complex(T, &.{
            .channels = channels,
            .index = position,
            .tensor = execution.signal,
        });

        const weight: T = if (execution.window) |window|
            @floatCast(try cast.load_float(window, sample))
        else
            1;

        value.* = .{ loaded[0] * weight, loaded[1] * weight };
    }
}

fn framing_of(
    context: *const Context,
    shape: *const Shape,
    inputs: *const FramingInputs,
) Error!Framing {
    assert(shape.rank <= Shape.rank_max);
    assert(context.opset >= 0);
    assert(inputs.frame_step.data_type != .undefined);

    if (shape.rank != 3) return error.ShapeInvalid;

    const channels = shape.dimensions[2];

    if (channels != 1) {
        if (channels != 2) return error.ShapeInvalid;
    }

    const signal_length = shape.dimensions[1];
    const step = inputs.frame_step.integer_scalar() orelse return error.InputInvalid;
    const frame_length: i64 = if (inputs.frame_length) |tensor|
        (tensor.integer_scalar() orelse return error.InputInvalid)
    else if (inputs.window_length) |length|
        @intCast(length)
    else
        @intCast(signal_length);

    if (step <= 0) return error.ValueInvalid;
    if (frame_length <= 0) return error.ValueInvalid;
    if (frame_length > signal_length) return error.ShapeInvalid;

    const frame_length_unsigned: u64 = @intCast(frame_length);
    const step_unsigned: u64 = @intCast(step);

    const result: Framing = .{
        .frame_length = frame_length_unsigned,
        .frame_step = step_unsigned,
        .frames = 1 + @divFloor(signal_length - frame_length_unsigned, step_unsigned),
        .onesided = try context.int("onesided", 1) != 0,
        .window_length = inputs.window_length orelse frame_length_unsigned,
    };

    assert(result.frames > 0);

    return result;
}

fn infer_short_time(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const signal = try context_module.input(inputs, 0);

    try float_check(signal.data_type);

    const window = context_module.input_optional(inputs, 2);

    if (window) |operand| {
        if (operand.shape.rank != 1) return error.ShapeInvalid;
        if (operand.data_type != signal.data_type) return error.InputInvalid;
    }

    const operand_length = context_module.input_optional(inputs, 3);
    const length = if (operand_length) |operand| try operand.known() else null;

    const framing = try framing_of(context, &signal.shape, &.{
        .frame_length = length,
        .frame_step = try (try context_module.input(inputs, 1)).known(),
        .window_length = if (window) |operand| operand.shape.dimensions[0] else null,
    });

    const batch = signal.shape.dimensions[0];
    const precision: Precision = .{ .data_type = signal.data_type, .inverse = false };
    const shape = try Shape.init(&.{ batch, framing.frames, framing.bins(), 2 });

    context.scratch_request(scratch_bytes_of(precision, framing.frame_length));
    outputs[0].set(signal.data_type, shape);
}

fn infer_mel(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const bins_tensor = try (try context_module.input(inputs, 0)).known();
    const mel_bins = bins_tensor.integer_scalar() orelse return error.InputInvalid;
    const tensor_length = try (try context_module.input(inputs, 1)).known();
    const dft_length = tensor_length.integer_scalar() orelse return error.InputInvalid;

    if (mel_bins <= 0) return error.ValueInvalid;
    if (dft_length <= 0) return error.ValueInvalid;

    const spectrogram_bins: u64 = @intCast(@divFloor(dft_length, 2) + 1);
    const shape = try Shape.init(&.{ spectrogram_bins, @intCast(mel_bins) });

    outputs[0].set(try output_type(context), shape);
}

fn mel_of(inputs: []const Value) Error!Mel {
    assert(inputs.len < std.math.maxInt(u32));

    if (inputs.len < 5) return error.InputMissing;

    const bins_input = try context_module.tensor_input(inputs, 0);
    const input_length = try context_module.tensor_input(inputs, 1);
    const mel_bins = bins_input.integer_scalar() orelse return error.InputInvalid;
    const sample_rate = try scalar_float(inputs, 2);
    const hertz_low: f32 = @floatCast(try scalar_float(inputs, 3));
    const hertz_high: f32 = @floatCast(try scalar_float(inputs, 4));
    const edge_low: f32 = 2595 * std.math.log10(1 + hertz_low / 700.0);
    const edge_high: f32 = 2595 * std.math.log10(1 + hertz_high / 700.0);
    const divisions: f32 = @floatFromInt(mel_bins + 2);

    if (sample_rate == 0) return error.ValueInvalid;
    if (mel_bins <= 0) return error.ValueInvalid;

    const result: Mel = .{
        .dft_length = input_length.integer_scalar() orelse return error.InputInvalid,
        .edge_low = edge_low,
        .mel_bins = @intCast(mel_bins),
        .sample_rate = sample_rate,
        .step = (edge_high - edge_low) / divisions,
    };

    assert(result.dft_length > 0);

    return result;
}

fn scalar_float(inputs: []const Value, index: u32) Error!f64 {
    assert(inputs.len < std.math.maxInt(u32));
    assert(index < inputs.len);

    const tensor = try context_module.tensor_input(inputs, index);

    if (tensor.count() != 1) return error.InputInvalid;

    return try cast.load_float(tensor, 0);
}

fn mel_store(output: *Tensor, index: i64, value: f64) Error!void {
    assert(output.shape.rank == 2);
    assert(!std.math.isNan(value));

    if (index < 0) return error.ValueInvalid;
    if (index >= output.count()) return error.ValueInvalid;

    try cast.store_float(output, .{ .index = @intCast(index), .value = value });
}

fn execute_mel(inputs: []const Value, output: *Tensor) Error!void {
    assert(output.shape.rank == 2);
    assert(inputs.len < std.math.maxInt(u32));

    const mel = try mel_of(inputs);
    const spectrogram_bins = output.shape.dimensions[0];
    const mel_bins = output.shape.dimensions[1];
    const columns: i64 = @intCast(mel_bins);

    for (0..@intCast(output.count())) |index| {
        try cast.store_float(output, .{ .index = index, .value = 0 });
    }

    for (0..@intCast(mel_bins)) |mel_index| {
        const left = try mel.frequency_bin(mel_index);
        const center = try mel.frequency_bin(mel_index + 1);
        const right = try mel.frequency_bin(mel_index + 2);
        const column: i64 = @intCast(mel_index);

        if (center >= spectrogram_bins) return error.ValueInvalid;

        if (center == left) {
            try mel_store(output, center * columns + column, 1);
        } else {
            var row = left;

            while (row <= center) : (row += 1) {
                assert(row - left <= center - left);

                const numerator: f64 = @floatFromInt(row - left);
                const denominator: f64 = @floatFromInt(center - left);
                const ratio = numerator / denominator;

                try mel_store(output, row * columns + column, ratio);
            }
        }

        var row = center;

        while (row < right) : (row += 1) {
            assert(row - center < right - center);

            const numerator: f64 = @floatFromInt(right - row);
            const denominator: f64 = @floatFromInt(right - center);
            const ratio = numerator / denominator;

            try mel_store(output, row * columns + column, ratio);
        }
    }
}

fn PassType(comptime T: type) type {
    return struct {
        inner_count: u64,
        inverse: bool,
        length: u64,
        outer_count: u64,
        radix: u64,
        source: []const [2]T,
        target: [][2]T,
    };
}

const Position = struct {
    factor: u64,
    inner: u64,
    outer: u64,
};

const Angle = struct {
    index: u64,
    length: u64,
    step: f64,
};

const Factors = struct {
    count: u32,
    values: [factor_count_max]u64,
};

const factor_count_max = 64;

fn twiddle_exact(angle: *const Angle) [2]f64 {
    assert(angle.index <= angle.length);
    assert(angle.length > 0);

    const eighths = angle.index << 3;
    const length = angle.length;

    if (eighths < 4 * length) {
        if (eighths < 2 * length) {
            if (eighths < length) return trigonometry(.{ .turn = eighths, .step = angle.step });

            const flipped = trigonometry(.{ .turn = 2 * length - eighths, .step = angle.step });

            return .{ flipped[1], flipped[0] };
        }

        const second = eighths - 2 * length;

        if (second < length) {
            const value = trigonometry(.{ .turn = second, .step = angle.step });

            return .{ -value[1], value[0] };
        }

        const value = trigonometry(.{ .turn = 2 * length - second, .step = angle.step });

        return .{ -value[0], value[1] };
    }

    const mirrored = 8 * length - eighths;

    if (mirrored < 2 * length) {
        if (mirrored < length) {
            const value = trigonometry(.{ .turn = mirrored, .step = angle.step });

            return .{ value[0], -value[1] };
        }

        const value = trigonometry(.{ .turn = 2 * length - mirrored, .step = angle.step });

        return .{ value[1], -value[0] };
    }

    const fourth = mirrored - 2 * length;

    if (fourth < length) {
        const value = trigonometry(.{ .turn = fourth, .step = angle.step });

        return .{ -value[1], -value[0] };
    }

    const value = trigonometry(.{ .turn = 2 * length - fourth, .step = angle.step });

    return .{ -value[0], -value[1] };
}

const Turn = struct {
    step: f64,
    turn: u64,
};

fn trigonometry(turn: Turn) [2]f64 {
    assert(turn.step > 0);
    assert(turn.turn <= std.math.maxInt(u53));

    const angle = @as(f64, @floatFromInt(turn.turn)) * turn.step;

    return .{ @cos(angle), @sin(angle) };
}

fn twiddle_shift(length: u64) u6 {
    assert(length > 0);
    assert(length <= Shape.count_max);

    const value_count = @divFloor(length + 2, 2);

    var shift: u6 = 1;

    while ((@as(u64, 1) << shift) * (@as(u64, 1) << shift) < value_count) {
        assert(shift < 32);

        shift += 1;
    }

    if (shift > 1) assert(@as(u64, 1) << (2 * shift - 2) < value_count);

    return shift;
}

fn twiddle(comptime T: type, angle: *const Angle) [2]T {
    assert(angle.index < angle.length);
    assert(angle.step > 0);

    const shift = twiddle_shift(angle.length);
    const mask = (@as(u64, 1) << shift) - 1;
    const mirrored = 2 * angle.index > angle.length;
    const index = if (mirrored) angle.length - angle.index else angle.index;

    const low = twiddle_exact(&.{
        .index = index & mask,
        .length = angle.length,
        .step = angle.step,
    });

    const high = twiddle_exact(&.{
        .index = (index >> shift) << shift,
        .length = angle.length,
        .step = angle.step,
    });

    const real: T = @floatCast(low[0] * high[0] - low[1] * high[1]);
    const imaginary: T = @floatCast(low[0] * high[1] + low[1] * high[0]);

    if (mirrored) return .{ real, -imaginary };

    return .{ real, imaginary };
}

fn angle_step(length: u64) f64 {
    assert(length > 0);
    assert(length <= Shape.count_max);

    const pi_long: f80 = std.math.pi;
    const result: f64 = @floatCast(0.25 * pi_long / @as(f80, @floatFromInt(length)));

    assert(result > 0);

    return result;
}

fn pass_load(comptime T: type, pass: *const PassType(T), position: *const Position) [2]T {
    assert(position.factor < pass.radix);
    assert(position.inner < pass.inner_count);

    const column = position.factor + pass.radix * position.outer;
    const index = position.inner + pass.inner_count * column;

    return pass.source[@intCast(index)];
}

fn pass_store(
    comptime T: type,
    pass: *const PassType(T),
    position: *const Position,
    value: [2]T,
) void {
    assert(position.factor < pass.radix);
    assert(position.outer < pass.outer_count);
    assert(value.len == 2);

    const column = position.outer + pass.outer_count * position.factor;
    const index = position.inner + pass.inner_count * column;
    const target = &pass.target[@intCast(index)];

    if (position.inner == 0) {
        target.* = value;

        return;
    }

    if (position.factor == 0) {
        target.* = value;

        return;
    }

    const weight = twiddle(T, &.{
        .index = position.factor * pass.outer_count * position.inner,
        .length = pass.length,
        .step = angle_step(pass.length),
    });

    if (pass.inverse) {
        target.* = .{
            value[0] * weight[0] - value[1] * weight[1],
            value[0] * weight[1] + value[1] * weight[0],
        };
    } else {
        target.* = .{
            value[0] * weight[0] + value[1] * weight[1],
            value[1] * weight[0] - value[0] * weight[1],
        };
    }
}

fn butterfly_two(comptime T: type, pass: *const PassType(T), position: *const Position) void {
    assert(pass.radix == 2);
    assert(position.factor == 0);

    const first = pass_load(T, pass, position);
    const second = pass_load(T, pass, &position_at(position, 1));

    pass_store(T, pass, position, .{ first[0] + second[0], first[1] + second[1] });

    pass_store(T, pass, &position_at(position, 1), .{
        first[0] - second[0],
        first[1] - second[1],
    });
}

fn position_at(position: *const Position, factor: u64) Position {
    assert(position.factor == 0);
    assert(factor < 8);

    return .{ .factor = factor, .inner = position.inner, .outer = position.outer };
}

fn butterfly_three(comptime T: type, pass: *const PassType(T), position: *const Position) void {
    assert(pass.radix == 3);
    assert(position.factor == 0);

    const sign: T = if (pass.inverse) 1 else -1;
    const twiddle_real: T = -0.5;
    const twiddle_imaginary: T = sign * @as(T, 0.8660254037844386467637231707529362);
    const zero = pass_load(T, pass, position);
    const one = pass_load(T, pass, &position_at(position, 1));
    const two = pass_load(T, pass, &position_at(position, 2));
    const sum: [2]T = .{ one[0] + two[0], one[1] + two[1] };
    const difference: [2]T = .{ one[0] - two[0], one[1] - two[1] };
    const center: [2]T = .{ zero[0] + sum[0] * twiddle_real, zero[1] + sum[1] * twiddle_real };

    const rotated: [2]T = .{
        -difference[1] * twiddle_imaginary,
        difference[0] * twiddle_imaginary,
    };

    pass_store(T, pass, position, .{ zero[0] + sum[0], zero[1] + sum[1] });

    pass_store(T, pass, &position_at(position, 1), .{
        center[0] + rotated[0],
        center[1] + rotated[1],
    });

    pass_store(T, pass, &position_at(position, 2), .{
        center[0] - rotated[0],
        center[1] - rotated[1],
    });
}

fn butterfly_four(comptime T: type, pass: *const PassType(T), position: *const Position) void {
    assert(pass.radix == 4);
    assert(position.factor == 0);

    const zero = pass_load(T, pass, position);
    const one = pass_load(T, pass, &position_at(position, 1));
    const two = pass_load(T, pass, &position_at(position, 2));
    const three = pass_load(T, pass, &position_at(position, 3));
    const even_sum: [2]T = .{ zero[0] + two[0], zero[1] + two[1] };
    const even_difference: [2]T = .{ zero[0] - two[0], zero[1] - two[1] };
    const odd_sum: [2]T = .{ one[0] + three[0], one[1] + three[1] };
    const odd_difference: [2]T = .{ one[0] - three[0], one[1] - three[1] };
    const rotated: [2]T = if (pass.inverse)
        .{ -odd_difference[1], odd_difference[0] }
    else
        .{ odd_difference[1], -odd_difference[0] };

    pass_store(T, pass, position, .{ even_sum[0] + odd_sum[0], even_sum[1] + odd_sum[1] });

    pass_store(T, pass, &position_at(position, 1), .{
        even_difference[0] + rotated[0],
        even_difference[1] + rotated[1],
    });

    pass_store(T, pass, &position_at(position, 2), .{
        even_sum[0] - odd_sum[0],
        even_sum[1] - odd_sum[1],
    });

    pass_store(T, pass, &position_at(position, 3), .{
        even_difference[0] - rotated[0],
        even_difference[1] - rotated[1],
    });
}

fn FifthType(comptime T: type) type {
    return struct {
        cosine_first: T,
        cosine_second: T,
        sine_first: T,
        sine_second: T,
    };
}

fn butterfly_five_arm(comptime T: type, terms: [5][2]T, weights: FifthType(T)) [2][2]T {
    assert(!std.math.isNan(weights.cosine_first));
    assert(terms.len == 5);

    const center: [2]T = .{
        terms[0][0] + weights.cosine_first * terms[1][0] + weights.cosine_second * terms[2][0],
        terms[0][1] + weights.cosine_first * terms[1][1] + weights.cosine_second * terms[2][1],
    };

    const rotated: [2]T = .{
        -(weights.sine_first * terms[4][1] + weights.sine_second * terms[3][1]),
        weights.sine_first * terms[4][0] + weights.sine_second * terms[3][0],
    };

    return .{
        .{ center[0] + rotated[0], center[1] + rotated[1] },
        .{ center[0] - rotated[0], center[1] - rotated[1] },
    };
}

fn butterfly_five(comptime T: type, pass: *const PassType(T), position: *const Position) void {
    assert(pass.radix == 5);
    assert(position.factor == 0);

    const sign: T = if (pass.inverse) 1 else -1;
    const cosine_first: T = 0.3090169943749474241022934171828191;
    const sine_first: T = sign * @as(T, 0.9510565162951535721164393333793821);
    const cosine_second: T = -0.8090169943749474241022934171828191;
    const sine_second: T = sign * @as(T, 0.5877852522924731291687059546390728);
    const zero = pass_load(T, pass, position);
    const one = pass_load(T, pass, &position_at(position, 1));
    const two = pass_load(T, pass, &position_at(position, 2));
    const three = pass_load(T, pass, &position_at(position, 3));
    const four = pass_load(T, pass, &position_at(position, 4));

    const terms: [5][2]T = .{
        zero,
        .{ one[0] + four[0], one[1] + four[1] },
        .{ two[0] + three[0], two[1] + three[1] },
        .{ two[0] - three[0], two[1] - three[1] },
        .{ one[0] - four[0], one[1] - four[1] },
    };

    const outer = butterfly_five_arm(T, terms, .{
        .cosine_first = cosine_first,
        .cosine_second = cosine_second,
        .sine_first = sine_first,
        .sine_second = sine_second,
    });

    const inner = butterfly_five_arm(T, terms, .{
        .cosine_first = cosine_second,
        .cosine_second = cosine_first,
        .sine_first = sine_second,
        .sine_second = -sine_first,
    });

    pass_store(T, pass, position, .{
        terms[0][0] + terms[1][0] + terms[2][0],
        terms[0][1] + terms[1][1] + terms[2][1],
    });

    pass_store(T, pass, &position_at(position, 1), outer[0]);
    pass_store(T, pass, &position_at(position, 4), outer[1]);
    pass_store(T, pass, &position_at(position, 2), inner[0]);
    pass_store(T, pass, &position_at(position, 3), inner[1]);
}

fn factorize(length: u64) Factors {
    assert(length > 1);
    assert(length <= Shape.count_max);

    var result: Factors = .{ .count = 0, .values = @splat(0) };
    var remaining = length;

    while (@mod(remaining, 8) == 0) {
        assert(result.count < factor_count_max);

        result.values[result.count] = 8;
        result.count += 1;
        remaining = @divExact(remaining, 8);
    }

    while (@mod(remaining, 4) == 0) {
        assert(result.count < factor_count_max);

        result.values[result.count] = 4;
        result.count += 1;
        remaining = @divExact(remaining, 4);
    }

    if (@mod(remaining, 2) == 0) {
        remaining = @divExact(remaining, 2);
        result.values[result.count] = result.values[0];
        result.values[0] = 2;
        result.count += 1;
    }

    var divisor: u64 = 3;

    while (divisor * divisor <= remaining) : (divisor += 2) {
        assert(divisor <= length);

        while (@mod(remaining, divisor) == 0) {
            assert(result.count < factor_count_max);

            result.values[result.count] = divisor;
            result.count += 1;
            remaining = @divExact(remaining, divisor);
        }
    }

    if (remaining > 1) {
        result.values[result.count] = remaining;
        result.count += 1;
    }

    assert(result.count > 0);

    return result;
}

fn factors_supported(factors: *const Factors) bool {
    assert(factors.count > 0);
    assert(factors.count <= factor_count_max);

    for (factors.values[0..factors.count]) |factor| {
        const supported = switch (factor) {
            2, 3, 4, 5 => true,
            else => false,
        };

        if (!supported) return false;
    }

    return true;
}

fn LineType(comptime T: type) type {
    return struct {
        inverse: bool,
        values: [][2]T,
        work: [][2]T,
    };
}

fn line_transform(comptime T: type, line: *const LineType(T)) void {
    assert(line.values.len > 0);
    assert(line.work.len >= line.values.len);

    const length: u64 = line.values.len;
    const scale: T = if (line.inverse) 1 / @as(T, @floatFromInt(length)) else 1;

    if (length == 1) {
        line.values[0] = .{ line.values[0][0] * scale, line.values[0][1] * scale };

        return;
    }

    const factors = factorize(length);

    if (!factors_supported(&factors)) return line_transform_direct(T, line);

    const work = line.work[0..line.values.len];

    var source: [][2]T = line.values;
    var target: [][2]T = work;
    var outer_count: u64 = 1;

    for (factors.values[0..factors.count]) |radix| {
        const pass: PassType(T) = .{
            .inner_count = @divExact(length, radix * outer_count),
            .inverse = line.inverse,
            .length = length,
            .outer_count = outer_count,
            .radix = radix,
            .source = source,
            .target = target,
        };

        pass_run(T, &pass);

        std.mem.swap([][2]T, &source, &target);
        outer_count *= radix;
    }

    assert(outer_count == length);

    for (line.values, source) |*value, result| {
        value.* = if (scale == 1) result else .{ result[0] * scale, result[1] * scale };
    }
}

fn pass_run(comptime T: type, pass: *const PassType(T)) void {
    assert(pass.radix >= 2);
    assert(pass.radix <= 5);

    for (0..@intCast(pass.outer_count)) |outer| {
        for (0..@intCast(pass.inner_count)) |inner| {
            const position: Position = .{ .factor = 0, .inner = inner, .outer = outer };

            switch (pass.radix) {
                2 => butterfly_two(T, pass, &position),
                3 => butterfly_three(T, pass, &position),
                4 => butterfly_four(T, pass, &position),
                5 => butterfly_five(T, pass, &position),
                else => unreachable,
            }
        }
    }
}

fn line_transform_direct(comptime T: type, line: *const LineType(T)) void {
    assert(line.values.len > 1);
    assert(line.work.len >= line.values.len);

    const length: u64 = line.values.len;
    const sign: f64 = if (line.inverse) 1 else -1;
    const step = 2 * std.math.pi / @as(f64, @floatFromInt(length));
    const copy = line.work[0..line.values.len];

    @memcpy(copy, line.values);

    for (line.values, 0..) |*value, bin| {
        var real: f64 = 0;
        var imaginary: f64 = 0;

        for (copy, 0..) |sample, index| {
            const turn: f64 = @floatFromInt(@mod(bin * index, length));
            const cosine = @cos(sign * step * turn);
            const sine = @sin(sign * step * turn);
            const sample_real: f64 = sample[0];
            const sample_imaginary: f64 = sample[1];

            real += sample_real * cosine - sample_imaginary * sine;
            imaginary += sample_real * sine + sample_imaginary * cosine;
        }

        if (line.inverse) {
            real /= @floatFromInt(length);
            imaginary /= @floatFromInt(length);
        }

        value.* = .{ @floatCast(real), @floatCast(imaginary) };
    }
}

test "the window values match their closed forms at the ends and the middle" {
    try std.testing.expectApproxEqAbs(@as(f64, 0), window_value(.hann_window, 0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1), window_value(.hann_window, 0.5), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.08), window_value(.hamming_window, 0), 1e-2);
    try std.testing.expectApproxEqAbs(@as(f64, 1), window_value(.blackman_window, 0.5), 1e-12);

    try std.testing.expectApproxEqAbs(
        window_value(.blackman_window, 0.25),
        window_value(.blackman_window, 0.75),
        1e-12,
    );
}

test "the inverse transform of the forward transform returns the signal" {
    const lengths = [_]u32{ 1, 2, 7, 8, 10, 12, 15, 16, 30 };

    var values_storage: [30][2]f64 = undefined;
    var work_storage: [30][2]f64 = undefined;

    for (lengths) |length| {
        const values = values_storage[0..length];

        for (values, 0..) |*value, index| {
            const position: f64 = @floatFromInt(index);

            value.* = .{ @sin(position * 1.3) + 0.25, @cos(position * 0.7) };
        }

        line_transform(f64, &.{ .inverse = false, .values = values, .work = &work_storage });

        const expected = values[0];
        var sum: [2]f64 = .{ 0, 0 };

        for (0..length) |index| {
            const position: f64 = @floatFromInt(index);

            sum[0] += @sin(position * 1.3) + 0.25;
            sum[1] += @cos(position * 0.7);
        }

        try std.testing.expectApproxEqAbs(sum[0], expected[0], 1e-9);
        try std.testing.expectApproxEqAbs(sum[1], expected[1], 1e-9);

        line_transform(f64, &.{ .inverse = true, .values = values, .work = &work_storage });

        for (values, 0..) |value, index| {
            const position: f64 = @floatFromInt(index);

            try std.testing.expectApproxEqAbs(@sin(position * 1.3) + 0.25, value[0], 1e-9);
            try std.testing.expectApproxEqAbs(@cos(position * 0.7), value[1], 1e-9);
        }
    }
}

test "the factored transform agrees with the direct transform" {
    const lengths = [_]u32{ 6, 10, 12, 20, 30, 45 };

    var factored_storage: [45][2]f64 = undefined;
    var direct_storage: [45][2]f64 = undefined;
    var work_storage: [45][2]f64 = undefined;

    for (lengths) |length| {
        const factored = factored_storage[0..length];
        const direct = direct_storage[0..length];

        for (factored, direct, 0..) |*left, *right, index| {
            const position: f64 = @floatFromInt(index);

            left.* = .{ position * position - 3, 1.0 / (position + 1.0) };
            right.* = left.*;
        }

        line_transform(f64, &.{ .inverse = false, .values = factored, .work = &work_storage });
        line_transform_direct(f64, &.{ .inverse = false, .values = direct, .work = &work_storage });

        for (factored, direct) |left, right| {
            try std.testing.expectApproxEqAbs(right[0], left[0], 1e-8);
            try std.testing.expectApproxEqAbs(right[1], left[1], 1e-8);
        }
    }
}

test "the twiddle factors lie on the unit circle at their angles" {
    const length: u64 = 12;
    const step = angle_step(length);

    for (0..length) |index| {
        const value = twiddle(f64, &.{ .index = index, .length = length, .step = step });
        const angle = 2 * std.math.pi * @as(f64, @floatFromInt(index)) / 12;

        try std.testing.expectApproxEqAbs(@cos(angle), value[0], 1e-12);
        try std.testing.expectApproxEqAbs(@sin(angle), value[1], 1e-12);
    }
}

test "factorize puts the factor two first and multiplies back to the length" {
    const factors = factorize(40);

    try std.testing.expectEqualSlices(u64, &.{ 8, 5 }, factors.values[0..factors.count]);

    const twelve = factorize(12);

    try std.testing.expectEqualSlices(u64, &.{ 4, 3 }, twelve.values[0..twelve.count]);

    const thirty = factorize(30);

    try std.testing.expectEqualSlices(u64, &.{ 2, 3, 5 }, thirty.values[0..thirty.count]);

    const ninety_six = factorize(24);

    try std.testing.expectEqualSlices(u64, &.{ 8, 3 }, ninety_six.values[0..ninety_six.count]);
}

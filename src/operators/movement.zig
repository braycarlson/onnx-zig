const std = @import("std");

const broadcast = @import("broadcast.zig");
const cast = @import("cast.zig");
const context_module = @import("context.zig");
const DataType = @import("../data_type.zig").DataType;
const Operator = @import("../operator.zig").Operator;
const Shape = @import("../shape.zig");
const Tensor = @import("../tensor.zig");
const Value = @import("../value.zig").Value;

const Context = context_module.Context;
const Error = context_module.Error;
const Operand = context_module.Operand;
const Output = context_module.Output;
const assert = std.debug.assert;

pub const operators = [_]Operator{
    .cast,
    .cast_like,
    .concatenate,
    .constant,
    .constant_of_shape,
    .expand,
    .flatten,
    .identity,
    .reshape,
    .shape,
    .size,
    .squeeze,
    .transpose,
    .unsqueeze,
};

const Axes = union(enum) {
    absent,
    values: []const i64,
};

pub fn infer(
    operator: Operator,
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.node.operator.len > 0);

    switch (operator) {
        .identity => try infer_identity(inputs, outputs),
        .shape => {
            const source = try context_module.input(inputs, 0);
            const range = try shape_range(context, source.shape.rank);

            outputs[0].set(.int64, try Shape.init(&.{range[1] - range[0]}));
        },
        .size => outputs[0].set(.int64, Shape.scalar),
        .constant => try infer_constant(context, outputs),
        .reshape => try infer_reshape(context, inputs, outputs),
        .flatten => try infer_flatten(context, inputs, outputs),
        .squeeze => try infer_squeeze(context, inputs, outputs),
        .unsqueeze => try infer_unsqueeze(context, inputs, outputs),
        .transpose => try infer_transpose(context, inputs, outputs),
        .concatenate => try infer_concatenate(context, inputs, outputs),
        .expand => try infer_expand(inputs, outputs),
        .constant_of_shape => try infer_constant_of_shape(context, inputs, outputs),
        .cast, .cast_like => try cast.infer(operator, context, inputs, outputs),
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

    if (operator == .identity) return execute_identity(inputs, outputs);

    const output = try context_module.tensor_output(outputs, 0);

    switch (operator) {
        .reshape, .flatten, .squeeze, .unsqueeze => {
            const source = try context_module.tensor_input(inputs, 0);

            assert(source.bytes.len == output.bytes.len);

            @memcpy(output.bytes, source.bytes);
        },
        .shape => try execute_shape(context, inputs, output),
        .size => {
            const source = try context_module.tensor_input(inputs, 0);

            output.items(i64)[0] = @intCast(source.shape.count());
        },
        .constant => try execute_constant(context, output),
        .transpose => try execute_transpose(context, inputs, output),
        .concatenate => try execute_concatenate(context, inputs, output),
        .expand => try execute_expand(inputs, output),
        .constant_of_shape => try execute_constant_of_shape(context, output),
        .cast, .cast_like => try cast.execute(context, inputs, output),
        else => unreachable,
    }
}

fn infer_identity(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const source = try context_module.input(inputs, 0);

    if (source.kind == .tensor) return outputs[0].set(source.data_type, source.shape);

    assert(source.kind == .sequence);

    const count: u32 = if (source.sequence) |sequence| sequence.count() else 0;

    outputs[0] = .{
        .data_type = source.data_type,
        .kind = .sequence,
        .sequence_count = count,
        .shape = source.shape,
    };
}

fn execute_identity(inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    if (inputs.len == 0) return error.InputMissing;

    switch (inputs[0]) {
        .absent => return error.InputMissing,
        .map, .sequence => outputs[0] = inputs[0],
        .tensor => |*source| {
            const output = try context_module.tensor_output(outputs, 0);

            assert(source.bytes.len == output.bytes.len);

            @memcpy(output.bytes, source.bytes);
        },
    }
}

pub fn shape_range(context: *const Context, rank: u8) Error![2]u64 {
    assert(rank <= Shape.rank_max);
    assert(context.opset >= 0);

    const names = [2][]const u8{ "start", "end" };
    const defaults = [2]i64{ 0, rank };

    var result: [2]u64 = undefined;

    for (&result, names, defaults) |*bound, name, default| {
        const axis = try context.int(name, default);
        const normalized = if (axis < 0) axis +| rank else axis;

        bound.* = @intCast(std.math.clamp(normalized, 0, rank));
    }

    result[1] = @max(result[0], result[1]);

    assert(result[0] <= result[1]);
    assert(result[1] <= rank);

    return result;
}

fn execute_shape(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type == .int64);

    const source = try context_module.tensor_input(inputs, 0);
    const range = try shape_range(context, source.shape.rank);
    const target = output.items(i64);

    assert(target.len == range[1] - range[0]);

    for (target, source.shape.dimensions[range[0]..range[1]]) |*result, dimension| {
        result.* = @intCast(dimension);
    }
}

fn infer_constant(context: *const Context, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(context.opset >= 0);

    if (context.has("value")) {
        const value = try context.tensor("value");

        return outputs[0].set(value.data_type, value.shape);
    }

    if (context.has("sparse_value")) {
        const value = try context.tensor("sparse_value");

        return outputs[0].set(value.data_type, value.shape);
    }

    if (context.has("value_float")) return outputs[0].set(.float, Shape.scalar);
    if (context.has("value_int")) return outputs[0].set(.int64, Shape.scalar);
    if (context.has("value_string")) return outputs[0].set(.string, Shape.scalar);

    if (context.has("value_floats")) {
        const values = try context.floats("value_floats", &.{});

        return outputs[0].set(.float, try Shape.init(&.{values.len}));
    }

    if (context.has("value_ints")) {
        const values = try context.ints("value_ints", &.{});

        return outputs[0].set(.int64, try Shape.init(&.{values.len}));
    }

    if (context.has("value_strings")) {
        const values = try context.strings("value_strings", &.{});

        return outputs[0].set(.string, try Shape.init(&.{values.len}));
    }

    return error.AttributeInvalid;
}

fn execute_constant(context: *const Context, output: *Tensor) Error!void {
    assert(output.data_type != .undefined);
    assert(context.node.outputs.len > 0);

    if (context.has("value")) return @memcpy(output.bytes, (try context.tensor("value")).bytes);

    if (context.has("sparse_value")) {
        return @memcpy(output.bytes, (try context.tensor("sparse_value")).bytes);
    }

    switch (output.data_type) {
        .float => if (context.has("value_floats")) {
            @memcpy(output.items(f32), try context.floats("value_floats", &.{}));
        } else {
            output.items(f32)[0] = try context.float("value_float", 0);
        },
        .int64 => if (context.has("value_ints")) {
            @memcpy(output.items(i64), try context.ints("value_ints", &.{}));
        } else {
            output.items(i64)[0] = try context.int("value_int", 0);
        },
        .string => if (context.has("value_strings")) {
            @memcpy(output.items([]const u8), try context.strings("value_strings", &.{}));
        } else {
            const text = try context.string(&.{ .name = "value_string", .default = "" });

            output.items([]const u8)[0] = text;
        },
        else => return error.AttributeInvalid,
    }
}

fn infer_reshape(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const source = try context_module.input(inputs, 0);
    const target = try (try context_module.input(inputs, 1)).known();
    const allow_zero = try context.int("allowzero", 0) != 0;

    var buffer: [Shape.rank_max]i64 = undefined;

    const requested = target.integers(&buffer) catch return error.ShapeInvalid;

    outputs[0].set(source.data_type, try reshape_resolve(&source.shape, requested, allow_zero));
}

pub fn reshape_resolve(input: *const Shape, requested: []const i64, allow_zero: bool) Error!Shape {
    assert(requested.len <= Shape.rank_max);
    assert(input.rank <= Shape.rank_max);

    var result: Shape = .{ .rank = @intCast(requested.len), .dimensions = @splat(0) };
    var inferred: ?u8 = null;
    var known: u64 = 1;

    for (requested, 0..) |dimension, index| {
        if (dimension < -1) return error.ShapeInvalid;

        if (dimension == -1) {
            if (inferred != null) return error.ShapeInvalid;

            inferred = @intCast(index);

            continue;
        }

        const copied = dimension == 0 and !allow_zero;

        if (copied) {
            if (index >= input.rank) return error.ShapeInvalid;
        }

        const resolved: u64 = if (copied) input.dimensions[index] else @intCast(dimension);

        result.dimensions[index] = resolved;
        known = std.math.mul(u64, known, resolved) catch return error.ShapeInvalid;
    }

    const total = input.count();

    if (inferred) |index| {
        if (known == 0) return error.ShapeInvalid;
        if (@rem(total, known) != 0) return error.ShapeInvalid;

        result.dimensions[index] = @divExact(total, known);
    } else {
        if (known != total) return error.ShapeInvalid;
    }

    assert(result.count() == total);
    assert(result.rank == requested.len);

    return result;
}

fn infer_flatten(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const source = try context_module.input(inputs, 0);
    const axis_attribute = try context.int("axis", 1);
    const axis = if (axis_attribute < 0) axis_attribute +| source.shape.rank else axis_attribute;

    if (axis < 0) return error.AttributeInvalid;
    if (axis > source.shape.rank) return error.AttributeInvalid;

    const split: u8 = @intCast(axis);

    var outer: u64 = 1;
    var inner: u64 = 1;

    for (source.shape.slice()[0..split]) |dimension| outer *= dimension;
    for (source.shape.slice()[split..]) |dimension| inner *= dimension;

    outputs[0].set(source.data_type, try Shape.init(&.{ outer, inner }));
}

fn axes_of(
    context: *const Context,
    inputs: []const Operand,
    buffer: *[Shape.rank_max]i64,
) Error!Axes {
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    if (context.opset < 13) {
        if (!context.has("axes")) return .absent;

        return .{ .values = try context.ints("axes", &.{}) };
    }

    const operand = context_module.input_optional(inputs, 1) orelse return .absent;
    const tensor = try operand.known();
    const values = tensor.integers(buffer) catch return error.ShapeInvalid;

    assert(values.len <= Shape.rank_max);

    return .{ .values = values };
}

fn infer_squeeze(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const source = try context_module.input(inputs, 0);

    var buffer: [Shape.rank_max]i64 = undefined;
    var remove: [Shape.rank_max]bool = @splat(false);

    switch (try axes_of(context, inputs, &buffer)) {
        .values => |axes| for (axes) |axis_attribute| {
            const axis = Shape.axis_normalize(source.shape.rank, axis_attribute) orelse
                return error.AttributeInvalid;

            if (source.shape.dimensions[axis] != 1) return error.ShapeInvalid;

            remove[axis] = true;
        },
        .absent => for (source.shape.slice(), 0..) |dimension, axis| {
            remove[axis] = dimension == 1;
        },
    }

    var result: Shape = .{ .rank = 0, .dimensions = @splat(0) };

    for (source.shape.slice(), 0..) |dimension, axis| {
        if (remove[axis]) continue;

        result.dimensions[result.rank] = dimension;
        result.rank += 1;
    }

    outputs[0].set(source.data_type, result);
}

fn infer_unsqueeze(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const source = try context_module.input(inputs, 0);

    var buffer: [Shape.rank_max]i64 = undefined;

    const axes = switch (try axes_of(context, inputs, &buffer)) {
        .values => |values| values,
        .absent => return error.AttributeInvalid,
    };

    const rank = source.shape.rank + axes.len;

    if (rank > Shape.rank_max) return error.RankExceeded;

    var inserted: [Shape.rank_max]bool = @splat(false);

    for (axes) |axis_attribute| {
        const axis = Shape.axis_normalize(@intCast(rank), axis_attribute) orelse
            return error.AttributeInvalid;

        if (inserted[axis]) return error.AttributeInvalid;

        inserted[axis] = true;
    }

    var result: Shape = .{ .rank = @intCast(rank), .dimensions = @splat(0) };
    var source_axis: u8 = 0;

    for (0..rank) |axis| {
        if (inserted[axis]) {
            result.dimensions[axis] = 1;
        } else {
            result.dimensions[axis] = source.shape.dimensions[source_axis];
            source_axis += 1;
        }
    }

    assert(source_axis == source.shape.rank);

    outputs[0].set(source.data_type, result);
}

fn permutation_of(context: *const Context, rank: u8) Error![Shape.rank_max]u8 {
    assert(rank <= Shape.rank_max);
    assert(context.opset >= 0);

    var result: [Shape.rank_max]u8 = @splat(0);
    var seen: [Shape.rank_max]bool = @splat(false);

    const requested: ?[]const i64 = if (context.has("perm"))
        try context.ints("perm", &.{})
    else
        null;

    if (requested) |values| {
        if (values.len != rank) return error.AttributeInvalid;
    }

    for (0..rank) |axis| {
        const chosen: i64 = if (requested) |values| values[axis] else @intCast(rank - 1 - axis);
        const normalized = Shape.axis_normalize(rank, chosen) orelse return error.AttributeInvalid;

        if (seen[normalized]) return error.AttributeInvalid;

        seen[normalized] = true;
        result[axis] = normalized;
    }

    assert(result[0] < @max(rank, 1));

    return result;
}

fn infer_transpose(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const source = try context_module.input(inputs, 0);
    const permutation = try permutation_of(context, source.shape.rank);

    var result: Shape = .{ .rank = source.shape.rank, .dimensions = @splat(0) };

    for (0..source.shape.rank) |axis| {
        result.dimensions[axis] = source.shape.dimensions[permutation[axis]];
    }

    outputs[0].set(source.data_type, result);
}

fn execute_transpose(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const source = try context_module.tensor_input(inputs, 0);
    const permutation = try permutation_of(context, source.shape.rank);
    const source_strides = source.shape.strides();

    var strides: [Shape.rank_max]u64 = @splat(0);

    for (0..source.shape.rank) |axis| strides[axis] = source_strides[permutation[axis]];

    copy_strided(source, output, &strides);
}

pub fn copy_strided(
    source: *const Tensor,
    output: *Tensor,
    strides: *const [Shape.rank_max]u64,
) void {
    assert(source.data_type == output.data_type);
    assert(offset_last(&output.shape, strides) < @max(source.count(), 1));

    const size = output.data_type.size();
    const count = output.count();

    var walker: broadcast.Walker = .strided(&output.shape, &.{strides.*});

    for (0..@intCast(count)) |index| {
        const offset: usize = @intCast(walker.offsets[0]);

        @memcpy(output.bytes[index * size ..][0..size], source.bytes[offset * size ..][0..size]);
        walker.step();
    }
}

fn offset_last(shape: *const Shape, strides: *const [Shape.rank_max]u64) u64 {
    assert(shape.rank <= Shape.rank_max);

    var result: u64 = 0;

    for (shape.slice(), strides[0..shape.rank]) |dimension, stride| {
        if (dimension == 0) return 0;

        result += (dimension - 1) * stride;
    }

    assert(result < Shape.count_max);

    return result;
}

fn infer_concatenate(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const first = try context_module.input(inputs, 0);
    const axis = Shape.axis_normalize(first.shape.rank, try context.int_required("axis")) orelse
        return error.AttributeInvalid;

    var result = first.shape;

    result.dimensions[axis] = 0;

    for (inputs, 0..) |_, index| {
        const operand = try context_module.input(inputs, @intCast(index));

        if (operand.data_type != first.data_type) return error.TypeUnsupported;
        if (operand.shape.rank != first.shape.rank) return error.ShapeInvalid;

        for (0..first.shape.rank) |dimension| {
            if (dimension == axis) continue;
            if (operand.shape.dimensions[dimension] != first.shape.dimensions[dimension]) {
                return error.ShapeInvalid;
            }
        }

        result.dimensions[axis] += operand.shape.dimensions[axis];
    }

    outputs[0].set(first.data_type, result);
}

fn execute_concatenate(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const axis = Shape.axis_normalize(output.shape.rank, try context.int_required("axis")) orelse
        return error.AttributeInvalid;

    var outer: u64 = 1;

    for (output.shape.slice()[0..axis]) |dimension| outer *= dimension;

    if (outer == 0) return;

    const output_bytes: u64 = output.bytes.len;
    const output_row = @divExact(output_bytes, outer);

    var position: u64 = 0;

    for (inputs, 0..) |_, index| {
        const operand = try context_module.tensor_input(inputs, @intCast(index));
        const row: u64 = @divExact(operand.bytes.len, outer);

        for (0..@intCast(outer)) |block| {
            const target_offset: usize = @intCast(block * output_row + position);
            const source_offset: usize = @intCast(block * row);

            @memcpy(
                output.bytes[target_offset..][0..@intCast(row)],
                operand.bytes[source_offset..][0..@intCast(row)],
            );
        }

        position += row;
    }

    assert(position == output_row);
}

fn infer_expand(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const source = try context_module.input(inputs, 0);
    const target = try (try context_module.input(inputs, 1)).known();

    var buffer: [Shape.rank_max]i64 = undefined;

    const requested = target.integers(&buffer) catch return error.ShapeInvalid;
    const shape = try Shape.from_signed(requested);

    outputs[0].set(source.data_type, try source.shape.broadcast(shape.slice()));
}

fn execute_expand(inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const source = try context_module.tensor_input(inputs, 0);
    const strides = source.shape.broadcast_strides(output.shape.slice());

    copy_strided(source, output, &strides);
}

fn infer_constant_of_shape(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const target = try (try context_module.input(inputs, 0)).known();

    var buffer: [Shape.rank_max]i64 = undefined;

    const requested = target.integers(&buffer) catch return error.ShapeInvalid;
    const data_type: DataType = if (context.has("value"))
        (try context.tensor("value")).data_type
    else
        .float;

    outputs[0].set(data_type, try Shape.from_signed(requested));
}

fn execute_constant_of_shape(context: *const Context, output: *Tensor) Error!void {
    assert(output.data_type != .undefined);
    assert(context.opset >= 0);

    if (!context.has("value")) return @memset(output.bytes, 0);

    const value = try context.tensor("value");

    if (value.count() != 1) return error.AttributeInvalid;

    assert(value.data_type == output.data_type);

    const size = output.data_type.size();

    for (0..@intCast(output.count())) |index| {
        @memcpy(output.bytes[index * size ..][0..size], value.bytes[0..size]);
    }
}

test "reshape_resolve infers one dimension and copies zeros" {
    const input = try Shape.init(&.{ 2, 3, 4 });
    const resolved = try reshape_resolve(&input, &.{ 0, -1 }, false);

    try std.testing.expectEqualSlices(u64, &.{ 2, 12 }, resolved.slice());
    try std.testing.expectError(error.ShapeInvalid, reshape_resolve(&input, &.{ 5, -1 }, false));
    try std.testing.expectError(error.ShapeInvalid, reshape_resolve(&input, &.{ -1, -1 }, false));
}

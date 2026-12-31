const std = @import("std");

const context_module = @import("context.zig");
const DataType = @import("../data_type.zig").DataType;
const Operator = @import("../operator.zig").Operator;
const Shape = @import("../shape.zig");
const Tensor = @import("../tensor.zig");
const value_module = @import("../value.zig");

const Context = context_module.Context;
const Error = context_module.Error;
const Operand = context_module.Operand;
const Output = context_module.Output;
const Sequence = value_module.Sequence;
const Value = value_module.Value;
const assert = std.debug.assert;

pub const operators = [_]Operator{
    .concatenate_from_sequence,
    .optional,
    .optional_get_element,
    .optional_has_element,
    .sequence_at,
    .sequence_construct,
    .sequence_empty,
    .sequence_erase,
    .sequence_insert,
    .sequence_length,
    .split_to_sequence,
};

const Block = struct {
    inner: u64,
    outer: u64,
};

const Split = struct {
    axis: u8,
    count: u32,
    keep: bool,
    lengths: [lengths_max]u64,
};

pub const lengths_max: u32 = 1 << 12;

pub fn infer(
    operator: Operator,
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    switch (operator) {
        .sequence_empty => outputs[0] = sequence_output(try element_type_of(context)),
        .sequence_construct => outputs[0] = try construct_output(inputs),
        .sequence_insert, .sequence_erase => {
            const sequence = try sequence_input(inputs, 0);

            outputs[0] = sequence_output(sequence.data_type);
        },
        .sequence_at => try infer_at(inputs, outputs),
        .sequence_length => outputs[0].set(.int64, Shape.scalar),
        .split_to_sequence => {
            const input = try context_module.input(inputs, 0);

            outputs[0] = sequence_output(input.data_type);
        },
        .concatenate_from_sequence => try infer_concatenate(context, inputs, outputs),
        .optional => infer_optional(context, inputs, outputs),
        .optional_has_element => outputs[0].set(.bool, Shape.scalar),
        .optional_get_element => try infer_get(inputs, outputs),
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

    switch (operator) {
        .sequence_empty => {
            const element_type = try element_type_of(context);

            outputs[0] = .{ .sequence = .of_tensors(element_type, &.{}) };
        },
        .sequence_construct => try execute_construct(context, inputs, outputs),
        .sequence_insert => try execute_insert(context, inputs, outputs),
        .sequence_erase => try execute_erase(context, inputs, outputs),
        .sequence_at => try execute_at(inputs, outputs),
        .sequence_length => {
            const sequence = try sequence_value(inputs, 0);

            const output = try context_module.tensor_output(outputs, 0);

            output.items(i64)[0] = @intCast(sequence.tensors.len);
        },
        .split_to_sequence => try execute_split(context, inputs, outputs),
        .concatenate_from_sequence => try execute_concatenate(context, inputs, outputs),
        .optional => outputs[0] = if (inputs.len > 0) inputs[0] else .absent,
        .optional_has_element => {
            const present = inputs.len > 0 and inputs[0] != .absent;

            (try context_module.tensor_output(outputs, 0)).items(bool)[0] = present;
        },
        .optional_get_element => try execute_get(inputs, outputs),
        else => unreachable,
    }
}

fn sequence_output(element_type: DataType) Output {
    assert(element_type != .undefined);

    return .{
        .data_type = element_type,
        .kind = .sequence,
        .sequence_count = 0,
        .shape = Shape.scalar,
    };
}

fn element_type_of(context: *const Context) Error!DataType {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 0);

    const raw = try context.int("dtype", @backingInt(DataType.float));
    const result = DataType.from_proto(raw) orelse return error.AttributeInvalid;

    if (result == .undefined) return error.AttributeInvalid;

    return result;
}

fn sequence_input(inputs: []const Operand, index: u32) Error!*const Operand {
    assert(inputs.len < std.math.maxInt(u32));
    assert(index < inputs.len);

    const operand = try context_module.input(inputs, index);

    if (operand.kind != .sequence) return error.InputInvalid;

    return operand;
}

fn sequence_value(inputs: []const Value, index: u32) Error!*const Sequence {
    assert(inputs.len < std.math.maxInt(u32));
    assert(index < std.math.maxInt(u32));

    if (index >= inputs.len) return error.InputMissing;

    return switch (inputs[index]) {
        .sequence => |*sequence| sequence,
        .absent => error.InputMissing,
        .map, .tensor => error.InputInvalid,
    };
}

fn construct_output(inputs: []const Operand) Error!Output {
    assert(inputs.len < std.math.maxInt(u32));

    const first = try context_module.input(inputs, 0);

    for (inputs) |*operand| {
        if (operand.kind != .tensor) return error.InputInvalid;
        if (operand.data_type != first.data_type) return error.TypeUnsupported;
    }

    return sequence_output(first.data_type);
}

fn position_of(tensor: ?*const Tensor, count: u32, insert: bool) Error!u32 {
    assert(count < Shape.count_max);
    if (tensor) |value| assert(value.data_type != .undefined);

    const limit: i64 = if (insert) count else @as(i64, count) - 1;
    const default: i64 = if (insert) count else @as(i64, count) - 1;
    const raw: i64 = if (tensor) |value|
        value.integer_scalar() orelse return error.ShapeInvalid
    else
        default;
    const shifted = if (raw < 0) raw + count else raw;

    if (shifted < 0) return error.ValueInvalid;
    if (shifted > limit) return error.ValueInvalid;

    const result: u32 = @intCast(shifted);

    assert(result <= count);

    return result;
}

fn infer_at(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const operand = try sequence_input(inputs, 0);
    const sequence = operand.sequence orelse return error.ShapeDeferred;
    const position_tensor = try (try context_module.input(inputs, 1)).known();
    const count: u32 = @intCast(sequence.tensors.len);
    const position = try position_of(position_tensor, count, false);
    const element = &sequence.tensors[position];

    outputs[0].set(element.data_type, element.shape);
}

fn execute_at(inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len >= 2);

    const sequence = try sequence_value(inputs, 0);
    const count: u32 = @intCast(sequence.tensors.len);
    const position = try position_of(try context_module.tensor_input(inputs, 1), count, false);
    const output = try context_module.tensor_output(outputs, 0);

    @memcpy(output.bytes, sequence.tensors[position].bytes);
}

fn execute_construct(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const tensors = try context.region_tensors(@intCast(inputs.len));

    for (tensors, 0..) |*target, index| {
        target.* = (try context_module.tensor_input(inputs, @intCast(index))).*;
    }

    outputs[0] = .{ .sequence = .of_tensors(tensors[0].data_type, tensors) };
}

fn execute_insert(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len >= 2);

    const sequence = try sequence_value(inputs, 0);
    const inserted = try context_module.tensor_input(inputs, 1);

    if (sequence.tensors.len > 0) {
        if (inserted.data_type != sequence.element_type) return error.TypeUnsupported;
    }

    const count: u32 = @intCast(sequence.tensors.len);
    const position_tensor = context_module.tensor_input_optional(inputs, 2);
    const position = try position_of(position_tensor, count, true);
    const tensors = try context.region_tensors(count + 1);

    @memcpy(tensors[0..position], sequence.tensors[0..position]);

    tensors[position] = inserted.*;

    @memcpy(tensors[position + 1 ..], sequence.tensors[position..]);

    outputs[0] = .{ .sequence = .of_tensors(inserted.data_type, tensors) };
}

fn execute_erase(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const sequence = try sequence_value(inputs, 0);
    const count: u32 = @intCast(sequence.tensors.len);

    if (count == 0) return error.ValueInvalid;

    const position_tensor = context_module.tensor_input_optional(inputs, 1);
    const position = try position_of(position_tensor, count, false);
    const tensors = try context.region_tensors(count - 1);

    @memcpy(tensors[0..position], sequence.tensors[0..position]);
    @memcpy(tensors[position..], sequence.tensors[position + 1 ..]);

    outputs[0] = .{ .sequence = .of_tensors(sequence.element_type, tensors) };
}

fn split_of(context: *const Context, input: *const Tensor, lengths: ?*const Tensor) Error!Split {
    assert(input.data_type != .undefined);
    assert(input.shape.rank <= Shape.rank_max);
    if (lengths) |value| assert(value.data_type != .undefined);

    const axis = Shape.axis_normalize(input.shape.rank, try context.int("axis", 0)) orelse
        return error.AttributeInvalid;
    const extent = input.shape.dimensions[axis];

    var result: Split = .{
        .axis = axis,
        .count = 0,
        .keep = try context.int("keepdims", 1) != 0,
        .lengths = undefined,
    };

    const chosen = lengths orelse {
        if (extent > lengths_max) return error.CapacityExceeded;

        result.count = @intCast(extent);
        @memset(result.lengths[0..result.count], 1);

        return result;
    };

    result.keep = true;

    try split_lengths(&result, .{ .lengths = chosen, .extent = extent });

    return result;
}

const Lengths = struct {
    extent: u64,
    lengths: *const Tensor,
};

fn split_lengths(split: *Split, source: Lengths) Error!void {
    assert(split.count == 0);
    assert(source.lengths.data_type != .undefined);

    if (source.lengths.shape.rank == 0) {
        const piece = source.lengths.integer_scalar() orelse return error.ShapeInvalid;

        if (piece <= 0) return error.ValueInvalid;

        const size: u64 = @intCast(piece);

        split.count = @intCast(@divFloor(source.extent + size - 1, size));

        if (split.count > lengths_max) return error.CapacityExceeded;

        for (split.lengths[0..split.count], 0..) |*length, index| {
            length.* = @min(size, source.extent - index * size);
        }

        return;
    }

    if (source.lengths.count() > lengths_max) return error.CapacityExceeded;

    var buffer: [lengths_max]i64 = undefined;

    const values = source.lengths.integers(&buffer) catch return error.TypeUnsupported;

    var total: u64 = 0;

    for (values, 0..) |value, index| {
        if (value < 0) return error.ValueInvalid;

        split.lengths[index] = @intCast(value);
        total += @intCast(value);
    }

    if (total != source.extent) return error.ValueInvalid;

    split.count = @intCast(values.len);
}

fn block_of(shape: *const Shape, axis: u8) Block {
    assert(axis < shape.rank);
    assert(shape.rank <= Shape.rank_max);

    var result: Block = .{ .inner = 1, .outer = 1 };

    for (shape.slice()[0..axis]) |dimension| result.outer *= dimension;
    for (shape.slice()[axis + 1 ..]) |dimension| result.inner *= dimension;

    assert(result.inner * result.outer * shape.dimensions[axis] == shape.count());

    return result;
}

fn execute_split(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const input = try context_module.tensor_input(inputs, 0);
    const split = try split_of(context, input, context_module.tensor_input_optional(inputs, 1));
    const tensors = try context.region_tensors(split.count);
    const block = block_of(&input.shape, split.axis);
    const size = input.data_type.size();
    const row = input.shape.dimensions[split.axis] * block.inner * size;

    var offset: u64 = 0;

    for (tensors, split.lengths[0..split.count]) |*target, length| {
        var shape = input.shape;

        shape.dimensions[split.axis] = length;
        target.* = try context.region_tensor(input.data_type, shape);

        const piece = length * block.inner * size;

        for (0..@intCast(block.outer)) |outer| {
            const source = outer * row + offset;
            const destination = outer * piece;

            @memcpy(
                target.bytes[@intCast(destination)..][0..@intCast(piece)],
                input.bytes[@intCast(source)..][0..@intCast(piece)],
            );
        }

        offset += piece;

        if (!split.keep) target.* = target.reshaped(try squeezed(&shape, split.axis));
    }

    outputs[0] = .{ .sequence = .of_tensors(input.data_type, tensors) };
}

fn squeezed(shape: *const Shape, axis: u8) Error!Shape {
    assert(axis < shape.rank);
    assert(shape.dimensions[axis] == 1);

    var result: Shape = .{ .rank = shape.rank - 1, .dimensions = @splat(0) };

    for (shape.slice(), 0..) |dimension, index| {
        if (index < axis) result.dimensions[index] = dimension;
        if (index > axis) result.dimensions[index - 1] = dimension;
    }

    assert(result.count() == shape.count());

    return result;
}

fn infer_concatenate(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const operand = try sequence_input(inputs, 0);
    const sequence = operand.sequence orelse return error.ShapeDeferred;

    if (sequence.tensors.len == 0) return error.ValueInvalid;

    const first = &sequence.tensors[0];
    const stacked = try context.int("new_axis", 0) != 0;
    const rank: u8 = if (stacked) first.shape.rank + 1 else first.shape.rank;
    const axis = Shape.axis_normalize(rank, try context.int_required("axis")) orelse
        return error.AttributeInvalid;

    var result = if (stacked) try unsqueezed(&first.shape, axis) else first.shape;

    result.dimensions[axis] = 0;

    for (sequence.tensors) |*tensor| {
        const compatibility: Compatibility = .{
            .axis = axis,
            .first = first,
            .stacked = stacked,
            .other = tensor,
        };

        if (!tensor_compatible(&compatibility)) return error.ShapeInvalid;

        result.dimensions[axis] += if (stacked) 1 else tensor.shape.dimensions[axis];
    }

    outputs[0].set(first.data_type, result);
}

const Compatibility = struct {
    axis: u8,
    first: *const Tensor,
    other: *const Tensor,
    stacked: bool,
};

fn tensor_compatible(compatibility: *const Compatibility) bool {
    assert(compatibility.first.data_type != .undefined);
    assert(compatibility.other.data_type != .undefined);

    const first = compatibility.first;
    const other = compatibility.other;

    if (first.data_type != other.data_type) return false;
    if (first.shape.rank != other.shape.rank) return false;

    for (0..first.shape.rank) |index| {
        const skipped = !compatibility.stacked and index == compatibility.axis;

        if (skipped) continue;
        if (first.shape.dimensions[index] != other.shape.dimensions[index]) return false;
    }

    return true;
}

fn unsqueezed(shape: *const Shape, axis: u8) Error!Shape {
    assert(axis <= shape.rank);
    assert(shape.rank <= Shape.rank_max);

    if (shape.rank == Shape.rank_max) return error.RankExceeded;

    var result: Shape = .{ .rank = shape.rank + 1, .dimensions = @splat(0) };

    for (0..result.rank) |index| {
        if (index < axis) result.dimensions[index] = shape.dimensions[index];
        if (index == axis) result.dimensions[index] = 1;
        if (index > axis) result.dimensions[index] = shape.dimensions[index - 1];
    }

    assert(result.count() == shape.count());

    return result;
}

fn execute_concatenate(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const sequence = try sequence_value(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const stacked = try context.int("new_axis", 0) != 0;
    const axis = Shape.axis_normalize(output.shape.rank, try context.int_required("axis")) orelse
        return error.AttributeInvalid;
    const block = block_of(&output.shape, axis);
    const size = output.data_type.size();
    const row = output.shape.dimensions[axis] * block.inner * size;

    var offset: u64 = 0;

    for (sequence.tensors) |*tensor| {
        const extent: u64 = if (stacked) 1 else tensor.shape.dimensions[axis];
        const piece = extent * block.inner * size;

        for (0..@intCast(block.outer)) |outer| {
            const destination = outer * row + offset;
            const source = outer * piece;

            @memcpy(
                output.bytes[@intCast(destination)..][0..@intCast(piece)],
                tensor.bytes[@intCast(source)..][0..@intCast(piece)],
            );
        }

        offset += piece;
    }

    assert(offset == row);
}

fn infer_optional(context: *const Context, inputs: []const Operand, outputs: []Output) void {
    assert(outputs.len > 0);
    assert(inputs.len <= 1);
    assert(context.node.operator.len > 0);

    const operand = context_module.input_optional(inputs, 0) orelse {
        outputs[0] = .unset;

        return;
    };

    outputs[0] = .{
        .data_type = operand.data_type,
        .kind = operand.kind,
        .sequence_count = 0,
        .shape = operand.shape,
    };
}

fn infer_get(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const operand = try context_module.input(inputs, 0);

    outputs[0] = .{
        .data_type = operand.data_type,
        .kind = operand.kind,
        .sequence_count = 0,
        .shape = operand.shape,
    };
}

fn execute_get(inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    switch (inputs[0]) {
        .absent => return error.InputMissing,
        .map, .sequence => outputs[0] = inputs[0],
        .tensor => |*tensor| {
            const output = try context_module.tensor_output(outputs, 0);

            @memcpy(output.bytes, tensor.bytes);
        },
    }
}

test "position_of wraps negative positions and bounds insertion at the end" {
    const position: ?*const Tensor = null;

    try std.testing.expectEqual(@as(u32, 2), try position_of(position, 2, true));
    try std.testing.expectEqual(@as(u32, 1), try position_of(position, 2, false));
    try std.testing.expectError(error.ValueInvalid, position_of(position, 0, false));
}

test "squeezed and unsqueezed are inverses on the chosen axis" {
    const shape = try Shape.init(&.{ 2, 3, 4 });
    const grown = try unsqueezed(&shape, 1);
    const restored = try squeezed(&grown, 1);

    try std.testing.expectEqualSlices(u64, &.{ 2, 1, 3, 4 }, grown.slice());
    try std.testing.expectEqualSlices(u64, shape.slice(), restored.slice());
}

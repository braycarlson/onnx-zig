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
const Scalar = cast.Scalar;
const assert = std.debug.assert;

pub const operators = [_]Operator{
    .center_crop_pad,
    .compress,
    .depth_to_space,
    .eye_like,
    .gather,
    .gather_elements,
    .gather_nd,
    .non_zero,
    .one_hot,
    .pad,
    .range,
    .reverse_sequence,
    .scatter,
    .scatter_elements,
    .scatter_nd,
    .slice,
    .space_to_depth,
    .split,
    .tensor_scatter,
    .tile,
    .triangular,
};

const element_bytes_max = 16;
const pads_max = 2 * Shape.rank_max;
const splits_max = 256;

const Buffer = [element_bytes_max]u8;
const Strides = [Shape.rank_max]u64;

const Reduction = enum {
    none,
    add,
    multiply,
    maximum,
    minimum,
};

const PadMode = enum {
    constant,
    edge,
    reflect,
    wrap,
};

const Coordinates = struct {
    dimensions: [Shape.rank_max]u64,
    index: [Shape.rank_max]u64,
    rank: u8,

    fn init(shape: *const Shape) Coordinates {
        assert(shape.rank <= Shape.rank_max);

        const result: Coordinates = .{
            .dimensions = shape.dimensions,
            .index = @splat(0),
            .rank = shape.rank,
        };

        assert(result.rank == shape.rank);

        return result;
    }

    fn step(coordinates: *Coordinates) void {
        assert(coordinates.rank <= Shape.rank_max);
        assert(coordinates.index[0] <= coordinates.dimensions[0]);

        for (0..coordinates.rank) |reverse| {
            const axis = coordinates.rank - 1 - reverse;

            coordinates.index[axis] += 1;

            if (coordinates.index[axis] < coordinates.dimensions[axis]) return;

            coordinates.index[axis] = 0;
        }
    }

    fn offset(coordinates: *const Coordinates, strides: *const Strides) u64 {
        assert(coordinates.rank <= Shape.rank_max);
        assert(strides.len == Shape.rank_max);

        var result: u64 = 0;

        for (0..coordinates.rank) |axis| {
            result += coordinates.index[axis] * strides[axis];
        }

        assert(coordinates.rank > 0 or result == 0);

        return result;
    }
};

const Span = struct {
    count: u64,
    start: u64,
};

const Combination = struct {
    reduction: Reduction,
    source: u64,
    target: u64,
};

const SliceRequest = struct {
    axes: ?[]const i64,
    ends: []const i64,
    starts: []const i64,
    steps: ?[]const i64,
};

const Slicing = struct {
    shape: Shape,
    starts: [Shape.rank_max]i64,
    steps: [Shape.rank_max]i64,
};

const SliceAxis = struct {
    dimension: u64,
    end: i64,
    start: i64,
    step: i64,
};

const SliceBounds = struct {
    count: u64,
    start: i64,
};

const PadRequest = struct {
    axes: ?[]const i64,
    mode: PadMode,
    pads: []const i64,
};

const Padding = struct {
    begins: [Shape.rank_max]i64,
    mode: PadMode,
    shape: Shape,
};

const Placement = struct {
    dimension: u64,
    position: i64,
};

const RangeRequest = struct {
    delta: Scalar,
    limit: Scalar,
    start: Scalar,
};

const View = struct {
    permutation: [6]u8,
    shape: Shape,
};

const GatherShapes = struct {
    data: *const Shape,
    indices: *const Shape,
};

const Blocks = struct {
    inner: u64,
    outer: u64,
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

    switch (operator) {
        .gather => try infer_gather(context, inputs, outputs),
        .gather_elements => try infer_gather_elements(context, inputs, outputs),
        .gather_nd => try infer_gather_nd(context, inputs, outputs),
        .scatter, .scatter_elements => try infer_scatter_elements(context, inputs, outputs),
        .scatter_nd => try infer_scatter_nd(inputs, outputs),
        .tensor_scatter => try infer_tensor_scatter(context, inputs, outputs),
        .slice => try infer_slice(context, inputs, outputs),
        .split => try infer_split(context, inputs, outputs),
        .pad => try infer_pad(context, inputs, outputs),
        .tile => try infer_tile(inputs, outputs),
        .range => try infer_range(inputs, outputs),
        .one_hot => try infer_one_hot(context, inputs, outputs),
        .triangular => try infer_triangular(inputs, outputs),
        .eye_like => try infer_eye_like(context, inputs, outputs),
        .non_zero => try infer_non_zero(inputs, outputs),
        .compress => try infer_compress(context, inputs, outputs),
        .reverse_sequence => try infer_reverse_sequence(context, inputs, outputs),
        .center_crop_pad => try infer_center_crop_pad(context, inputs, outputs),
        .depth_to_space => try infer_depth_to_space(context, inputs, outputs),
        .space_to_depth => try infer_space_to_depth(context, inputs, outputs),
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

    if (operator == .split) return execute_split(context, inputs, outputs);

    const output = try context_module.tensor_output(outputs, 0);

    switch (operator) {
        .gather => try execute_gather(context, inputs, output),
        .gather_elements => try execute_gather_elements(context, inputs, output),
        .gather_nd => try execute_gather_nd(context, inputs, output),
        .scatter, .scatter_elements => try execute_scatter_elements(context, inputs, output),
        .scatter_nd => try execute_scatter_nd(context, inputs, output),
        .tensor_scatter => try execute_tensor_scatter(context, inputs, output),
        .slice => try execute_slice(context, inputs, output),
        .pad => try execute_pad(context, inputs, output),
        .tile => try execute_tile(inputs, output),
        .range => try execute_range(inputs, output),
        .one_hot => try execute_one_hot(context, inputs, output),
        .triangular => try execute_triangular(context, inputs, output),
        .eye_like => try execute_eye_like(context, output),
        .non_zero => try execute_non_zero(inputs, output),
        .compress => try execute_compress(context, inputs, output),
        .reverse_sequence => try execute_reverse_sequence(context, inputs, output),
        .center_crop_pad => try execute_center_crop_pad(inputs, output),
        .depth_to_space => try execute_depth_to_space(context, inputs, output),
        .space_to_depth => try execute_space_to_depth(context, inputs, output),
        else => unreachable,
    }
}

fn element_bytes(tensor: *const Tensor, index: u64) []u8 {
    assert(tensor.data_type != .undefined);
    assert(index < tensor.shape.count());

    const size = tensor.data_type.size();

    return tensor.bytes[index * size ..][0..size];
}

fn elements_bytes(tensor: *const Tensor, span: Span) []u8 {
    assert(tensor.data_type != .undefined);
    assert(span.start + span.count <= tensor.shape.count());

    const size = tensor.data_type.size();

    return tensor.bytes[span.start * size ..][0 .. span.count * size];
}

fn zero_bytes(data_type: DataType, buffer: *align(Tensor.alignment_bytes) Buffer) []const u8 {
    assert(data_type != .undefined);
    assert(data_type.size() <= buffer.len);

    @memset(buffer, 0);

    if (data_type == .string) std.mem.bytesAsValue([]const u8, buffer[0..16]).* = "";

    return buffer[0..data_type.size()];
}

fn product(dimensions: []const u64) u64 {
    assert(dimensions.len <= Shape.rank_max);

    var result: u64 = 1;

    for (dimensions) |dimension| result *= dimension;

    assert(dimensions.len > 0 or result == 1);

    return result;
}

fn blocks_around(shape: *const Shape, axis: u8) Blocks {
    assert(shape.rank <= Shape.rank_max);
    assert(axis < shape.rank);

    const result: Blocks = .{
        .inner = product(shape.slice()[axis + 1 ..]),
        .outer = product(shape.slice()[0..axis]),
    };

    assert(result.inner * result.outer * shape.dimensions[axis] == shape.count());

    return result;
}

fn shape_join(parts: []const []const u64) Error!Shape {
    assert(parts.len > 0);
    assert(parts.len <= 4);

    var dimensions: [Shape.rank_max]u64 = @splat(0);
    var rank: u32 = 0;

    for (parts) |part| {
        if (rank + part.len > Shape.rank_max) return error.RankExceeded;

        @memcpy(dimensions[rank..][0..part.len], part);
        rank += @intCast(part.len);
    }

    return Shape.init(dimensions[0..rank]);
}

fn axis_of(rank: u8, axis: i64) Error!u8 {
    assert(rank <= Shape.rank_max);
    assert(axis > std.math.minInt(i64));

    return Shape.axis_normalize(rank, axis) orelse error.AttributeInvalid;
}

fn index_type_check(data_type: DataType) Error!void {
    assert(data_type != .undefined);
    assert(data_type.size() > 0);

    switch (data_type) {
        .int32, .int64 => {},
        else => return error.TypeUnsupported,
    }
}

fn index_load(tensor: *const Tensor, index: u64) Error!i64 {
    assert(tensor.data_type != .undefined);
    assert(index < tensor.shape.count());

    return switch (tensor.data_type) {
        .int64 => tensor.items(i64)[index],
        .int32 => tensor.items(i32)[index],
        else => error.TypeUnsupported,
    };
}

fn index_wrap(placement: Placement) Error!u64 {
    assert(placement.dimension <= Shape.count_max);
    assert(placement.position > std.math.minInt(i64) or placement.dimension == 0);

    const dimension: i64 = @intCast(placement.dimension);
    const shift: i64 = if (placement.position < 0) dimension else 0;
    const wrapped = placement.position +| shift;

    if (wrapped < 0) return error.ValueInvalid;
    if (wrapped >= dimension) return error.ValueInvalid;

    const result: u64 = @intCast(wrapped);

    assert(result < placement.dimension);

    return result;
}

fn tensor_integers(tensor: *const Tensor, buffer: []i64) Error![]const i64 {
    assert(buffer.len > 0);
    assert(tensor.data_type != .undefined);

    const result = tensor.integers(buffer) catch |err| switch (err) {
        error.TypeInvalid => return error.TypeUnsupported,
        error.RankExceeded => return error.InputInvalid,
    };

    assert(result.len == tensor.count());

    return result;
}

fn element_integer(tensor: *const Tensor, index: u64) Error!i64 {
    assert(tensor.data_type != .undefined);
    assert(index < tensor.shape.count());

    const scalar = try cast.load(tensor, index);

    const result: i64 = switch (scalar) {
        .signed => |value| value,
        .unsigned => |value| std.math.cast(i64, value) orelse return error.ValueInvalid,
        .float => |value| float: {
            if (!std.math.isFinite(value)) return error.ValueInvalid;
            if (@abs(value) > 0x1p62) return error.ValueInvalid;

            break :float @intFromFloat(@trunc(value));
        },
    };

    if (scalar == .signed) assert(result == scalar.signed);

    return result;
}

fn reduction_of(context: *const Context) Error!Reduction {
    assert(context.opset >= 0);
    assert(context.node.operator.len > 0);

    const name = try context.string(&.{ .default = "none", .name = "reduction" });

    if (std.mem.eql(u8, name, "none")) return .none;
    if (std.mem.eql(u8, name, "add")) return .add;
    if (std.mem.eql(u8, name, "mul")) return .multiply;
    if (std.mem.eql(u8, name, "max")) return .maximum;
    if (std.mem.eql(u8, name, "min")) return .minimum;

    return error.AttributeInvalid;
}

fn scalar_reduce(reduction: Reduction, pair: [2]Scalar) Scalar {
    assert(reduction != .none);
    assert(std.meta.activeTag(pair[0]) == std.meta.activeTag(pair[1]));

    switch (pair[0]) {
        inline else => |left, tag| {
            const right = @field(pair[1], @tagName(tag));
            const floating = tag == .float;

            const value = switch (reduction) {
                .none => unreachable,
                .add => if (floating) left + right else left +% right,
                .multiply => if (floating) left * right else left *% right,
                .maximum => @max(left, right),
                .minimum => @min(left, right),
            };

            return @unionInit(Scalar, @tagName(tag), value);
        },
    }
}

fn element_combine(
    output: *Tensor,
    updates: *const Tensor,
    combination: *const Combination,
) Error!void {
    assert(output.data_type == updates.data_type);
    assert(combination.target < output.shape.count());
    assert(combination.source < updates.shape.count());

    if (combination.reduction == .none) {
        const target = element_bytes(output, combination.target);

        return @memcpy(target, element_bytes(updates, combination.source));
    }

    const current = try cast.load(output, combination.target);
    const update = try cast.load(updates, combination.source);
    const reduced = scalar_reduce(combination.reduction, .{ current, update });

    try cast.store(output, combination.target, reduced, false);
}

fn infer_gather(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);
    const indices = try context_module.input(inputs, 1);

    if (data.shape.rank == 0) return error.ShapeInvalid;

    try index_type_check(indices.data_type);

    const axis = try axis_of(data.shape.rank, try context.int("axis", 0));
    const dimensions = data.shape.slice();

    const shape = try shape_join(&.{
        dimensions[0..axis],
        indices.shape.slice(),
        dimensions[axis + 1 ..],
    });

    outputs[0].set(data.data_type, shape);
}

fn execute_gather(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);
    const indices = try context_module.tensor_input(inputs, 1);
    const axis = try axis_of(data.shape.rank, try context.int("axis", 0));
    const blocks = blocks_around(&data.shape, axis);
    const dimension = data.shape.dimensions[axis];
    const count = indices.count();

    for (0..blocks.outer) |outer| {
        for (0..count) |position| {
            const raw = try index_load(indices, position);
            const index = try index_wrap(.{ .dimension = dimension, .position = raw });
            const target_index = outer * count + position;
            const source_index = outer * dimension + index;
            const target: Span = .{ .count = blocks.inner, .start = target_index * blocks.inner };
            const source: Span = .{ .count = blocks.inner, .start = source_index * blocks.inner };

            @memcpy(elements_bytes(output, target), elements_bytes(data, source));
        }
    }
}

fn infer_gather_elements(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);
    const indices = try context_module.input(inputs, 1);

    try index_type_check(indices.data_type);

    if (data.shape.rank != indices.shape.rank) return error.ShapeInvalid;
    if (data.shape.rank == 0) return error.ShapeInvalid;

    const axis = try axis_of(data.shape.rank, try context.int("axis", 0));

    for (indices.shape.slice(), data.shape.slice(), 0..) |extent, bound, dimension| {
        if (dimension == axis) continue;
        if (extent > bound) return error.ShapeInvalid;
    }

    outputs[0].set(data.data_type, indices.shape);
}

fn execute_gather_elements(
    context: *const Context,
    inputs: []const Value,
    output: *Tensor,
) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);
    const indices = try context_module.tensor_input(inputs, 1);
    const axis = try axis_of(data.shape.rank, try context.int("axis", 0));
    const strides = data.shape.strides();

    var coordinates: Coordinates = .init(&indices.shape);

    for (0..indices.count()) |position| {
        const raw = try index_load(indices, position);
        const dimension = data.shape.dimensions[axis];
        const index = try index_wrap(.{ .dimension = dimension, .position = raw });
        const base = coordinates.offset(&strides) + index * strides[axis];
        const source = base - coordinates.index[axis] * strides[axis];

        @memcpy(element_bytes(output, position), element_bytes(data, source));
        coordinates.step();
    }
}

fn gather_nd_batch(context: *const Context, shapes: GatherShapes) Error!u8 {
    assert(shapes.data.rank <= Shape.rank_max);
    assert(shapes.indices.rank <= Shape.rank_max);
    assert(context.opset >= 0);

    const data = shapes.data;
    const indices = shapes.indices;

    const batch = try context.int("batch_dims", 0);

    if (batch < 0) return error.AttributeInvalid;
    if (batch >= data.rank) return error.AttributeInvalid;
    if (batch >= indices.rank) return error.AttributeInvalid;

    const result: u8 = @intCast(batch);

    for (0..result) |axis| {
        if (data.dimensions[axis] != indices.dimensions[axis]) return error.ShapeInvalid;
    }

    const depth = indices.dimensions[indices.rank - 1];

    if (depth + result > data.rank) return error.ShapeInvalid;

    assert(result < indices.rank);

    return result;
}

fn infer_gather_nd(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);
    const indices = try context_module.input(inputs, 1);

    try index_type_check(indices.data_type);

    if (indices.shape.rank == 0) return error.ShapeInvalid;

    const batch = try gather_nd_batch(context, .{ .data = &data.shape, .indices = &indices.shape });
    const depth = indices.shape.dimensions[indices.shape.rank - 1];
    const leading = indices.shape.slice()[0 .. indices.shape.rank - 1];
    const trailing = data.shape.slice()[batch + depth ..];

    outputs[0].set(data.data_type, try shape_join(&.{ leading, trailing }));
}

fn execute_gather_nd(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);
    const indices = try context_module.tensor_input(inputs, 1);
    const batch = try gather_nd_batch(context, .{ .data = &data.shape, .indices = &indices.shape });
    const depth = indices.shape.dimensions[indices.shape.rank - 1];
    const batches = product(indices.shape.slice()[0..batch]);
    const tuples = product(indices.shape.slice()[batch .. indices.shape.rank - 1]);
    const batch_elements = product(data.shape.slice()[batch..]);
    const block = product(data.shape.slice()[batch + depth ..]);
    const strides = data.shape.strides();

    for (0..batches) |batch_index| {
        for (0..tuples) |tuple| {
            const tuple_index = batch_index * tuples + tuple;

            var source = batch_index * batch_elements;

            for (0..depth) |component| {
                const raw = try index_load(indices, tuple_index * depth + component);
                const dimension = data.shape.dimensions[batch + component];
                const index = try index_wrap(.{ .dimension = dimension, .position = raw });

                source += index * strides[batch + component];
            }

            const target: Span = .{ .count = block, .start = tuple_index * block };

            const span: Span = .{ .count = block, .start = source };

            @memcpy(elements_bytes(output, target), elements_bytes(data, span));
        }
    }
}

fn infer_scatter_elements(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);
    const indices = try context_module.input(inputs, 1);
    const updates = try context_module.input(inputs, 2);

    try index_type_check(indices.data_type);

    if (updates.data_type != data.data_type) return error.TypeUnsupported;
    if (data.shape.rank != indices.shape.rank) return error.ShapeInvalid;
    if (!updates.shape.equal(indices.shape.slice())) return error.ShapeInvalid;
    if (data.shape.rank == 0) return error.ShapeInvalid;

    _ = try axis_of(data.shape.rank, try context.int("axis", 0));
    _ = try reduction_of(context);

    outputs[0].set(data.data_type, data.shape);
}

fn execute_scatter_elements(
    context: *const Context,
    inputs: []const Value,
    output: *Tensor,
) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);
    const indices = try context_module.tensor_input(inputs, 1);
    const updates = try context_module.tensor_input(inputs, 2);
    const axis = try axis_of(data.shape.rank, try context.int("axis", 0));
    const reduction = try reduction_of(context);
    const strides = data.shape.strides();

    @memcpy(output.bytes, data.bytes);

    var coordinates: Coordinates = .init(&indices.shape);

    for (0..indices.count()) |position| {
        const raw = try index_load(indices, position);
        const dimension = data.shape.dimensions[axis];
        const index = try index_wrap(.{ .dimension = dimension, .position = raw });
        const base = coordinates.offset(&strides) + index * strides[axis];
        const target = base - coordinates.index[axis] * strides[axis];

        try element_combine(output, updates, &.{
            .reduction = reduction,
            .source = position,
            .target = target,
        });

        coordinates.step();
    }
}

fn infer_scatter_nd(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const data = try context_module.input(inputs, 0);
    const indices = try context_module.input(inputs, 1);
    const updates = try context_module.input(inputs, 2);

    try index_type_check(indices.data_type);

    if (updates.data_type != data.data_type) return error.TypeUnsupported;
    if (indices.shape.rank == 0) return error.ShapeInvalid;

    const depth = indices.shape.dimensions[indices.shape.rank - 1];

    if (depth > data.shape.rank) return error.ShapeInvalid;

    const expected = try shape_join(&.{
        indices.shape.slice()[0 .. indices.shape.rank - 1],
        data.shape.slice()[depth..],
    });

    if (!updates.shape.equal(expected.slice())) return error.ShapeInvalid;

    outputs[0].set(data.data_type, data.shape);
}

fn execute_scatter_nd(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);
    const indices = try context_module.tensor_input(inputs, 1);
    const updates = try context_module.tensor_input(inputs, 2);
    const reduction = try reduction_of(context);
    const depth = indices.shape.dimensions[indices.shape.rank - 1];
    const tuples = product(indices.shape.slice()[0 .. indices.shape.rank - 1]);
    const block = product(data.shape.slice()[depth..]);
    const strides = data.shape.strides();

    @memcpy(output.bytes, data.bytes);

    for (0..tuples) |tuple| {
        var target: u64 = 0;

        for (0..depth) |component| {
            const raw = try index_load(indices, tuple * depth + component);
            const dimension = data.shape.dimensions[component];

            const index = try index_wrap(.{ .dimension = dimension, .position = raw });

            target += index * strides[component];
        }

        for (0..block) |element| {
            try element_combine(output, updates, &.{
                .reduction = reduction,
                .source = tuple * block + element,
                .target = target + element,
            });
        }
    }
}

fn tensor_scatter_axis(context: *const Context, rank: u8) Error!u8 {
    assert(rank <= Shape.rank_max);
    assert(context.opset >= 0);

    const result = try axis_of(rank, try context.int("axis", -2));

    if (result == 0) return error.AttributeInvalid;

    return result;
}

fn tensor_scatter_circular(context: *const Context) Error!bool {
    assert(context.opset >= 0);
    assert(context.node.operator.len > 0);

    const mode = try context.string(&.{ .default = "linear", .name = "mode" });

    if (std.mem.eql(u8, mode, "linear")) return false;
    if (std.mem.eql(u8, mode, "circular")) return true;

    return error.AttributeInvalid;
}

fn infer_tensor_scatter(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const cache = try context_module.input(inputs, 0);
    const update = try context_module.input(inputs, 1);
    const axis = try tensor_scatter_axis(context, cache.shape.rank);

    if (update.data_type != cache.data_type) return error.TypeUnsupported;
    if (update.shape.rank != cache.shape.rank) return error.ShapeInvalid;

    for (update.shape.slice(), cache.shape.slice(), 0..) |update_size, cache_size, dimension| {
        if (dimension == axis) {
            if (update_size > cache_size) return error.ShapeInvalid;

            continue;
        }

        if (update_size != cache_size) return error.ShapeInvalid;
    }

    if (context_module.input_optional(inputs, 2)) |write_indices| {
        try index_type_check(write_indices.data_type);

        if (cache.shape.rank == 0) return error.ShapeInvalid;
        if (write_indices.shape.count() != cache.shape.dimensions[0]) return error.ShapeInvalid;
    }

    _ = try tensor_scatter_circular(context);

    outputs[0].set(cache.data_type, cache.shape);
}

fn execute_tensor_scatter(
    context: *const Context,
    inputs: []const Value,
    output: *Tensor,
) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const cache = try context_module.tensor_input(inputs, 0);
    const update = try context_module.tensor_input(inputs, 1);
    const write_indices = context_module.tensor_input_optional(inputs, 2);
    const axis = try tensor_scatter_axis(context, cache.shape.rank);
    const circular = try tensor_scatter_circular(context);
    const blocks = blocks_around(&cache.shape, axis);
    const capacity = cache.shape.dimensions[axis];
    const length = update.shape.dimensions[axis];
    const per_batch = product(cache.shape.slice()[1..axis]);

    @memcpy(output.bytes, cache.bytes);

    for (0..blocks.outer) |outer| {
        const batch = @divFloor(outer, per_batch);
        const start: i64 = if (write_indices) |tensor| try index_load(tensor, batch) else 0;

        if (start < 0) return error.ValueInvalid;

        for (0..length) |sequence| {
            const raw: u64 = @as(u64, @intCast(start)) + sequence;
            const position = if (circular) @mod(raw, capacity) else raw;

            if (position >= capacity) return error.ValueInvalid;

            const target_index = outer * capacity + position;
            const source_index = outer * length + sequence;
            const target: Span = .{ .count = blocks.inner, .start = target_index * blocks.inner };
            const source: Span = .{ .count = blocks.inner, .start = source_index * blocks.inner };

            @memcpy(elements_bytes(output, target), elements_bytes(update, source));
        }
    }
}

fn slice_bounds(axis: *const SliceAxis) SliceBounds {
    assert(axis.step != 0);
    assert(axis.dimension <= Shape.count_max);

    if (axis.dimension == 0) return .{ .count = 0, .start = 0 };

    const dimension: i64 = @intCast(axis.dimension);
    const start_wrapped = if (axis.start < 0) axis.start +| dimension else axis.start;
    const end_wrapped = if (axis.end < 0) axis.end +| dimension else axis.end;

    if (axis.step > 0) {
        const start = std.math.clamp(start_wrapped, 0, dimension);
        const end = std.math.clamp(end_wrapped, 0, dimension);

        if (end <= start) return .{ .count = 0, .start = start };

        return .{ .count = @intCast(1 + @divTrunc(end - start - 1, axis.step)), .start = start };
    }

    const start = std.math.clamp(start_wrapped, 0, dimension - 1);
    const end = std.math.clamp(end_wrapped, -1, dimension - 1);

    if (start <= end) return .{ .count = 0, .start = start };

    return .{ .count = @intCast(1 - @divTrunc(start - end - 1, axis.step)), .start = start };
}

fn slicing_resolve(shape: *const Shape, request: *const SliceRequest) Error!Slicing {
    assert(shape.rank <= Shape.rank_max);
    assert(request.starts.len < std.math.maxInt(u32));

    if (request.ends.len != request.starts.len) return error.InputInvalid;
    if (request.axes) |axes| if (axes.len != request.starts.len) return error.InputInvalid;
    if (request.steps) |steps| if (steps.len != request.starts.len) return error.InputInvalid;

    var result: Slicing = .{ .shape = shape.*, .starts = @splat(0), .steps = @splat(1) };
    var seen: [Shape.rank_max]bool = @splat(false);

    for (request.starts, request.ends, 0..) |start, end, position| {
        const requested: i64 = if (request.axes) |axes| axes[position] else @intCast(position);
        const axis = Shape.axis_normalize(shape.rank, requested) orelse return error.InputInvalid;
        const step: i64 = if (request.steps) |steps| steps[position] else 1;

        if (seen[axis]) return error.InputInvalid;
        if (step == 0) return error.InputInvalid;

        const bounds = slice_bounds(&.{
            .dimension = shape.dimensions[axis],
            .end = end,
            .start = start,
            .step = step,
        });

        seen[axis] = true;
        result.starts[axis] = bounds.start;
        result.steps[axis] = step;
        result.shape.dimensions[axis] = bounds.count;
    }

    assert(result.shape.count() <= shape.count());

    return result;
}

fn slice_request(
    context: *const Context,
    parameters: *const [4]?*const Tensor,
    buffers: *[4][Shape.rank_max]i64,
) Error!SliceRequest {
    assert(context.opset >= 0);
    assert(parameters.len == buffers.len);

    if (context.opset < 10) {
        if (!context.has("starts")) return error.AttributeInvalid;
        if (!context.has("ends")) return error.AttributeInvalid;

        return .{
            .axes = if (context.has("axes")) try context.ints("axes", &.{}) else null,
            .ends = try context.ints("ends", &.{}),
            .starts = try context.ints("starts", &.{}),
            .steps = null,
        };
    }

    var lists: [4]?[]const i64 = @splat(null);

    for (parameters, buffers, &lists) |parameter, *buffer, *list| {
        if (parameter) |tensor| list.* = try tensor_integers(tensor, buffer);
    }

    return .{
        .axes = lists[2],
        .ends = lists[1] orelse return error.InputMissing,
        .starts = lists[0] orelse return error.InputMissing,
        .steps = lists[3],
    };
}

fn infer_slice(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);

    var parameters: [4]?*const Tensor = @splat(null);
    var buffers: [4][Shape.rank_max]i64 = undefined;

    if (context.opset >= 10) {
        for (&parameters, 0..) |*parameter, slot| {
            const index: u32 = @intCast(slot + 1);
            const operand = context_module.input_optional(inputs, index) orelse continue;

            parameter.* = try operand.known();
        }
    }

    const request = try slice_request(context, &parameters, &buffers);
    const slicing = try slicing_resolve(&data.shape, &request);

    outputs[0].set(data.data_type, slicing.shape);
}

fn execute_slice(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);

    var parameters: [4]?*const Tensor = @splat(null);
    var buffers: [4][Shape.rank_max]i64 = undefined;

    if (context.opset >= 10) {
        for (&parameters, 0..) |*parameter, slot| {
            parameter.* = context_module.tensor_input_optional(inputs, @intCast(slot + 1));
        }
    }

    const request = try slice_request(context, &parameters, &buffers);
    const slicing = try slicing_resolve(&data.shape, &request);
    const strides = data.shape.strides();

    assert(output.shape.equal(slicing.shape.slice()));

    var base: i64 = 0;
    var deltas: [Shape.rank_max]i64 = @splat(0);

    for (0..data.shape.rank) |axis| {
        const stride: i64 = @intCast(strides[axis]);

        base +%= slicing.starts[axis] *% stride;
        deltas[axis] = slicing.steps[axis] *% stride;
    }

    var coordinates: Coordinates = .init(&output.shape);

    for (0..output.count()) |position| {
        var source = base;

        for (0..data.shape.rank) |axis| {
            source +%= @as(i64, @intCast(coordinates.index[axis])) *% deltas[axis];
        }

        @memcpy(element_bytes(output, position), element_bytes(data, @intCast(source)));
        coordinates.step();
    }
}

fn split_sizes(
    context: *const Context,
    inputs: []const Operand,
    buffer: *[splits_max]i64,
) Error![]const i64 {
    assert(inputs.len < std.math.maxInt(u32));
    assert(buffer.len == splits_max);

    if (context.opset < 13) return context.ints("split", &.{});

    const operand = context_module.input_optional(inputs, 1) orelse return &.{};

    return tensor_integers(try operand.known(), buffer);
}

fn infer_split(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);
    const axis = try axis_of(data.shape.rank, try context.int("axis", 0));
    const dimension = data.shape.dimensions[axis];

    var buffer: [splits_max]i64 = undefined;

    const sizes = try split_sizes(context, inputs, &buffer);

    if (sizes.len > 0) {
        if (sizes.len != outputs.len) return error.InputInvalid;

        var total: u64 = 0;

        for (sizes, outputs) |size, *output| {
            if (size < 0) return error.InputInvalid;

            var shape = data.shape;

            shape.dimensions[axis] = @intCast(size);
            total += @intCast(size);
            output.set(data.data_type, shape);
        }

        if (total != dimension) return error.InputInvalid;

        return;
    }

    const parts_requested = if (context.opset >= 18) try context.int("num_outputs", 0) else 0;
    const parts: u64 = if (parts_requested > 0) @intCast(parts_requested) else outputs.len;

    if (parts != outputs.len) return error.AttributeInvalid;

    const size = std.math.divCeil(u64, dimension, parts) catch return error.AttributeInvalid;

    if (size * (parts - 1) > dimension) return error.ShapeInvalid;

    for (outputs, 0..) |*output, part| {
        var shape = data.shape;

        shape.dimensions[axis] = if (part + 1 == parts) dimension - size * (parts - 1) else size;
        output.set(data.data_type, shape);
    }
}

fn execute_split(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const data = try context_module.tensor_input(inputs, 0);
    const axis = try axis_of(data.shape.rank, try context.int("axis", 0));
    const blocks = blocks_around(&data.shape, axis);
    const row = data.shape.dimensions[axis] * blocks.inner;

    var position: u64 = 0;

    for (0..outputs.len) |index| {
        const output = context_module.tensor_output_optional(outputs, @intCast(index));
        const part = if (output) |tensor| tensor.shape.dimensions[axis] * blocks.inner else 0;

        if (output) |tensor| {
            for (0..blocks.outer) |outer| {
                const target: Span = .{ .count = part, .start = outer * part };
                const source: Span = .{ .count = part, .start = outer * row + position };

                @memcpy(elements_bytes(tensor, target), elements_bytes(data, source));
            }
        }

        position += part;
    }

    assert(position <= row);
}

fn pad_mode(context: *const Context) Error!PadMode {
    assert(context.opset >= 0);
    assert(context.node.operator.len > 0);

    const name = try context.string(&.{ .default = "constant", .name = "mode" });

    if (std.mem.eql(u8, name, "constant")) return .constant;
    if (std.mem.eql(u8, name, "edge")) return .edge;
    if (std.mem.eql(u8, name, "reflect")) return .reflect;
    if (std.mem.eql(u8, name, "wrap")) return .wrap;

    return error.AttributeInvalid;
}

fn padding_resolve(shape: *const Shape, request: *const PadRequest) Error!Padding {
    assert(shape.rank <= Shape.rank_max);
    assert(request.pads.len < std.math.maxInt(u32));

    const count = if (request.axes) |axes| axes.len else shape.rank;

    if (request.pads.len != 2 * count) return error.InputInvalid;

    var result: Padding = .{ .begins = @splat(0), .mode = request.mode, .shape = shape.* };

    for (0..count) |position| {
        const requested: i64 = if (request.axes) |axes| axes[position] else @intCast(position);
        const axis = Shape.axis_normalize(shape.rank, requested) orelse return error.InputInvalid;
        const begin = request.pads[position];
        const end = request.pads[count + position];
        const dimension: i64 = @intCast(shape.dimensions[axis]);
        const resolved = dimension +| begin +| end;

        if (resolved < 0) return error.ShapeInvalid;

        if (request.mode != .constant) {
            if (dimension == 0) {
                if (resolved > 0) return error.ShapeInvalid;
            }
        }

        result.begins[axis] = begin;
        result.shape.dimensions[axis] = @intCast(resolved);
    }

    _ = try result.shape.count_checked();

    return result;
}

fn pad_request(
    context: *const Context,
    parameters: *const [2]?*const Tensor,
    buffers: *[2][pads_max]i64,
) Error!PadRequest {
    assert(context.opset >= 0);
    assert(parameters.len == buffers.len);

    const mode = try pad_mode(context);

    if (context.opset < 11) {
        const name = if (context.opset < 2) "paddings" else "pads";

        if (!context.has(name)) return error.AttributeInvalid;

        return .{ .axes = null, .mode = mode, .pads = try context.ints(name, &.{}) };
    }

    const pads = parameters[0] orelse return error.InputMissing;

    const axes: ?[]const i64 = if (parameters[1]) |tensor| axes: {
        break :axes try tensor_integers(tensor, &buffers[1]);
    } else null;

    return .{ .axes = axes, .mode = mode, .pads = try tensor_integers(pads, &buffers[0]) };
}

fn infer_pad(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);

    var parameters: [2]?*const Tensor = @splat(null);
    var buffers: [2][pads_max]i64 = undefined;

    if (context.opset >= 11) {
        for (&parameters, [2]u32{ 1, 3 }) |*parameter, slot| {
            const operand = context_module.input_optional(inputs, slot) orelse continue;

            parameter.* = try operand.known();
        }
    }

    if (context_module.input_optional(inputs, 2)) |constant| {
        if (constant.data_type != data.data_type) return error.TypeUnsupported;
    }

    const request = try pad_request(context, &parameters, &buffers);
    const padding = try padding_resolve(&data.shape, &request);

    outputs[0].set(data.data_type, padding.shape);
}

fn axis_map(mode: PadMode, placement: Placement) ?u64 {
    assert(placement.dimension <= Shape.count_max);
    assert(placement.position > std.math.minInt(i64));

    const dimension: i64 = @intCast(placement.dimension);

    if (dimension == 0) return null;

    const last = dimension - 1;
    const inside = std.math.clamp(placement.position, 0, last) == placement.position;

    const result: ?u64 = if (inside) @intCast(placement.position) else switch (mode) {
        .constant => null,
        .edge => @intCast(std.math.clamp(placement.position, 0, last)),
        .wrap => @intCast(@mod(placement.position, dimension)),
        .reflect => reflect: {
            if (last == 0) break :reflect 0;

            const folded = @mod(placement.position, 2 * last);

            break :reflect @intCast(if (folded > last) 2 * last - folded else folded);
        },
    };

    if (result) |value| assert(value < placement.dimension);

    return result;
}

fn pad_copy(
    source: *const Tensor,
    output: *Tensor,
    padding: *const Padding,
    constant: []const u8,
) void {
    assert(source.data_type == output.data_type);
    assert(output.shape.equal(padding.shape.slice()));
    assert(constant.len <= output.data_type.size());

    const strides = source.shape.strides();

    var coordinates: Coordinates = .init(&output.shape);

    outer: for (0..output.count()) |position| {
        defer coordinates.step();

        const target = element_bytes(output, position);

        var offset: u64 = 0;

        for (0..source.shape.rank) |axis| {
            const shifted = @as(i64, @intCast(coordinates.index[axis])) - padding.begins[axis];
            const dimension = source.shape.dimensions[axis];
            const placement: Placement = .{ .dimension = dimension, .position = shifted };

            const mapped = axis_map(padding.mode, placement) orelse {
                @memcpy(target, constant);

                continue :outer;
            };

            offset += mapped * strides[axis];
        }

        @memcpy(target, element_bytes(source, offset));
    }
}

fn pad_constant(
    context: *const Context,
    inputs: []const Value,
    output: *const Tensor,
    buffer: *align(Tensor.alignment_bytes) Buffer,
) Error![]const u8 {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);
    assert(context.opset >= 0);

    const result = zero_bytes(output.data_type, buffer);

    if (context.opset >= 11) {
        const constant = context_module.tensor_input_optional(inputs, 2) orelse return result;

        if (constant.count() > 0) @memcpy(buffer[0..result.len], element_bytes(constant, 0));

        return result;
    }

    const value = try context.float("value", 0);

    if (value == 0) return result;
    if (output.data_type == .string) return error.TypeUnsupported;

    var element: Tensor = .{
        .data_type = output.data_type,
        .shape = Shape.scalar,
        .bytes = buffer[0..result.len],
    };

    try cast.store(&element, 0, .{ .float = value }, false);

    return result;
}

fn execute_pad(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);

    var parameters: [2]?*const Tensor = @splat(null);
    var buffers: [2][pads_max]i64 = undefined;
    var constant_buffer: Buffer align(Tensor.alignment_bytes) = undefined;

    if (context.opset >= 11) {
        parameters[0] = context_module.tensor_input_optional(inputs, 1);
        parameters[1] = context_module.tensor_input_optional(inputs, 3);
    }

    const request = try pad_request(context, &parameters, &buffers);
    const padding = try padding_resolve(&data.shape, &request);
    const constant = try pad_constant(context, inputs, output, &constant_buffer);

    pad_copy(data, output, &padding, constant);
}

fn infer_tile(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const data = try context_module.input(inputs, 0);
    const repeats = try (try context_module.input(inputs, 1)).known();

    var buffer: [Shape.rank_max]i64 = undefined;

    const counts = try tensor_integers(repeats, &buffer);

    if (counts.len != data.shape.rank) return error.InputInvalid;

    var shape = data.shape;

    for (counts, 0..) |count, axis| {
        if (count < 0) return error.ValueInvalid;

        shape.dimensions[axis] *= @intCast(count);
    }

    _ = try shape.count_checked();

    outputs[0].set(data.data_type, shape);
}

fn execute_tile(inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);
    const padding: Padding = .{ .begins = @splat(0), .mode = .wrap, .shape = output.shape };

    pad_copy(data, output, &padding, &.{});
}

fn infer_center_crop_pad(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);
    const target = try (try context_module.input(inputs, 1)).known();

    var buffer: [Shape.rank_max]i64 = undefined;

    const sizes = try tensor_integers(target, &buffer);
    const axes: ?[]const i64 = if (context.has("axes")) try context.ints("axes", &.{}) else null;
    const count = if (axes) |values| values.len else data.shape.rank;

    if (sizes.len != count) return error.InputInvalid;

    var shape = data.shape;

    for (sizes, 0..) |size, position| {
        const requested: i64 = if (axes) |values| values[position] else @intCast(position);
        const axis = try axis_of(data.shape.rank, requested);

        if (size < 0) return error.ValueInvalid;

        shape.dimensions[axis] = @intCast(size);
    }

    _ = try shape.count_checked();

    outputs[0].set(data.data_type, shape);
}

fn execute_center_crop_pad(inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);

    if (data.shape.rank != output.shape.rank) return error.ShapeInvalid;

    var padding: Padding = .{ .begins = @splat(0), .mode = .constant, .shape = output.shape };
    var constant_buffer: Buffer align(Tensor.alignment_bytes) = undefined;

    for (0..data.shape.rank) |axis| {
        const source: i64 = @intCast(data.shape.dimensions[axis]);
        const target: i64 = @intCast(output.shape.dimensions[axis]);

        padding.begins[axis] = if (target >= source)
            @divFloor(target - source, 2)
        else
            -@divFloor(source - target, 2);
    }

    pad_copy(data, output, &padding, zero_bytes(output.data_type, &constant_buffer));
}

fn range_type_check(data_type: DataType) Error!void {
    assert(data_type != .undefined);
    assert(data_type.size() > 0);

    switch (data_type) {
        .float, .double, .int16, .int32, .int64 => {},
        else => return error.TypeUnsupported,
    }
}

fn range_count(request: RangeRequest) Error!u64 {
    assert(std.meta.activeTag(request.start) == std.meta.activeTag(request.limit));
    assert(std.meta.activeTag(request.start) == std.meta.activeTag(request.delta));

    const quotient: i128 = switch (request.start) {
        .float => |start| float: {
            const delta = request.delta.float;

            if (delta == 0) return error.ValueInvalid;

            const value = @ceil((request.limit.float - start) / delta);

            if (!std.math.isFinite(value)) return error.ValueInvalid;
            if (@abs(value) > Shape.count_max) return error.ShapeOverflow;

            break :float @intFromFloat(value);
        },
        .signed => |start| signed: {
            const delta = request.delta.signed;

            if (delta == 0) return error.ValueInvalid;

            const difference = @as(i128, start) - request.limit.signed;

            break :signed -@divFloor(difference, delta);
        },
        .unsigned => return error.TypeUnsupported,
    };

    if (quotient <= 0) return 0;
    if (quotient > Shape.count_max) return error.ShapeOverflow;

    const result: u64 = @intCast(quotient);

    assert(result > 0);

    return result;
}

fn range_request(tensors: *const [3]*const Tensor) Error!RangeRequest {
    assert(tensors[0].data_type == tensors[1].data_type);
    assert(tensors[0].data_type == tensors[2].data_type);

    for (tensors) |tensor| {
        if (tensor.count() != 1) return error.InputInvalid;
    }

    return .{
        .delta = try cast.load(tensors[2], 0),
        .limit = try cast.load(tensors[1], 0),
        .start = try cast.load(tensors[0], 0),
    };
}

fn infer_range(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const start = try context_module.input(inputs, 0);

    try range_type_check(start.data_type);

    for (1..3) |index| {
        const operand = try context_module.input(inputs, @intCast(index));

        if (operand.data_type != start.data_type) return error.TypeUnsupported;
    }

    const tensors: [3]*const Tensor = .{
        try start.known(),
        try (try context_module.input(inputs, 1)).known(),
        try (try context_module.input(inputs, 2)).known(),
    };

    const count = try range_count(try range_request(&tensors));

    outputs[0].set(start.data_type, try Shape.init(&.{count}));
}

fn execute_range(inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const tensors: [3]*const Tensor = .{
        try context_module.tensor_input(inputs, 0),
        try context_module.tensor_input(inputs, 1),
        try context_module.tensor_input(inputs, 2),
    };

    const request = try range_request(&tensors);

    assert(output.count() == try range_count(request));

    for (0..output.count()) |index| {
        const value: Scalar = switch (request.start) {
            .float => |start| .{
                .float = start + @as(f64, @floatFromInt(index)) * request.delta.float,
            },
            .signed => |start| .{
                .signed = start +% @as(i64, @intCast(index)) *% request.delta.signed,
            },
            .unsigned => return error.TypeUnsupported,
        };

        try cast.store(output, index, value, false);
    }
}

fn one_hot_axis(context: *const Context, rank: u8) Error!u8 {
    assert(rank <= Shape.rank_max);
    assert(context.opset >= 0);

    if (rank >= Shape.rank_max) return error.RankExceeded;

    const result = try axis_of(rank + 1, try context.int("axis", -1));

    assert(result <= rank);

    return result;
}

fn infer_one_hot(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const indices = try context_module.input(inputs, 0);
    const depth_tensor = try (try context_module.input(inputs, 1)).known();
    const values = try context_module.input(inputs, 2);

    if (values.shape.count() != 2) return error.InputInvalid;
    if (depth_tensor.count() != 1) return error.InputInvalid;

    const depth = try element_integer(depth_tensor, 0);

    if (depth <= 0) return error.ValueInvalid;

    const axis = try one_hot_axis(context, indices.shape.rank);
    const dimensions = indices.shape.slice();
    const depth_dimension: u64 = @intCast(depth);

    const shape = try shape_join(&.{
        dimensions[0..axis],
        &.{depth_dimension},
        dimensions[axis..],
    });

    outputs[0].set(values.data_type, shape);
}

fn execute_one_hot(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const indices = try context_module.tensor_input(inputs, 0);
    const values = try context_module.tensor_input(inputs, 2);
    const axis = try one_hot_axis(context, indices.shape.rank);
    const depth = output.shape.dimensions[axis];
    const outer = product(indices.shape.slice()[0..axis]);
    const inner = product(indices.shape.slice()[axis..]);
    const depth_signed: i64 = @intCast(depth);

    for (0..outer) |outer_index| {
        for (0..inner) |inner_index| {
            const raw = try element_integer(indices, outer_index * inner + inner_index);
            const resolved = if (raw < 0) raw + depth_signed else raw;

            for (0..depth) |depth_index| {
                const hot = resolved == @as(i64, @intCast(depth_index));
                const target = (outer_index * depth + depth_index) * inner + inner_index;

                @memcpy(element_bytes(output, target), element_bytes(values, @intFromBool(hot)));
            }
        }
    }
}

fn infer_triangular(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const data = try context_module.input(inputs, 0);

    if (data.shape.rank < 2) return error.ShapeInvalid;

    if (context_module.input_optional(inputs, 1)) |offset| {
        try index_type_check(offset.data_type);
    }

    outputs[0].set(data.data_type, data.shape);
}

fn execute_triangular(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);
    const offset_tensor = context_module.tensor_input_optional(inputs, 1);
    const offset: i64 = if (offset_tensor) |tensor| try index_load(tensor, 0) else 0;
    const upper = try context.int("upper", 1) != 0;
    const rows = data.shape.dimensions[data.shape.rank - 2];
    const columns = data.shape.dimensions[data.shape.rank - 1];

    var zero_buffer: Buffer align(Tensor.alignment_bytes) = undefined;

    const zero = zero_bytes(data.data_type, &zero_buffer);

    for (0..data.count()) |index| {
        const column: i64 = @intCast(@mod(index, columns));
        const row: i64 = @intCast(@mod(@divFloor(index, columns), rows));
        const difference = column - row;
        const kept = if (upper) difference >= offset else difference <= offset;
        const source = if (kept) element_bytes(data, index) else zero;

        @memcpy(element_bytes(output, index), source);
    }
}

fn infer_eye_like(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);

    if (data.shape.rank != 2) return error.ShapeInvalid;

    const data_type = if (context.has("dtype"))
        DataType.from_proto(try context.int("dtype", 0)) orelse return error.AttributeInvalid
    else
        data.data_type;

    if (data_type == .undefined) return error.AttributeInvalid;
    if (data_type == .string) return error.TypeUnsupported;

    outputs[0].set(data_type, data.shape);
}

fn execute_eye_like(context: *const Context, output: *Tensor) Error!void {
    assert(output.shape.rank == 2);
    assert(context.opset >= 0);

    const offset = try context.int("k", 0);
    const columns = output.shape.dimensions[1];

    for (0..output.count()) |index| {
        const column: i64 = @intCast(@mod(index, columns));
        const row: i64 = @intCast(@divFloor(index, columns));
        const diagonal = column - row == offset;

        try cast.store(output, index, .{ .unsigned = @intFromBool(diagonal) }, false);
    }
}

fn element_nonzero(tensor: *const Tensor, index: u64) Error!bool {
    assert(tensor.data_type != .undefined);
    assert(index < tensor.shape.count());

    if (tensor.data_type == .string) return tensor.items([]const u8)[index].len > 0;

    return switch (try cast.load(tensor, index)) {
        .float => |value| value != 0,
        .signed => |value| value != 0,
        .unsigned => |value| value != 0,
    };
}

fn nonzero_count(tensor: *const Tensor) Error!u64 {
    assert(tensor.data_type != .undefined);
    assert(tensor.shape.rank <= Shape.rank_max);

    var result: u64 = 0;

    for (0..tensor.count()) |index| {
        if (try element_nonzero(tensor, index)) result += 1;
    }

    assert(result <= tensor.count());

    return result;
}

fn infer_non_zero(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const data = try (try context_module.input(inputs, 0)).known();
    const count = try nonzero_count(data);

    outputs[0].set(.int64, try Shape.init(&.{ data.shape.rank, count }));
}

fn execute_non_zero(inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type == .int64);

    const data = try context_module.tensor_input(inputs, 0);
    const count = output.shape.dimensions[1];
    const target = output.items(i64);

    var coordinates: Coordinates = .init(&data.shape);
    var found: u64 = 0;

    for (0..data.count()) |index| {
        defer coordinates.step();

        if (!try element_nonzero(data, index)) continue;
        if (found >= count) return error.ValueInvalid;

        for (0..data.shape.rank) |axis| {
            target[axis * count + found] = @intCast(coordinates.index[axis]);
        }

        found += 1;
    }

    if (found != count) return error.ValueInvalid;
}

fn compress_selected(condition: *const Tensor, dimension: u64) Error!u64 {
    assert(condition.data_type != .undefined);
    assert(dimension <= Shape.count_max);

    if (condition.data_type != .bool) return error.TypeUnsupported;
    if (condition.shape.rank != 1) return error.ShapeInvalid;
    if (condition.count() > dimension) return error.ShapeInvalid;

    var result: u64 = 0;

    for (condition.items(bool)) |selected| result += @intFromBool(selected);

    assert(result <= dimension);

    return result;
}

fn infer_compress(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);
    const condition = try (try context_module.input(inputs, 1)).known();

    if (!context.has("axis")) {
        const selected = try compress_selected(condition, data.shape.count());

        return outputs[0].set(data.data_type, try Shape.init(&.{selected}));
    }

    const axis = try axis_of(data.shape.rank, try context.int("axis", 0));

    var shape = data.shape;

    shape.dimensions[axis] = try compress_selected(condition, data.shape.dimensions[axis]);
    outputs[0].set(data.data_type, shape);
}

fn execute_compress(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);
    const condition = try context_module.tensor_input(inputs, 1);
    const flattened = !context.has("axis");
    const axis: u8 = if (flattened) 0 else try axis_of(data.shape.rank, try context.int("axis", 0));
    const flat = try Shape.init(&.{data.count()});
    const shape = if (flattened) flat else data.shape;
    const blocks = blocks_around(&shape, axis);
    const dimension = shape.dimensions[axis];
    const selected = @divFloor(output.count(), @max(1, blocks.outer * blocks.inner));

    var written: u64 = 0;

    for (0..blocks.outer) |outer| {
        for (condition.items(bool), 0..) |chosen, index| {
            if (!chosen) continue;

            const target: Span = .{ .count = blocks.inner, .start = written * blocks.inner };
            const source_index = outer * dimension + index;
            const source: Span = .{ .count = blocks.inner, .start = source_index * blocks.inner };

            @memcpy(elements_bytes(output, target), elements_bytes(data, source));
            written += 1;
        }
    }

    assert(written == selected * blocks.outer);
}

fn reverse_sequence_axes(context: *const Context, rank: u8) Error![2]u8 {
    assert(rank <= Shape.rank_max);
    assert(context.opset >= 0);

    if (rank < 2) return error.ShapeInvalid;

    const batch = try context.int("batch_axis", 1);
    const time = try context.int("time_axis", 0);

    if (batch == time) return error.AttributeInvalid;
    if (batch < 0) return error.AttributeInvalid;
    if (batch > 1) return error.AttributeInvalid;
    if (time < 0) return error.AttributeInvalid;
    if (time > 1) return error.AttributeInvalid;

    return .{ @intCast(batch), @intCast(time) };
}

fn infer_reverse_sequence(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);
    const lengths = try context_module.input(inputs, 1);
    const axes = try reverse_sequence_axes(context, data.shape.rank);

    try index_type_check(lengths.data_type);

    if (!lengths.shape.equal(&.{data.shape.dimensions[axes[0]]})) return error.ShapeInvalid;

    outputs[0].set(data.data_type, data.shape);
}

fn execute_reverse_sequence(
    context: *const Context,
    inputs: []const Value,
    output: *Tensor,
) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);
    const lengths = try context_module.tensor_input(inputs, 1);
    const axes = try reverse_sequence_axes(context, data.shape.rank);
    const strides = data.shape.strides();
    const time_dimension = data.shape.dimensions[axes[1]];

    var coordinates: Coordinates = .init(&data.shape);

    for (0..data.count()) |index| {
        defer coordinates.step();

        const sequence_raw = try index_load(lengths, coordinates.index[axes[0]]);

        if (sequence_raw < 0) return error.ValueInvalid;
        if (sequence_raw > time_dimension) return error.ValueInvalid;

        const time = coordinates.index[axes[1]];
        const sequence_count: u64 = @intCast(sequence_raw);
        const reversed = if (time < sequence_count) sequence_count - 1 - time else time;
        const source = index + reversed * strides[axes[1]] - time * strides[axes[1]];

        @memcpy(element_bytes(output, index), element_bytes(data, source));
    }
}

fn view_copy(source: *const Tensor, output: *Tensor, view: *const View) void {
    assert(view.shape.rank == view.permutation.len);
    assert(view.shape.count() == source.shape.count());
    assert(output.shape.count() == source.shape.count());

    const strides_view = view.shape.strides();

    var strides: Strides = @splat(0);
    var permuted: Shape = .{ .rank = view.shape.rank, .dimensions = @splat(0) };

    for (view.permutation, 0..) |axis, position| {
        strides[position] = strides_view[axis];
        permuted.dimensions[position] = view.shape.dimensions[axis];
    }

    var walker: broadcast.Walker = .strided(&permuted, &.{strides});

    for (0..output.count()) |index| {
        @memcpy(element_bytes(output, index), element_bytes(source, walker.offsets[0]));
        walker.step();
    }
}

fn block_size(context: *const Context) Error!u64 {
    assert(context.opset >= 0);
    assert(context.node.operator.len > 0);

    const result = try context.int_required("blocksize");

    if (result <= 0) return error.AttributeInvalid;
    if (result > Shape.count_max) return error.AttributeInvalid;

    const size: u64 = @intCast(result);

    assert(size > 0);

    return size;
}

fn depth_to_space_column_first(context: *const Context) Error!bool {
    assert(context.opset >= 0);
    assert(context.node.operator.len > 0);

    const mode = try context.string(&.{ .default = "DCR", .name = "mode" });

    if (std.mem.eql(u8, mode, "DCR")) return false;
    if (std.mem.eql(u8, mode, "CRD")) return true;

    return error.AttributeInvalid;
}

fn infer_depth_to_space(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);
    const block = try block_size(context);

    _ = try depth_to_space_column_first(context);

    if (data.shape.rank != 4) return error.ShapeInvalid;
    if (@mod(data.shape.dimensions[1], block * block) != 0) return error.ShapeInvalid;

    const dimensions = data.shape.dimensions;

    const shape = try Shape.init(&.{
        dimensions[0],
        @divExact(dimensions[1], block * block),
        dimensions[2] * block,
        dimensions[3] * block,
    });

    outputs[0].set(data.data_type, shape);
}

fn execute_depth_to_space(
    context: *const Context,
    inputs: []const Value,
    output: *Tensor,
) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);
    const block = try block_size(context);
    const dimensions = data.shape.dimensions;
    const channels = @divExact(dimensions[1], block * block);

    const view: View = if (try depth_to_space_column_first(context)) .{
        .permutation = .{ 0, 1, 4, 2, 5, 3 },
        .shape = try Shape.init(&.{
            dimensions[0],
            channels,
            block,
            block,
            dimensions[2],
            dimensions[3],
        }),
    } else .{
        .permutation = .{ 0, 3, 4, 1, 5, 2 },
        .shape = try Shape.init(&.{
            dimensions[0],
            block,
            block,
            channels,
            dimensions[2],
            dimensions[3],
        }),
    };

    view_copy(data, output, &view);
}

fn infer_space_to_depth(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);
    const block = try block_size(context);

    if (data.shape.rank != 4) return error.ShapeInvalid;
    if (@mod(data.shape.dimensions[2], block) != 0) return error.ShapeInvalid;
    if (@mod(data.shape.dimensions[3], block) != 0) return error.ShapeInvalid;

    const dimensions = data.shape.dimensions;

    const shape = try Shape.init(&.{
        dimensions[0],
        dimensions[1] * block * block,
        @divExact(dimensions[2], block),
        @divExact(dimensions[3], block),
    });

    outputs[0].set(data.data_type, shape);
}

fn execute_space_to_depth(
    context: *const Context,
    inputs: []const Value,
    output: *Tensor,
) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const data = try context_module.tensor_input(inputs, 0);
    const block = try block_size(context);
    const dimensions = data.shape.dimensions;

    const view: View = .{
        .permutation = .{ 0, 3, 5, 1, 2, 4 },
        .shape = try Shape.init(&.{
            dimensions[0],
            dimensions[1],
            @divExact(dimensions[2], block),
            block,
            @divExact(dimensions[3], block),
            block,
        }),
    };

    view_copy(data, output, &view);
}

test "slice_bounds clamps like numpy for both step signs" {
    const forward = slice_bounds(&.{ .dimension = 10, .end = 1000, .start = -3, .step = 1 });

    try std.testing.expectEqual(@as(u64, 3), forward.count);
    try std.testing.expectEqual(@as(i64, 7), forward.start);

    const backward = slice_bounds(&.{
        .dimension = 10,
        .end = std.math.minInt(i64) + 1,
        .start = 20,
        .step = -3,
    });

    try std.testing.expectEqual(@as(u64, 4), backward.count);
    try std.testing.expectEqual(@as(i64, 9), backward.start);
}

test "axis_map reflects, wraps, and clamps outside the source" {
    const placement: Placement = .{ .dimension = 3, .position = -4 };

    try std.testing.expectEqual(@as(?u64, 0), axis_map(.reflect, placement));
    try std.testing.expectEqual(@as(?u64, 2), axis_map(.wrap, placement));
    try std.testing.expectEqual(@as(?u64, 0), axis_map(.edge, placement));
    try std.testing.expectEqual(@as(?u64, null), axis_map(.constant, placement));
}

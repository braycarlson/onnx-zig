const std = @import("std");

const broadcast = @import("broadcast.zig");
const cast = @import("cast.zig");
const context_module = @import("context.zig");
const DataType = @import("../data_type.zig").DataType;
const Operator = @import("../operator.zig").Operator;
const quantization = @import("quantization.zig");
const Shape = @import("../shape.zig");
const Tensor = @import("../tensor.zig");
const Value = @import("../value.zig").Value;

const Context = context_module.Context;
const Error = context_module.Error;
const Operand = context_module.Operand;
const Output = context_module.Output;
const assert = std.debug.assert;

pub const operators = [_]Operator{
    .determinant,
    .einsum,
    .gemm,
    .matrix_multiply,
    .matrix_multiply_integer,
    .quantized_matrix_multiply,
};

const Geometry = struct {
    batch: Shape,
    columns: u64,
    depth: u64,
    left_batch: Shape,
    output: Shape,
    right_batch: Shape,
    rows: u64,
};

const Types = struct {
    left: DataType,
    right: DataType,
};

const Pair = struct {
    left: *const Shape,
    right: *const Shape,
};

const Layout = struct {
    left_depth_stride: u64,
    left_row_stride: u64,
    right_column_stride: u64,
    right_depth_stride: u64,
};

const Parameter = struct {
    batch: Shape,
    length: u64,
    stride: u64,
    tensor: ?*const Tensor,

    const none: Parameter = .{
        .batch = Shape.scalar,
        .length = 1,
        .stride = 0,
        .tensor = null,
    };
};

const ParameterKind = enum {
    column,
    row,
};

const Extent = struct {
    geometry: *const Geometry,
    kind: ParameterKind,
};

const Place = struct {
    offset: u64,
    position: u64,
};

const Equation = struct {
    contraction: [labels_max]u8,
    contraction_count: u8,
    counts: [labels_max]u8,
    input_count: u8,
    inputs: [einsum_inputs_max]Term,
    output: Term,
    sizes: [labels_max]u64,
};

const Term = struct {
    labels: [Shape.rank_max]u8,
    rank: u8,
};

const Tokens = struct {
    count: u8,
    ellipsis: ?u8,
    labels: [Shape.rank_max]u8,
};

const Range = struct {
    begin: u8,
    end: u8,
};

const Odometer = struct {
    index: [labels_max]u64,
    input_count: u8,
    offsets: [einsum_inputs_max]u64,
    position_count: u8,
    sizes: [labels_max]u64,
    strides: [einsum_inputs_max][labels_max]u64,

    fn step(odometer: *Odometer, range: Range) void {
        assert(range.begin <= range.end);
        assert(range.end <= odometer.position_count);

        var position: u32 = range.end;

        while (position > range.begin) {
            position -= 1;
            odometer.index[position] += 1;

            for (0..odometer.input_count) |slot| {
                odometer.offsets[slot] += odometer.strides[slot][position];
            }

            if (odometer.index[position] < odometer.sizes[position]) return;

            for (0..odometer.input_count) |slot| {
                const span = odometer.strides[slot][position] * odometer.sizes[position];

                odometer.offsets[slot] -= span;
            }

            odometer.index[position] = 0;
        }
    }
};

const einsum_inputs_max = 8;
const label_letters: u8 = 52;
const labels_max: u8 = label_letters + Shape.rank_max;
const slot_left = 0;
const slot_right = 1;
const slot_left_parameter = 2;
const slot_right_parameter = 3;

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
        .determinant => try infer_determinant(context, inputs, outputs),
        .einsum => try infer_einsum(context, inputs, outputs),
        .gemm => try infer_gemm(context, inputs, outputs),
        .matrix_multiply => try infer_matrix_multiply(context, inputs, outputs),
        .matrix_multiply_integer => try infer_integer(context, inputs, outputs),
        .quantized_matrix_multiply => try infer_quantized(context, inputs, outputs),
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

    switch (operator) {
        .determinant => try execute_determinant(context, inputs, outputs),
        .einsum => try execute_einsum(context, inputs, outputs),
        .gemm => try execute_gemm(context, inputs, outputs),
        .matrix_multiply => try execute_matrix_multiply(context, inputs, outputs),
        .matrix_multiply_integer => try execute_integer(context, inputs, outputs),
        .quantized_matrix_multiply => try execute_quantized(context, inputs, outputs),
        else => unreachable,
    }
}

fn AccumulatorType(comptime data_type: DataType) type {
    comptime assert(data_type != .undefined);

    return switch (data_type) {
        .float16, .bfloat16 => f32,
        .float8e4m3fn, .float8e4m3fnuz, .float8e5m2, .float8e5m2fnuz => f32,
        .int8, .int16 => i32,
        .uint8, .uint16 => u32,
        else => data_type.NativeType(),
    };
}

fn matrix_type(data_type: DataType) bool {
    assert(data_type != .undefined);

    const result = switch (data_type) {
        .float, .double, .float16, .bfloat16 => true,
        .int32, .int64, .uint32, .uint64 => true,
        else => false,
    };

    if (result) assert(data_type.size() >= 2);

    return result;
}

fn accumulator_size(data_type: DataType) Error!u64 {
    assert(data_type != .undefined);

    const result: u64 = switch (data_type) {
        inline .float, .double, .float16, .bfloat16, .int32, .int64, .uint32, .uint64 => |known| {
            return @sizeOf(AccumulatorType(known));
        },
        inline .int8, .uint8 => 4,
        inline .float8e4m3fn, .float8e4m3fnuz, .float8e5m2, .float8e5m2fnuz => 4,
        else => return error.TypeUnsupported,
    };

    assert(result <= 8);

    return result;
}

fn widen(
    comptime data_type: DataType,
    comptime Sum: type,
    items: []const data_type.NativeType(),
    index: u64,
) Sum {
    comptime assert(data_type != .undefined);

    assert(index < items.len);
    assert(items.len <= Shape.count_max);

    const value = items[@intCast(index)];

    return switch (data_type) {
        .bfloat16 => @floatCast(cast.bfloat16_decode(value)),
        .float8e4m3fn, .float8e4m3fnuz, .float8e5m2, .float8e5m2fnuz => {
            const format = comptime cast.minifloat_of(data_type).?;

            return @floatCast(cast.minifloat_decode(format, value));
        },
        .float, .double, .float16 => @floatCast(value),
        else => @intCast(value),
    };
}

fn NarrowingType(comptime data_type: DataType) type {
    comptime assert(data_type != .undefined);

    return struct {
        sums: []const AccumulatorType(data_type),
        target: []data_type.NativeType(),
    };
}

fn narrow_row(comptime data_type: DataType, narrowing: *const NarrowingType(data_type)) void {
    comptime assert(data_type != .undefined);

    assert(narrowing.sums.len == narrowing.target.len);
    assert(narrowing.target.len <= Shape.count_max);

    const Native = data_type.NativeType();
    const Sum = AccumulatorType(data_type);

    if (comptime Native == Sum) {
        @memcpy(narrowing.target, narrowing.sums);

        return;
    }

    for (narrowing.target, narrowing.sums) |*target, sum| {
        target.* = switch (data_type) {
            .bfloat16 => cast.bfloat16_encode(sum),
            .float16 => @floatCast(sum),
            else => @truncate(sum),
        };
    }
}

fn geometry_of(pair: Pair) Error!Geometry {
    assert(pair.left.rank <= Shape.rank_max);
    assert(pair.right.rank <= Shape.rank_max);

    if (pair.left.rank == 0) return error.ShapeInvalid;
    if (pair.right.rank == 0) return error.ShapeInvalid;

    const left = pair.left.slice();
    const right = pair.right.slice();
    const left_matrix = left.len >= 2;
    const right_matrix = right.len >= 2;
    const depth = left[left.len - 1];
    const right_depth = if (right_matrix) right[right.len - 2] else right[0];
    if (depth != right_depth) return error.ShapeInvalid;

    const left_batch = try Shape.init(if (left_matrix) left[0 .. left.len - 2] else &.{});
    const right_batch = try Shape.init(if (right_matrix) right[0 .. right.len - 2] else &.{});
    const batch = try left_batch.broadcast(right_batch.slice());
    const rows = if (left_matrix) left[left.len - 2] else 1;
    const columns = if (right_matrix) right[right.len - 1] else 1;

    var dimensions: [Shape.rank_max + 2]u64 = @splat(0);
    var rank: u32 = batch.rank;

    @memcpy(dimensions[0..rank], batch.slice());

    if (left_matrix) {
        dimensions[rank] = rows;
        rank += 1;
    }

    if (right_matrix) {
        dimensions[rank] = columns;
        rank += 1;
    }

    const result: Geometry = .{
        .batch = batch,
        .columns = columns,
        .depth = depth,
        .left_batch = left_batch,
        .output = try Shape.init(dimensions[0..rank]),
        .right_batch = right_batch,
        .rows = rows,
    };

    assert(result.output.count() == batch.count() * rows * columns);

    return result;
}

fn scratch_count(geometry: *const Geometry, widened: bool) u64 {
    assert(geometry.columns <= Shape.count_max);
    assert(geometry.depth <= Shape.count_max);

    const matrix = if (widened) geometry.depth * geometry.columns else 0;
    const result = geometry.columns + geometry.depth + matrix;

    assert(result >= geometry.columns);

    return result;
}

fn infer_matrix_multiply(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const left = try context_module.input(inputs, 0);
    const right = try context_module.input(inputs, 1);

    if (!matrix_type(left.data_type)) return error.TypeUnsupported;
    if (right.data_type != left.data_type) return error.TypeUnsupported;

    const geometry = try geometry_of(.{ .left = &left.shape, .right = &right.shape });
    const widened = try accumulator_size(left.data_type) != left.data_type.size();
    const count = scratch_count(&geometry, widened);

    context.scratch_request(count * try accumulator_size(left.data_type));
    outputs[0].set(left.data_type, geometry.output);
}

fn execute_matrix_multiply(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const left = try context_module.tensor_input(inputs, 0);
    const right = try context_module.tensor_input(inputs, 1);
    const output = try context_module.tensor_output(outputs, 0);
    const geometry = try geometry_of(.{ .left = &left.shape, .right = &right.shape });

    assert(output.shape.equal(geometry.output.slice()));

    switch (left.data_type) {
        inline .float, .double, .float16, .bfloat16, .int32, .int64, .uint32, .uint64 => |known| {
            const Sum = AccumulatorType(known);
            const scratch = try context.scratch_take(Sum, scratch_count(&geometry, true));

            const epilogue: NarrowType(known) = .{
                .geometry = &geometry,
                .output = output.items(known.NativeType()),
            };

            try multiply(.{ .left = known, .right = known }, NarrowType(known), &.{
                .epilogue = &epilogue,
                .geometry = &geometry,
                .layout = matrix_layout(&geometry),
                .left = left.items(known.NativeType()),
                .left_parameter = Parameter.none,
                .right = right.items(known.NativeType()),
                .right_parameter = Parameter.none,
                .scratch = scratch,
            });
        },
        else => return error.TypeUnsupported,
    }
}

fn JobType(comptime types: Types, comptime Epilogue: type) type {
    comptime assert(types.left != .undefined);
    comptime assert(types.right != .undefined);

    return struct {
        epilogue: *const Epilogue,
        geometry: *const Geometry,
        layout: Layout,
        left: []const types.left.NativeType(),
        left_parameter: Parameter,
        right: []const types.right.NativeType(),
        right_parameter: Parameter,
        scratch: []Epilogue.Sum,
    };
}

const Position = struct {
    batch: u64,
    row: u64,
    walker: *const broadcast.Walker,
};

fn multiply(
    comptime types: Types,
    comptime Epilogue: type,
    job: *const JobType(types, Epilogue),
) Error!void {
    comptime assert(types.left != .undefined);

    assert(job.scratch.len >= scratch_count(job.geometry, false));

    const geometry = job.geometry;

    assert(job.left.len == geometry.left_batch.count() * geometry.rows * geometry.depth);
    assert(job.right.len == geometry.right_batch.count() * geometry.depth * geometry.columns);

    const Sum = Epilogue.Sum;
    const columns = geometry.columns;
    const layout = job.layout;
    const sums = job.scratch[0..@intCast(columns)];
    const left_row = job.scratch[@intCast(columns)..][0..@intCast(geometry.depth)];
    const widened = job.scratch[@intCast(columns + geometry.depth)..];

    var walker: broadcast.Walker = .init(&geometry.batch, &.{
        &geometry.left_batch,
        &geometry.right_batch,
        &job.left_parameter.batch,
        &job.right_parameter.batch,
    });

    for (0..@intCast(geometry.batch.count())) |batch_index| {
        const right = try right_prepare(types, Epilogue, &.{
            .job = job,
            .offsets = walker.offsets,
            .widened = widened,
        });

        const left_base = walker.offsets[slot_left] * geometry.rows * geometry.depth;

        for (0..@intCast(geometry.rows)) |row| {
            const zero = try parameter_sum(Sum, &job.left_parameter, .{
                .offset = walker.offsets[slot_left_parameter],
                .position = row,
            });

            const left_start = left_base + row * layout.left_row_stride;

            gather_row(types.left, Sum, &.{
                .source = job.left[@intCast(left_start)..],
                .stride = layout.left_depth_stride,
                .target = left_row,
                .zero = zero,
            });

            row_product(Sum, &.{
                .layout = layout,
                .left = left_row,
                .right = right,
                .sums = sums,
            });

            const position: Position = .{ .batch = batch_index, .row = row, .walker = &walker };

            try job.epilogue.finish(&position, sums);
        }

        walker.step();
    }
}

fn PreparationType(comptime types: Types, comptime Epilogue: type) type {
    comptime assert(types.right != .undefined);

    return struct {
        job: *const JobType(types, Epilogue),
        offsets: [broadcast.inputs_max]u64,
        widened: []Epilogue.Sum,
    };
}

fn right_prepare(
    comptime types: Types,
    comptime Epilogue: type,
    preparation: *const PreparationType(types, Epilogue),
) Error![]const Epilogue.Sum {
    comptime assert(types.right != .undefined);

    assert(preparation.job.geometry.columns <= Shape.count_max);
    assert(preparation.job.geometry.depth <= Shape.count_max);

    const Sum = Epilogue.Sum;
    const job = preparation.job;
    const geometry = job.geometry;
    const size = geometry.depth * geometry.columns;
    const base = preparation.offsets[slot_right] * size;
    const source = job.right[@intCast(base)..][0..@intCast(size)];

    if (comptime types.right.NativeType() == Sum) {
        if (job.right_parameter.tensor == null) return source;
    }

    const target = preparation.widened[0..@intCast(size)];
    const integer = @typeInfo(Sum) == .int;

    for (0..@intCast(geometry.columns)) |column| {
        const zero = try parameter_sum(Sum, &job.right_parameter, .{
            .offset = preparation.offsets[slot_right_parameter],
            .position = column,
        });

        for (0..@intCast(geometry.depth)) |depth_index| {
            const index = depth_index * job.layout.right_depth_stride +
                column * job.layout.right_column_stride;

            const value = widen(types.right, Sum, source, index);

            target[index] = if (comptime integer) value -% zero else value - zero;
        }
    }

    assert(target.len == size);

    return target;
}

fn GatherType(comptime data_type: DataType, comptime Sum: type) type {
    comptime assert(data_type != .undefined);

    return struct {
        source: []const data_type.NativeType(),
        stride: u64,
        target: []Sum,
        zero: Sum,
    };
}

fn gather_row(
    comptime data_type: DataType,
    comptime Sum: type,
    gather: *const GatherType(data_type, Sum),
) void {
    comptime assert(data_type != .undefined);

    assert(gather.stride > 0);
    assert(gather.target.len == 0 or gather.source.len > (gather.target.len - 1) * gather.stride);

    const integer = @typeInfo(Sum) == .int;
    const source = gather.source;
    const stride = gather.stride;
    const zero = gather.zero;

    for (gather.target, 0..) |*target, depth_index| {
        const value = widen(data_type, Sum, source, depth_index * stride);

        target.* = if (comptime integer) value -% zero else value - zero;
    }
}

fn RowType(comptime Sum: type) type {
    return struct {
        layout: Layout,
        left: []const Sum,
        right: []const Sum,
        sums: []Sum,
    };
}

fn row_product(comptime Sum: type, row: *const RowType(Sum)) void {
    assert(row.right.len >= row.left.len * row.sums.len);
    assert(row.layout.right_column_stride > 0);

    if (row.layout.right_column_stride == 1) return row_product_contiguous(Sum, row);

    row_product_strided(Sum, row);
}

fn row_product_contiguous(comptime Sum: type, row: *const RowType(Sum)) void {
    assert(row.layout.right_column_stride == 1);
    assert(row.layout.right_depth_stride >= row.sums.len);

    const integer = comptime @typeInfo(Sum) == .int;
    const right = row.right;
    const stride = row.layout.right_depth_stride;
    const sums = row.sums;

    @memset(sums, 0);

    for (row.left, 0..) |left_value, depth_index| {
        const start = depth_index * stride;
        const right_row = right[start..][0..sums.len];

        if (integer) {
            for (sums, right_row) |*sum, right_value| {
                sum.* +%= left_value *% right_value;
            }
        } else {
            for (sums, right_row) |*sum, right_value| {
                sum.* += left_value * right_value;
            }
        }
    }
}

fn row_product_strided(comptime Sum: type, row: *const RowType(Sum)) void {
    assert(row.layout.right_column_stride > 1);
    assert(row.layout.right_depth_stride > 0);

    const integer = comptime @typeInfo(Sum) == .int;
    const layout = row.layout;
    const left = row.left;
    const right = row.right;

    for (row.sums, 0..) |*sum, column| {
        const base = column * layout.right_column_stride;

        var total: Sum = 0;

        for (left, 0..) |left_value, depth_index| {
            const right_value = right[base + depth_index * layout.right_depth_stride];

            if (integer) {
                total +%= left_value *% right_value;
            } else {
                total += left_value * right_value;
            }
        }

        sum.* = total;
    }
}

fn NarrowType(comptime data_type: DataType) type {
    comptime assert(data_type != .undefined);

    return struct {
        geometry: *const Geometry,
        output: []data_type.NativeType(),

        const Sum = AccumulatorType(data_type);

        fn finish(narrow: *const @This(), position: *const Position, sums: []Sum) Error!void {
            assert(sums.len == narrow.geometry.columns);
            assert(position.row < narrow.geometry.rows);

            const columns = narrow.geometry.columns;
            const start = (position.batch * narrow.geometry.rows + position.row) * columns;

            narrow_row(data_type, &.{
                .sums = sums,
                .target = narrow.output[@intCast(start)..][0..@intCast(columns)],
            });
        }
    };
}

fn parameter_of(shape: *const Shape, extent: Extent) Error!Parameter {
    assert(shape.rank <= Shape.rank_max);
    assert(extent.geometry.batch.rank <= Shape.rank_max);

    const length = switch (extent.kind) {
        .column => extent.geometry.columns,
        .row => extent.geometry.rows,
    };

    if (shape.count() == 1) return Parameter.none;

    if (shape.rank == 1) {
        if (shape.dimensions[0] != length) return error.ShapeInvalid;

        return .{ .batch = Shape.scalar, .length = length, .stride = 1, .tensor = null };
    }

    const dimensions = shape.slice();
    const last = dimensions[dimensions.len - 1];
    const second = dimensions[dimensions.len - 2];

    const expected: [2]u64 = switch (extent.kind) {
        .column => .{ 1, length },
        .row => .{ length, 1 },
    };

    if (second != expected[0]) return error.ShapeInvalid;
    if (last != expected[1]) return error.ShapeInvalid;

    const batch = try Shape.init(dimensions[0 .. dimensions.len - 2]);
    const merged = try extent.geometry.batch.broadcast(batch.slice());

    if (!merged.equal(extent.geometry.batch.slice())) return error.ShapeInvalid;

    return .{ .batch = batch, .length = length, .stride = 1, .tensor = null };
}

fn parameter_value(parameter: *const Parameter, place: Place) Error!f64 {
    assert(place.position < std.math.maxInt(u32) * @as(u64, 1 << 16));
    assert(parameter.stride <= 1);

    const tensor = parameter.tensor orelse return 0;
    const index = place.offset * parameter.length + place.position * parameter.stride;
    const result = cast.as_float(try cast.load(tensor, @intCast(index)));

    assert(index < tensor.count());

    return result;
}

fn parameter_sum(comptime Sum: type, parameter: *const Parameter, place: Place) Error!Sum {
    assert(place.offset <= Shape.count_max);
    assert(parameter.length > 0);

    const value = try parameter_value(parameter, place);

    if (comptime @typeInfo(Sum) == .float) return @floatCast(value);

    return @intFromFloat(value);
}

fn infer_gemm(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const left = try context_module.input(inputs, 0);
    const right = try context_module.input(inputs, 1);
    const bias = context_module.input_optional(inputs, 2);

    if (!matrix_type(left.data_type)) return error.TypeUnsupported;
    if (right.data_type != left.data_type) return error.TypeUnsupported;

    const geometry = try gemm_geometry(context, .{ .left = &left.shape, .right = &right.shape });

    if (bias) |operand| {
        if (operand.data_type != left.data_type) return error.TypeUnsupported;

        _ = try bias_strides(&operand.shape, &geometry);
    }

    context.scratch_request(scratch_count(&geometry, true) * try accumulator_size(left.data_type));
    outputs[0].set(left.data_type, geometry.output);
}

fn gemm_geometry(context: *const Context, pair: Pair) Error!Geometry {
    assert(pair.left.rank <= Shape.rank_max);
    assert(pair.right.rank <= Shape.rank_max);

    if (pair.left.rank != 2) return error.ShapeInvalid;
    if (pair.right.rank != 2) return error.ShapeInvalid;

    const transpose_left = try context.int("transA", 0) != 0;
    const transpose_right = try context.int("transB", 0) != 0;
    const left = pair.left.dimensions;
    const right = pair.right.dimensions;
    const rows = if (transpose_left) left[1] else left[0];
    const depth = if (transpose_left) left[0] else left[1];
    const right_depth = if (transpose_right) right[1] else right[0];
    const columns = if (transpose_right) right[0] else right[1];

    if (depth != right_depth) return error.ShapeInvalid;

    const result: Geometry = .{
        .batch = Shape.scalar,
        .columns = columns,
        .depth = depth,
        .left_batch = Shape.scalar,
        .output = try Shape.init(&.{ rows, columns }),
        .right_batch = Shape.scalar,
        .rows = rows,
    };

    assert(result.output.count() == rows * columns);

    return result;
}

fn bias_strides(shape: *const Shape, geometry: *const Geometry) Error![2]u64 {
    assert(geometry.output.rank == 2);
    assert(shape.rank <= Shape.rank_max);

    if (shape.rank > 2) return error.ShapeInvalid;

    for (0..2) |index| {
        const dimension = shape.dimension_aligned(.{ .index = @intCast(index), .rank = 2 });

        if (dimension != 1) {
            if (dimension != geometry.output.dimensions[index]) return error.ShapeInvalid;
        }
    }

    const strides = shape.broadcast_strides(geometry.output.slice());
    const result: [2]u64 = .{ strides[0], strides[1] };

    assert(result[1] <= 1);

    return result;
}

fn execute_gemm(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const left = try context_module.tensor_input(inputs, 0);
    const right = try context_module.tensor_input(inputs, 1);
    const bias = context_module.tensor_input_optional(inputs, 2);
    const output = try context_module.tensor_output(outputs, 0);
    const geometry = try gemm_geometry(context, .{ .left = &left.shape, .right = &right.shape });
    const transpose_left = try context.int("transA", 0) != 0;
    const transpose_right = try context.int("transB", 0) != 0;
    const zeros: [2]u64 = .{ 0, 0 };
    const strides_bias = if (bias) |tensor| try bias_strides(&tensor.shape, &geometry) else zeros;

    const layout: Layout = .{
        .left_depth_stride = if (transpose_left) geometry.rows else 1,
        .left_row_stride = if (transpose_left) 1 else geometry.depth,
        .right_column_stride = if (transpose_right) geometry.depth else 1,
        .right_depth_stride = if (transpose_right) 1 else geometry.columns,
    };

    const scale: Scale = .{
        .alpha = try context.float("alpha", 1),
        .beta = try context.float("beta", 1),
        .bias = bias,
        .bias_strides = strides_bias,
    };

    assert(output.shape.equal(geometry.output.slice()));
    assert(layout.left_depth_stride > 0);
    assert(scale.bias_strides[1] <= 1);

    switch (left.data_type) {
        inline .float, .double, .float16, .bfloat16, .int32, .int64, .uint32, .uint64 => |known| {
            const count = scratch_count(&geometry, true);
            const scratch = try context.scratch_take(AccumulatorType(known), count);

            const epilogue: AffineType(known) = .{
                .geometry = &geometry,
                .output = output.items(known.NativeType()),
                .scale = scale,
            };

            try multiply(.{ .left = known, .right = known }, AffineType(known), &.{
                .epilogue = &epilogue,
                .geometry = &geometry,
                .layout = layout,
                .left = left.items(known.NativeType()),
                .left_parameter = Parameter.none,
                .right = right.items(known.NativeType()),
                .right_parameter = Parameter.none,
                .scratch = scratch,
            });
        },
        else => return error.TypeUnsupported,
    }
}

const Scale = struct {
    alpha: f32,
    beta: f32,
    bias: ?*const Tensor,
    bias_strides: [2]u64,
};

fn AffineType(comptime data_type: DataType) type {
    comptime assert(data_type != .undefined);

    return struct {
        geometry: *const Geometry,
        output: []data_type.NativeType(),
        scale: Scale,

        const Sum = AccumulatorType(data_type);

        fn finish(affine: *const @This(), position: *const Position, sums: []Sum) Error!void {
            assert(sums.len == affine.geometry.columns);
            assert(position.row < affine.geometry.rows);

            const scale = &affine.scale;
            const columns = affine.geometry.columns;
            const start = position.row * columns;
            const bias = if (scale.beta == 0) null else scale.bias;

            for (sums, 0..) |*sum, column| {
                const bias_value: Sum = if (bias) |tensor| widen(
                    data_type,
                    Sum,
                    tensor.items(data_type.NativeType()),
                    position.row * scale.bias_strides[0] + column * scale.bias_strides[1],
                ) else 0;

                sum.* = affine_value(Sum, .{
                    .alpha = scale.alpha,
                    .beta = scale.beta,
                    .bias = bias_value,
                    .sum = sum.*,
                });
            }

            narrow_row(data_type, &.{
                .sums = sums,
                .target = affine.output[@intCast(start)..][0..@intCast(columns)],
            });
        }
    };
}

fn CombinationType(comptime Sum: type) type {
    return struct {
        alpha: f32,
        beta: f32,
        bias: Sum,
        sum: Sum,
    };
}

fn affine_value(comptime Sum: type, combination: CombinationType(Sum)) Sum {
    assert(!std.math.isNan(combination.alpha) or @typeInfo(Sum) == .float);
    assert(!std.math.isNan(combination.beta) or @typeInfo(Sum) == .float);

    if (comptime @typeInfo(Sum) == .float) {
        const alpha: Sum = @floatCast(combination.alpha);
        const beta: Sum = @floatCast(combination.beta);

        return alpha * combination.sum + beta * combination.bias;
    }

    const sum: f64 = @floatFromInt(combination.sum);
    const bias: f64 = @floatFromInt(combination.bias);
    const value = @trunc(combination.alpha * sum + combination.beta * bias);

    return std.math.lossyCast(Sum, value);
}

fn infer_integer(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const left = try context_module.input(inputs, 0);
    const right = try context_module.input(inputs, 1);

    if (!quantized_operand(left.data_type)) return error.TypeUnsupported;
    if (!quantized_operand(right.data_type)) return error.TypeUnsupported;

    const geometry = try geometry_of(.{ .left = &left.shape, .right = &right.shape });

    if (context_module.input_optional(inputs, 2)) |zero| {
        if (zero.data_type != left.data_type) return error.TypeUnsupported;

        _ = try parameter_of(&zero.shape, .{ .geometry = &geometry, .kind = .row });
    }

    if (context_module.input_optional(inputs, 3)) |zero| {
        if (zero.data_type != right.data_type) return error.TypeUnsupported;

        _ = try parameter_of(&zero.shape, .{ .geometry = &geometry, .kind = .column });
    }

    context.scratch_request(scratch_count(&geometry, true) * @sizeOf(i32));
    outputs[0].set(.int32, geometry.output);
}

fn quantized_operand(data_type: DataType) bool {
    assert(data_type != .undefined);

    const result = switch (data_type) {
        .int8, .uint8 => true,
        else => false,
    };

    if (result) assert(data_type.size() == 1);

    return result;
}

fn parameter_bound(tensor: ?*const Tensor, extent: Extent) Error!Parameter {
    assert(extent.geometry.rows <= Shape.count_max);
    assert(extent.geometry.columns <= Shape.count_max);

    if (tensor) |value| assert(value.data_type != .undefined);

    const present = tensor orelse return Parameter.none;

    var result = try parameter_of(&present.shape, extent);

    result.tensor = present;

    assert(result.tensor != null);

    return result;
}

fn execute_integer(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const left = try context_module.tensor_input(inputs, 0);
    const right = try context_module.tensor_input(inputs, 1);
    const output = try context_module.tensor_output(outputs, 0);
    const geometry = try geometry_of(.{ .left = &left.shape, .right = &right.shape });
    const left_zero = context_module.tensor_input_optional(inputs, 2);
    const right_zero = context_module.tensor_input_optional(inputs, 3);
    const scratch = try context.scratch_take(i32, scratch_count(&geometry, true));
    const epilogue: Integer = .{ .geometry = &geometry, .output = output.items(i32) };

    const job_left = try parameter_bound(left_zero, .{ .geometry = &geometry, .kind = .row });
    const job_right = try parameter_bound(right_zero, .{ .geometry = &geometry, .kind = .column });

    switch (left.data_type) {
        inline .int8, .uint8 => |left_type| switch (right.data_type) {
            inline .int8, .uint8 => |right_type| try multiply(.{
                .left = left_type,
                .right = right_type,
            }, Integer, &.{
                .epilogue = &epilogue,
                .geometry = &geometry,
                .layout = matrix_layout(&geometry),
                .left = left.items(left_type.NativeType()),
                .left_parameter = job_left,
                .right = right.items(right_type.NativeType()),
                .right_parameter = job_right,
                .scratch = scratch,
            }),
            else => return error.TypeUnsupported,
        },
        else => return error.TypeUnsupported,
    }
}

fn matrix_layout(geometry: *const Geometry) Layout {
    assert(geometry.depth <= Shape.count_max);
    assert(geometry.columns <= Shape.count_max);

    return .{
        .left_depth_stride = 1,
        .left_row_stride = geometry.depth,
        .right_column_stride = 1,
        .right_depth_stride = geometry.columns,
    };
}

const Integer = struct {
    geometry: *const Geometry,
    output: []i32,

    const Sum = i32;

    fn finish(integer: *const Integer, position: *const Position, sums: []Sum) Error!void {
        assert(sums.len == integer.geometry.columns);
        assert(position.row < integer.geometry.rows);

        const columns = integer.geometry.columns;
        const start = (position.batch * integer.geometry.rows + position.row) * columns;

        @memcpy(integer.output[@intCast(start)..][0..@intCast(columns)], sums);
    }
};

fn infer_quantized(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const left = try context_module.input(inputs, 0);
    const right = try context_module.input(inputs, 3);
    const output_scale = try context_module.input(inputs, 6);
    const output_zero = try context_module.input(inputs, 7);

    if (left.data_type != right.data_type) return error.TypeUnsupported;
    if (try accumulator_size(left.data_type) != 4) return error.TypeUnsupported;
    if (try accumulator_size(output_zero.data_type) != 4) return error.TypeUnsupported;
    if (output_scale.shape.count() != 1) return error.ShapeInvalid;
    if (output_zero.shape.count() != 1) return error.ShapeInvalid;

    const geometry = try geometry_of(.{ .left = &left.shape, .right = &right.shape });

    for ([_]u32{ 1, 2, 4, 5 }) |index| {
        const operand = try context_module.input(inputs, index);
        const kind: ParameterKind = if (index < 3) .row else .column;

        _ = try parameter_of(&operand.shape, .{ .geometry = &geometry, .kind = kind });
    }

    for ([_]u32{ 1, 4 }) |index| {
        const scale = try context_module.input(inputs, index);
        const zero = try context_module.input(inputs, index + 1);

        if (scale.shape.count() != zero.shape.count()) return error.ShapeInvalid;

        if (scale.shape.count() != 1) {
            if (!scale.shape.equal(zero.shape.slice())) return error.ShapeInvalid;
        }
    }

    context.scratch_request(scratch_count(&geometry, true) * 4);
    outputs[0].set(output_zero.data_type, geometry.output);
}

const Quantized = struct {
    geometry: *const Geometry,
    left_scale: Parameter,
    output: *Tensor,
    output_scale: f64,
    output_zero: f64,
    right_scale: Parameter,
    scale_type: DataType,

    const Sum = i32;

    fn finish(quantized: *const Quantized, position: *const Position, sums: []Sum) Error!void {
        assert(sums.len == quantized.geometry.columns);
        assert(position.row < quantized.geometry.rows);

        try quantized_row(Sum, quantized, position, sums);
    }
};

const Minifloat = struct {
    inner: Quantized,

    const Sum = f32;

    fn finish(minifloat: *const Minifloat, position: *const Position, sums: []Sum) Error!void {
        assert(sums.len == minifloat.inner.geometry.columns);
        assert(position.row < minifloat.inner.geometry.rows);

        try quantized_row(Sum, &minifloat.inner, position, sums);
    }
};

fn quantized_row(
    comptime Sum: type,
    quantized: *const Quantized,
    position: *const Position,
    sums: []Sum,
) Error!void {
    assert(sums.len == quantized.geometry.columns);
    assert(position.row < quantized.geometry.rows);

    const scale_type = quantized.scale_type;
    const columns = quantized.geometry.columns;
    const start = (position.batch * quantized.geometry.rows + position.row) * columns;
    const integer_output = quantization.integer_range(quantized.output.data_type) != null;

    const wrap: quantization.Range = .{
        .high = std.math.maxInt(i32),
        .low = std.math.minInt(i32),
    };

    const left_scale = try parameter_value(&quantized.left_scale, .{
        .offset = position.walker.offsets[slot_left_parameter],
        .position = position.row,
    });

    for (sums, 0..) |sum, column| {
        const right_scale = try parameter_value(&quantized.right_scale, .{
            .offset = position.walker.offsets[slot_right_parameter],
            .position = column,
        });

        const product = quantization.precision_round(scale_type, left_scale * right_scale);
        const quotient: f64 = product / quantized.output_scale;
        const multiplier = quantization.precision_round(scale_type, quotient);
        const total: f64 = if (comptime Sum == i32) @floatFromInt(sum) else @floatCast(sum);
        const value = total * multiplier + quantized.output_zero;
        const index = start + column;

        if (integer_output) {
            const integer = quantization.saturate_integer(&.{ .range = wrap, .value = value });

            try cast.store(quantized.output, @intCast(index), .{ .signed = integer }, true);
        } else {
            try cast.store(quantized.output, @intCast(index), .{ .float = value }, true);
        }
    }
}

fn execute_quantized(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const left = try context_module.tensor_input(inputs, 0);
    const right = try context_module.tensor_input(inputs, 3);
    const output = try context_module.tensor_output(outputs, 0);
    const output_scale = try context_module.tensor_input(inputs, 6);
    const output_zero = try context_module.tensor_input(inputs, 7);
    const geometry = try geometry_of(.{ .left = &left.shape, .right = &right.shape });
    const row: Extent = .{ .geometry = &geometry, .kind = .row };
    const column: Extent = .{ .geometry = &geometry, .kind = .column };
    const left_zero = try parameter_bound(try context_module.tensor_input(inputs, 2), row);
    const right_zero = try parameter_bound(try context_module.tensor_input(inputs, 5), column);

    const quantized: Quantized = .{
        .geometry = &geometry,
        .left_scale = try parameter_bound(try context_module.tensor_input(inputs, 1), row),
        .output = output,
        .output_scale = cast.as_float(try cast.load(output_scale, 0)),
        .output_zero = cast.as_float(try cast.load(output_zero, 0)),
        .right_scale = try parameter_bound(try context_module.tensor_input(inputs, 4), column),
        .scale_type = output_scale.data_type,
    };

    switch (left.data_type) {
        inline .int8, .uint8 => |known| {
            try multiply(.{ .left = known, .right = known }, Quantized, &.{
                .epilogue = &quantized,
                .geometry = &geometry,
                .layout = matrix_layout(&geometry),
                .left = left.items(known.NativeType()),
                .left_parameter = left_zero,
                .right = right.items(known.NativeType()),
                .right_parameter = right_zero,
                .scratch = try context.scratch_take(i32, scratch_count(&geometry, true)),
            });
        },
        inline .float8e4m3fn, .float8e4m3fnuz, .float8e5m2, .float8e5m2fnuz => |known| {
            const minifloat: Minifloat = .{ .inner = quantized };

            try multiply(.{ .left = known, .right = known }, Minifloat, &.{
                .epilogue = &minifloat,
                .geometry = &geometry,
                .layout = matrix_layout(&geometry),
                .left = left.items(known.NativeType()),
                .left_parameter = left_zero,
                .right = right.items(known.NativeType()),
                .right_parameter = right_zero,
                .scratch = try context.scratch_take(f32, scratch_count(&geometry, true)),
            });
        },
        else => return error.TypeUnsupported,
    }
}

fn infer_determinant(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);

    switch (input.data_type) {
        .float, .double, .float16, .bfloat16 => {},
        else => return error.TypeUnsupported,
    }

    if (input.shape.rank < 2) return error.ShapeInvalid;

    const dimensions = input.shape.slice();
    const size = dimensions[dimensions.len - 1];

    if (dimensions[dimensions.len - 2] != size) return error.ShapeInvalid;

    context.scratch_request(size * size * @sizeOf(f64));
    outputs[0].set(input.data_type, try Shape.init(dimensions[0 .. dimensions.len - 2]));
}

fn execute_determinant(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const dimensions = input.shape.slice();
    const size = dimensions[dimensions.len - 1];
    const matrix = try context.scratch_take(f64, size * size);

    for (0..@intCast(output.count())) |batch_index| {
        const base = batch_index * matrix.len;

        for (matrix, 0..) |*element, index| {
            element.* = cast.as_float(try cast.load(input, base + index));
        }

        const determinant = determinant_of(matrix, size);

        try cast.store(output, batch_index, .{ .float = determinant }, true);
    }
}

fn determinant_of(matrix: []f64, order: u64) f64 {
    assert(matrix.len == order * order);
    assert(order <= Shape.count_max);

    var result: f64 = 1;

    for (0..order) |column| {
        var pivot = column;

        for (column + 1..order) |row| {
            const candidate = @abs(matrix[row * order + column]);

            if (candidate > @abs(matrix[pivot * order + column])) pivot = row;
        }

        const pivot_value: f64 = matrix[pivot * order + column];

        if (pivot_value == 0) return 0;

        if (pivot != column) {
            for (0..order) |index| {
                std.mem.swap(f64, &matrix[pivot * order + index], &matrix[column * order + index]);
            }

            result = -result;
        }

        result *= pivot_value;

        for (column + 1..order) |row| {
            const factor: f64 = matrix[row * order + column] / pivot_value;

            for (column + 1..order) |index| {
                matrix[row * order + index] -= factor * matrix[column * order + index];
            }
        }
    }

    var magnitude: f64 = 1;

    for (0..order) |index| magnitude *= @abs(matrix[index * order + index]);

    if (!std.math.isNan(result)) assert(@abs(result) == magnitude);

    return result;
}

fn infer_einsum(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    if (inputs.len == 0) return error.InputMissing;
    if (inputs.len > einsum_inputs_max) return error.InputInvalid;

    var shapes: [einsum_inputs_max]Shape = undefined;

    for (inputs, 0..) |*operand, index| {
        if (operand.kind != .tensor) return error.InputInvalid;
        if (operand.data_type != inputs[0].data_type) return error.TypeUnsupported;

        shapes[index] = operand.shape;
    }

    if (!einsum_type(inputs[0].data_type)) return error.TypeUnsupported;

    const text = try context.string(&.{ .default = "", .name = "equation" });
    const equation = try equation_parse(text, shapes[0..inputs.len]);

    outputs[0].set(inputs[0].data_type, try einsum_shape(&equation));
}

fn einsum_type(data_type: DataType) bool {
    assert(data_type != .undefined);

    const result = switch (data_type) {
        .float, .double, .float16, .bfloat16 => true,
        .int8, .int16, .int32, .int64, .uint8, .uint16, .uint32, .uint64 => true,
        else => false,
    };

    if (result) assert(data_type.size() <= 8);

    return result;
}

fn einsum_shape(equation: *const Equation) Error!Shape {
    assert(equation.output.rank <= Shape.rank_max);
    assert(equation.input_count > 0);

    var dimensions: [Shape.rank_max]u64 = @splat(0);

    for (equation.output.labels[0..equation.output.rank], 0..) |label, index| {
        dimensions[index] = equation.sizes[label];
    }

    return Shape.init(dimensions[0..equation.output.rank]);
}

fn label_of(character: u8) ?u8 {
    assert(label_letters == 52);

    const result: ?u8 = switch (character) {
        'A'...'Z' => character - 'A',
        'a'...'z' => character - 'a' + 26,
        else => null,
    };

    if (result) |label| assert(label < label_letters);

    return result;
}

fn tokens_of(text: []const u8) Error!Tokens {
    assert(text.len < std.math.maxInt(u32));
    assert(Shape.rank_max < label_letters);

    var result: Tokens = .{ .count = 0, .ellipsis = null, .labels = @splat(0) };
    var index: u32 = 0;

    while (index < text.len) : (index += 1) {
        const character = text[index];

        if (character == ' ') continue;

        if (character == '.') {
            if (!std.mem.startsWith(u8, text[index..], "...")) return error.AttributeInvalid;
            if (result.ellipsis != null) return error.AttributeInvalid;

            result.ellipsis = result.count;
            index += 2;

            continue;
        }

        const label = label_of(character) orelse return error.AttributeInvalid;

        if (result.count == Shape.rank_max) return error.AttributeInvalid;

        result.labels[result.count] = label;
        result.count += 1;
    }

    assert(result.count <= Shape.rank_max);

    return result;
}

fn term_of(tokens: *const Tokens, rank: u8) Error!Term {
    assert(tokens.count <= Shape.rank_max);
    assert(rank <= Shape.rank_max);

    if (tokens.count > rank) return error.ShapeInvalid;

    const ellipsis_rank = rank - tokens.count;
    const split = tokens.ellipsis orelse tokens.count;

    if (tokens.ellipsis == null) {
        if (ellipsis_rank != 0) return error.ShapeInvalid;
    }

    var result: Term = .{ .labels = @splat(0), .rank = rank };

    @memcpy(result.labels[0..split], tokens.labels[0..split]);

    for (0..ellipsis_rank) |offset| {
        result.labels[split + offset] = @intCast(labels_max - ellipsis_rank + offset);
    }

    @memcpy(result.labels[split + ellipsis_rank .. rank], tokens.labels[split..tokens.count]);

    assert(result.rank == rank);

    return result;
}

fn equation_parse(text: []const u8, shapes: []const Shape) Error!Equation {
    assert(text.len < std.math.maxInt(u32));
    assert(shapes.len > 0);
    assert(shapes.len <= einsum_inputs_max);

    const arrow = std.mem.find(u8, text, "->");
    const left = if (arrow) |position| text[0..position] else text;

    var result: Equation = .{
        .contraction = @splat(0),
        .contraction_count = 0,
        .counts = @splat(0),
        .input_count = @intCast(shapes.len),
        .inputs = undefined,
        .output = .{ .labels = @splat(0), .rank = 0 },
        .sizes = @splat(0),
    };

    var terms = std.mem.splitScalar(u8, left, ',');
    var term_count: u32 = 0;

    while (terms.next()) |term_text| {
        assert(term_count <= shapes.len);

        if (term_count == shapes.len) return error.InputInvalid;

        const tokens = try tokens_of(term_text);

        result.inputs[term_count] = try term_of(&tokens, shapes[term_count].rank);
        term_count += 1;
    }

    if (term_count != shapes.len) return error.InputInvalid;

    try equation_sizes(&result, shapes);
    try equation_output(&result, if (arrow) |position| text[position + 2 ..] else null);
    equation_contraction(&result);

    assert(result.output.rank <= Shape.rank_max);

    return result;
}

fn equation_sizes(equation: *Equation, shapes: []const Shape) Error!void {
    assert(shapes.len == equation.input_count);
    assert(equation.input_count <= einsum_inputs_max);

    for (equation.inputs[0..equation.input_count], shapes) |*term, *shape| {
        for (term.labels[0..term.rank], shape.slice()) |label, size| {
            const seen = equation.counts[label] > 0;
            const current = equation.sizes[label];

            equation.counts[label] += 1;

            if (!seen) {
                equation.sizes[label] = size;

                continue;
            }

            if (current == size) continue;
            if (label < label_letters) return error.ShapeInvalid;

            if (current == 1) {
                equation.sizes[label] = size;
            } else {
                if (size != 1) return error.ShapeInvalid;
            }
        }
    }
}

fn ellipsis_rank_of(equation: *const Equation) u8 {
    assert(labels_max > label_letters);
    assert(equation.input_count > 0);

    var result: u8 = 0;

    for (label_letters..labels_max) |label| {
        if (equation.counts[label] > 0) {
            result = @intCast(labels_max - label);

            break;
        }
    }

    assert(result <= Shape.rank_max);

    return result;
}

fn equation_output(equation: *Equation, text: ?[]const u8) Error!void {
    assert(equation.input_count > 0);
    assert(equation.output.rank == 0);

    if (text) |output_text| assert(output_text.len < std.math.maxInt(u32));

    const ellipsis_rank = ellipsis_rank_of(equation);

    if (text) |output_text| {
        const tokens = try tokens_of(output_text);
        const rank = tokens.count + if (tokens.ellipsis == null) 0 else ellipsis_rank;

        if (rank > Shape.rank_max) return error.ShapeInvalid;

        equation.output = try term_of(&tokens, @intCast(rank));

        var used: [labels_max]bool = @splat(false);

        for (equation.output.labels[0..equation.output.rank]) |label| {
            if (equation.counts[label] == 0) return error.AttributeInvalid;
            if (used[label]) return error.AttributeInvalid;

            used[label] = true;
        }

        return;
    }

    for (0..ellipsis_rank) |offset| {
        equation.output.labels[offset] = @intCast(labels_max - ellipsis_rank + offset);
    }

    equation.output.rank = ellipsis_rank;

    for (0..label_letters) |label| {
        if (equation.counts[label] != 1) continue;
        if (equation.output.rank == Shape.rank_max) return error.ShapeInvalid;

        equation.output.labels[equation.output.rank] = @intCast(label);
        equation.output.rank += 1;
    }
}

fn equation_contraction(equation: *Equation) void {
    assert(equation.contraction_count == 0);
    assert(equation.output.rank <= Shape.rank_max);

    var in_output: [labels_max]bool = @splat(false);

    for (equation.output.labels[0..equation.output.rank]) |label| {
        in_output[label] = true;
    }

    for (0..labels_max) |label| {
        if (equation.counts[label] == 0) continue;
        if (in_output[label]) continue;

        equation.contraction[equation.contraction_count] = @intCast(label);
        equation.contraction_count += 1;
    }

    assert(equation.contraction_count <= labels_max);
}

fn odometer_of(equation: *const Equation, shapes: []const Shape) Odometer {
    assert(shapes.len == equation.input_count);
    assert(equation.output.rank + equation.contraction_count <= labels_max);

    var result: Odometer = .{
        .index = @splat(0),
        .input_count = equation.input_count,
        .offsets = @splat(0),
        .position_count = equation.output.rank + equation.contraction_count,
        .sizes = @splat(0),
        .strides = @splat(@splat(0)),
    };

    var order: [labels_max]u8 = @splat(0);

    @memcpy(order[0..equation.output.rank], equation.output.labels[0..equation.output.rank]);

    @memcpy(
        order[equation.output.rank..result.position_count],
        equation.contraction[0..equation.contraction_count],
    );

    for (order[0..result.position_count], 0..) |label, position| {
        result.sizes[position] = equation.sizes[label];

        for (equation.inputs[0..equation.input_count], shapes, 0..) |*term, *shape, slot| {
            const strides = shape.strides();

            for (term.labels[0..term.rank], 0..) |term_label, axis| {
                if (term_label != label) continue;
                if (shape.dimensions[axis] == 1) continue;

                result.strides[slot][position] += strides[axis];
            }
        }
    }

    assert(result.position_count <= labels_max);

    return result;
}

fn execute_einsum(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len <= einsum_inputs_max);

    var tensors: [einsum_inputs_max]*const Tensor = undefined;
    var shapes: [einsum_inputs_max]Shape = undefined;

    for (0..inputs.len) |index| {
        tensors[index] = try context_module.tensor_input(inputs, @intCast(index));
        shapes[index] = tensors[index].shape;
    }

    const output = try context_module.tensor_output(outputs, 0);
    const text = try context.string(&.{ .default = "", .name = "equation" });
    const equation = try equation_parse(text, shapes[0..inputs.len]);

    const contraction: Contraction = .{
        .equation = &equation,
        .inputs = tensors[0..inputs.len],
        .output = output,
    };

    switch (output.data_type) {
        inline .float, .double, .float16, .bfloat16 => |known| einsum_typed(known, &contraction),
        inline .int8, .int16, .int32, .int64 => |known| einsum_typed(known, &contraction),
        inline .uint8, .uint16, .uint32, .uint64 => |known| einsum_typed(known, &contraction),
        else => return error.TypeUnsupported,
    }
}

const Contraction = struct {
    equation: *const Equation,
    inputs: []const *const Tensor,
    output: *Tensor,
};

fn einsum_typed(comptime data_type: DataType, contraction: *const Contraction) void {
    assert(contraction.inputs.len == contraction.equation.input_count);
    assert(contraction.output.data_type == data_type);

    const Sum = AccumulatorType(data_type);
    const Native = data_type.NativeType();
    const equation = contraction.equation;
    const integer = comptime @typeInfo(Sum) == .int;

    var shapes: [einsum_inputs_max]Shape = undefined;
    var items: [einsum_inputs_max][]const Native = undefined;

    for (contraction.inputs, 0..) |tensor, slot| {
        shapes[slot] = tensor.shape;
        items[slot] = tensor.items(Native);
    }

    var odometer = odometer_of(equation, shapes[0..contraction.inputs.len]);
    const inner: Range = .{ .begin = equation.output.rank, .end = odometer.position_count };
    const outer: Range = .{ .begin = 0, .end = equation.output.rank };
    const target = contraction.output.items(Native);

    var inner_count: u64 = 1;

    for (equation.contraction[0..equation.contraction_count]) |label| {
        inner_count *= equation.sizes[label];
    }

    for (target) |*element| {
        var total: Sum = 0;

        for (0..@intCast(inner_count)) |_| {
            var product: Sum = 1;

            for (items[0..contraction.inputs.len], 0..) |values, slot| {
                const value = widen(data_type, Sum, values, odometer.offsets[slot]);

                product = if (integer) product *% value else product * value;
            }

            total = if (integer) total +% product else total + product;
            odometer.step(inner);
        }

        var narrowed: [1]Native = undefined;

        narrow_row(data_type, &.{ .sums = &.{total}, .target = &narrowed });
        element.* = narrowed[0];
        odometer.step(outer);
    }
}

fn tensor_of(comptime data_type: DataType, shape: Shape, storage: []align(16) u8) Tensor {
    assert(shape.count() * data_type.size() == storage.len);
    assert(shape.rank <= Shape.rank_max);

    const result: Tensor = .{ .data_type = data_type, .shape = shape, .bytes = storage };

    assert(result.count() == shape.count());

    return result;
}

test "matrix multiply matches a hand computed product in both loop orders" {
    const left = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const right = [_]f32{ 7, 8, 9, 10, 11, 12 };
    const expected = [_]f32{ 58, 64, 139, 154 };

    var sums: [2]f32 = undefined;
    var right_transposed: [6]f32 = undefined;

    for (0..3) |depth_index| {
        for (0..2) |column| {
            right_transposed[column * 3 + depth_index] = right[depth_index * 2 + column];
        }
    }

    for (0..2) |row| {
        row_product(f32, &.{
            .layout = .{
                .left_depth_stride = 1,
                .left_row_stride = 3,
                .right_column_stride = 1,
                .right_depth_stride = 2,
            },
            .left = left[row * 3 ..][0..3],
            .right = &right,
            .sums = &sums,
        });

        try std.testing.expectEqualSlices(f32, expected[row * 2 ..][0..2], &sums);

        row_product(f32, &.{
            .layout = .{
                .left_depth_stride = 1,
                .left_row_stride = 3,
                .right_column_stride = 3,
                .right_depth_stride = 1,
            },
            .left = left[row * 3 ..][0..3],
            .right = &right_transposed,
            .sums = &sums,
        });

        try std.testing.expectEqualSlices(f32, expected[row * 2 ..][0..2], &sums);
    }
}

test "geometry follows numpy matmul promotion and batch broadcasting" {
    const left = try Shape.init(&.{ 2, 1, 3, 4 });
    const right = try Shape.init(&.{ 5, 4, 6 });
    const geometry = try geometry_of(.{ .left = &left, .right = &right });

    try std.testing.expectEqualSlices(u64, &.{ 2, 5, 3, 6 }, geometry.output.slice());

    const vector = try Shape.init(&.{4});
    const vector_geometry = try geometry_of(.{ .left = &vector, .right = &right });

    try std.testing.expectEqualSlices(u64, &.{ 5, 6 }, vector_geometry.output.slice());

    const wrong = try Shape.init(&.{ 3, 5 });

    const rejected = geometry_of(.{ .left = &left, .right = &wrong });

    try std.testing.expectError(error.ShapeInvalid, rejected);
}

test "determinant is multiplicative" {
    var left = [_]f64{ 2, 1, 0, 1, 3, 1, 0, 1, 4 };
    var right = [_]f64{ 1, 2, 3, 0, 1, 4, 5, 6, 0 };
    var product: [9]f64 = @splat(0);

    for (0..3) |row| {
        for (0..3) |column| {
            for (0..3) |depth_index| {
                const term = left[row * 3 + depth_index] * right[depth_index * 3 + column];

                product[row * 3 + column] += term;
            }
        }
    }

    const expected = determinant_of(&left, 3) * determinant_of(&right, 3);

    try std.testing.expectApproxEqAbs(expected, determinant_of(&product, 3), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 18), expected, 1e-9);
}

test "einsum contracts a matrix product and takes a trace" {
    const shape = try Shape.init(&.{ 2, 2 });

    var left_storage: [32]u8 align(16) = undefined;
    var right_storage: [32]u8 align(16) = undefined;
    var output_storage: [32]u8 align(16) = undefined;
    var trace_storage: [16]u8 align(16) = undefined;

    const left = tensor_of(.double, shape, &left_storage);
    const right = tensor_of(.double, shape, &right_storage);
    var output = tensor_of(.double, shape, &output_storage);

    @memcpy(left.items(f64), &[_]f64{ 1, 2, 3, 4 });
    @memcpy(right.items(f64), &[_]f64{ 5, 6, 7, 8 });

    const product = try equation_parse("ij,jk", &.{ shape, shape });

    einsum_typed(.double, &.{
        .equation = &product,
        .inputs = &.{ &left, &right },
        .output = &output,
    });

    try std.testing.expectEqualSlices(f64, &.{ 19, 22, 43, 50 }, output.items(f64));

    const diagonal = try equation_parse("ii", &.{shape});

    try std.testing.expectEqual(@as(u8, 0), diagonal.output.rank);

    var trace = tensor_of(.double, Shape.scalar, trace_storage[0..8]);

    einsum_typed(.double, &.{ .equation = &diagonal, .inputs = &.{&left}, .output = &trace });

    try std.testing.expectEqual(@as(f64, 5), trace.items(f64)[0]);
    try std.testing.expectError(error.AttributeInvalid, equation_parse("i.j", &.{shape}));
}

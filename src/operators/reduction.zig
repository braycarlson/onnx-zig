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
const Walker = broadcast.Walker;
const assert = std.debug.assert;

pub const operators = [_]Operator{
    .argument_maximum,
    .argument_minimum,
    .cumulative_sum,
    .hardmax,
    .log_softmax,
    .reduce_l1,
    .reduce_l2,
    .reduce_log_sum,
    .reduce_log_sum_exponential,
    .reduce_maximum,
    .reduce_mean,
    .reduce_minimum,
    .reduce_product,
    .reduce_sum,
    .reduce_sum_square,
    .softmax,
    .top_k,
    .unique,
};

const Fold = enum {
    absolute_sum,
    euclidean,
    log_sum,
    log_sum_exponential,
    maximum,
    mean,
    minimum,
    product,
    square_sum,
    sum,
};

const Category = enum {
    integer,
    real,
    text,
};

const Mask = u16;

const Geometry = struct {
    kept: Shape,
    reduced: Shape,
    strides: [Shape.rank_max]u64,
};

const Reduction = struct {
    keep: bool,
    mask: Mask,
};

const AxisRequest = struct {
    axis: i64,
    rank: u8,
};

const Axes = struct {
    count: u32,
    values: [Shape.rank_max]i64,

    fn slice(axes: *const Axes) []const i64 {
        assert(axes.count <= Shape.rank_max);

        const result = axes.values[0..axes.count];

        assert(result.len == axes.count);

        return result;
    }
};

const Plan = struct {
    geometry: Geometry,
    output: Shape,
};

const PlanRequest = struct {
    axes: ?*const Tensor,
    operator: Operator,
    shape: *const Shape,
};

const Job = struct {
    fold: Fold,
    geometry: *const Geometry,
    source: *const Tensor,
    target: *Tensor,
};

const ArgumentJob = struct {
    axis: u8,
    geometry: *const Geometry,
    select_last: bool,
    source: *const Tensor,
    target: *Tensor,
    want: std.math.Order,
};

const SoftmaxJob = struct {
    geometry: *const Geometry,
    operator: Operator,
    source: *const Tensor,
    target: *Tensor,
};

const CumulativeJob = struct {
    axis: u8,
    exclusive: bool,
    geometry: *const Geometry,
    reverse: bool,
    source: *const Tensor,
    target: *Tensor,
};

const TopJob = struct {
    axis: u8,
    count: u64,
    indices: ?*Tensor,
    largest: bool,
    order: []u32,
    source: *const Tensor,
    target: *Tensor,
};

const UniqueJob = struct {
    layout: Layout,
    outputs: []Value,
    sorted: bool,
    source: *const Tensor,
};

const Group = struct {
    base: u64,
    walker: *const Walker,
};

const Pair = struct {
    left: u32,
    right: u32,
};

const Offsets = struct {
    left: u64,
    right: u64,
};

const Sift = struct {
    heap: []u32,
    root: u32,
};

const Buckets = struct {
    counts: []u32,
    firsts: []u32,
    groups: []u32,
    order: []u32,
    positions: []u32,
    unique: u32,
};

const Layout = struct {
    axis: ?u8,
    count: u64,
    inner: u64,
    size: u64,

    const Position = struct {
        element: u64,
        slice: u64,
    };

    fn offset(layout: *const Layout, position: Position) u64 {
        assert(position.slice < layout.count);
        assert(position.element < layout.size);

        const outer = @divFloor(position.element, layout.inner);
        const inner = @mod(position.element, layout.inner);
        const result = (outer * layout.count + position.slice) * layout.inner + inner;

        assert(result < layout.count * layout.size);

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

    switch (operator) {
        .reduce_l1,
        .reduce_l2,
        .reduce_log_sum,
        .reduce_log_sum_exponential,
        .reduce_maximum,
        .reduce_mean,
        .reduce_minimum,
        .reduce_product,
        .reduce_sum,
        .reduce_sum_square,
        => try infer_reduce(operator, context, inputs, outputs),
        .argument_maximum, .argument_minimum => try infer_argument(context, inputs, outputs),
        .hardmax, .log_softmax, .softmax => try infer_softmax(context, inputs, outputs),
        .cumulative_sum => try infer_cumulative_sum(inputs, outputs),
        .top_k => try infer_top_k(context, inputs, outputs),
        .unique => try infer_unique(context, inputs, outputs),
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
        .reduce_l1,
        .reduce_l2,
        .reduce_log_sum,
        .reduce_log_sum_exponential,
        .reduce_maximum,
        .reduce_mean,
        .reduce_minimum,
        .reduce_product,
        .reduce_sum,
        .reduce_sum_square,
        => try execute_reduce(operator, context, inputs, outputs),
        .argument_maximum, .argument_minimum => {
            try execute_argument(operator, context, inputs, outputs);
        },
        .hardmax, .log_softmax, .softmax => try execute_softmax(operator, context, inputs, outputs),
        .cumulative_sum => try execute_cumulative_sum(context, inputs, outputs),
        .top_k => try execute_top_k(context, inputs, outputs),
        .unique => try execute_unique(context, inputs, outputs),
        else => unreachable,
    }
}

fn LaneType(comptime data_type: DataType) type {
    return struct {
        const Native = data_type.NativeType();

        const category: Category = switch (data_type) {
            .float, .double, .float16, .bfloat16 => .real,
            .string => .text,
            else => .integer,
        };

        const integral = data_type.is_integer();

        const Key = switch (category) {
            .real => f64,
            .integer => if (data_type == .bool) u8 else Native,
            .text => Native,
        };

        fn load(values: []const Native, index: u64) f64 {
            comptime assert(category != .text);
            assert(index < values.len);

            return switch (data_type) {
                .float, .double, .float16 => @floatCast(values[index]),
                .bfloat16 => cast.bfloat16_decode(values[index]),
                .bool => @floatFromInt(@intFromBool(values[index])),
                else => @floatFromInt(values[index]),
            };
        }

        fn store(values: []Native, index: u64, value: f64) void {
            assert(index < values.len);
            comptime assert(category != .text);

            if (comptime integral) assert(!std.math.isNan(value));

            values[index] = switch (data_type) {
                .float, .double, .float16 => @floatCast(value),
                .bfloat16 => cast.bfloat16_encode(@floatCast(value)),
                .bool => value != 0,
                else => saturate(Native, value),
            };
        }

        fn key(values: []const Native, index: u64) Key {
            assert(index < values.len);

            return switch (category) {
                .real => load(values, index),
                .integer => if (data_type == .bool) @intFromBool(values[index]) else values[index],
                .text => values[index],
            };
        }

        fn compare(values: []const Native, offsets: Offsets) std.math.Order {
            assert(offsets.left < values.len);
            assert(offsets.right < values.len);

            const left = key(values, offsets.left);
            const right = key(values, offsets.right);

            return switch (category) {
                .integer => std.math.order(left, right),
                .real => real: {
                    if (std.math.isNan(left)) break :real if (std.math.isNan(right)) .eq else .gt;
                    if (std.math.isNan(right)) break :real .lt;

                    break :real std.math.order(left, right);
                },
                .text => std.mem.order(u8, left, right),
            };
        }
    };
}

fn saturate(comptime T: type, value: f64) T {
    comptime assert(@typeInfo(T) == .int);

    assert(!std.math.isNan(value));

    const truncated = @trunc(value);
    const low: f64 = @floatFromInt(std.math.minInt(T));
    const high: f64 = @floatFromInt(std.math.maxInt(T));

    if (truncated <= low) return std.math.minInt(T);
    if (truncated >= high) return std.math.maxInt(T);

    const result: T = @intFromFloat(truncated);

    assert(@as(f64, @floatFromInt(result)) == truncated);

    return result;
}

fn ordered_supports(data_type: DataType) bool {
    return switch (data_type) {
        .float, .double, .float16, .bfloat16 => true,
        .int8, .int16, .int32, .int64 => true,
        .uint8, .uint16, .uint32, .uint64 => true,
        else => false,
    };
}

fn real_supports(data_type: DataType) bool {
    return switch (data_type) {
        .float, .double, .float16, .bfloat16 => true,
        else => false,
    };
}

fn unique_supports(data_type: DataType) bool {
    return switch (data_type) {
        .bool, .string => true,
        else => ordered_supports(data_type),
    };
}

fn reduce_supports(fold: Fold, data_type: DataType) bool {
    return switch (data_type) {
        .bool => fold == .maximum or fold == .minimum,
        else => ordered_supports(data_type),
    };
}

fn fold_of(operator: Operator) Fold {
    return switch (operator) {
        .reduce_l1 => .absolute_sum,
        .reduce_l2 => .euclidean,
        .reduce_log_sum => .log_sum,
        .reduce_log_sum_exponential => .log_sum_exponential,
        .reduce_maximum => .maximum,
        .reduce_mean => .mean,
        .reduce_minimum => .minimum,
        .reduce_product => .product,
        .reduce_sum => .sum,
        .reduce_sum_square => .square_sum,
        else => unreachable,
    };
}

fn fold_exact(fold: Fold) bool {
    return switch (fold) {
        .absolute_sum, .maximum, .minimum, .product, .square_sum, .sum => true,
        .euclidean, .log_sum, .log_sum_exponential, .mean => false,
    };
}

fn axes_from_input(operator: Operator, opset: i64) bool {
    assert(opset >= 0);
    assert(fold_of(operator) != .sum or operator == .reduce_sum);

    if (operator == .reduce_sum) return opset >= 13;

    return opset >= 18;
}

fn axis_resolve(request: AxisRequest) Error!u8 {
    assert(request.rank <= Shape.rank_max);

    if (request.axis == std.math.minInt(i64)) return error.AttributeInvalid;

    const result = Shape.axis_normalize(request.rank, request.axis) orelse {
        return error.AttributeInvalid;
    };

    assert(result < request.rank);

    return result;
}

fn mask_of(axis: u8) Mask {
    assert(axis < Shape.rank_max);

    const result = @as(Mask, 1) << @intCast(axis);

    assert(result != 0);

    return result;
}

fn mask_all(rank: u8) Mask {
    assert(rank <= Shape.rank_max);

    const result = (@as(Mask, 1) << @intCast(rank)) - 1;

    assert(result >> @intCast(rank) == 0);

    return result;
}

fn mask_has(mask: Mask, axis: u32) bool {
    assert(axis < Shape.rank_max);
    assert(mask >> Shape.rank_max == 0);

    return ((mask >> @intCast(axis)) & 1) != 0;
}

fn geometry_of(shape: *const Shape, mask: Mask) Geometry {
    assert(shape.rank <= Shape.rank_max);
    assert(mask >> @intCast(shape.rank) == 0);

    var kept = shape.*;
    var reduced = shape.*;

    for (0..shape.rank) |axis| {
        if (mask_has(mask, @intCast(axis))) {
            kept.dimensions[axis] = 1;
        } else {
            reduced.dimensions[axis] = 1;
        }
    }

    const result: Geometry = .{ .kept = kept, .reduced = reduced, .strides = shape.strides() };

    assert(kept.count() * reduced.count() == shape.count());

    return result;
}

fn shape_reduced(shape: *const Shape, reduction: Reduction) Error!Shape {
    assert(shape.rank <= Shape.rank_max);
    assert(reduction.mask >> @intCast(shape.rank) == 0);

    var dimensions: [Shape.rank_max]u64 = @splat(0);
    var rank: u32 = 0;

    for (shape.slice(), 0..) |dimension, axis| {
        if (mask_has(reduction.mask, @intCast(axis))) {
            if (reduction.keep) {
                dimensions[rank] = 1;
                rank += 1;
            }
        } else {
            dimensions[rank] = dimension;
            rank += 1;
        }
    }

    const result = try Shape.init(dimensions[0..rank]);

    assert(result.rank <= shape.rank);

    return result;
}

fn infer_reduce(
    operator: Operator,
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);

    if (!reduce_supports(fold_of(operator), data.data_type)) return error.TypeUnsupported;

    var axes: ?*const Tensor = null;

    if (axes_from_input(operator, context.opset)) {
        if (context_module.input_optional(inputs, 1)) |operand| axes = try operand.known();
    }

    const plan = try reduce_plan(context, .{
        .axes = axes,
        .operator = operator,
        .shape = &data.shape,
    });

    outputs[0].set(data.data_type, plan.output);
}

fn reduce_axes(context: *const Context, request: PlanRequest) Error!Axes {
    assert(request.shape.rank <= Shape.rank_max);
    assert(context.opset >= 0);

    var result: Axes = .{ .count = 0, .values = @splat(0) };

    if (!axes_from_input(request.operator, context.opset)) {
        const attribute = try context.ints("axes", &.{});

        if (attribute.len > Shape.rank_max) return error.AttributeInvalid;

        @memcpy(result.values[0..attribute.len], attribute);
        result.count = @intCast(attribute.len);

        return result;
    }

    const tensor = request.axes orelse return result;
    const values = tensor.integers(&result.values) catch return error.InputInvalid;

    result.count = @intCast(values.len);

    assert(result.count <= Shape.rank_max);

    return result;
}

fn reduce_plan(context: *const Context, request: PlanRequest) Error!Plan {
    assert(request.shape.rank <= Shape.rank_max);
    assert(context.opset >= 0);

    const axes = try reduce_axes(context, request);
    const keep = try context.int("keepdims", 1) != 0;
    const noop = try context.int("noop_with_empty_axes", 0) != 0;
    const rank = request.shape.rank;
    const everything = axes.count == 0 and !noop;

    var mask: Mask = if (everything) mask_all(rank) else 0;

    for (axes.slice()) |axis| {
        mask |= mask_of(try axis_resolve(.{ .axis = axis, .rank = rank }));
    }

    const geometry = geometry_of(request.shape, mask);
    const output = try shape_reduced(request.shape, .{ .keep = keep, .mask = mask });

    assert(output.count() == geometry.kept.count());

    return .{ .geometry = geometry, .output = output };
}

fn execute_reduce(
    operator: Operator,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const source = try context_module.tensor_input(inputs, 0);
    const target = try context_module.tensor_output(outputs, 0);
    const from_input = axes_from_input(operator, context.opset);
    const axes = if (from_input) context_module.tensor_input_optional(inputs, 1) else null;
    const fold = fold_of(operator);

    if (!reduce_supports(fold, source.data_type)) return error.TypeUnsupported;

    const plan = try reduce_plan(context, .{
        .axes = axes,
        .operator = operator,
        .shape = &source.shape,
    });

    const job: Job = .{
        .fold = fold,
        .geometry = &plan.geometry,
        .source = source,
        .target = target,
    };

    switch (source.data_type) {
        inline .float, .double, .float16, .bfloat16 => |constant| {
            reduce_kernel(constant, FloatAccumulatorType(constant), &job);
        },
        inline .int8,
        .int16,
        .int32,
        .int64,
        .uint8,
        .uint16,
        .uint32,
        .uint64,
        .bool,
        => |constant| {
            if (fold_exact(fold)) {
                reduce_kernel(constant, IntegerAccumulatorType(constant), &job);
            } else {
                reduce_kernel(constant, FloatAccumulatorType(constant), &job);
            }
        },
        else => return error.TypeUnsupported,
    }
}

fn reduce_kernel(comptime data_type: DataType, comptime Accumulator: type, job: *const Job) void {
    assert(job.source.data_type == data_type);
    assert(job.target.count() == job.geometry.kept.count());

    const source = job.source.items(data_type.NativeType());
    const target = job.target.items(data_type.NativeType());
    const template = Walker.strided(&job.geometry.reduced, &.{job.geometry.strides});

    var outer = Walker.strided(&job.geometry.kept, &.{job.geometry.strides});

    for (0..@intCast(outer.count)) |target_index| {
        var accumulator: Accumulator = .init(job.fold);
        var inner = template;

        for (0..@intCast(inner.count)) |_| {
            accumulator.add(source, outer.offsets[0] + inner.offsets[0]);
            inner.step();
        }

        accumulator.store(target, target_index);
        outer.step();
    }
}

fn FloatAccumulatorType(comptime data_type: DataType) type {
    const Native = data_type.NativeType();

    return struct {
        count: u64,
        fold: Fold,
        maximum: f64,
        total: f64,

        const Accumulator = @This();

        fn init(fold: Fold) Accumulator {
            const result: Accumulator = .{
                .count = 0,
                .fold = fold,
                .maximum = -std.math.inf(f64),
                .total = switch (fold) {
                    .product => 1,
                    .maximum => -std.math.inf(f64),
                    .minimum => std.math.inf(f64),
                    else => 0,
                },
            };

            assert(result.count == 0);

            return result;
        }

        fn add(accumulator: *Accumulator, source: []const Native, offset: u64) void {
            assert(offset < source.len);
            assert(accumulator.count < Shape.count_max);

            const value = LaneType(data_type).load(source, offset);

            accumulator.count += 1;

            switch (accumulator.fold) {
                .sum, .mean, .log_sum => accumulator.total += value,
                .square_sum, .euclidean => accumulator.total += value * value,
                .absolute_sum => accumulator.total += @abs(value),
                .product => accumulator.total *= value,
                .maximum, .minimum => accumulator.extremum(source, offset),
                .log_sum_exponential => accumulator.exponential(source, offset),
            }
        }

        fn extremum(accumulator: *Accumulator, source: []const Native, offset: u64) void {
            assert(offset < source.len);
            assert(accumulator.count > 0);

            if (std.math.isNan(accumulator.total)) return;

            const value = LaneType(data_type).load(source, offset);

            const replace = switch (accumulator.fold) {
                .maximum => !(value <= accumulator.total),
                .minimum => !(value >= accumulator.total),
                else => unreachable,
            };

            if (replace) accumulator.total = value;
        }

        fn exponential(accumulator: *Accumulator, source: []const Native, offset: u64) void {
            assert(offset < source.len);
            assert(accumulator.fold == .log_sum_exponential);

            const value = LaneType(data_type).load(source, offset);

            if (value > accumulator.maximum) {
                const scale = @exp(accumulator.maximum - value);

                accumulator.total = accumulator.total * scale + 1;
                accumulator.maximum = value;

                return;
            }

            if (accumulator.maximum == -std.math.inf(f64)) return;

            accumulator.total += @exp(value - accumulator.maximum);
        }

        fn store(accumulator: *const Accumulator, target: []Native, index: u64) void {
            assert(index < target.len);
            assert(accumulator.count <= Shape.count_max);

            const count: f64 = @floatFromInt(accumulator.count);

            const result: f64 = switch (accumulator.fold) {
                .euclidean => @sqrt(accumulator.total),
                .mean => accumulator.total / count,
                .log_sum => @log(accumulator.total),
                .log_sum_exponential => accumulator.maximum + @log(accumulator.total),
                else => accumulator.total,
            };

            var stored = result;

            if (comptime LaneType(data_type).integral) {
                if (std.math.isNan(result)) stored = 0;
            }

            LaneType(data_type).store(target, index, stored);
        }
    };
}

fn IntegerAccumulatorType(comptime data_type: DataType) type {
    const Native = data_type.NativeType();
    const Key = LaneType(data_type).Key;

    return struct {
        count: u64,
        fold: Fold,
        total: Key,

        const Accumulator = @This();

        fn init(fold: Fold) Accumulator {
            const result: Accumulator = .{
                .count = 0,
                .fold = fold,
                .total = switch (fold) {
                    .product => 1,
                    .maximum => std.math.minInt(Key),
                    .minimum => std.math.maxInt(Key),
                    else => 0,
                },
            };

            assert(fold_exact(result.fold));

            return result;
        }

        fn add(accumulator: *Accumulator, source: []const Native, offset: u64) void {
            assert(offset < source.len);
            assert(accumulator.count < Shape.count_max);

            const value = LaneType(data_type).key(source, offset);

            accumulator.count += 1;

            switch (accumulator.fold) {
                .sum => accumulator.total +%= value,
                .square_sum => accumulator.total +%= value *% value,
                .absolute_sum => accumulator.total +%= if (value < 0) 0 -% value else value,
                .product => accumulator.total *%= value,
                .maximum => accumulator.total = @max(accumulator.total, value),
                .minimum => accumulator.total = @min(accumulator.total, value),
                .euclidean, .log_sum, .log_sum_exponential, .mean => unreachable,
            }
        }

        fn store(accumulator: *const Accumulator, target: []Native, index: u64) void {
            assert(index < target.len);
            assert(accumulator.count <= Shape.count_max);

            if (comptime data_type == .bool) {
                target[index] = accumulator.total != 0;
            } else {
                target[index] = accumulator.total;
            }
        }
    };
}

fn infer_argument(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);

    if (!ordered_supports(data.data_type)) return error.TypeUnsupported;

    const axis = try axis_resolve(.{ .axis = try context.int("axis", 0), .rank = data.shape.rank });
    const keep = try context.int("keepdims", 1) != 0;

    if (data.shape.dimensions[axis] == 0) return error.ShapeInvalid;

    const output = try shape_reduced(&data.shape, .{ .keep = keep, .mask = mask_of(axis) });

    outputs[0].set(.int64, output);
}

fn execute_argument(
    operator: Operator,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const source = try context_module.tensor_input(inputs, 0);
    const target = try context_module.tensor_output(outputs, 0);
    const axis_raw = try context.int("axis", 0);
    const axis = try axis_resolve(.{ .axis = axis_raw, .rank = source.shape.rank });
    const geometry = geometry_of(&source.shape, mask_of(axis));

    const job: ArgumentJob = .{
        .axis = axis,
        .geometry = &geometry,
        .select_last = try context.int("select_last_index", 0) != 0,
        .source = source,
        .target = target,
        .want = if (operator == .argument_maximum) .gt else .lt,
    };

    switch (source.data_type) {
        inline .float,
        .double,
        .float16,
        .bfloat16,
        .int8,
        .int16,
        .int32,
        .int64,
        .uint8,
        .uint16,
        .uint32,
        .uint64,
        => |constant| argument_kernel(constant, &job),
        else => return error.TypeUnsupported,
    }
}

fn argument_kernel(comptime data_type: DataType, job: *const ArgumentJob) void {
    assert(job.source.data_type == data_type);
    assert(job.target.count() == job.geometry.kept.count());

    const source = job.source.items(data_type.NativeType());
    const target = job.target.items(i64);
    const length = job.source.shape.dimensions[job.axis];
    const stride = job.geometry.strides[job.axis];

    var outer = Walker.strided(&job.geometry.kept, &.{job.geometry.strides});

    for (target) |*result| {
        const base = outer.offsets[0];

        var best: u64 = 0;

        for (1..@intCast(length)) |position| {
            const order = LaneType(data_type).compare(source, .{
                .left = base + position * stride,
                .right = base + best * stride,
            });

            const tie = order == .eq;
            const take = order == job.want or (tie and job.select_last);

            if (take) best = position;
        }

        result.* = @intCast(best);
        outer.step();
    }
}

fn softmax_mask(context: *const Context, shape: *const Shape) Error!Mask {
    assert(shape.rank <= Shape.rank_max);
    assert(context.opset >= 0);

    const legacy = context.opset < 13;
    const axis_default: i64 = if (legacy) 1 else -1;
    const axis_raw = try context.int("axis", axis_default);
    const axis = try axis_resolve(.{ .axis = axis_raw, .rank = shape.rank });

    if (!legacy) return mask_of(axis);

    const result = mask_all(shape.rank) & ~(mask_of(axis) - 1);

    assert(mask_has(result, axis));

    return result;
}

fn infer_softmax(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);

    if (!real_supports(data.data_type)) return error.TypeUnsupported;

    _ = try softmax_mask(context, &data.shape);

    outputs[0].set(data.data_type, data.shape);
}

fn execute_softmax(
    operator: Operator,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const source = try context_module.tensor_input(inputs, 0);
    const target = try context_module.tensor_output(outputs, 0);
    const geometry = geometry_of(&source.shape, try softmax_mask(context, &source.shape));

    const job: SoftmaxJob = .{
        .geometry = &geometry,
        .operator = operator,
        .source = source,
        .target = target,
    };

    switch (source.data_type) {
        inline .float, .double, .float16, .bfloat16 => |constant| softmax_kernel(constant, &job),
        else => return error.TypeUnsupported,
    }
}

fn softmax_kernel(comptime data_type: DataType, job: *const SoftmaxJob) void {
    assert(job.source.data_type == data_type);
    assert(job.target.count() == job.source.count());

    const template = Walker.strided(&job.geometry.reduced, &.{job.geometry.strides});

    var outer = Walker.strided(&job.geometry.kept, &.{job.geometry.strides});

    for (0..@intCast(outer.count)) |_| {
        const group: Group = .{ .base = outer.offsets[0], .walker = &template };

        switch (job.operator) {
            .hardmax => hardmax_group(data_type, job, group),
            .softmax, .log_softmax => exponential_group(data_type, job, group),
            else => unreachable,
        }

        outer.step();
    }
}

fn hardmax_group(comptime data_type: DataType, job: *const SoftmaxJob, group: Group) void {
    assert(group.walker.count <= job.source.count());
    assert(job.operator == .hardmax);

    const source = job.source.items(data_type.NativeType());
    const target = job.target.items(data_type.NativeType());

    var best = group.base;
    var inner = group.walker.*;

    for (0..@intCast(inner.count)) |_| {
        const offset = group.base + inner.offsets[0];

        if (LaneType(data_type).compare(source, .{ .left = offset, .right = best }) == .gt) {
            best = offset;
        }

        inner.step();
    }

    inner = group.walker.*;

    for (0..@intCast(inner.count)) |_| {
        const offset = group.base + inner.offsets[0];
        const value: f64 = if (offset == best) 1 else 0;

        LaneType(data_type).store(target, offset, value);
        inner.step();
    }
}

fn exponential_group(comptime data_type: DataType, job: *const SoftmaxJob, group: Group) void {
    assert(group.walker.count <= job.source.count());
    assert(job.operator != .hardmax);

    const source = job.source.items(data_type.NativeType());
    const target = job.target.items(data_type.NativeType());

    var maximum = -std.math.inf(f64);
    var inner = group.walker.*;

    for (0..@intCast(inner.count)) |_| {
        maximum = @max(maximum, LaneType(data_type).load(source, group.base + inner.offsets[0]));
        inner.step();
    }

    var total: f64 = 0;

    inner = group.walker.*;

    for (0..@intCast(inner.count)) |_| {
        total += @exp(LaneType(data_type).load(source, group.base + inner.offsets[0]) - maximum);
        inner.step();
    }

    const logarithm = @log(total);

    inner = group.walker.*;

    for (0..@intCast(inner.count)) |_| {
        const offset = group.base + inner.offsets[0];
        const shifted = LaneType(data_type).load(source, offset) - maximum;
        const value = if (job.operator == .softmax) @exp(shifted) / total else shifted - logarithm;

        LaneType(data_type).store(target, offset, value);
        inner.step();
    }
}

fn infer_cumulative_sum(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const data = try context_module.input(inputs, 0);

    _ = try context_module.input(inputs, 1);

    if (!ordered_supports(data.data_type)) return error.TypeUnsupported;

    outputs[0].set(data.data_type, data.shape);
}

fn execute_cumulative_sum(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(context.opset >= 0);
    assert(inputs.len < std.math.maxInt(u32));

    const source = try context_module.tensor_input(inputs, 0);
    const target = try context_module.tensor_output(outputs, 0);
    const axis_tensor = try context_module.tensor_input(inputs, 1);

    var buffer: [1]i64 = undefined;

    const axis_values = axis_tensor.integers(&buffer) catch return error.InputInvalid;

    if (axis_values.len != 1) return error.InputInvalid;

    const axis = try axis_resolve(.{ .axis = axis_values[0], .rank = source.shape.rank });
    const geometry = geometry_of(&source.shape, mask_of(axis));

    const job: CumulativeJob = .{
        .axis = axis,
        .exclusive = try context.int("exclusive", 0) != 0,
        .geometry = &geometry,
        .reverse = try context.int("reverse", 0) != 0,
        .source = source,
        .target = target,
    };

    switch (source.data_type) {
        inline .float,
        .double,
        .float16,
        .bfloat16,
        .int8,
        .int16,
        .int32,
        .int64,
        .uint8,
        .uint16,
        .uint32,
        .uint64,
        => |constant| cumulative_kernel(constant, &job),
        else => return error.TypeUnsupported,
    }
}

fn cumulative_kernel(comptime data_type: DataType, job: *const CumulativeJob) void {
    assert(job.source.data_type == data_type);
    assert(job.target.count() == job.source.count());

    const Element = LaneType(data_type);
    const integral = Element.integral;
    const Sum = if (integral) data_type.NativeType() else f64;
    const source = job.source.items(data_type.NativeType());
    const target = job.target.items(data_type.NativeType());
    const length = job.source.shape.dimensions[job.axis];
    const stride = job.geometry.strides[job.axis];

    var outer = Walker.strided(&job.geometry.kept, &.{job.geometry.strides});

    for (0..@intCast(outer.count)) |_| {
        var total: Sum = 0;

        for (0..@intCast(length)) |step| {
            const position = if (job.reverse) length - 1 - step else step;
            const offset = outer.offsets[0] + position * stride;
            const value: Sum = if (integral) source[offset] else Element.load(source, offset);
            const running = if (integral) total +% value else total + value;
            const result = if (job.exclusive) total else running;

            total = running;

            if (integral) {
                target[offset] = result;
            } else {
                Element.store(target, offset, result);
            }
        }

        outer.step();
    }
}

fn top_k_value(context: *const Context, source: ?*const Tensor) Error!u64 {
    assert(context.opset >= 0);

    if (source) |tensor| assert(tensor.data_type != .undefined);

    if (context.opset < 10) {
        const attribute = try context.int_required("k");

        if (attribute < 0) return error.AttributeInvalid;

        const result: u64 = @intCast(attribute);

        assert(result <= std.math.maxInt(i64));

        return result;
    }

    const tensor = source orelse return error.InputMissing;

    var buffer: [1]i64 = undefined;

    const values = tensor.integers(&buffer) catch return error.InputInvalid;

    if (values.len != 1) return error.InputInvalid;
    if (values[0] < 0) return error.ValueInvalid;

    const result: u64 = @intCast(values[0]);

    assert(result <= std.math.maxInt(i64));

    return result;
}

fn infer_top_k(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);

    if (!ordered_supports(data.data_type)) return error.TypeUnsupported;

    var source: ?*const Tensor = null;

    if (context.opset >= 10) source = try (try context_module.input(inputs, 1)).known();

    const count = try top_k_value(context, source);
    const axis_raw = try context.int("axis", -1);
    const axis = try axis_resolve(.{ .axis = axis_raw, .rank = data.shape.rank });
    const length = data.shape.dimensions[axis];

    if (count > length) return error.ValueInvalid;
    if (length > std.math.maxInt(u32)) return error.CapacityExceeded;

    var shape = data.shape;

    shape.dimensions[axis] = count;
    outputs[0].set(data.data_type, shape);

    if (outputs.len > 1) outputs[1].set(.int64, shape);

    context.scratch_request(length * @sizeOf(u32));
}

fn execute_top_k(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const source = try context_module.tensor_input(inputs, 0);
    const requested = if (context.opset >= 10) try context_module.tensor_input(inputs, 1) else null;
    const axis_raw = try context.int("axis", -1);
    const axis = try axis_resolve(.{ .axis = axis_raw, .rank = source.shape.rank });

    const job: TopJob = .{
        .axis = axis,
        .count = try top_k_value(context, requested),
        .indices = context_module.tensor_output_optional(outputs, 1),
        .largest = try context.int("largest", 1) != 0,
        .order = try context.scratch_take(u32, source.shape.dimensions[axis]),
        .source = source,
        .target = try context_module.tensor_output(outputs, 0),
    };

    switch (source.data_type) {
        inline .float,
        .double,
        .float16,
        .bfloat16,
        .int8,
        .int16,
        .int32,
        .int64,
        .uint8,
        .uint16,
        .uint32,
        .uint64,
        => |constant| top_k_kernel(constant, &job),
        else => return error.TypeUnsupported,
    }
}

fn top_k_kernel(comptime data_type: DataType, job: *const TopJob) void {
    assert(job.source.data_type == data_type);
    assert(job.target.shape.dimensions[job.axis] == job.count);

    const length = job.source.shape.dimensions[job.axis];

    if (length == 0) return;

    const source = job.source.items(data_type.NativeType());
    const target = job.target.items(data_type.NativeType());
    const indices: ?[]i64 = if (job.indices) |tensor| tensor.items(i64) else null;
    const source_strides = job.source.shape.strides();
    const target_strides = job.target.shape.strides();

    var kept = job.source.shape;

    kept.dimensions[job.axis] = 1;

    var outer = Walker.strided(&kept, &.{ source_strides, target_strides });

    for (0..@intCast(outer.count)) |_| {
        const ranking: TopOrderType(data_type) = .{
            .base = outer.offsets[0],
            .largest = job.largest,
            .source = source,
            .stride = source_strides[job.axis],
        };

        for (job.order, 0..) |*slot, position| {
            slot.* = @intCast(position);
        }

        heap_sort(TopOrderType(data_type), &ranking, job.order);

        for (0..@intCast(job.count)) |rank| {
            const offset = outer.offsets[1] + rank * target_strides[job.axis];
            const chosen = job.order[rank];

            target[offset] = source[ranking.base + chosen * ranking.stride];

            if (indices) |slots| slots[offset] = chosen;
        }

        outer.step();
    }
}

fn TopOrderType(comptime data_type: DataType) type {
    return struct {
        base: u64,
        largest: bool,
        source: []const data_type.NativeType(),
        stride: u64,

        fn valid(order: *const @This()) bool {
            assert(order.stride > 0);

            return order.base < order.source.len;
        }

        fn before(order: *const @This(), pair: Pair) bool {
            assert(pair.left != pair.right);
            assert(order.base < order.source.len);

            const comparison = LaneType(data_type).compare(order.source, .{
                .left = order.base + pair.left * order.stride,
                .right = order.base + pair.right * order.stride,
            });

            if (comparison == .eq) return pair.left < pair.right;
            if (order.largest) return comparison == .gt;

            return comparison == .lt;
        }
    };
}

fn heap_sort(comptime Order: type, order: *const Order, indices: []u32) void {
    assert(indices.len <= std.math.maxInt(u32));
    assert(order.valid());

    const count: u32 = @intCast(indices.len);

    if (count < 2) return;

    const half = @divFloor(count, 2);

    for (0..half) |step| {
        const root: u32 = half - 1 - @as(u32, @intCast(step));

        heap_sift(Order, order, &.{ .heap = indices, .root = root });
    }

    for (1..count) |step| {
        const end = count - @as(u32, @intCast(step));

        std.mem.swap(u32, &indices[0], &indices[end]);
        heap_sift(Order, order, &.{ .heap = indices[0..end], .root = 0 });
    }

    for (1..count) |position| {
        assert(!order.before(.{ .left = indices[position], .right = indices[position - 1] }));
    }
}

fn heap_sift(comptime Order: type, order: *const Order, sift: *const Sift) void {
    assert(sift.root < sift.heap.len);
    assert(order.valid());

    const heap = sift.heap;
    const length = heap.len;

    var root: u64 = sift.root;

    for (0..64) |_| {
        const left = 2 * root + 1;

        if (left >= length) return;

        var child = left;

        if (left + 1 < length) {
            const pair: Pair = .{ .left = heap[left], .right = heap[left + 1] };

            if (order.before(pair)) child = left + 1;
        }

        if (!order.before(.{ .left = heap[root], .right = heap[child] })) return;

        std.mem.swap(u32, &heap[root], &heap[child]);
        root = child;
    }

    unreachable;
}

fn UniqueOrderType(comptime data_type: DataType) type {
    return struct {
        layout: *const Layout,
        source: []const data_type.NativeType(),

        fn valid(order: *const @This()) bool {
            assert(order.layout.count <= std.math.maxInt(u32));

            return order.source.len == order.layout.count * order.layout.size;
        }

        fn slice_order(order: *const @This(), pair: Pair) std.math.Order {
            assert(pair.left < order.layout.count);
            assert(pair.right < order.layout.count);

            for (0..@intCast(order.layout.size)) |element| {
                const comparison = LaneType(data_type).compare(order.source, .{
                    .left = order.layout.offset(.{ .element = element, .slice = pair.left }),
                    .right = order.layout.offset(.{ .element = element, .slice = pair.right }),
                });

                if (comparison != .eq) return comparison;
            }

            return .eq;
        }

        fn before(order: *const @This(), pair: Pair) bool {
            assert(pair.left != pair.right);
            assert(order.layout.size <= order.source.len);

            const comparison = order.slice_order(pair);

            if (comparison == .eq) return pair.left < pair.right;

            return comparison == .lt;
        }
    };
}

fn unique_layout(context: *const Context, shape: *const Shape) Error!Layout {
    assert(shape.rank <= Shape.rank_max);
    assert(context.opset >= 0);

    if (!context.has("axis")) {
        return .{ .axis = null, .count = shape.count(), .inner = 1, .size = 1 };
    }

    const axis_raw = try context.int_required("axis");
    const axis = try axis_resolve(.{ .axis = axis_raw, .rank = shape.rank });

    var outer: u64 = 1;
    var inner: u64 = 1;

    for (shape.slice(), 0..) |dimension, index| {
        if (index < axis) outer *= dimension;
        if (index > axis) inner *= dimension;
    }

    const result: Layout = .{
        .axis = axis,
        .count = shape.dimensions[axis],
        .inner = inner,
        .size = outer * inner,
    };

    assert(result.count * result.size == shape.count());

    return result;
}

fn unique_shape(shape: *const Shape, layout: *const Layout, unique: u64) Error!Shape {
    assert(shape.rank <= Shape.rank_max);
    assert(unique <= layout.count);

    const axis = layout.axis orelse return Shape.init(&.{unique});

    var result = shape.*;

    result.dimensions[axis] = unique;

    assert(result.rank == shape.rank);

    return result;
}

fn infer_unique(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const data = try context_module.input(inputs, 0);

    if (!unique_supports(data.data_type)) return error.TypeUnsupported;

    const source = try data.known();
    const layout = try unique_layout(context, &data.shape);

    if (layout.count > std.math.maxInt(u32)) return error.CapacityExceeded;

    const unique = switch (data.data_type) {
        inline .float,
        .double,
        .float16,
        .bfloat16,
        .int8,
        .int16,
        .int32,
        .int64,
        .uint8,
        .uint16,
        .uint32,
        .uint64,
        .bool,
        .string,
        => |constant| try unique_count(constant, context, source, &layout),
        else => return error.TypeUnsupported,
    };

    outputs[0].set(data.data_type, try unique_shape(&data.shape, &layout, unique));

    for (outputs[1..], 1..) |*output, index| {
        const length = if (index == 2) layout.count else unique;

        output.set(.int64, try Shape.init(&.{length}));
    }

    context.scratch_request(layout.count * 5 * @sizeOf(u32));
}

fn unique_count(
    comptime data_type: DataType,
    context: *const Context,
    source: *const Tensor,
    layout: *const Layout,
) Error!u64 {
    assert(source.data_type == data_type);
    assert(layout.count <= std.math.maxInt(u32));

    const ranking: UniqueOrderType(data_type) = .{
        .layout = layout,
        .source = source.items(data_type.NativeType()),
    };

    const order = context.scratch_take(u32, layout.count) catch |err| switch (err) {
        error.CapacityExceeded => return unique_count_quadratic(data_type, &ranking),
        else => return err,
    };

    for (order, 0..) |*slot, position| {
        slot.* = @intCast(position);
    }

    heap_sort(UniqueOrderType(data_type), &ranking, order);

    var result: u64 = 0;

    for (order, 0..) |slice, position| {
        var fresh = true;

        if (position > 0) {
            fresh = ranking.slice_order(.{ .left = order[position - 1], .right = slice }) != .eq;
        }

        if (fresh) result += 1;
    }

    assert(result <= layout.count);

    return result;
}

fn unique_count_quadratic(
    comptime data_type: DataType,
    ranking: *const UniqueOrderType(data_type),
) u64 {
    assert(ranking.valid());
    assert(ranking.layout.count <= std.math.maxInt(u32));

    var result: u64 = 0;

    for (0..@intCast(ranking.layout.count)) |slice| {
        var fresh = true;

        for (0..slice) |earlier| {
            const pair: Pair = .{ .left = @intCast(earlier), .right = @intCast(slice) };

            if (ranking.slice_order(pair) == .eq) {
                fresh = false;

                break;
            }
        }

        if (fresh) result += 1;
    }

    assert(result <= ranking.layout.count);

    return result;
}

fn execute_unique(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const source = try context_module.tensor_input(inputs, 0);

    const job: UniqueJob = .{
        .layout = try unique_layout(context, &source.shape),
        .outputs = outputs,
        .sorted = try context.int("sorted", 1) != 0,
        .source = source,
    };

    if (job.layout.count > std.math.maxInt(u32)) return error.CapacityExceeded;

    switch (source.data_type) {
        inline .float,
        .double,
        .float16,
        .bfloat16,
        .int8,
        .int16,
        .int32,
        .int64,
        .uint8,
        .uint16,
        .uint32,
        .uint64,
        .bool,
        .string,
        => |constant| try unique_kernel(constant, context, &job),
        else => return error.TypeUnsupported,
    }
}

fn unique_kernel(
    comptime data_type: DataType,
    context: *const Context,
    job: *const UniqueJob,
) Error!void {
    assert(job.source.data_type == data_type);
    assert(job.layout.count <= std.math.maxInt(u32));

    const count: u32 = @intCast(job.layout.count);
    const scratch = try context.scratch_take(u32, @as(u64, count) * 5);

    const ranking: UniqueOrderType(data_type) = .{
        .layout = &job.layout,
        .source = job.source.items(data_type.NativeType()),
    };

    var buckets: Buckets = .{
        .counts = scratch[0..count],
        .firsts = scratch[count .. 2 * count],
        .groups = scratch[2 * count .. 3 * count],
        .order = scratch[3 * count .. 4 * count],
        .positions = scratch[4 * count .. 5 * count],
        .unique = 0,
    };

    for (buckets.order, 0..) |*slot, position| {
        slot.* = @intCast(position);
    }

    heap_sort(UniqueOrderType(data_type), &ranking, buckets.order);
    unique_group(data_type, &ranking, &buckets);
    unique_position(&buckets, job.sorted);
    try unique_write(data_type, job, &buckets);
}

fn unique_group(
    comptime data_type: DataType,
    ranking: *const UniqueOrderType(data_type),
    buckets: *Buckets,
) void {
    assert(ranking.valid());
    assert(buckets.order.len == ranking.layout.count);

    buckets.unique = 0;

    for (buckets.order, 0..) |slice, position| {
        var fresh = true;

        if (position > 0) {
            const pair: Pair = .{ .left = buckets.order[position - 1], .right = slice };

            fresh = ranking.slice_order(pair) != .eq;
        }

        if (fresh) {
            buckets.firsts[buckets.unique] = slice;
            buckets.counts[buckets.unique] = 0;
            buckets.unique += 1;
        }

        buckets.groups[slice] = buckets.unique - 1;
        buckets.counts[buckets.unique - 1] += 1;
    }

    assert(buckets.unique <= buckets.order.len);
}

fn unique_position(buckets: *const Buckets, sorted: bool) void {
    assert(buckets.unique <= buckets.order.len);
    assert(buckets.positions.len == buckets.order.len);

    if (sorted) {
        for (0..buckets.unique) |group| {
            buckets.positions[group] = @intCast(group);
        }

        return;
    }

    var next: u32 = 0;

    for (buckets.groups, 0..) |group, slice| {
        if (buckets.firsts[group] == slice) {
            buckets.positions[group] = next;
            next += 1;
        }
    }

    assert(next == buckets.unique);
}

fn unique_write(
    comptime data_type: DataType,
    job: *const UniqueJob,
    buckets: *const Buckets,
) Error!void {
    assert(job.source.data_type == data_type);
    assert(buckets.unique <= job.layout.count);

    const source = job.source.items(data_type.NativeType());
    const target = try context_module.tensor_output(job.outputs, 0);
    const values = target.items(data_type.NativeType());
    const indices = context_module.tensor_output_optional(job.outputs, 1);
    const inverse = context_module.tensor_output_optional(job.outputs, 2);
    const counts = context_module.tensor_output_optional(job.outputs, 3);

    const layout_target: Layout = .{
        .axis = job.layout.axis,
        .count = buckets.unique,
        .inner = job.layout.inner,
        .size = job.layout.size,
    };

    for (0..buckets.unique) |group| {
        const position = buckets.positions[group];
        const first = buckets.firsts[group];

        for (0..@intCast(job.layout.size)) |element| {
            const from = job.layout.offset(.{ .element = element, .slice = first });
            const to = layout_target.offset(.{ .element = element, .slice = position });

            values[to] = source[from];
        }

        if (indices) |tensor| tensor.items(i64)[position] = first;
        if (counts) |tensor| tensor.items(i64)[position] = buckets.counts[group];
    }

    if (inverse) |tensor| {
        for (tensor.items(i64), buckets.groups) |*slot, group| {
            slot.* = buckets.positions[group];
        }
    }
}

test "heap sort orders top k candidates by value with ties on the lower index" {
    const values = [_]f32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3 };

    var indices: [values.len]u32 = undefined;

    for (&indices, 0..) |*slot, position| {
        slot.* = @intCast(position);
    }

    const ranking: TopOrderType(.float) = .{
        .base = 0,
        .largest = true,
        .source = &values,
        .stride = 1,
    };

    heap_sort(TopOrderType(.float), &ranking, &indices);

    var seen: [values.len]bool = @splat(false);

    for (indices, 0..) |index, position| {
        try std.testing.expect(!seen[index]);

        seen[index] = true;

        if (position == 0) continue;

        const previous = indices[position - 1];

        try std.testing.expect(values[previous] >= values[index]);

        if (values[previous] == values[index]) try std.testing.expect(previous < index);
    }

    try std.testing.expectEqualSlices(u32, &.{ 5, 12, 14 }, indices[0..3]);
}

test "geometry splits a shape into kept and reduced extents" {
    const shape = try Shape.init(&.{ 2, 3, 4 });
    const geometry = geometry_of(&shape, mask_of(1));

    try std.testing.expectEqualSlices(u64, &.{ 2, 1, 4 }, geometry.kept.slice());
    try std.testing.expectEqualSlices(u64, &.{ 1, 3, 1 }, geometry.reduced.slice());

    const dropped = try shape_reduced(&shape, .{ .keep = false, .mask = mask_of(1) | mask_of(2) });

    try std.testing.expectEqualSlices(u64, &.{2}, dropped.slice());
}

test "unique layout addresses slices along an inner axis" {
    const layout: Layout = .{ .axis = 1, .count = 4, .inner = 2, .size = 4 };

    try std.testing.expectEqual(@as(u64, 2), layout.offset(.{ .element = 0, .slice = 1 }));
    try std.testing.expectEqual(@as(u64, 11), layout.offset(.{ .element = 3, .slice = 1 }));
}

const std = @import("std");

const broadcast = @import("broadcast.zig");
const cast = @import("cast.zig");
const context_module = @import("context.zig");
const Twister = @import("../twister.zig");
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
    .batch_normalization,
    .dropout,
    .group_normalization,
    .instance_normalization,
    .layer_normalization,
    .lp_normalization,
    .normalization_mean_variance,
    .rms_normalization,
};

const Method = enum {
    deviation,
    norm_absolute,
    norm_euclidean,
    root_mean_square,
    standard,
};

const Strides = [Shape.rank_max]u64;

const Plan = struct {
    bias_strides: Strides,
    epsilon: f64,
    kept: Shape,
    method: Method,
    scale_strides: Strides,
    view: Shape,
};

const Layout = struct {
    scale: ?*const Shape,
    source: *const Shape,
};

const Statistics = struct {
    factor: []f64,
    shift: []f64,
};

const Parameters = struct {
    bias: ?*const Tensor,
    scale: ?*const Tensor,
};

const Element = struct {
    index: u64,
    value: f64,
};

const Normalized = struct {
    parameters: Parameters,
    source: *const Tensor,
    target: *Tensor,
};

const Running = struct {
    mean: *const Tensor,
    momentum: f64,
    variance: *const Tensor,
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

    const source = try context_module.input(inputs, 0);

    if (!float_supported(source.data_type)) return error.TypeUnsupported;

    if (operator == .dropout) return infer_dropout(context, source, outputs);

    const scale_shape: ?*const Shape = if (context_module.input_optional(inputs, 1)) |scale|
        &scale.shape
    else
        null;

    const layout: Layout = .{ .scale = scale_shape, .source = &source.shape };
    const plan = try plan_of(operator, context, layout);

    context.scratch_request(plan.kept.count() * 2 * @sizeOf(f64));
    outputs[0].set(source.data_type, source.shape);

    switch (operator) {
        .layer_normalization => try infer_layer(context, source, &plan, outputs),
        .batch_normalization => try infer_batch(inputs, &plan, outputs),
        else => {},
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

    if (operator == .dropout) return execute_dropout(context, inputs, outputs);

    const source = try context_module.tensor_input(inputs, 0);
    const target = try context_module.tensor_output(outputs, 0);
    const parameters = parameters_of(operator, inputs);
    const scale_shape: ?*const Shape = if (parameters.scale) |scale| &scale.shape else null;
    const layout: Layout = .{ .scale = scale_shape, .source = &source.shape };
    const plan = try plan_of(operator, context, layout);
    const kept_count = plan.kept.count();
    const scratch = try context.scratch_take(f64, kept_count * 2);

    const statistics: Statistics = .{
        .factor = scratch[@intCast(kept_count)..],
        .shift = scratch[0..@intCast(kept_count)],
    };

    assert(target.count() == source.count());

    if (operator == .batch_normalization) {
        try batch_statistics(context, inputs, outputs, &plan, &statistics);
    } else {
        statistics_compute(&plan, source, &statistics);
        statistics_finish(&plan, &statistics);
    }

    const normalized: Normalized = .{
        .parameters = parameters,
        .source = source,
        .target = target,
    };

    try normalize(&plan, &normalized, &statistics);

    if (operator == .layer_normalization) layer_outputs(outputs, &statistics);
}

fn float_supported(data_type: DataType) bool {
    return switch (data_type) {
        .float, .double, .float16, .bfloat16 => true,
        else => false,
    };
}

fn element_load(tensor: *const Tensor, index: u64) f64 {
    assert(index < tensor.count());
    assert(float_supported(tensor.data_type));

    const position: usize = @intCast(index);

    return switch (tensor.data_type) {
        .float => tensor.items(f32)[position],
        .double => tensor.items(f64)[position],
        .float16 => tensor.items(f16)[position],
        .bfloat16 => cast.bfloat16_decode(tensor.items(u16)[position]),
        else => unreachable,
    };
}

fn element_store(tensor: *Tensor, element: Element) void {
    assert(element.index < tensor.count());
    assert(float_supported(tensor.data_type));

    const position: usize = @intCast(element.index);

    switch (tensor.data_type) {
        .float => tensor.items(f32)[position] = @floatCast(element.value),
        .double => tensor.items(f64)[position] = element.value,
        .float16 => tensor.items(f16)[position] = @floatCast(element.value),
        .bfloat16 => {
            tensor.items(u16)[position] = cast.bfloat16_encode(@floatCast(element.value));
        },
        else => unreachable,
    }
}

fn parameters_of(operator: Operator, inputs: []const Value) Parameters {
    assert(inputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    return switch (operator) {
        .normalization_mean_variance, .lp_normalization => .{ .bias = null, .scale = null },
        .rms_normalization => .{
            .bias = null,
            .scale = context_module.tensor_input_optional(inputs, 1),
        },
        else => .{
            .bias = context_module.tensor_input_optional(inputs, 2),
            .scale = context_module.tensor_input_optional(inputs, 1),
        },
    };
}

fn plan_of(operator: Operator, context: *const Context, layout: Layout) Error!Plan {
    assert(layout.source.rank <= Shape.rank_max);
    assert(context.opset >= 0);

    const epsilon: f64 = try context.float("epsilon", 1e-5);

    var result: Plan = .{
        .bias_strides = @splat(0),
        .epsilon = epsilon,
        .kept = layout.source.*,
        .method = .standard,
        .scale_strides = @splat(0),
        .view = layout.source.*,
    };

    switch (operator) {
        .layer_normalization, .rms_normalization => try plan_trailing(context, layout, &result),
        .batch_normalization, .instance_normalization => try plan_channel(operator, &result),
        .group_normalization => try plan_group(context, layout.source, &result),
        .normalization_mean_variance => try plan_axes(context, &result),
        .lp_normalization => try plan_lp(context, &result),
        else => unreachable,
    }

    if (operator == .rms_normalization) result.method = .root_mean_square;

    assert(result.kept.rank == result.view.rank);
    assert(result.view.count() == layout.source.count());

    return result;
}

fn plan_trailing(context: *const Context, layout: Layout, plan: *Plan) Error!void {
    assert(plan.view.rank == layout.source.rank);
    assert(layout.source.rank <= Shape.rank_max);

    const axis_raw = try context.int("axis", -1);
    const axis = Shape.axis_normalize(layout.source.rank, axis_raw) orelse
        return error.AttributeInvalid;

    for (axis..layout.source.rank) |position| plan.kept.dimensions[position] = 1;

    const scale = layout.scale orelse return error.InputMissing;

    if (scale.rank > layout.source.rank) return error.ShapeInvalid;

    const combined = try layout.source.broadcast(scale.slice());

    if (!combined.equal(layout.source.slice())) return error.ShapeInvalid;

    plan.scale_strides = scale.broadcast_strides(layout.source.slice());
    plan.bias_strides = plan.scale_strides;
}

fn plan_channel(operator: Operator, plan: *Plan) Error!void {
    assert(plan.view.rank == plan.kept.rank);
    assert(operator == .batch_normalization or operator == .instance_normalization);

    if (plan.view.rank < 2) return error.ShapeInvalid;

    for (0..plan.view.rank) |position| {
        if (position != 1) plan.kept.dimensions[position] = 1;
    }

    if (operator == .instance_normalization) plan.kept.dimensions[0] = plan.view.dimensions[0];

    plan.scale_strides[1] = 1;
    plan.bias_strides[1] = 1;

    assert(plan.kept.dimensions[1] == plan.view.dimensions[1]);
}

fn plan_group(context: *const Context, shape: *const Shape, plan: *Plan) Error!void {
    assert(shape.rank <= Shape.rank_max);
    assert(context.opset >= 0);

    if (shape.rank < 2) return error.ShapeInvalid;

    const groups_raw = try context.int_required("num_groups");

    if (groups_raw <= 0) return error.AttributeInvalid;

    const groups: u64 = @intCast(groups_raw);
    const channels = shape.dimensions[1];

    if (channels % groups != 0) return error.ShapeInvalid;

    const per_group = @divExact(channels, groups);
    var spatial: u64 = 1;

    for (shape.slice()[2..]) |dimension| spatial *= dimension;

    plan.view = try Shape.init(&.{ shape.dimensions[0], groups, per_group, spatial });
    plan.kept = try Shape.init(&.{ shape.dimensions[0], groups, 1, 1 });
    plan.scale_strides = @splat(0);

    if (context.opset >= 21) {
        plan.scale_strides[1] = per_group;
        plan.scale_strides[2] = 1;
    } else {
        plan.scale_strides[1] = 1;
    }

    plan.bias_strides = plan.scale_strides;

    assert(plan.view.count() == shape.count());
}

fn plan_axes(context: *const Context, plan: *Plan) Error!void {
    assert(plan.view.rank == plan.kept.rank);
    assert(context.opset >= 0);

    const axes = try context.ints("axes", &.{ 0, 2, 3 });

    for (axes) |axis_raw| {
        const axis = Shape.axis_normalize(plan.view.rank, axis_raw) orelse
            return error.AttributeInvalid;

        plan.kept.dimensions[axis] = 1;
    }

    plan.method = .deviation;
}

fn plan_lp(context: *const Context, plan: *Plan) Error!void {
    assert(plan.view.rank == plan.kept.rank);
    assert(context.opset >= 0);

    const axis_raw = try context.int("axis", -1);
    const axis = Shape.axis_normalize(plan.view.rank, axis_raw) orelse
        return error.AttributeInvalid;
    const order = try context.int("p", 2);

    plan.kept.dimensions[axis] = 1;

    plan.method = switch (order) {
        1 => .norm_absolute,
        2 => .norm_euclidean,
        else => return error.AttributeInvalid,
    };
}

fn infer_layer(
    context: *const Context,
    source: *const Operand,
    plan: *const Plan,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(plan.kept.rank == source.shape.rank);

    const stash = try context.int("stash_type", 1);
    const stash_float = stash == 1;
    const statistic_type: DataType = if (source.data_type == .double)
        .double
    else if (stash_float)
        .float
    else
        source.data_type;

    for (outputs[1..@min(outputs.len, 3)]) |*output| output.set(statistic_type, plan.kept);
}

fn infer_batch(inputs: []const Operand, plan: *const Plan, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);
    assert(plan.view.rank >= 2);

    const channels = plan.view.dimensions[1];

    for (1..5) |index| {
        const operand = try context_module.input(inputs, @intCast(index));

        if (operand.shape.count() != channels) return error.ShapeInvalid;
        if (!float_supported(operand.data_type)) return error.TypeUnsupported;
    }

    const mean = try context_module.input(inputs, 3);
    const shape = try Shape.init(&.{channels});

    for (outputs[1..]) |*output| output.set(mean.data_type, shape);
}

fn statistics_compute(
    plan: *const Plan,
    source: *const Tensor,
    statistics: *const Statistics,
) void {
    assert(statistics.shift.len == plan.kept.count());
    assert(statistics.factor.len == statistics.shift.len);

    const factor = statistics.factor;
    const shift = statistics.shift;

    @memset(shift, 0);
    @memset(factor, 0);

    const total = plan.view.count();

    if (total == 0) return;

    const reduced: f64 = @floatFromInt(@divExact(total, plan.kept.count()));

    const centered = switch (plan.method) {
        .standard, .deviation => true,
        .root_mean_square, .norm_absolute, .norm_euclidean => false,
    };

    if (centered) {
        var walker: Walker = .init(&plan.view, &.{&plan.kept});

        for (0..@intCast(total)) |index| {
            shift[@intCast(walker.offsets[0])] += element_load(source, index);
            walker.step();
        }

        for (shift) |*mean| mean.* /= reduced;
    }

    var walker: Walker = .init(&plan.view, &.{&plan.kept});

    for (0..@intCast(total)) |index| {
        const slot: usize = @intCast(walker.offsets[0]);
        const difference = element_load(source, index) - shift[slot];

        factor[slot] += switch (plan.method) {
            .norm_absolute => @abs(difference),
            else => difference * difference,
        };

        walker.step();
    }

    const averaged = switch (plan.method) {
        .standard, .deviation, .root_mean_square => true,
        .norm_absolute, .norm_euclidean => false,
    };

    if (averaged) {
        for (factor) |*sum| sum.* /= reduced;
    }
}

fn statistics_finish(plan: *const Plan, statistics: *const Statistics) void {
    assert(statistics.factor.len == statistics.shift.len);
    assert(plan.epsilon >= 0);

    for (statistics.factor) |*factor| {
        factor.* = switch (plan.method) {
            .standard, .root_mean_square => 1.0 / @sqrt(factor.* + plan.epsilon),
            .deviation => 1.0 / (@sqrt(factor.*) + 1e-9),
            .norm_absolute => 1.0 / factor.*,
            .norm_euclidean => 1.0 / @sqrt(factor.*),
        };
    }
}

fn normalize(
    plan: *const Plan,
    normalized: *const Normalized,
    statistics: *const Statistics,
) Error!void {
    assert(normalized.target.count() == normalized.source.count());
    assert(statistics.factor.len == plan.kept.count());

    const total = plan.view.count();

    if (total == 0) return;

    const factor = statistics.factor;
    const kept_strides = plan.kept.broadcast_strides(plan.view.slice());
    const parameters = normalized.parameters;
    const shift = statistics.shift;
    const strides = [_]Strides{ kept_strides, plan.scale_strides, plan.bias_strides };

    var walker: Walker = .strided(&plan.view, &strides);

    for (0..@intCast(total)) |index| {
        const slot: usize = @intCast(walker.offsets[0]);
        const centered = element_load(normalized.source, index) - shift[slot];

        var value = centered * factor[slot];

        if (parameters.scale) |scale| {
            value *= try parameter_load(scale, walker.offsets[1]);
        }

        if (parameters.bias) |bias| {
            value += try parameter_load(bias, walker.offsets[2]);
        }

        element_store(normalized.target, .{ .index = index, .value = value });
        walker.step();
    }
}

fn parameter_load(tensor: *const Tensor, index: u64) Error!f64 {
    assert(tensor.data_type != .undefined);
    assert(index <= Shape.count_max);

    if (index >= tensor.count()) return error.ShapeInvalid;

    const result = cast.as_float(try cast.load(tensor, @intCast(index)));

    assert(!std.math.isInf(result) or tensor.data_type.is_float());

    return result;
}

fn layer_outputs(outputs: []Value, statistics: *const Statistics) void {
    assert(outputs.len > 0);
    assert(statistics.factor.len == statistics.shift.len);

    if (context_module.tensor_output_optional(outputs, 1)) |mean| {
        for (statistics.shift, 0..) |value, index| {
            element_store(mean, .{ .index = index, .value = value });
        }
    }

    if (context_module.tensor_output_optional(outputs, 2)) |inverse| {
        for (statistics.factor, 0..) |value, index| {
            element_store(inverse, .{ .index = index, .value = value });
        }
    }
}

fn batch_statistics(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
    plan: *const Plan,
    statistics: *const Statistics,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);
    assert(statistics.shift.len == plan.kept.count());

    const source = try context_module.tensor_input(inputs, 0);
    const mean = try context_module.tensor_input(inputs, 3);
    const variance = try context_module.tensor_input(inputs, 4);
    const training = if (context.opset >= 14)
        try context.int("training_mode", 0) != 0
    else
        outputs.len > 1;

    if (!training) {
        for (statistics.shift, statistics.factor, 0..) |*shift, *factor, index| {
            shift.* = try parameter_load(mean, index);
            factor.* = try parameter_load(variance, index);
        }

        return statistics_finish(plan, statistics);
    }

    statistics_compute(plan, source, statistics);

    const momentum: f64 = try context.float("momentum", 0.9);
    const running: Running = .{ .mean = mean, .momentum = momentum, .variance = variance };

    try batch_running(outputs, &running, statistics);
    statistics_finish(plan, statistics);
}

fn batch_running(
    outputs: []Value,
    running: *const Running,
    statistics: *const Statistics,
) Error!void {
    assert(outputs.len > 0);
    assert(running.momentum >= 0);
    assert(statistics.factor.len == statistics.shift.len);

    const keep = running.momentum;
    const update = 1 - running.momentum;

    for (statistics.shift, statistics.factor, 0..) |saved_mean, saved_variance, index| {
        const prior_mean = try parameter_load(running.mean, index);
        const prior_variance = try parameter_load(running.variance, index);

        const values = [4]f64{
            prior_mean * keep + saved_mean * update,
            prior_variance * keep + saved_variance * update,
            saved_mean,
            saved_variance,
        };

        for (values, 1..) |value, slot| {
            const target = context_module.tensor_output_optional(outputs, @intCast(slot)) orelse
                continue;

            element_store(target, .{ .index = index, .value = value });
        }
    }
}

fn infer_dropout(context: *const Context, source: *const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(source.shape.rank <= Shape.rank_max);

    outputs[0].set(source.data_type, source.shape);

    if (outputs.len < 2) return;

    const mask_type: DataType = if (context.opset >= 10) .bool else source.data_type;

    outputs[1].set(mask_type, source.shape);
}

fn execute_dropout(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const source = try context_module.tensor_input(inputs, 0);
    const result = try context_module.tensor_output(outputs, 0);
    const mask = context_module.tensor_output_optional(outputs, 1);
    const ratio = try dropout_ratio(context, inputs);
    const active = dropout_training(context, inputs) and ratio != 0;

    assert(result.bytes.len == source.bytes.len);

    if (!active) {
        @memcpy(result.bytes, source.bytes);

        if (mask) |target| try mask_fill(target);

        return;
    }

    if (ratio < 0) return error.ValueInvalid;
    if (ratio > 1) return error.ValueInvalid;

    const seed = try context.int("seed", 0);

    var twister: Twister = .init(@as(u32, @truncate(@as(u64, @bitCast(seed)))));

    const scale: f64 = if (source.data_type == .double)
        1.0 / (1.0 - ratio)
    else
        @as(f32, 1.0) / (1 - @as(f32, @floatCast(ratio)));

    for (0..@intCast(source.count())) |index| {
        const kept = twister.uniform() >= ratio;
        const masked = if (kept) element_load(source, index) else 0;

        element_store(result, .{ .index = index, .value = masked * scale });

        if (mask) |target| {
            try cast.store(target, index, .{ .unsigned = @intFromBool(kept) }, false);
        }
    }
}

fn dropout_ratio(context: *const Context, inputs: []const Value) Error!f64 {
    assert(inputs.len > 0);
    assert(context.opset >= 0);

    if (context.opset < 12) return 0.5;

    const tensor = context_module.tensor_input_optional(inputs, 1) orelse return 0.5;
    const result = try parameter_load(tensor, 0);

    assert(!std.math.isNan(result));

    return result;
}

fn dropout_training(context: *const Context, inputs: []const Value) bool {
    assert(inputs.len > 0);
    assert(context.opset >= 0);

    if (context.opset < 12) return false;

    const tensor = context_module.tensor_input_optional(inputs, 2) orelse return false;

    assert(tensor.data_type == .bool);

    return tensor.items(bool)[0];
}

fn mask_fill(target: *Tensor) Error!void {
    assert(target.data_type != .undefined);
    assert(target.count() <= Shape.count_max);

    for (0..@intCast(target.count())) |index| {
        try cast.store(target, index, .{ .unsigned = 1 }, false);
    }
}

test "twister matches the reference sequence for the default seed" {
    var twister: Twister = .init(5489);

    try std.testing.expectEqual(@as(u32, 3499211612), twister.next_word());
    try std.testing.expectEqual(@as(u32, 581869302), twister.next_word());

    var seeded: Twister = .init(0);

    try std.testing.expectApproxEqAbs(@as(f64, 0.5488135039273248), seeded.uniform(), 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, 0.7151893663724195), seeded.uniform(), 1e-15);
}

test "layer statistics leave every row with zero mean and unit variance" {
    var storage: [24]u8 align(Tensor.alignment_bytes) = @splat(0);
    var result_storage: [24]u8 align(Tensor.alignment_bytes) = @splat(0);
    var scratch: [4]f64 = undefined;

    const shape = try Shape.init(&.{ 2, 3 });
    const source: Tensor = .{ .data_type = .float, .shape = shape, .bytes = &storage };

    var target: Tensor = .{ .data_type = .float, .shape = shape, .bytes = &result_storage };

    @memcpy(source.items(f32), &[_]f32{ 1, 2, 6, -3, 0, 9 });

    var plan: Plan = .{
        .bias_strides = @splat(0),
        .epsilon = 0,
        .kept = try Shape.init(&.{ 2, 1 }),
        .method = .standard,
        .scale_strides = @splat(0),
        .view = shape,
    };

    const statistics: Statistics = .{ .factor = scratch[2..], .shift = scratch[0..2] };

    const normalized: Normalized = .{
        .parameters = .{ .bias = null, .scale = null },
        .source = &source,
        .target = &target,
    };

    statistics_compute(&plan, &source, &statistics);
    statistics_finish(&plan, &statistics);
    try normalize(&plan, &normalized, &statistics);

    for (0..2) |row| {
        var sum: f64 = 0;
        var square: f64 = 0;

        for (target.items(f32)[row * 3 ..][0..3]) |value| {
            sum += value;
            square += value * value;
        }

        assert(square >= 0);

        try std.testing.expectApproxEqAbs(@as(f64, 0), sum, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f64, 3), square, 1e-5);
    }

    plan.method = .norm_euclidean;
    statistics_compute(&plan, &source, &statistics);
    statistics_finish(&plan, &statistics);

    assert(statistics.shift[0] == 0);

    try std.testing.expectApproxEqAbs(1 / @sqrt(@as(f64, 41)), statistics.factor[0], 1e-12);
}

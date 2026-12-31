const std = @import("std");

const cast = @import("cast.zig");
const context_module = @import("context.zig");
const data_type_module = @import("../data_type.zig");
const Operator = @import("../operator.zig").Operator;
const Tensor = @import("../tensor.zig");
const Value = @import("../value.zig").Value;

const Context = context_module.Context;
const Error = context_module.Error;
const Operand = context_module.Operand;
const Output = context_module.Output;
const assert = std.debug.assert;

pub const operators = [_]Operator{
    .adagrad,
    .adam,
    .momentum,
};

const Parameters = struct {
    alpha: f64,
    beta: f64,
    decay_factor: f64,
    epsilon: f64,
    nesterov: bool,
    norm_coefficient: f64,
    norm_coefficient_post: f64,
    rate: f64,
    step: i64,
};

const State = struct {
    gradient: f64,
    second: f64,
    first: f64,
    weight: f64,
};

const Step = struct {
    parameters: *const Parameters,
    state: State,
};

const Group = struct {
    count: u32,
    index: u32,
    states: u32,
};

const state_count_max = 2;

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
        .adagrad, .adam, .momentum => try infer_optimizer(operator, inputs, outputs),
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
        .adagrad, .adam, .momentum => try execute_optimizer(operator, context, inputs, outputs),
        else => unreachable,
    }
}

fn state_count(operator: Operator) u32 {
    assert(@backingInt(operator) > 0);

    return switch (operator) {
        .adagrad, .momentum => 1,
        .adam => 2,
        else => unreachable,
    };
}

fn group_count(operator: Operator, counts: [2]u64) Error!u32 {
    assert(counts[0] < std.math.maxInt(u32));
    assert(counts[1] < std.math.maxInt(u32));

    const states = state_count(operator);
    const inputs_per_group = 2 + states;

    if (counts[0] < 2 + inputs_per_group) return error.InputMissing;
    if (@mod(counts[0] - 2, inputs_per_group) != 0) return error.InputInvalid;

    const result: u32 = @intCast(@divExact(counts[0] - 2, inputs_per_group));

    if (counts[1] != result * (1 + states)) return error.InputInvalid;

    assert(result > 0);

    return result;
}

fn infer_optimizer(operator: Operator, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const groups = try group_count(operator, .{ inputs.len, outputs.len });
    const states = state_count(operator);
    const rate = try context_module.input(inputs, 0);
    const step = try context_module.input(inputs, 1);

    if (!data_type_module.contains(&data_type_module.floats, rate.data_type)) {
        return error.TypeUnsupported;
    }

    if (step.data_type != .int64) return error.TypeUnsupported;
    if (rate.shape.count() != 1) return error.ShapeInvalid;
    if (step.shape.count() != 1) return error.ShapeInvalid;

    for (0..groups) |index| {
        const weight = try context_module.input(inputs, @intCast(2 + index));

        if (!data_type_module.contains(&data_type_module.floats, weight.data_type)) {
            return error.TypeUnsupported;
        }

        for (1..2 + states) |slot| {
            const companion = try context_module.input(inputs, @intCast(2 + slot * groups + index));

            if (companion.data_type != weight.data_type) return error.InputInvalid;
            if (!companion.shape.equal(weight.shape.slice())) return error.ShapeInvalid;
        }

        for (0..1 + states) |slot| {
            outputs[slot * groups + index].set(weight.data_type, weight.shape);
        }
    }
}

fn float_required(context: *const Context, name: []const u8) Error!f64 {
    assert(name.len > 0);
    assert(context.opset >= 0);

    if (!context.has(name)) return error.AttributeInvalid;

    return try context.float(name, 0);
}

fn parameters_of(
    operator: Operator,
    context: *const Context,
    inputs: []const Value,
) Error!Parameters {
    assert(inputs.len >= 2);
    assert(context.opset >= 0);

    const rate = try context_module.tensor_input(inputs, 0);
    const step = try context_module.tensor_input(inputs, 1);

    var result: Parameters = .{
        .alpha = try context.float("alpha", 0.9),
        .beta = try context.float("beta", 0.999),
        .decay_factor = try context.float("decay_factor", 0),
        .epsilon = try context.float("epsilon", 1e-6),
        .nesterov = false,
        .norm_coefficient = try context.float("norm_coefficient", 0),
        .norm_coefficient_post = try context.float("norm_coefficient_post", 0),
        .rate = cast.as_float(try cast.load(rate, 0)),
        .step = step.items(i64)[0],
    };

    if (operator == .momentum) {
        const mode = try context.string(&.{ .name = "mode", .default = "" });

        result.alpha = try float_required(context, "alpha");
        result.beta = try float_required(context, "beta");
        result.norm_coefficient = try float_required(context, "norm_coefficient");

        if (std.mem.eql(u8, mode, "nesterov")) {
            result.nesterov = true;
        } else {
            if (!std.mem.eql(u8, mode, "standard")) return error.AttributeInvalid;
        }
    }

    const coefficients = [_]f64{
        result.alpha,
        result.beta,
        result.decay_factor,
        result.epsilon,
        result.norm_coefficient,
        result.norm_coefficient_post,
    };

    for (coefficients) |coefficient| {
        if (std.math.isNan(coefficient)) return error.AttributeInvalid;
    }

    if (result.epsilon < 0) return error.AttributeInvalid;

    assert(!std.math.isNan(result.alpha));

    return result;
}

fn execute_optimizer(
    operator: Operator,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const groups = try group_count(operator, .{ inputs.len, outputs.len });
    const parameters = try parameters_of(operator, context, inputs);
    const values: Values = .{ .inputs = inputs, .outputs = outputs };

    for (0..groups) |index| {
        const group: Group = .{
            .count = groups,
            .index = @intCast(index),
            .states = state_count(operator),
        };

        try execute_group(operator, &parameters, group, &values);
    }
}

const Values = struct {
    inputs: []const Value,
    outputs: []Value,
};

fn execute_group(
    operator: Operator,
    parameters: *const Parameters,
    group: Group,
    values: *const Values,
) Error!void {
    assert(group.index < group.count);
    assert(group.states <= state_count_max);
    assert(values.outputs.len == group.count * (1 + group.states));

    const weight = try context_module.tensor_input(values.inputs, 2 + group.index);
    const gradient = try context_module.tensor_input(values.inputs, 2 + group.count + group.index);

    var states: [state_count_max]*const Tensor = undefined;
    var targets: [1 + state_count_max]?*Tensor = @splat(null);

    for (0..group.states) |slot| {
        const position: u32 = @intCast(2 + (2 + slot) * group.count + group.index);

        states[slot] = try context_module.tensor_input(values.inputs, position);
    }

    for (0..1 + group.states) |slot| {
        const position: u32 = @intCast(slot * group.count + group.index);

        targets[slot] = context_module.tensor_output_optional(values.outputs, position);
    }

    for (0..@intCast(weight.count())) |element| {
        const state: State = .{
            .gradient = try cast.load_float(gradient, element),
            .first = try cast.load_float(states[0], element),
            .second = if (group.states > 1) try cast.load_float(states[1], element) else 0,
            .weight = try cast.load_float(weight, element),
        };

        const updated = update(operator, &.{ .parameters = parameters, .state = state });
        const results = [_]f64{ updated.weight, updated.first, updated.second };

        for (targets[0 .. 1 + group.states], results[0 .. 1 + group.states]) |target, result| {
            if (target) |tensor| {
                try cast.store_float(tensor, .{ .index = element, .value = result });
            }
        }
    }
}

fn update(operator: Operator, step: *const Step) State {
    assert(step.parameters.epsilon >= 0);
    assert(std.mem.findScalar(Operator, &operators, operator) != null);

    return switch (operator) {
        .adagrad => update_adagrad(step),
        .adam => update_adam(step),
        .momentum => update_momentum(step),
        else => unreachable,
    };
}

fn update_adagrad(step: *const Step) State {
    assert(!std.math.isNan(step.parameters.decay_factor));
    assert(step.parameters.epsilon >= 0);

    const parameters = step.parameters;
    const state = step.state;
    const count: f64 = @floatFromInt(parameters.step);
    const rate: f64 = parameters.rate / (1 + count * parameters.decay_factor);
    const gradient: f64 = parameters.norm_coefficient * state.weight + state.gradient;
    const accumulated: f64 = state.first + gradient * gradient;
    const root: f64 = @sqrt(accumulated) + parameters.epsilon;

    return .{
        .gradient = gradient,
        .first = accumulated,
        .second = 0,
        .weight = state.weight - rate * gradient / root,
    };
}

fn update_adam(step: *const Step) State {
    assert(!std.math.isNan(step.parameters.alpha));
    assert(!std.math.isNan(step.parameters.beta));

    const parameters = step.parameters;
    const state = step.state;
    const gradient: f64 = parameters.norm_coefficient * state.weight + state.gradient;
    const momentum: f64 = parameters.alpha * state.first + (1 - parameters.alpha) * gradient;
    const decay: f64 = (1 - parameters.beta) * (gradient * gradient);
    const accumulated: f64 = parameters.beta * state.second + decay;
    const root: f64 = @sqrt(accumulated) + parameters.epsilon;
    const count: f64 = @floatFromInt(parameters.step);
    const correction_second: f64 = @sqrt(1 - std.math.pow(f64, parameters.beta, count));
    const correction_first: f64 = 1 - std.math.pow(f64, parameters.alpha, count);
    const correction: f64 = correction_second / correction_first;
    const rate = if (parameters.step > 0) parameters.rate * correction else parameters.rate;
    const weight = state.weight - rate * (momentum / root);

    return .{
        .gradient = gradient,
        .first = momentum,
        .second = accumulated,
        .weight = (1 - parameters.norm_coefficient_post) * weight,
    };
}

fn update_momentum(step: *const Step) State {
    assert(!std.math.isNan(step.parameters.alpha));
    assert(!std.math.isNan(step.parameters.beta));

    const parameters = step.parameters;
    const state = step.state;
    const gradient = parameters.norm_coefficient * state.weight + state.gradient;
    const beta = if (parameters.step > 0) parameters.beta else 1;
    const momentum = parameters.alpha * state.first + beta * gradient;
    const direction = if (parameters.nesterov) gradient + parameters.alpha * momentum else momentum;

    return .{
        .gradient = gradient,
        .first = momentum,
        .second = 0,
        .weight = state.weight - parameters.rate * direction,
    };
}

const parameters_test: Parameters = .{
    .alpha = 0.9,
    .beta = 0.999,
    .decay_factor = 0,
    .epsilon = 0,
    .nesterov = false,
    .norm_coefficient = 0,
    .norm_coefficient_post = 0,
    .rate = 0.5,
    .step = 0,
};

test "a first adagrad step moves the weight by the rate against the gradient sign" {
    const state: State = .{ .gradient = -4, .first = 0, .second = 0, .weight = 1 };
    const updated = update_adagrad(&.{ .parameters = &parameters_test, .state = state });

    try std.testing.expectApproxEqAbs(@as(f64, 1.5), updated.weight, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 16), updated.first, 1e-12);
}

test "momentum with zero alpha reduces to plain gradient descent" {
    var parameters = parameters_test;

    parameters.alpha = 0;
    parameters.beta = 1;
    parameters.step = 3;

    const state: State = .{ .gradient = 2, .first = 7, .second = 0, .weight = 1 };
    const standard = update_momentum(&.{ .parameters = &parameters, .state = state });

    parameters.nesterov = true;

    const nesterov = update_momentum(&.{ .parameters = &parameters, .state = state });

    try std.testing.expectApproxEqAbs(@as(f64, 0), standard.weight, 1e-12);
    try std.testing.expectApproxEqAbs(standard.weight, nesterov.weight, 1e-12);
}

test "the first adam step without correction scales the normalized gradient" {
    var parameters = parameters_test;

    parameters.alpha = 0;
    parameters.beta = 0;

    const state: State = .{ .gradient = -3, .first = 0, .second = 0, .weight = 2 };
    const updated = update_adam(&.{ .parameters = &parameters, .state = state });

    try std.testing.expectApproxEqAbs(@as(f64, 2.5), updated.weight, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 9), updated.second, 1e-12);
}

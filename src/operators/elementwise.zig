const std = @import("std");

const broadcast = @import("broadcast.zig");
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

pub const unary_operators = [_]Operator{
    .absolute,
    .arccosine,
    .arccosine_hyperbolic,
    .arcsine,
    .arcsine_hyperbolic,
    .arctangent,
    .arctangent_hyperbolic,
    .bitwise_not,
    .ceiling,
    .celu,
    .cosine,
    .cosine_hyperbolic,
    .elu,
    .error_function,
    .exponential,
    .floor,
    .gelu,
    .hard_sigmoid,
    .hard_swish,
    .is_infinite,
    .is_nan,
    .leaky_relu,
    .logarithm,
    .logical_not,
    .mish,
    .negate,
    .reciprocal,
    .relu,
    .round,
    .selu,
    .shrink,
    .sigmoid,
    .sign,
    .sine,
    .sine_hyperbolic,
    .softplus,
    .softsign,
    .square_root,
    .swish,
    .tangent,
    .tangent_hyperbolic,
    .thresholded_relu,
};

pub const binary_operators = [_]Operator{
    .add,
    .bit_shift,
    .bitwise_and,
    .bitwise_or,
    .bitwise_xor,
    .divide,
    .equal,
    .greater,
    .greater_or_equal,
    .less,
    .less_or_equal,
    .logical_and,
    .logical_or,
    .logical_xor,
    .modulo,
    .multiply,
    .power,
    .prelu,
    .subtract,
};

pub const variadic_operators = [_]Operator{
    .maximum,
    .mean,
    .minimum,
    .sum,
};

pub const operators = unary_operators ++ binary_operators ++ variadic_operators ++ [_]Operator{
    .clip,
    .where,
};
const Parameters = struct {
    alpha: f64,
    approximate: bool,
    beta: f64,
    detect_negative: bool,
    detect_positive: bool,
    fmod: bool,
    gamma: f64,
    left: bool,
};

const TypeSet = enum {
    boolean,
    floating,
    integer,
    numeric,
    signed,
    unsigned,
    comparable,
    any,
};

const Extremum = enum {
    maximum,
    minimum,
};

const Operands = struct {
    left: *const Tensor,
    right: *const Tensor,
};

const Power = struct {
    base: *const Tensor,
    exponent: *const Tensor,
};

fn PairType(comptime T: type) type {
    comptime assert(@sizeOf(T) <= 16);

    return struct {
        left: T,
        right: T,
    };
}

pub fn infer(
    operator: Operator,
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.node.operator.len > 0);

    if (operator == .where) return infer_where(inputs, outputs);
    if (operator == .clip) return infer_clip(inputs, outputs);
    if (contains(&variadic_operators, operator)) return infer_variadic(operator, inputs, outputs);
    if (contains(&unary_operators, operator)) return infer_unary(operator, inputs, outputs);

    assert(contains(&binary_operators, operator));

    return infer_binary(operator, inputs, outputs);
}

pub fn execute(
    operator: Operator,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const parameters = try parameters_of(operator, context);
    const output = try context_module.tensor_output(outputs, 0);

    switch (operator) {
        .where => return execute_where(inputs, output),
        .clip => return execute_clip(context, inputs, output),
        inline .maximum, .mean, .minimum, .sum => |constant| {
            return execute_variadic(constant, inputs, output);
        },
        else => {},
    }

    inline for (unary_operators) |constant| {
        if (operator == constant) return execute_unary(constant, &parameters, inputs, output);
    }

    inline for (binary_operators) |constant| {
        if (operator == constant) return execute_binary(constant, &parameters, inputs, output);
    }

    unreachable;
}

fn contains(comptime set: []const Operator, operator: Operator) bool {
    comptime assert(set.len > 0);
    comptime assert(set.len <= 64);

    for (set) |candidate| {
        if (candidate == operator) return true;
    }

    return false;
}

fn type_set(operator: Operator) TypeSet {
    return switch (operator) {
        .logical_and, .logical_or, .logical_xor, .logical_not => .boolean,
        .bitwise_and, .bitwise_or, .bitwise_xor, .bitwise_not => .integer,
        .bit_shift => .unsigned,
        .absolute, .add, .subtract, .multiply, .divide, .modulo, .power => .numeric,
        .maximum, .minimum, .sign, .relu, .clip, .prelu, .shrink, .sum => .numeric,
        .negate, .leaky_relu => .signed,
        .equal => .any,
        .greater, .greater_or_equal, .less, .less_or_equal => .comparable,
        .where => .any,
        else => .floating,
    };
}

fn supports(operator: Operator, data_type: DataType) bool {
    if (data_type == .undefined) return false;

    const numeric = data_type_module.contains(&data_type_module.numeric, data_type);
    const integer = data_type_module.contains(&data_type_module.integers, data_type);

    const result = switch (type_set(operator)) {
        .boolean => data_type == .bool,
        .floating => data_type_module.contains(&data_type_module.floats, data_type),
        .integer => integer,
        .numeric => numeric,
        .signed => numeric and data_type.is_signed(),
        .unsigned => integer and !data_type.is_signed(),
        .comparable => numeric or data_type == .bool,
        .any => numeric or data_type == .bool or data_type == .string,
    };

    if (result) assert(data_type.size() <= 16);
    if (result) assert(data_type != .complex64);

    return result;
}

fn result_type(operator: Operator, data_type: DataType) DataType {
    assert(data_type != .undefined);

    const result: DataType = switch (operator) {
        .equal, .greater, .greater_or_equal, .less, .less_or_equal => .bool,
        .is_infinite, .is_nan => .bool,
        else => data_type,
    };

    assert(result != .undefined);

    return result;
}

fn parameters_of(operator: Operator, context: *const Context) Error!Parameters {
    assert(context.opset >= 0);

    const alpha_default: f32 = switch (operator) {
        .leaky_relu => 0.01,
        .hard_sigmoid => 0.2,
        .selu => 1.67326319217681884765625,
        .shrink => 0,
        else => 1.0,
    };

    const beta_default: f32 = if (operator == .hard_sigmoid) 0.5 else 0;
    const gamma_default: f32 = if (operator == .selu) 1.05070102214813232421875 else 0;
    const approximate = try context.string(&.{ .name = "approximate", .default = "none" });
    const direction = try context.string(&.{ .name = "direction", .default = "LEFT" });

    var result: Parameters = .{
        .alpha = try context.float("alpha", alpha_default),
        .approximate = std.mem.eql(u8, approximate, "tanh"),
        .beta = try context.float("beta", beta_default),
        .detect_negative = try context.int("detect_negative", 1) != 0,
        .detect_positive = try context.int("detect_positive", 1) != 0,
        .fmod = try context.int("fmod", 0) != 0,
        .gamma = try context.float("gamma", gamma_default),
        .left = std.mem.eql(u8, direction, "LEFT"),
    };

    if (operator == .shrink) {
        result.alpha = try context.float("lambd", 0.5);
        result.beta = try context.float("bias", 0);
    }

    return result;
}

fn infer_unary(operator: Operator, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const source = try context_module.input(inputs, 0);

    if (!supports(operator, source.data_type)) return error.TypeUnsupported;

    outputs[0].set(result_type(operator, source.data_type), source.shape);
}

fn infer_binary(operator: Operator, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const left = try context_module.input(inputs, 0);

    if (!supports(operator, left.data_type)) return error.TypeUnsupported;

    const right = try context_module.input(inputs, 1);
    const mixed = operator != .power and right.data_type != left.data_type;

    if (mixed) return error.TypeUnsupported;

    const shape = try left.shape.broadcast(right.shape.slice());

    if (operator == .prelu) {
        if (!shape.equal(left.shape.slice())) return error.ShapeInvalid;
    }

    outputs[0].set(result_type(operator, left.data_type), shape);
}

fn infer_variadic(operator: Operator, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const first = try context_module.input(inputs, 0);

    if (!supports(operator, first.data_type)) return error.TypeUnsupported;

    if (operator == .mean) {
        if (!first.data_type.is_float()) return error.TypeUnsupported;
    }

    var shape = first.shape;

    for (1..inputs.len) |index| {
        const operand = try context_module.input(inputs, @intCast(index));

        if (operand.data_type != first.data_type) return error.TypeUnsupported;

        shape = try shape.broadcast(operand.shape.slice());
    }

    outputs[0].set(first.data_type, shape);
}

fn infer_where(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const condition = try context_module.input(inputs, 0);
    const branch_true = try context_module.input(inputs, 1);
    const branch_false = try context_module.input(inputs, 2);

    if (condition.data_type != .bool) return error.TypeUnsupported;
    if (branch_true.data_type != branch_false.data_type) return error.TypeUnsupported;
    if (!supports(.where, branch_true.data_type)) return error.TypeUnsupported;

    const shape = try broadcast.shape_of(&.{
        &condition.shape,
        &branch_true.shape,
        &branch_false.shape,
    });

    outputs[0].set(branch_true.data_type, shape);
}

fn infer_clip(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const source = try context_module.input(inputs, 0);

    if (!supports(.clip, source.data_type)) return error.TypeUnsupported;

    outputs[0].set(source.data_type, source.shape);
}

fn ComputeType(comptime T: type) type {
    comptime assert(@typeInfo(T) == .float);

    return if (T == f16) f32 else T;
}

fn signed_of(comptime T: type) bool {
    comptime assert(@typeInfo(T) != .bool);

    return switch (@typeInfo(T)) {
        .float => true,
        .int => |integer| integer.signedness == .signed,
        else => false,
    };
}

fn activation(operator: Operator) bool {
    assert(type_set(operator) == .floating);

    return switch (operator) {
        .celu, .elu, .gelu, .hard_sigmoid, .hard_swish, .mish, .selu => true,
        .sigmoid, .softplus, .softsign, .swish, .thresholded_relu => true,
        else => false,
    };
}

fn nan_propagates(operator: Operator) bool {
    assert(activation(operator));

    return switch (operator) {
        .celu, .hard_sigmoid, .thresholded_relu => false,
        else => true,
    };
}

fn execute_unary(
    comptime operator: Operator,
    parameters: *const Parameters,
    inputs: []const Value,
    output: *Tensor,
) Error!void {
    assert(inputs.len > 0);
    assert(output.data_type != .undefined);

    const source = try context_module.tensor_input(inputs, 0);

    assert(output.shape.equal(source.shape.slice()));

    switch (source.data_type) {
        inline else => |data_type| {
            if (comptime !supports(operator, data_type)) return error.TypeUnsupported;

            const T = data_type.NativeType();
            const values = source.items(T);
            const predicate = comptime (operator == .is_nan or operator == .is_infinite);

            if (predicate) {
                return predicate_into(operator, T, parameters, values, output.items(bool));
            }

            const target = output.items(T);

            switch (comptime type_set(operator)) {
                .floating => if (comptime activation(operator)) {
                    activation_into(operator, T, parameters, values, target);
                } else {
                    transcendental_into(operator, T, values, target);
                },
                .boolean, .integer => bits_into(operator, T, values, target),
                else => numeric_into(operator, T, parameters, values, target),
            }
        },
    }
}

fn predicate_into(
    comptime operator: Operator,
    comptime T: type,
    parameters: *const Parameters,
    source: []const T,
    target: []bool,
) void {
    assert(source.len == target.len);
    assert(target.len <= Shape.count_max);

    for (target, source) |*result, value| {
        const positive = value > 0 and parameters.detect_positive;
        const negative = value < 0 and parameters.detect_negative;

        result.* = switch (operator) {
            .is_nan => std.math.isNan(value),
            .is_infinite => std.math.isInf(value) and (positive or negative),
            else => @compileError("runtime: unary operator without a predicate kernel"),
        };
    }
}

fn bits_into(comptime operator: Operator, comptime T: type, source: []const T, target: []T) void {
    assert(source.len == target.len);
    assert(target.len <= Shape.count_max);

    for (target, source) |*result, value| {
        result.* = switch (operator) {
            .logical_not => !value,
            .bitwise_not => ~value,
            else => @compileError("runtime: unary operator without a bitwise kernel"),
        };
    }
}

fn numeric_into(
    comptime operator: Operator,
    comptime T: type,
    parameters: *const Parameters,
    source: []const T,
    target: []T,
) void {
    assert(source.len == target.len);
    assert(target.len <= Shape.count_max);

    const float = comptime @typeInfo(T) == .float;
    const signed = comptime signed_of(T);
    const negative_one: T = if (signed) -1 else 0;
    const alpha: T = if (float) @floatCast(parameters.alpha) else 0;

    for (target, source) |*result, value| {
        const negated: T = if (float) -value else 0 -% value;
        const wide: f64 = if (float) @floatCast(value) else @floatFromInt(value);

        result.* = switch (operator) {
            .absolute => if (signed) (if (value < 0) negated else value) else value,
            .negate => negated,
            .sign => if (value > 0) 1 else if (value < 0) negative_one else 0,
            .relu => if (value > 0) value else 0,
            .leaky_relu => if (value >= 0)
                value
            else if (float)
                alpha * value
            else
                @intFromFloat(@trunc(wide * parameters.alpha)),
            .shrink => narrowed: {
                const shrunk: f64 = if (wide < -parameters.alpha)
                    wide + parameters.beta
                else if (wide > parameters.alpha)
                    wide - parameters.beta
                else
                    0;

                break :narrowed if (float) @floatCast(shrunk) else @intFromFloat(shrunk);
            },
            else => @compileError("runtime: unary operator without a numeric kernel"),
        };
    }
}

fn transcendental_into(
    comptime operator: Operator,
    comptime T: type,
    source: []const T,
    target: []T,
) void {
    assert(source.len == target.len);
    assert(target.len <= Shape.count_max);

    const F = ComputeType(T);

    for (target, source) |*result, value| {
        const element: F = value;

        if (std.math.isNan(element)) {
            result.* = value;

            continue;
        }

        const computed: F = switch (operator) {
            .arccosine => std.math.acos(element),
            .arccosine_hyperbolic => std.math.acosh(element),
            .arcsine => std.math.asin(element),
            .arcsine_hyperbolic => std.math.asinh(element),
            .arctangent => std.math.atan(element),
            .arctangent_hyperbolic => std.math.atanh(element),
            .ceiling => @ceil(element),
            .cosine => @cos(element),
            .cosine_hyperbolic => std.math.cosh(element),
            .error_function => @floatCast(error_function(element)),
            .exponential => @exp(element),
            .floor => @floor(element),
            .logarithm => @log(element),
            .reciprocal => 1.0 / element,
            .round => round_even(F, element),
            .sine => @sin(element),
            .sine_hyperbolic => std.math.sinh(element),
            .square_root => @sqrt(element),
            .tangent => @tan(element),
            .tangent_hyperbolic => std.math.tanh(element),
            else => @compileError("runtime: unary operator without a float kernel"),
        };

        result.* = @floatCast(computed);
    }
}

fn activation_into(
    comptime operator: Operator,
    comptime T: type,
    parameters: *const Parameters,
    source: []const T,
    target: []T,
) void {
    assert(source.len == target.len);
    assert(target.len <= Shape.count_max);

    const F = ComputeType(T);
    const alpha: F = @floatCast(parameters.alpha);
    const beta: F = @floatCast(parameters.beta);
    const gamma: F = @floatCast(parameters.gamma);
    const propagates = comptime nan_propagates(operator);

    for (target, source) |*result, value| {
        const element: F = value;

        if (propagates) {
            if (std.math.isNan(element)) {
                result.* = value;

                continue;
            }
        }

        const computed: F = switch (operator) {
            .celu => @max(0, element) + @min(0, alpha * (@exp(element * 1.0 / alpha) - 1)),
            .elu => if (element >= 0) element else alpha * (@exp(element) - 1),
            .gelu => gelu(F, element, parameters.approximate),
            .hard_sigmoid => @max(0, @min(1, alpha * element + beta)),
            .hard_swish => element * @max(0, @min(1, element / 6.0 + 0.5)),
            .mish => element * std.math.tanh(softplus(F, element)),
            .selu => if (element > 0) gamma * element else gamma * (alpha * @exp(element) - alpha),
            .sigmoid => sigmoid(F, element),
            .softplus => softplus(F, element),
            .softsign => element / (1.0 + @abs(element)),
            .swish => swish: {
                const scaled = alpha * element;

                if (std.math.isNan(scaled)) break :swish scaled;

                break :swish element * sigmoid(F, scaled);
            },
            .thresholded_relu => if (element > alpha) element else 0,
            else => @compileError("runtime: unary operator without an activation kernel"),
        };

        result.* = @floatCast(computed);
    }
}

fn sigmoid(comptime F: type, input: F) F {
    assert(!std.math.isNan(input));

    const exponent = @exp(-@abs(input));
    const result: F = if (input >= 0) 1.0 / (1.0 + exponent) else exponent / (1.0 + exponent);

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

fn softplus(comptime F: type, input: F) F {
    assert(!std.math.isNan(input));

    const result: F = if (input > 20) input else std.math.log1p(@exp(input));

    assert(result >= 0);

    return result;
}

fn gelu(comptime F: type, input: F, approximate: bool) F {
    assert(!std.math.isNan(input));

    const wide: f64 = @floatCast(input);
    const cubic = input + 0.044715 * input * input * input;
    const result: F = if (approximate)
        0.5 * input * (1 + std.math.tanh(@sqrt(2.0 / std.math.pi) * cubic))
    else
        @floatCast(0.5 * wide * (1 + error_function(wide / std.math.sqrt2)));

    assert(std.math.isNan(result) or result >= -0.2);

    return result;
}

fn round_even(comptime F: type, input: F) F {
    assert(!std.math.isNan(input));

    const tie = @abs(input - @trunc(input)) == 0.5;
    const result = if (tie) 2 * @round(input * 0.5) else @round(input);

    if (std.math.isFinite(input)) assert(@abs(result - input) <= 0.5);

    return result;
}

pub fn error_function(input: f64) f64 {
    assert(!std.math.isNan(input));

    const magnitude = @abs(input);
    const complement = if (magnitude < 0.5) 0 else 1 - error_complement(magnitude);
    const result = if (magnitude < 0.5)
        error_series(input)
    else if (input < 0)
        -complement
    else
        complement;

    assert(result >= -1);
    assert(result <= 1);

    return result;
}

fn error_series(input: f64) f64 {
    assert(@abs(input) < 0.5);

    var term = input;
    var sum = input;

    for (1..24) |order| {
        const index: f64 = @floatFromInt(order);

        term *= -input * input / index;
        sum += term / (2.0 * index + 1.0);
    }

    const result = 2.0 / @sqrt(std.math.pi) * sum;

    assert(@abs(result) < 0.6);

    return result;
}

fn error_complement(input: f64) f64 {
    assert(input >= 0);

    const ratio = 1.0 / (1.0 + 0.5 * input);
    const polynomial = -input * input - 1.26551223 + ratio * (1.00002368 + ratio *
        (0.37409196 + ratio * (0.09678418 + ratio * (-0.18628806 + ratio *
            (0.27886807 + ratio * (-1.13520398 + ratio * (1.48851587 + ratio *
                (-0.82215223 + ratio * 0.17087277))))))));
    const result = ratio * @exp(polynomial);

    assert(result >= 0);

    return result;
}

fn execute_binary(
    comptime operator: Operator,
    parameters: *const Parameters,
    inputs: []const Value,
    output: *Tensor,
) Error!void {
    assert(inputs.len > 0);
    assert(output.data_type != .undefined);

    const left = try context_module.tensor_input(inputs, 0);
    const right = try context_module.tensor_input(inputs, 1);

    if (operator == .power) return execute_power(.{ .base = left, .exponent = right }, output);

    switch (left.data_type) {
        inline else => |data_type| {
            if (comptime !supports(operator, data_type)) return error.TypeUnsupported;

            const operands: Operands = .{ .left = left, .right = right };

            try binary_loop(operator, data_type.NativeType(), parameters, operands, output);
        },
    }
}

fn binary_loop(
    comptime operator: Operator,
    comptime T: type,
    parameters: *const Parameters,
    operands: Operands,
    output: *Tensor,
) Error!void {
    assert(operands.left.data_type == operands.right.data_type);
    assert(operands.left.shape.rank <= output.shape.rank);

    const left_items = operands.left.items(T);
    const right_items = operands.right.items(T);
    const target = output.items(ResultType(operator, T));
    const left_direct = operands.left.shape.equal(output.shape.slice());
    const right_direct = operands.right.shape.equal(output.shape.slice());
    const direct = left_direct and right_direct;

    if (direct) {
        for (target, left_items, right_items) |*result, left, right| {
            const pair: PairType(T) = .{ .left = left, .right = right };

            result.* = try binary(operator, T, parameters, &pair);
        }

        return;
    }

    const shapes = [2]*const Shape{ &operands.left.shape, &operands.right.shape };

    var walker: broadcast.Walker = .init(&output.shape, &shapes);

    for (target) |*result| {
        const pair: PairType(T) = .{
            .left = left_items[@intCast(walker.offsets[0])],
            .right = right_items[@intCast(walker.offsets[1])],
        };

        result.* = try binary(operator, T, parameters, &pair);
        walker.step();
    }
}

fn binary(
    comptime operator: Operator,
    comptime T: type,
    parameters: *const Parameters,
    pair: *const PairType(T),
) Error!ResultType(operator, T) {
    comptime assert(@sizeOf(T) <= 16);

    if (T == []const u8) {
        comptime assert(operator == .equal);

        return std.mem.eql(u8, pair.left, pair.right);
    }

    const float = comptime @typeInfo(T) == .float;

    return switch (operator) {
        .add => if (float) pair.left + pair.right else pair.left +% pair.right,
        .subtract => if (float) pair.left - pair.right else pair.left -% pair.right,
        .multiply => product(T, pair),
        .divide => try divide(T, pair),
        .modulo => try modulo(T, pair, parameters.fmod),
        .equal => pair.left == pair.right,
        .greater => ordered(T, pair, .gt),
        .greater_or_equal => ordered(T, pair, .gte),
        .less => ordered(T, pair, .lt),
        .less_or_equal => ordered(T, pair, .lte),
        .logical_and => pair.left and pair.right,
        .logical_or => pair.left or pair.right,
        .logical_xor => pair.left != pair.right,
        .bitwise_and => pair.left & pair.right,
        .bitwise_or => pair.left | pair.right,
        .bitwise_xor => pair.left ^ pair.right,
        .bit_shift => shift(T, pair, parameters.left),
        .prelu => if (pair.left < 0) product(T, pair) else pair.left,
        else => @compileError("runtime: binary operator without a kernel"),
    };
}

fn ResultType(comptime operator: Operator, comptime T: type) type {
    comptime assert(@sizeOf(T) <= 16);

    return switch (operator) {
        .equal, .greater, .greater_or_equal, .less, .less_or_equal => bool,
        else => T,
    };
}

fn product(comptime T: type, pair: *const PairType(T)) T {
    comptime assert(@typeInfo(T) != .bool);

    if (comptime @typeInfo(T) == .float) return pair.left * pair.right;

    return pair.left *% pair.right;
}

fn ordered(
    comptime T: type,
    pair: *const PairType(T),
    comptime order: std.math.CompareOperator,
) bool {
    comptime assert(order != .eq);
    comptime assert(order != .neq);

    if (T == bool) {
        return std.math.compare(@intFromBool(pair.left), order, @intFromBool(pair.right));
    }

    return std.math.compare(pair.left, order, pair.right);
}

fn divide(comptime T: type, pair: *const PairType(T)) Error!T {
    comptime assert(@typeInfo(T) != .bool);

    if (comptime @typeInfo(T) == .float) return pair.left * 1.0 / pair.right;
    if (pair.right == 0) return error.ValueInvalid;

    if (comptime signed_of(T)) {
        if (pair.right == -1) return 0 -% pair.left;
    }

    const result = @divTrunc(pair.left, pair.right);

    assert(@abs(result) <= @abs(pair.left));

    return result;
}

fn modulo(comptime T: type, pair: *const PairType(T), fmod: bool) Error!T {
    comptime assert(@typeInfo(T) != .bool);

    if (comptime @typeInfo(T) == .float) {
        const result = if (fmod) @rem(pair.left, pair.right) else @mod(pair.left, pair.right);

        if (!std.math.isNan(result)) assert(@abs(result) <= @abs(pair.right));

        return result;
    }

    if (pair.right == 0) return error.ValueInvalid;

    if (comptime signed_of(T)) {
        if (pair.right == -1) return 0;
        if (fmod) return @rem(pair.left, pair.right);
    }

    const result = @mod(pair.left, pair.right);

    assert(@abs(result) < @abs(pair.right));

    return result;
}

fn shift(comptime T: type, pair: *const PairType(T), to_left: bool) T {
    comptime assert(@typeInfo(T).int.signedness == .unsigned);

    const bits = @typeInfo(T).int.bits;

    if (pair.right >= bits) return 0;

    const amount: std.math.Log2Int(T) = @intCast(pair.right);
    const result = if (to_left) pair.left << amount else pair.left >> amount;

    if (!to_left) assert(result <= pair.left);

    return result;
}

fn execute_power(power: Power, output: *Tensor) Error!void {
    assert(power.base.data_type == output.data_type);
    assert(power.exponent.shape.rank <= output.shape.rank);

    const shapes = [2]*const Shape{ &power.base.shape, &power.exponent.shape };

    var walker: broadcast.Walker = .init(&output.shape, &shapes);

    for (0..@intCast(output.count())) |index| {
        const base = cast.as_float(try cast.load(power.base, @intCast(walker.offsets[0])));
        const exponent = cast.as_float(try cast.load(power.exponent, @intCast(walker.offsets[1])));

        try cast.store(output, index, .{ .float = std.math.pow(f64, base, exponent) }, false);
        walker.step();
    }
}

fn execute_variadic(
    comptime operator: Operator,
    inputs: []const Value,
    output: *Tensor,
) Error!void {
    assert(inputs.len > 0);
    assert(output.data_type != .undefined);

    switch (output.data_type) {
        inline else => |data_type| {
            if (comptime !supports(operator, data_type)) return error.TypeUnsupported;

            const T = data_type.NativeType();
            const first = try context_module.tensor_input(inputs, 0);

            try broadcast_copy(T, first, output);

            for (1..inputs.len) |index| {
                const operand = try context_module.tensor_input(inputs, @intCast(index));

                variadic_accumulate(operator, T, operand, output);
            }

            if (operator == .mean) {
                if (comptime @typeInfo(T) != .float) return error.TypeUnsupported;

                variadic_mean(T, @intCast(inputs.len), output);
            }
        },
    }
}

pub fn broadcast_copy(comptime T: type, source: *const Tensor, output: *Tensor) Error!void {
    assert(source.data_type == output.data_type);
    assert(source.shape.rank <= output.shape.rank);

    const source_items = source.items(T);
    const target = output.items(T);

    if (source.shape.equal(output.shape.slice())) {
        @memcpy(target, source_items);

        return;
    }

    var walker: broadcast.Walker = .init(&output.shape, &.{&source.shape});

    for (target) |*result| {
        result.* = source_items[@intCast(walker.offsets[0])];
        walker.step();
    }
}

fn variadic_accumulate(
    comptime operator: Operator,
    comptime T: type,
    source: *const Tensor,
    output: *Tensor,
) void {
    assert(source.data_type == output.data_type);
    assert(source.shape.rank <= output.shape.rank);

    const float = comptime @typeInfo(T) == .float;
    const source_items = source.items(T);
    const target = output.items(T);

    var walker: broadcast.Walker = .init(&output.shape, &.{&source.shape});

    for (target) |*result| {
        const pair: PairType(T) = .{
            .left = result.*,
            .right = source_items[@intCast(walker.offsets[0])],
        };

        result.* = switch (operator) {
            .sum, .mean => if (float) pair.left + pair.right else pair.left +% pair.right,
            .maximum => extremum(T, .maximum, &pair),
            .minimum => extremum(T, .minimum, &pair),
            else => @compileError("runtime: variadic operator without a kernel"),
        };

        walker.step();
    }
}

fn extremum(comptime T: type, comptime kind: Extremum, pair: *const PairType(T)) T {
    comptime assert(@typeInfo(T) != .bool);

    if (comptime @typeInfo(T) == .float) {
        const unordered = std.math.isNan(pair.left) or std.math.isNan(pair.right);

        if (unordered) return std.math.nan(T);
    }

    return switch (kind) {
        .maximum => @max(pair.left, pair.right),
        .minimum => @min(pair.left, pair.right),
    };
}

fn variadic_mean(comptime T: type, count: u32, output: *Tensor) void {
    comptime assert(@typeInfo(T) == .float);

    assert(count > 0);
    assert(output.data_type.is_float());

    const divisor: T = @floatFromInt(count);

    for (output.items(T)) |*value| {
        value.* = value.* * 1.0 / divisor;
    }
}

fn execute_where(inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len > 0);
    assert(output.data_type != .undefined);

    const condition = try context_module.tensor_input(inputs, 0);
    const branch_true = try context_module.tensor_input(inputs, 1);
    const branch_false = try context_module.tensor_input(inputs, 2);

    assert(condition.data_type == .bool);
    assert(branch_true.data_type == output.data_type);

    const size = output.data_type.size();
    const conditions = condition.items(bool);
    const shapes = [3]*const Shape{ &condition.shape, &branch_true.shape, &branch_false.shape };

    var walker: broadcast.Walker = .init(&output.shape, &shapes);

    for (0..@intCast(output.count())) |index| {
        const chosen = conditions[@intCast(walker.offsets[0])];
        const source = if (chosen) branch_true else branch_false;
        const offset: usize = @intCast(if (chosen) walker.offsets[1] else walker.offsets[2]);

        @memcpy(output.bytes[index * size ..][0..size], source.bytes[offset * size ..][0..size]);
        walker.step();
    }
}

fn execute_clip(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len > 0);
    assert(output.data_type != .undefined);

    const source = try context_module.tensor_input(inputs, 0);

    switch (source.data_type) {
        inline else => |data_type| {
            if (comptime !supports(.clip, data_type)) return error.TypeUnsupported;

            const T = data_type.NativeType();

            var bounds: [2]T = undefined;

            try clip_bounds(T, context, inputs, &bounds);

            for (output.items(T), source.items(T)) |*target, value| {
                target.* = @min(@max(value, bounds[0]), bounds[1]);
            }
        },
    }
}

fn clip_bounds(
    comptime T: type,
    context: *const Context,
    inputs: []const Value,
    bounds: *[2]T,
) Error!void {
    assert(inputs.len > 0);
    assert(context.opset >= 0);

    const float = comptime @typeInfo(T) == .float;

    bounds.* = if (float)
        .{ -std.math.inf(T), std.math.inf(T) }
    else
        .{ std.math.minInt(T), std.math.maxInt(T) };

    if (context.opset < 11) {
        if (float) {
            bounds[0] = @floatCast(try context.float("min", -std.math.inf(f32)));
            bounds[1] = @floatCast(try context.float("max", std.math.inf(f32)));
        }

        return;
    }

    const source = try context_module.tensor_input(inputs, 0);

    for (1..3) |index| {
        const bound = context_module.tensor_input_optional(inputs, @intCast(index)) orelse continue;

        if (bound.data_type != source.data_type) return error.TypeUnsupported;
        if (bound.count() != 1) return error.ShapeInvalid;

        bounds[index - 1] = bound.items(T)[0];
    }
}

test "error_function matches known values" {
    const one = error_function(1);
    const negative_half = error_function(-0.5);
    const tiny = error_function(1e-5);

    try std.testing.expectApproxEqAbs(@as(f64, 0.8427007929497149), one, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, -0.5204998778130465), negative_half, 1e-6);
    try std.testing.expectApproxEqRel(@as(f64, 1.1283791670955126e-5), tiny, 1e-9);
}

test "round_even rounds halves to even" {
    try std.testing.expectEqual(@as(f32, 2), round_even(f32, 2.5));
    try std.testing.expectEqual(@as(f32, -2), round_even(f32, -2.5));
    try std.testing.expectEqual(@as(f32, 4), round_even(f32, 3.5));
    try std.testing.expectEqual(@as(f32, 1), round_even(f32, 1.4));
}

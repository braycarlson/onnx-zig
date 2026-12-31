const std = @import("std");

const codec = @import("operators/codec.zig");
const context_module = @import("operators/context.zig");
const attention = @import("operators/attention.zig");
const convolution = @import("operators/convolution.zig");
const detection = @import("operators/detection.zig");
const elementwise = @import("operators/elementwise.zig");
const image = @import("operators/image.zig");
const indexing = @import("operators/indexing.zig");
const linear = @import("operators/linear.zig");
const loss = @import("operators/loss.zig");
const machine_learning = @import("operators/machine_learning.zig");
const mapping = @import("operators/mapping.zig");
const movement = @import("operators/movement.zig");
const normalization = @import("operators/normalization.zig");
const pooling = @import("operators/pooling.zig");
const quantization = @import("operators/quantization.zig");
const random = @import("operators/random.zig");
const recurrent = @import("operators/recurrent.zig");
const reduction = @import("operators/reduction.zig");
const sequence = @import("operators/sequence.zig");
const signal = @import("operators/signal.zig");
const text = @import("operators/text.zig");
const training = @import("operators/training.zig");
const Operator = @import("operator.zig").Operator;
const Value = @import("value.zig").Value;

const assert = std.debug.assert;

pub const cast = @import("operators/cast.zig");

pub const Caller = context_module.Caller;
pub const Context = context_module.Context;
pub const Error = context_module.Error;
pub const Operand = context_module.Operand;
pub const Output = context_module.Output;

pub const Family = enum {
    attention,
    codec,
    convolution,
    detection,
    elementwise,
    image,
    indexing,
    linear,
    loss,
    machine_learning,
    mapping,
    movement,
    normalization,
    pooling,
    quantization,
    random,
    recurrent,
    reduction,
    sequence,
    signal,
    text,
    training,
    unsupported,
};

const Membership = struct {
    family: Family,
    operators: []const Operator,
};

const memberships = [_]Membership{
    .{ .family = .attention, .operators = &attention.operators },
    .{ .family = .codec, .operators = &codec.operators },
    .{ .family = .convolution, .operators = &convolution.operators },
    .{ .family = .detection, .operators = &detection.operators },
    .{ .family = .elementwise, .operators = &elementwise.operators },
    .{ .family = .image, .operators = &image.operators },
    .{ .family = .indexing, .operators = &indexing.operators },
    .{ .family = .linear, .operators = &linear.operators },
    .{ .family = .loss, .operators = &loss.operators },
    .{ .family = .machine_learning, .operators = &machine_learning.operators },
    .{ .family = .mapping, .operators = &mapping.operators },
    .{ .family = .movement, .operators = &movement.operators },
    .{ .family = .normalization, .operators = &normalization.operators },
    .{ .family = .pooling, .operators = &pooling.operators },
    .{ .family = .quantization, .operators = &quantization.operators },
    .{ .family = .random, .operators = &random.operators },
    .{ .family = .recurrent, .operators = &recurrent.operators },
    .{ .family = .reduction, .operators = &reduction.operators },
    .{ .family = .sequence, .operators = &sequence.operators },
    .{ .family = .signal, .operators = &signal.operators },
    .{ .family = .text, .operators = &text.operators },
    .{ .family = .training, .operators = &training.operators },
};

const family_table: [operator_count]Family = table: {
    var result: [operator_count]Family = @splat(.unsupported);

    for (memberships) |membership| {
        for (membership.operators) |operator| {
            const index = @backingInt(operator);

            if (result[index] != .unsupported) {
                @compileError("runtime: an operator belongs to two families");
            }

            result[index] = membership.family;
        }
    }

    break :table result;
};

const operator_count = @typeInfo(Operator).@"enum".field_names.len;

comptime {
    assert(memberships.len + 1 == @typeInfo(Family).@"enum".field_names.len);
}

pub fn family_of(operator: Operator) Family {
    assert(@backingInt(operator) < operator_count);

    return family_table[@backingInt(operator)];
}

pub fn infer(
    operator: Operator,
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.node.outputs.len >= outputs.len);
    assert(context.opset >= 0);

    return switch (family_of(operator)) {
        .attention => attention.infer(operator, context, inputs, outputs),
        .codec => codec.infer(operator, context, inputs, outputs),
        .convolution => convolution.infer(operator, context, inputs, outputs),
        .detection => detection.infer(operator, context, inputs, outputs),
        .elementwise => elementwise.infer(operator, context, inputs, outputs),
        .image => image.infer(operator, context, inputs, outputs),
        .indexing => indexing.infer(operator, context, inputs, outputs),
        .linear => linear.infer(operator, context, inputs, outputs),
        .loss => loss.infer(operator, context, inputs, outputs),
        .machine_learning => machine_learning.infer(operator, context, inputs, outputs),
        .mapping => mapping.infer(operator, context, inputs, outputs),
        .movement => movement.infer(operator, context, inputs, outputs),
        .normalization => normalization.infer(operator, context, inputs, outputs),
        .pooling => pooling.infer(operator, context, inputs, outputs),
        .quantization => quantization.infer(operator, context, inputs, outputs),
        .random => random.infer(operator, context, inputs, outputs),
        .recurrent => recurrent.infer(operator, context, inputs, outputs),
        .reduction => reduction.infer(operator, context, inputs, outputs),
        .sequence => sequence.infer(operator, context, inputs, outputs),
        .signal => signal.infer(operator, context, inputs, outputs),
        .text => text.infer(operator, context, inputs, outputs),
        .training => training.infer(operator, context, inputs, outputs),
        .unsupported => error.OperatorUnsupported,
    };
}

pub fn execute(
    operator: Operator,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.node.outputs.len >= outputs.len);

    return switch (family_of(operator)) {
        .attention => attention.execute(operator, context, inputs, outputs),
        .codec => codec.execute(operator, context, inputs, outputs),
        .convolution => convolution.execute(operator, context, inputs, outputs),
        .detection => detection.execute(operator, context, inputs, outputs),
        .elementwise => elementwise.execute(operator, context, inputs, outputs),
        .image => image.execute(operator, context, inputs, outputs),
        .indexing => indexing.execute(operator, context, inputs, outputs),
        .linear => linear.execute(operator, context, inputs, outputs),
        .loss => loss.execute(operator, context, inputs, outputs),
        .machine_learning => machine_learning.execute(operator, context, inputs, outputs),
        .mapping => mapping.execute(operator, context, inputs, outputs),
        .movement => movement.execute(operator, context, inputs, outputs),
        .normalization => normalization.execute(operator, context, inputs, outputs),
        .pooling => pooling.execute(operator, context, inputs, outputs),
        .quantization => quantization.execute(operator, context, inputs, outputs),
        .random => random.execute(operator, context, inputs, outputs),
        .recurrent => recurrent.execute(operator, context, inputs, outputs),
        .reduction => reduction.execute(operator, context, inputs, outputs),
        .sequence => sequence.execute(operator, context, inputs, outputs),
        .signal => signal.execute(operator, context, inputs, outputs),
        .text => text.execute(operator, context, inputs, outputs),
        .training => training.execute(operator, context, inputs, outputs),
        .unsupported => error.OperatorUnsupported,
    };
}

pub fn deterministic(operator: Operator) bool {
    assert(@backingInt(operator) < operator_count);

    return switch (operator) {
        .bernoulli,
        .multinomial,
        .random_normal,
        .random_normal_like,
        .random_uniform,
        .random_uniform_like,
        => false,
        else => true,
    };
}

pub fn shape_only(operator: Operator) bool {
    assert(@backingInt(operator) < operator_count);

    return switch (operator) {
        .shape, .size => true,
        else => false,
    };
}

test "every family member routes to its family" {
    for (memberships) |membership| {
        for (membership.operators) |operator| {
            try std.testing.expectEqual(membership.family, family_of(operator));
        }
    }

    try std.testing.expectEqual(Family.unsupported, family_of(.loop));
}

const std = @import("std");

const cast = @import("cast.zig");
const context_module = @import("context.zig");
const DataType = @import("../data_type.zig").DataType;
const Operator = @import("../operator.zig").Operator;
const Shape = @import("../shape.zig");
const Tensor = @import("../tensor.zig");
const Twister = @import("../twister.zig");
const Value = @import("../value.zig").Value;

const Context = context_module.Context;
const Error = context_module.Error;
const Operand = context_module.Operand;
const Output = context_module.Output;
const assert = std.debug.assert;

pub const operators = [_]Operator{
    .bernoulli,
    .multinomial,
    .random_normal,
    .random_normal_like,
    .random_uniform,
    .random_uniform_like,
};

const Distribution = struct {
    high: f64,
    low: f64,
    mean: f64,
    normal: bool,
    scale: f64,
};

pub fn infer(
    operator: Operator,
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    switch (operator) {
        .random_normal, .random_uniform => {
            const dimensions = try context.ints("shape", &.{});
            const data_type = try type_of(context, .float);

            outputs[0].set(data_type, try Shape.from_signed(dimensions));
        },
        .random_normal_like, .random_uniform_like, .bernoulli => {
            const input = try context_module.input(inputs, 0);

            outputs[0].set(try type_of(context, input.data_type), input.shape);
        },
        .multinomial => {
            const input = try context_module.input(inputs, 0);

            if (input.shape.rank != 2) return error.ShapeInvalid;

            const samples: u64 = @intCast(try context.int("sample_size", 1));
            const shape = try Shape.init(&.{ input.shape.dimensions[0], samples });

            outputs[0].set(try type_of(context, .int32), shape);
        },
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

    const output = try context_module.tensor_output(outputs, 0);

    var twister: Twister = .init(try seed_of(context));

    switch (operator) {
        .random_normal, .random_normal_like, .random_uniform, .random_uniform_like => {
            const distribution = try distribution_of(context, operator);

            try samples_fill(output, &twister, &distribution);
        },
        .bernoulli => {
            const probabilities = try context_module.tensor_input(inputs, 0);

            try bernoulli_fill(output, &twister, probabilities);
        },
        .multinomial => {
            const logits = try context_module.tensor_input(inputs, 0);

            try multinomial_fill(output, &twister, logits);
        },
        else => unreachable,
    }
}

fn type_of(context: *const Context, default: DataType) Error!DataType {
    assert(default != .undefined);
    assert(context.opset >= 0);

    const raw = try context.int("dtype", @backingInt(default));
    const result = DataType.from_proto(raw) orelse return error.AttributeInvalid;

    if (result == .undefined) return error.AttributeInvalid;

    return result;
}

fn seed_of(context: *const Context) Error!u32 {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 0);

    if (!context.has("seed")) return 0;

    const seed = try context.float("seed", 0);

    if (!std.math.isFinite(seed)) return 0;

    const ceiling: f64 = @floatFromInt(std.math.maxInt(u32));
    const whole: f64 = @trunc(@abs(@as(f64, seed)));
    const result: u32 = @intFromFloat(@min(whole, ceiling));

    assert(@as(f64, @floatFromInt(result)) == @min(whole, ceiling));

    return result;
}

fn distribution_of(context: *const Context, operator: Operator) Error!Distribution {
    assert(context.node.operator.len > 0);
    assert(@backingInt(operator) < std.math.maxInt(u16));

    const normal = switch (operator) {
        .random_normal, .random_normal_like => true,
        else => false,
    };

    return .{
        .high = try context.float("high", 1),
        .low = try context.float("low", 0),
        .mean = try context.float("mean", 0),
        .normal = normal,
        .scale = try context.float("scale", 1),
    };
}

fn samples_fill(output: *Tensor, twister: *Twister, distribution: *const Distribution) Error!void {
    assert(output.data_type != .undefined);
    assert(distribution.scale >= 0);

    const normal = distribution.normal;
    const offset = if (normal) distribution.mean else distribution.low;
    const scale = if (normal) distribution.scale else distribution.high - distribution.low;

    for (0..@intCast(output.count())) |index| {
        const position = if (normal) twister.normal() else twister.uniform();

        try cast.store(output, index, .{ .float = offset + scale * position }, false);
    }
}

fn bernoulli_fill(output: *Tensor, twister: *Twister, probabilities: *const Tensor) Error!void {
    assert(output.count() == probabilities.count());
    assert(output.data_type != .undefined);

    for (0..@intCast(output.count())) |index| {
        const probability = try cast.load_float(probabilities, index);
        const drawn = binomial_single(twister, probability);

        try cast.store_float(output, .{ .index = index, .value = drawn });
    }
}

fn binomial_single(twister: *Twister, probability: f64) f64 {
    assert(probability >= 0);
    assert(probability <= 1);

    const draw = twister.uniform();
    const result: f64 = if (probability <= 0.5)
        @floatFromInt(@intFromBool(draw > 1 - probability))
    else
        @floatFromInt(@intFromBool(draw <= probability));

    assert(result == 0 or result == 1);

    return result;
}

fn multinomial_fill(output: *Tensor, twister: *Twister, logits: *const Tensor) Error!void {
    assert(logits.shape.rank == 2);
    assert(output.shape.rank == 2);

    const rows = logits.shape.dimensions[0];
    const classes = logits.shape.dimensions[1];
    const samples = output.shape.dimensions[1];

    if (classes == 0) return error.ShapeInvalid;

    for (0..@intCast(rows)) |row| {
        const total = try row_total(logits, .{ .classes = classes, .row = row });

        for (0..@intCast(samples)) |sample| {
            const target = twister.uniform() * total;
            const chosen = try class_draw(logits, .{ .classes = classes, .row = row }, target);
            const index = row * samples + sample;

            try cast.store(output, @intCast(index), .{ .signed = @intCast(chosen) }, false);
        }
    }
}

const Row = struct {
    classes: u64,
    row: u64,
};

fn row_total(logits: *const Tensor, row: Row) Error!f64 {
    assert(row.classes > 0);
    assert(row.row < logits.shape.dimensions[0]);

    var result: f64 = 0;

    for (0..@intCast(row.classes)) |class| {
        const index = row.row * row.classes + class;

        result += @exp(cast.as_float(try cast.load(logits, @intCast(index))));
    }

    assert(result >= 0);

    return result;
}

fn class_draw(logits: *const Tensor, row: Row, target: f64) Error!u64 {
    assert(row.classes > 0);
    assert(target >= 0);

    var cumulative: f64 = 0;

    for (0..@intCast(row.classes)) |class| {
        const index = row.row * row.classes + class;

        cumulative += @exp(cast.as_float(try cast.load(logits, @intCast(index))));

        if (target < cumulative) return class;
    }

    const last = row.classes - 1;

    assert(last < row.classes);

    return last;
}

test "uniform samples stay inside the bounds and their mean is near the centre" {
    var storage: [4096]u8 align(Tensor.alignment_bytes) = undefined;

    const shape = try Shape.init(&.{1024});
    var tensor: Tensor = .{ .data_type = .float, .shape = shape, .bytes = &storage };
    var twister: Twister = .init(0);

    try samples_fill(&tensor, &twister, &.{
        .high = 3,
        .low = 1,
        .mean = 0,
        .normal = false,
        .scale = 1,
    });

    var sum: f64 = 0;

    for (tensor.items(f32)) |value| {
        try std.testing.expect(value >= 1);
        try std.testing.expect(value <= 3);

        sum += value;
    }

    try std.testing.expectApproxEqAbs(@as(f64, 2), sum / 1024, 0.1);
}

test "normal samples have the requested mean and scale" {
    var storage: [16384]u8 align(Tensor.alignment_bytes) = undefined;

    const shape = try Shape.init(&.{4096});
    var tensor: Tensor = .{ .data_type = .float, .shape = shape, .bytes = &storage };
    var twister: Twister = .init(0);

    try samples_fill(&tensor, &twister, &.{
        .high = 0,
        .low = 0,
        .mean = 5,
        .normal = true,
        .scale = 2,
    });

    var sum: f64 = 0;
    var squares: f64 = 0;

    for (tensor.items(f32)) |value| {
        sum += value;
        squares += value * value;
    }

    const mean = sum / 4096;
    const variance = squares / 4096 - mean * mean;

    try std.testing.expectApproxEqAbs(@as(f64, 5), mean, 0.15);
    try std.testing.expectApproxEqAbs(@as(f64, 4), variance, 0.4);
}

test "seeded draws reproduce numpy's RandomState binomial, uniform, and normal" {
    const probabilities = [_]f64{
        0.5488135,
        0.71518934,
        0.60276335,
        0.5448832,
        0.4236548,
        0.6458941,
        0.0,
        1.0,
        0.3,
    };

    const expected = [_]f64{ 0, 0, 0, 1, 0, 0, 0, 1, 1 };

    var twister: Twister = .init(0);

    for (probabilities, expected) |probability, outcome| {
        try std.testing.expectEqual(outcome, binomial_single(&twister, probability));
    }

    var storage: [32]u8 align(Tensor.alignment_bytes) = undefined;

    var tensor: Tensor = .{
        .data_type = .double,
        .shape = try Shape.init(&.{4}),
        .bytes = &storage,
    };

    var uniform: Twister = .init(3);

    try samples_fill(&tensor, &uniform, &.{
        .high = 5,
        .low = 2,
        .mean = 0,
        .normal = false,
        .scale = 1,
    });

    const uniform_expected = [_]f64{
        3.6523937077237267,
        4.124443467854315,
        2.872714216738833,
        3.532482815592989,
    };

    for (tensor.items(f64), uniform_expected) |actual, value| {
        try std.testing.expectApproxEqAbs(value, actual, 1e-12);
    }

    tensor.shape = try Shape.init(&.{3});
    tensor.bytes = storage[0..24];

    var normal: Twister = .init(3);

    try samples_fill(&tensor, &normal, &.{
        .high = 0,
        .low = 0,
        .mean = 1,
        .normal = true,
        .scale = 2,
    });

    const normal_expected = [_]f64{ 4.577256946860637, 1.8730197010239789, 1.1929949361440173 };

    for (tensor.items(f64), normal_expected) |actual, value| {
        try std.testing.expectApproxEqAbs(value, actual, 1e-12);
    }
}

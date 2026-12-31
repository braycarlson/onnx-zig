const std = @import("std");

const cast = @import("cast.zig");
const context_module = @import("context.zig");
const data_type_module = @import("../data_type.zig");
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
    .negative_log_likelihood_loss,
    .softmax_cross_entropy_loss,
};

const Reduction = enum {
    mean,
    none,
    sum,
};

const Layout = struct {
    classes: u64,
    ignore: bool,
    ignore_index: i64,
    inner: u64,
    outer: u64,
    reduction: Reduction,
};

const Problem = struct {
    layout: Layout,
    probabilities: ?*Tensor,
    scores: *const Tensor,
    softmax: bool,
    target: *const Tensor,
    weights: ?*const Tensor,
};

const Term = struct {
    loss: f64,
    weight: f64,
};

const Shapes = struct {
    scores: *const Shape,
    target: *const Shape,
};

const Element = struct {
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
    assert(std.mem.findScalar(Operator, &operators, operator) != null);

    switch (operator) {
        .negative_log_likelihood_loss, .softmax_cross_entropy_loss => {
            try infer_loss(operator, context, inputs, outputs);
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
    assert(context.opset >= 0);
    assert(std.mem.findScalar(Operator, &operators, operator) != null);

    switch (operator) {
        .negative_log_likelihood_loss, .softmax_cross_entropy_loss => {
            try execute_loss(operator, context, inputs, outputs);
        },
        else => unreachable,
    }
}

fn reduction_of(context: *const Context) Error!Reduction {
    assert(context.opset >= 0);
    assert(context.node.operator.len > 0);

    const text = try context.string(&.{ .name = "reduction", .default = "mean" });

    if (std.mem.eql(u8, text, "mean")) return .mean;
    if (std.mem.eql(u8, text, "none")) return .none;
    if (std.mem.eql(u8, text, "sum")) return .sum;

    return error.AttributeInvalid;
}

fn layout_of(context: *const Context, shapes: Shapes) Error!Layout {
    assert(shapes.scores.rank <= Shape.rank_max);
    assert(shapes.target.rank <= Shape.rank_max);

    const scores = shapes.scores;
    const target = shapes.target;

    if (scores.rank < 2) return error.ShapeInvalid;
    if (target.rank + 1 != scores.rank) return error.ShapeInvalid;
    if (target.dimensions[0] != scores.dimensions[0]) return error.ShapeInvalid;

    var inner: u64 = 1;

    for (target.slice()[1..], scores.slice()[2..]) |target_dimension, scores_dimension| {
        if (target_dimension != scores_dimension) return error.ShapeInvalid;

        inner *= target_dimension;
    }

    const result: Layout = .{
        .classes = scores.dimensions[1],
        .ignore = context.has("ignore_index"),
        .ignore_index = try context.int("ignore_index", 0),
        .inner = inner,
        .outer = scores.dimensions[0],
        .reduction = try reduction_of(context),
    };

    assert(result.outer * result.classes * result.inner == scores.count());

    return result;
}

fn infer_loss(
    operator: Operator,
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const scores = try context_module.input(inputs, 0);
    const target = try context_module.input(inputs, 1);

    if (!data_type_module.contains(&data_type_module.floats, scores.data_type)) {
        return error.TypeUnsupported;
    }

    switch (target.data_type) {
        .int32, .int64 => {},
        else => return error.TypeUnsupported,
    }

    const layout = try layout_of(context, .{ .scores = &scores.shape, .target = &target.shape });

    if (context_module.input_optional(inputs, 2)) |weights| {
        if (weights.data_type != scores.data_type) return error.InputInvalid;
        if (!weights.shape.equal(&.{layout.classes})) return error.ShapeInvalid;
    }

    const shape = if (layout.reduction == .none) target.shape else Shape.scalar;

    outputs[0].set(scores.data_type, shape);

    if (outputs.len > 1) {
        if (operator != .softmax_cross_entropy_loss) return error.InputInvalid;

        outputs[1].set(scores.data_type, scores.shape);
    }
}

fn execute_loss(
    operator: Operator,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const scores = try context_module.tensor_input(inputs, 0);
    const target = try context_module.tensor_input(inputs, 1);
    const output = try context_module.tensor_output(outputs, 0);

    const problem: Problem = .{
        .layout = try layout_of(context, .{ .scores = &scores.shape, .target = &target.shape }),
        .probabilities = context_module.tensor_output_optional(outputs, 1),
        .scores = scores,
        .softmax = operator == .softmax_cross_entropy_loss,
        .target = target,
        .weights = context_module.tensor_input_optional(inputs, 2),
    };

    const layout = problem.layout;

    var loss_sum: f64 = 0;
    var weight_sum: f64 = 0;

    for (0..@intCast(layout.outer)) |outer| {
        for (0..@intCast(layout.inner)) |inner| {
            const term = try term_of(&problem, .{ .inner = inner, .outer = outer });

            loss_sum += term.loss;
            weight_sum += term.weight;

            if (layout.reduction == .none) {
                try cast.store_float(output, .{
                    .index = outer * layout.inner + inner,
                    .value = term.loss,
                });
            }
        }
    }

    switch (layout.reduction) {
        .none => assert(output.count() == layout.outer * layout.inner),
        .sum => try cast.store_float(output, .{ .index = 0, .value = loss_sum }),
        .mean => try cast.store_float(output, .{ .index = 0, .value = loss_sum / weight_sum }),
    }
}

fn label_of(problem: *const Problem, element: Element) Error!i64 {
    assert(element.outer < problem.layout.outer);
    assert(element.inner < problem.layout.inner);

    const index = element.outer * problem.layout.inner + element.inner;

    const result = switch (try cast.load(problem.target, @intCast(index))) {
        .signed => |value| value,
        else => return error.TypeUnsupported,
    };

    assert(index < problem.target.count());

    return result;
}

fn term_of(problem: *const Problem, element: Element) Error!Term {
    assert(element.outer < problem.layout.outer);
    assert(element.inner < problem.layout.inner);

    const layout = problem.layout;
    const label = try label_of(problem, element);
    const ignored = layout.ignore and label == layout.ignore_index;
    const normalizer = if (problem.softmax) try softmax_normalizer(problem, element) else 0;

    if (ignored) return .{ .loss = 0, .weight = 0 };
    if (label < 0) return error.ValueInvalid;
    if (label >= layout.classes) return error.ValueInvalid;

    const class: u64 = @intCast(label);

    assert(class < layout.classes);

    const position = (element.outer * layout.classes + class) * layout.inner + element.inner;
    const score = try cast.load_float(problem.scores, position);
    const weight = if (problem.weights) |weights| try cast.load_float(weights, class) else 1;

    return .{ .loss = -weight * (score - normalizer), .weight = weight };
}

fn softmax_normalizer(problem: *const Problem, element: Element) Error!f64 {
    assert(problem.softmax);
    assert(element.outer < problem.layout.outer);

    const layout = problem.layout;
    const base = element.outer * layout.classes * layout.inner + element.inner;

    var maximum = -std.math.inf(f64);

    for (0..@intCast(layout.classes)) |class| {
        maximum = @max(maximum, try cast.load_float(problem.scores, base + class * layout.inner));
    }

    var exponential_sum: f64 = 0;

    for (0..@intCast(layout.classes)) |class| {
        const score = try cast.load_float(problem.scores, base + class * layout.inner);

        exponential_sum += @exp(score - maximum);
    }

    const result = maximum + @log(exponential_sum);

    if (problem.probabilities) |probabilities| {
        for (0..@intCast(layout.classes)) |class| {
            const position = base + class * layout.inner;
            const score = try cast.load_float(problem.scores, position);

            try cast.store_float(probabilities, .{ .index = position, .value = score - result });
        }
    }

    assert(!std.math.isInf(result) or std.math.isInf(maximum));

    return result;
}

test "the softmax normalizer is the log of the summed exponentials" {
    var scores_storage: [3]f32 align(Tensor.alignment_bytes) = .{ 1, 2, 3 };
    var target_storage: [1]i64 align(Tensor.alignment_bytes) = .{2};
    var probabilities_storage: [3]f32 align(Tensor.alignment_bytes) = @splat(0);

    var probabilities: Tensor = .{
        .data_type = .float,
        .shape = try Shape.init(&.{ 1, 3 }),
        .bytes = std.mem.sliceAsBytes(&probabilities_storage),
    };

    const scores: Tensor = .{
        .data_type = .float,
        .shape = try Shape.init(&.{ 1, 3 }),
        .bytes = std.mem.sliceAsBytes(&scores_storage),
    };

    const target: Tensor = .{
        .data_type = .int64,

        .shape = try Shape.init(&.{1}),
        .bytes = std.mem.sliceAsBytes(&target_storage),
    };

    const problem: Problem = .{
        .layout = .{
            .classes = 3,
            .ignore = false,
            .ignore_index = 0,
            .inner = 1,
            .outer = 1,
            .reduction = .mean,
        },

        .probabilities = &probabilities,
        .scores = &scores,
        .softmax = true,
        .target = &target,
        .weights = null,
    };

    const term = try term_of(&problem, .{ .inner = 0, .outer = 0 });

    const expected = @log(@exp(1.0) + @exp(2.0) + @exp(3.0)) - 3.0;

    try std.testing.expectApproxEqAbs(expected, term.loss, 1e-9);

    var probability_sum: f64 = 0;

    for (probabilities_storage) |log_probability| probability_sum += @exp(log_probability);

    try std.testing.expectApproxEqAbs(@as(f64, 1), probability_sum, 1e-6);
}

test "an ignored label carries no loss and no weight" {
    var scores_storage: [2]f32 align(Tensor.alignment_bytes) = .{ -0.5, -1.5 };
    var target_storage: [1]i32 align(Tensor.alignment_bytes) = .{7};

    const scores: Tensor = .{
        .data_type = .float,
        .shape = try Shape.init(&.{ 1, 2 }),
        .bytes = std.mem.sliceAsBytes(&scores_storage),
    };

    const target: Tensor = .{
        .data_type = .int32,

        .shape = try Shape.init(&.{1}),
        .bytes = std.mem.sliceAsBytes(&target_storage),
    };

    var problem: Problem = .{
        .layout = .{
            .classes = 2,
            .ignore = true,
            .ignore_index = 7,
            .inner = 1,
            .outer = 1,
            .reduction = .sum,
        },
        .probabilities = null,
        .scores = &scores,
        .softmax = false,
        .target = &target,
        .weights = null,
    };

    const ignored = try term_of(&problem, .{ .inner = 0, .outer = 0 });

    try std.testing.expectEqual(@as(f64, 0), ignored.weight);

    problem.layout.ignore = false;

    try std.testing.expectError(error.ValueInvalid, term_of(&problem, .{ .inner = 0, .outer = 0 }));

    target_storage[0] = 1;

    const counted = try term_of(&problem, .{ .inner = 0, .outer = 0 });

    try std.testing.expectEqual(@as(f64, 1.5), counted.loss);
}

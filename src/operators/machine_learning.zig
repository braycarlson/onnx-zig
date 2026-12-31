const std = @import("std");

const cast = @import("cast.zig");
const context_module = @import("context.zig");
const DataType = @import("../data_type.zig").DataType;
const Model = @import("../model.zig");
const Operator = @import("../operator.zig").Operator;
const Region = @import("../region.zig");
const Shape = @import("../shape.zig");
const Tensor = @import("../tensor.zig");
const Value = @import("../value.zig").Value;

const Context = context_module.Context;
const Error = context_module.Error;
const Operand = context_module.Operand;
const Output = context_module.Output;
const assert = std.debug.assert;

pub const operators = [_]Operator{
    .array_feature_extractor,
    .binarizer,
    .category_mapper,
    .feature_vectorizer,
    .imputer,
    .label_encoder,
    .linear_classifier,
    .linear_regressor,
    .normalizer,
    .one_hot_encoder,
    .scaler,
    .svm_classifier,
    .svm_regressor,
    .tree_ensemble,
    .tree_ensemble_classifier,
    .tree_ensemble_regressor,
};

const leaf_flag: u32 = 1 << 31;
const probability_floor: f32 = 1.0e-7;
const softmax_zero_floor: f64 = 1.0e-7;

const Aggregate = enum(u8) {
    average = 0,
    sum = 1,
    minimum = 2,
    maximum = 3,
};

const Transform = enum(u8) {
    none = 0,
    softmax = 1,
    logistic = 2,
    softmax_zero = 3,
    probit = 4,
};

const Mode = enum(u8) {
    less_equal = 0,
    less = 1,
    greater_equal = 2,
    greater = 3,
    equal = 4,
    not_equal = 5,
    member = 6,
    leaf = 7,
};

const Carver = struct {
    bytes: []u8,
    measuring: bool,
    used: u64,

    const measure: Carver = .{ .bytes = &.{}, .measuring = true, .used = 0 };

    fn take(carver: *Carver, comptime T: type, count: u64) Error![]T {
        assert(count <= Tensor.bytes_max);
        assert(carver.used <= Tensor.bytes_max);

        const start = std.mem.alignForward(u64, carver.used, Tensor.alignment_bytes);
        const end = start + count * @sizeOf(T);

        carver.used = end;

        if (carver.measuring) return &.{};
        if (end > carver.bytes.len) return error.CapacityExceeded;

        const chosen: []align(@alignOf(T)) u8 = @alignCast(
            carver.bytes[@intCast(start)..@intCast(end)],
        );

        const result = std.mem.bytesAsSlice(T, chosen);

        assert(result.len == count);

        return result;
    }
};

const Matrix = struct {
    columns: u64,
    rows: u64,
};

const Sample = struct {
    features: u64,
    index: u64,
    tensor: *const Tensor,

    fn feature(sample: *const Sample, column: u64) Error!f64 {
        assert(column < sample.features);
        assert(sample.index * sample.features + column < sample.tensor.count());

        return number(sample.tensor, sample.index * sample.features + column);
    }
};

const Numbers = union(enum) {
    floats: []const f32,
    tensor: *const Tensor,

    fn count(numbers: *const Numbers) u64 {
        const result: u64 = switch (numbers.*) {
            .floats => |floats| floats.len,
            .tensor => |tensor| tensor.count(),
        };

        assert(result <= Tensor.bytes_max);

        return result;
    }

    fn at(numbers: *const Numbers, index: u64) Error!f64 {
        assert(index < numbers.count());
        assert(numbers.count() <= Tensor.bytes_max);

        return switch (numbers.*) {
            .floats => |floats| floats[@intCast(index)],
            .tensor => |tensor| number(tensor, index),
        };
    }
};

const NumbersNames = struct {
    list: []const u8,
    tensor: []const u8,
};

const Labels = union(enum) {
    integers: []const i64,
    strings: []const []const u8,

    fn count(labels: *const Labels) u64 {
        const result: u64 = switch (labels.*) {
            .integers => |integers| integers.len,
            .strings => |strings| strings.len,
        };

        assert(result < std.math.maxInt(u32));

        return result;
    }

    fn data_type(labels: *const Labels) DataType {
        assert(labels.count() < std.math.maxInt(u32));

        return switch (labels.*) {
            .integers => .int64,
            .strings => .string,
        };
    }
};

const LabelNames = struct {
    integers: []const u8,
    strings: []const u8,
};

const Choice = union(enum) {
    class: u64,
    raw: i64,
};

const Entry = union(enum) {
    number: cast.Scalar,
    text: []const u8,
};

const Column = union(enum) {
    floats: []const f32,
    integers: []const i64,
    strings: []const []const u8,
    tensor: *const Tensor,

    fn count(column: *const Column) u64 {
        const result: u64 = switch (column.*) {
            .floats => |floats| floats.len,
            .integers => |integers| integers.len,
            .strings => |strings| strings.len,
            .tensor => |tensor| tensor.count(),
        };

        assert(result <= Tensor.bytes_max);

        return result;
    }

    fn data_type(column: *const Column) DataType {
        assert(column.count() <= Tensor.bytes_max);

        return switch (column.*) {
            .floats => .float,
            .integers => .int64,
            .strings => .string,
            .tensor => |tensor| tensor.data_type,
        };
    }

    fn entry(column: *const Column, index: u64) Error!Entry {
        assert(index < column.count());
        assert(column.count() <= Tensor.bytes_max);

        return switch (column.*) {
            .floats => |floats| .{ .number = .{ .float = floats[@intCast(index)] } },
            .integers => |integers| .{ .number = .{ .signed = integers[@intCast(index)] } },
            .strings => |strings| .{ .text = strings[@intCast(index)] },
            .tensor => |tensor| tensor_entry(tensor, index),
        };
    }
};

const ColumnNames = struct {
    floats: []const u8,
    integers: []const u8,
    strings: []const u8,
    tensor: []const u8,
};

const key_names: ColumnNames = .{
    .floats = "keys_floats",
    .integers = "keys_int64s",
    .strings = "keys_strings",
    .tensor = "keys_tensor",
};

const value_names: ColumnNames = .{
    .floats = "values_floats",
    .integers = "values_int64s",
    .strings = "values_strings",
    .tensor = "values_tensor",
};

const Encoding = struct {
    default: Entry,
    keys: Column,
    values: Column,
};

const Mapping = struct {
    default_integer: i64,
    default_string: []const u8,
    integers: []const i64,
    strings: []const []const u8,
};

const Linear = struct {
    coefficients: []const f32,
    features: u64,
    intercepts: []const f32,
    labels: Labels,
    sets: u64,
    transform: Transform,
    width: u64,
};

const Regression = struct {
    coefficients: []const f32,
    features: u64,
    intercepts: []const f32,
    targets: u64,
    transform: Transform,
};

const Imputation = struct {
    floats: []const f32,
    integers: []const i64,
    replaced_float: f32,
    replaced_integer: i64,
};

const Vectors = struct {
    left: []const f32,
    right: []const f32,
};

const Kernel = struct {
    coefficient: f32,
    degree: f32,
    gamma: f32,
    kind: Kind,

    const Kind = enum {
        linear,
        polynomial,
        radial,
        sigmoid,
    };

    fn dot(kernel: *const Kernel, vectors: *const Vectors) f32 {
        assert(vectors.left.len == vectors.right.len);
        assert(vectors.left.len < std.math.maxInt(u32));

        var total: f32 = 0;

        if (kernel.kind == .radial) {
            for (vectors.left, vectors.right) |left, right| {
                const difference = left - right;

                total += difference * difference;
            }

            const result = @exp(-kernel.gamma * total);

            assert(std.math.isNan(result) or result >= 0);

            return result;
        }

        for (vectors.left, vectors.right) |left, right| total += left * right;

        const shifted = total * kernel.gamma + kernel.coefficient;

        return switch (kernel.kind) {
            .linear => total,
            .polynomial => std.math.pow(f32, shifted, kernel.degree),
            .sigmoid => std.math.tanh(shifted),
            .radial => unreachable,
        };
    }
};

const Machine = struct {
    class_count: u64,
    coefficients: []const f32,
    features: u64,
    kernel: Kernel,
    labels: Labels,
    positive: bool,
    probability_a: []const f32,
    probability_b: []const f32,
    rho: []const f32,
    support_vectors: []const f32,
    transform: Transform,
    vector_count: u64,
    vectors_per_class: []const i64,

    fn binary(machine: *const Machine) bool {
        assert(machine.class_count > 0);

        return machine.rho.len == 1 and machine.labels.count() == 2;
    }

    fn pair_count(machine: *const Machine) u64 {
        assert(machine.class_count > 0);

        return @divExact(machine.class_count * (machine.class_count - 1), 2);
    }

    fn probabilistic(machine: *const Machine) bool {
        assert(machine.class_count > 0);

        return machine.vector_count > 0 and machine.probability_a.len > 0;
    }

    fn raw_count(machine: *const Machine) u64 {
        assert(machine.class_count > 0);

        if (machine.vector_count == 0) return machine.class_count;

        return machine.pair_count();
    }

    fn score_count(machine: *const Machine) u64 {
        assert(machine.class_count > 0);

        if (machine.probabilistic()) return machine.class_count;

        return machine.raw_count();
    }

    fn width(machine: *const Machine) u64 {
        assert(machine.class_count > 0);

        const count = machine.score_count();

        if (count != 1) return count;
        if (machine.transform == .probit) return 1;
        if (machine.binary()) return 2;

        return 1;
    }
};

const MachineSpace = struct {
    coupling: []f32,
    gradient: []f32,
    kernels: []f32,
    pairwise: []f32,
    probabilities: []f32,
    raw: []f32,
    row: []f32,
    scores: []f64,
    votes: []f32,
};

const Evidence = struct {
    scores: []const f32,
    votes: []const f32,
};

const Duel = struct {
    first: u64,
    start_first: u64,
    second: u64,
    start_second: u64,
};

const VectorRegression = struct {
    coefficients: []const f32,
    features: u64,
    kernel: Kernel,
    one_class: bool,
    rho: []const f32,
    support_count: u64,
    support_vectors: []const f32,
    transform: Transform,
};

const Members = struct {
    starts: []const u32,
    values: ?*const Tensor,
};

const Forest = struct {
    features: []const i64,
    leaf_counts: []const u32,
    leaf_starts: []const u32,
    members: Members,
    missing: []const i64,
    modes: []const Mode,
    children_false: []const u32,
    children_true: []const u32,
    roots: []const u32,
    strict_missing: bool,
    thresholds: Numbers,
    votes: []const u32,
};

const Tally = struct {
    aggregate: Aggregate,
    scores: []f64,
    targets: []const i64,
    weights: Numbers,
};

const Key = struct {
    node: i64,
    tree: i64,
};

const KeyOrder = struct {
    nodes: []const i64,
    trees: []const i64,
};

const VoteNames = struct {
    ids: []const u8,
    nodes: []const u8,
    trees: []const u8,
    weights: []const u8,
    weights_tensor: []const u8,
};

const class_votes: VoteNames = .{
    .ids = "class_ids",
    .nodes = "class_nodeids",
    .trees = "class_treeids",
    .weights = "class_weights",
    .weights_tensor = "class_weights_as_tensor",
};

const target_votes: VoteNames = .{
    .ids = "target_ids",
    .nodes = "target_nodeids",
    .trees = "target_treeids",
    .weights = "target_weights",
    .weights_tensor = "target_weights_as_tensor",
};

const Legacy = struct {
    false_ids: []const i64,
    features: []const i64,
    missing: []const i64,
    modes: []const []const u8,
    node_ids: []const i64,
    thresholds: Numbers,
    tree_ids: []const i64,
    true_ids: []const i64,
    vote_ids: []const i64,
    vote_nodes: []const i64,
    vote_trees: []const i64,
    weights: Numbers,
};

const LegacySpace = struct {
    leaf_counts: []u32,
    leaf_starts: []u32,
    modes: []Mode,
    children_false: []u32,
    children_true: []u32,
    node_order: []u32,
    roots: []u32,
    vote_order: []u32,
};

const LegacyLayout = struct {
    scores: []f64,
    space: LegacySpace,
};

const Classification = struct {
    base: Numbers,
    binary: bool,
    classes: u64,
    labels: Labels,
    transform: Transform,
    width: u64,
};

const Ensemble = struct {
    aggregate: Aggregate,
    false_ids: []const i64,
    false_leaves: []const i64,
    features: []const i64,
    leaf_targets: []const i64,
    leaf_weights: *const Tensor,
    members: ?*const Tensor,
    missing: []const i64,
    modes: *const Tensor,
    roots: []const i64,
    splits: *const Tensor,
    targets: u64,
    transform: Transform,
    true_ids: []const i64,
    true_leaves: []const i64,
};

const EnsembleSpace = struct {
    leaf_counts: []u32,
    leaf_starts: []u32,
    member_starts: []u32,
    modes: []Mode,
    children_false: []u32,
    children_true: []u32,
    roots: []u32,
    scores: []f64,
    votes: []u32,
};

const Link = struct {
    identifier: i64,
    leaf: bool,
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
        .array_feature_extractor => try infer_array_feature_extractor(inputs, outputs),
        .binarizer, .imputer => {
            const input = try features_operand(inputs, 0);

            outputs[0].set(input.data_type, input.shape);
        },
        .category_mapper => try infer_category_mapper(inputs, outputs),
        .feature_vectorizer => try infer_feature_vectorizer(context, inputs, outputs),
        .label_encoder => try infer_label_encoder(context, inputs, outputs),
        .linear_classifier => try infer_linear_classifier(context, inputs, outputs),
        .linear_regressor => try infer_linear_regressor(context, inputs, outputs),
        .normalizer, .scaler => {
            const input = try features_operand(inputs, 0);

            outputs[0].set(.float, input.shape);
        },
        .one_hot_encoder => try infer_one_hot_encoder(context, inputs, outputs),
        .svm_classifier => try infer_svm_classifier(context, inputs, outputs),
        .svm_regressor => try infer_svm_regressor(context, inputs, outputs),
        .tree_ensemble => try infer_tree_ensemble(context, inputs, outputs),
        .tree_ensemble_classifier => try infer_tree_classifier(context, inputs, outputs),
        .tree_ensemble_regressor => try infer_tree_regressor(context, inputs, outputs),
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
        .array_feature_extractor => try execute_array_feature_extractor(inputs, outputs),
        .binarizer => try execute_binarizer(context, inputs, outputs),
        .category_mapper => try execute_category_mapper(context, inputs, outputs),
        .feature_vectorizer => try execute_feature_vectorizer(context, inputs, outputs),
        .imputer => try execute_imputer(context, inputs, outputs),
        .label_encoder => try execute_label_encoder(context, inputs, outputs),
        .linear_classifier => try execute_linear_classifier(context, inputs, outputs),
        .linear_regressor => try execute_linear_regressor(context, inputs, outputs),
        .normalizer => try execute_normalizer(context, inputs, outputs),
        .one_hot_encoder => try execute_one_hot_encoder(context, inputs, outputs),
        .scaler => try execute_scaler(context, inputs, outputs),
        .svm_classifier => try execute_svm_classifier(context, inputs, outputs),
        .svm_regressor => try execute_svm_regressor(context, inputs, outputs),
        .tree_ensemble => try execute_tree_ensemble(context, inputs, outputs),
        .tree_ensemble_classifier => try execute_tree_classifier(context, inputs, outputs),
        .tree_ensemble_regressor => try execute_tree_regressor(context, inputs, outputs),
        else => unreachable,
    }
}

fn number(tensor: *const Tensor, index: u64) Error!f64 {
    assert(index < tensor.count());
    assert(tensor.data_type != .string);

    return cast.as_float(try cast.load(tensor, @intCast(index)));
}

fn number_store(tensor: *Tensor, index: u64, value: f64) Error!void {
    assert(index < tensor.count());
    assert(std.math.isNan(value) or @abs(value) >= 0);

    if (tensor.data_type == .string) return error.TypeUnsupported;

    try cast.store(tensor, @intCast(index), .{ .float = value }, false);
}

fn integer(tensor: *const Tensor, index: u64) Error!i64 {
    assert(index < tensor.count());
    assert(tensor.data_type != .string);

    return switch (try cast.load(tensor, @intCast(index))) {
        .signed => |value| value,
        .unsigned => |value| std.math.cast(i64, value) orelse error.ValueInvalid,
        .float => error.TypeUnsupported,
    };
}

fn tensor_entry(tensor: *const Tensor, index: u64) Error!Entry {
    assert(index < tensor.count());
    assert(tensor.data_type != .undefined);

    if (tensor.data_type == .string) return .{ .text = tensor.items([]const u8)[@intCast(index)] };

    return .{ .number = try cast.load(tensor, @intCast(index)) };
}

fn features_operand(inputs: []const Operand, index: u32) Error!*const Operand {
    assert(inputs.len < std.math.maxInt(u32));
    assert(index < 2);

    const operand = try context_module.input(inputs, index);

    switch (operand.data_type) {
        .float, .double, .int64, .int32 => {},
        else => return error.TypeUnsupported,
    }

    return operand;
}

fn matrix_of(shape: Shape) Error!Matrix {
    assert(shape.rank <= Shape.rank_max);
    assert(shape.count() <= Shape.count_max);

    if (shape.rank == 1) return .{ .columns = shape.dimensions[0], .rows = 1 };
    if (shape.rank != 2) return error.ShapeInvalid;

    return .{ .columns = shape.dimensions[1], .rows = shape.dimensions[0] };
}

fn dimension_last(shape: Shape) u64 {
    assert(shape.rank <= Shape.rank_max);
    assert(shape.count() <= Shape.count_max);

    if (shape.rank == 0) return 1;

    const result = shape.dimensions[shape.rank - 1];

    assert(result <= shape.count() or shape.count() == 0);

    return result;
}

fn numbers_of(context: *const Context, names: *const NumbersNames) Error!Numbers {
    assert(names.list.len > 0);
    assert(names.tensor.len > 0);

    if (context.has(names.tensor)) {
        const tensor = try context.tensor(names.tensor);

        if (tensor.data_type == .string) return error.AttributeInvalid;

        return .{ .tensor = tensor };
    }

    return .{ .floats = try context.floats(names.list, &.{}) };
}

fn labels_of(context: *const Context, names: *const LabelNames) Error!Labels {
    assert(names.integers.len > 0);
    assert(names.strings.len > 0);

    const strings = try context.strings(names.strings, &.{});

    if (strings.len > 0) return .{ .strings = strings };

    return .{ .integers = try context.ints(names.integers, &.{}) };
}

fn label_integer(integers: []const i64, choice: Choice) Error!i64 {
    assert(integers.len < std.math.maxInt(u32));
    assert(choice != .class or choice.class < std.math.maxInt(u32));

    const class = switch (choice) {
        .raw => |raw| return raw,
        .class => |class| class,
    };

    if (integers.len == 0) {
        const result: i64 = @intCast(class);

        assert(result >= 0);

        return result;
    }

    if (class >= integers.len) return error.ValueInvalid;

    const result = integers[@intCast(class)];

    assert(class < integers.len);

    return result;
}

fn label_string(strings: []const []const u8, choice: Choice) Error![]const u8 {
    assert(strings.len < std.math.maxInt(u32));
    assert(choice != .class or choice.class < std.math.maxInt(u32));

    const position: i64 = switch (choice) {
        .raw => |raw| raw,
        .class => |class| @intCast(class),
    };

    if (position < 0) return "";
    if (position >= strings.len) return error.ValueInvalid;

    return strings[@intCast(position)];
}

fn label_store(labels: *const Labels, output: *Tensor, index: u64, choice: Choice) Error!void {
    assert(index < output.count());
    assert(output.data_type == labels.data_type());
    assert(choice != .class or choice.class < std.math.maxInt(u32));

    switch (labels.*) {
        .integers => |integers| {
            output.items(i64)[@intCast(index)] = try label_integer(integers, choice);
        },
        .strings => |strings| {
            output.items([]const u8)[@intCast(index)] = try label_string(strings, choice);
        },
    }
}

fn argmax(comptime T: type, values: []const T) u64 {
    assert(values.len > 0);
    assert(values.len < std.math.maxInt(u32));

    var result: u64 = 0;

    for (values, 0..) |value, index| {
        if (value > values[@intCast(result)]) result = index;
    }

    assert(result < values.len);

    return result;
}

fn scores_write(output: *Tensor, row: u64, scores: []const f64) void {
    assert(output.data_type == .float);
    assert((row + 1) * scores.len <= output.count());

    const targets = output.items(f32)[@intCast(row * scores.len)..][0..scores.len];

    for (targets, scores) |*target, score| target.* = @floatCast(score);
}

fn transform_of(context: *const Context) Error!Transform {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 0);

    const name = try context.string(&.{ .name = "post_transform", .default = "NONE" });
    const names = [_][]const u8{ "NONE", "SOFTMAX", "LOGISTIC", "SOFTMAX_ZERO", "PROBIT" };

    for (names, 0..) |candidate, code| {
        if (std.mem.eql(u8, candidate, name)) return @fromBackingInt(@intCast(code));
    }

    return error.AttributeInvalid;
}

fn transform_numbered(code: i64) Error!Transform {
    assert(code > std.math.minInt(i64));
    assert(@backingInt(Transform.probit) == 4);

    if (code < 0) return error.AttributeInvalid;
    if (code > @backingInt(Transform.probit)) return error.AttributeInvalid;

    return @fromBackingInt(@intCast(code));
}

fn transform_apply(transform: Transform, scores: []f64) void {
    assert(scores.len > 0);
    assert(scores.len < std.math.maxInt(u32));

    switch (transform) {
        .none => {},
        .logistic => for (scores) |*score| {
            score.* = logistic(score.*);
        },
        .probit => for (scores) |*score| {
            score.* = probit(score.*);
        },
        .softmax => softmax(scores),
        .softmax_zero => softmax_zero(scores),
    }
}

fn logistic(value: f64) f64 {
    assert(std.math.isNan(value) or @abs(value) >= 0);

    const positive = 1.0 / (1.0 + @exp(-@abs(value)));
    const result = if (value < 0) 1.0 - positive else positive;

    assert(std.math.isNan(result) or result >= 0);

    return result;
}

fn logistic_narrow(value: f32) f32 {
    assert(std.math.isNan(value) or @abs(value) >= 0);

    const positive = 1.0 / (1.0 + @exp(-@abs(value)));
    const result = if (value < 0) 1.0 - positive else positive;

    assert(std.math.isNan(result) or result >= 0);

    return result;
}

fn probit(value: f64) f64 {
    assert(std.math.isNan(value) or @abs(value) >= 0);

    return 1.41421356 * error_inverse(value * 2 - 1);
}

fn error_inverse(value: f64) f64 {
    assert(std.math.isNan(value) or @abs(value) >= 0);

    const sign: f64 = if (value < 0) -1 else 1;
    const product = (1 - value) * (1 + value);

    if (product == 0) return 0;

    const logarithm = @log(product);
    const first = 2.0 / (std.math.pi * 0.147) + 0.5 * logarithm;
    const second = 1.0 / 0.147 * logarithm;
    const third = -first + @sqrt(first * first - second);
    const result = sign * @sqrt(third);

    assert(std.math.isNan(result) or result == 0 or std.math.sign(result) == sign);

    return result;
}

fn softmax(scores: []f64) void {
    assert(scores.len > 0);
    assert(scores.len < std.math.maxInt(u32));

    const peak = std.mem.max(f64, scores);

    var total: f64 = 0;

    for (scores) |*score| {
        score.* = @exp(score.* - peak);
        total += score.*;
    }

    for (scores) |*score| score.* /= total;
}

fn softmax_zero(scores: []f64) void {
    assert(scores.len > 0);
    assert(scores.len < std.math.maxInt(u32));

    const peak = std.mem.max(f64, scores);
    const shrink = @exp(-peak);

    var total: f64 = 0;

    for (scores) |*score| {
        const significant = @abs(score.*) > softmax_zero_floor;

        if (significant) {
            score.* = @exp(score.* - peak);
        } else {
            score.* *= shrink;
        }

        total += score.*;
    }

    if (total == 0) {
        @memset(scores, 0.5);

        return;
    }

    for (scores) |*score| score.* /= total;
}

fn infer_array_feature_extractor(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const data = try context_module.input(inputs, 0);
    const indices = try context_module.input(inputs, 1);

    switch (data.data_type) {
        .float, .double, .int64, .int32, .string => {},
        else => return error.TypeUnsupported,
    }

    switch (indices.data_type) {
        .int64, .int32 => {},
        else => return error.TypeUnsupported,
    }

    if (data.shape.rank == 0) return error.ShapeInvalid;

    const selected = indices.shape.count();

    if (data.shape.rank == 1) {
        outputs[0].set(data.data_type, try Shape.init(&.{ 1, selected }));

        return;
    }

    var shape = data.shape;

    shape.dimensions[shape.rank - 1] = selected;

    outputs[0].set(data.data_type, shape);
}

fn product_leading(shape: Shape) u64 {
    assert(shape.rank > 0);
    assert(shape.rank <= Shape.rank_max);

    var result: u64 = 1;

    for (shape.slice()[0 .. shape.rank - 1]) |dimension| result *= dimension;

    assert(result * shape.dimensions[shape.rank - 1] == shape.count());

    return result;
}

fn execute_array_feature_extractor(inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const data = try context_module.tensor_input(inputs, 0);
    const indices = try context_module.tensor_input(inputs, 1);
    const output = try context_module.tensor_output(outputs, 0);
    const last = dimension_last(data.shape);
    const selected = indices.count();
    const size: u64 = data.data_type.size();
    const outer: u64 = if (data.shape.rank == 1) 1 else product_leading(data.shape);

    assert(output.count() == outer * selected);

    for (0..@intCast(selected)) |slot| {
        var position = try integer(indices, slot);

        if (position < 0) position += @intCast(last);
        if (position < 0) return error.ValueInvalid;
        if (position >= last) return error.ValueInvalid;

        for (0..@intCast(outer)) |row| {
            const source: u64 = (row * last + @as(u64, @intCast(position))) * size;
            const target: u64 = (row * selected + slot) * size;

            @memcpy(
                output.bytes[@intCast(target)..][0..@intCast(size)],
                data.bytes[@intCast(source)..][0..@intCast(size)],
            );
        }
    }
}

fn execute_binarizer(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const threshold = try context.float("threshold", 0);

    for (0..@intCast(input.count())) |index| {
        const value = try number(input, index);
        const result: f64 = if (value > threshold) 1 else 0;

        try number_store(output, index, result);
    }
}

fn mapping_of(context: *const Context) Error!Mapping {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 0);

    const result: Mapping = .{
        .default_integer = try context.int("default_int64", -1),
        .default_string = try context.string(&.{ .name = "default_string", .default = "_Unused" }),
        .integers = try context.ints("cats_int64s", &.{}),
        .strings = try context.strings("cats_strings", &.{}),
    };

    if (result.integers.len != result.strings.len) return error.AttributeInvalid;

    return result;
}

fn legacy_mapping_of(context: *const Context) Error!Mapping {
    assert(context.node.operator.len > 0);
    assert(context.opset < 2);

    const result: Mapping = .{
        .default_integer = try context.int("default_int64", -1),
        .default_string = try context.string(&.{ .name = "default_string", .default = "_Unused" }),
        .integers = &.{},
        .strings = try context.strings("classes_strings", &.{}),
    };

    assert(result.integers.len == 0);

    return result;
}

fn mapping_integer(mapping: *const Mapping, text: []const u8) i64 {
    assert(mapping.strings.len < std.math.maxInt(u32));
    assert(text.len < std.math.maxInt(u32));

    for (mapping.strings, 0..) |candidate, index| {
        if (!std.mem.eql(u8, candidate, text)) continue;

        const indexed = mapping.integers.len == 0;
        const result: i64 = if (indexed) @intCast(index) else mapping.integers[index];

        assert(!indexed or result >= 0);

        return result;
    }

    return mapping.default_integer;
}

fn mapping_string(mapping: *const Mapping, value: i64) []const u8 {
    assert(mapping.strings.len < std.math.maxInt(u32));
    assert(value > std.math.minInt(i64));

    if (mapping.integers.len == 0) {
        if (value < 0) return mapping.default_string;
        if (value >= mapping.strings.len) return mapping.default_string;

        return mapping.strings[@intCast(value)];
    }

    for (mapping.integers, 0..) |candidate, index| {
        if (candidate == value) return mapping.strings[index];
    }

    return mapping.default_string;
}

fn mapping_execute(mapping: *const Mapping, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);

    if (input.data_type == .string) {
        for (output.items(i64), input.items([]const u8)) |*target, text| {
            target.* = mapping_integer(mapping, text);
        }

        return;
    }

    for (output.items([]const u8), input.items(i64)) |*target, value| {
        target.* = mapping_string(mapping, value);
    }
}

fn infer_category_mapper(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);

    switch (input.data_type) {
        .string => outputs[0].set(.int64, input.shape),
        .int64 => outputs[0].set(.string, input.shape),
        else => return error.TypeUnsupported,
    }
}

fn execute_category_mapper(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const mapping = try mapping_of(context);

    try mapping_execute(&mapping, inputs, outputs);
}

fn vectorizer_rows(shape: Shape) Error!u64 {
    assert(shape.rank <= Shape.rank_max);
    assert(shape.count() <= Shape.count_max);

    if (shape.rank == 1) return 1;
    if (shape.rank != 2) return error.ShapeInvalid;

    return shape.dimensions[0];
}

fn infer_feature_vectorizer(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const dimensions = try context.ints("inputdimensions", &.{});

    if (inputs.len == 0) return error.InputMissing;
    if (dimensions.len != inputs.len) return error.AttributeInvalid;

    const rows = try vectorizer_rows((try features_operand(inputs, 0)).shape);

    var total: u64 = 0;

    for (dimensions, 0..) |dimension, index| {
        const operand = try features_operand(inputs[index..], 0);

        if (dimension < 0) return error.AttributeInvalid;
        if (try vectorizer_rows(operand.shape) != rows) return error.ShapeInvalid;

        total += @intCast(dimension);
    }

    outputs[0].set(.float, try Shape.init(&.{ rows, total }));
}

fn execute_feature_vectorizer(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const dimensions = try context.ints("inputdimensions", &.{});
    const output = try context_module.tensor_output(outputs, 0);
    const width = dimension_last(output.shape);
    const targets = output.items(f32);

    var offset: u64 = 0;

    for (dimensions, 0..) |dimension, index| {
        const input = try context_module.tensor_input(inputs, @intCast(index));
        const columns = dimension_last(input.shape);
        const wanted: u64 = @intCast(dimension);

        for (0..@intCast(output.shape.dimensions[0])) |row| {
            for (0..@intCast(wanted)) |column| {
                const inside = column < columns;
                const value = if (inside) try number(input, row * columns + column) else 0;

                targets[@intCast(row * width + offset + column)] = @floatCast(value);
            }
        }

        offset += wanted;
    }

    assert(offset == width);
}

fn imputation_of(context: *const Context, features: u64) Error!Imputation {
    assert(features <= Shape.count_max);
    assert(context.opset >= 0);

    const result: Imputation = .{
        .floats = try context.floats("imputed_value_floats", &.{}),
        .integers = try context.ints("imputed_value_int64s", &.{}),
        .replaced_float = try context.float("replaced_value_float", 0),
        .replaced_integer = try context.int("replaced_value_int64", 0),
    };

    const count: u64 = if (result.floats.len > 0) result.floats.len else result.integers.len;

    if (count == 0) return error.AttributeInvalid;
    if (count == 1) return result;
    if (count != features) return error.AttributeInvalid;

    return result;
}

fn imputed(imputation: *const Imputation, scalar: cast.Scalar, column: u64) cast.Scalar {
    assert(column <= Shape.count_max);
    assert(imputation.floats.len + imputation.integers.len > 0);

    if (imputation.floats.len > 0) {
        const value = cast.as_float(scalar);
        const replaced: f64 = imputation.replaced_float;
        const wildcard = std.math.isNan(replaced);
        const matches = if (wildcard) std.math.isNan(value) else value == replaced;
        const slot = @min(column, imputation.floats.len - 1);

        if (matches) return .{ .float = imputation.floats[@intCast(slot)] };

        return scalar;
    }

    const slot = @min(column, imputation.integers.len - 1);

    const matches = switch (scalar) {
        .signed => |value| value == imputation.replaced_integer,
        .unsigned => |value| value == imputation.replaced_integer,
        .float => |value| value == @as(f64, @floatFromInt(imputation.replaced_integer)),
    };

    if (matches) return .{ .signed = imputation.integers[@intCast(slot)] };

    return scalar;
}

fn execute_imputer(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const features = dimension_last(input.shape);
    const imputation = try imputation_of(context, features);

    for (0..@intCast(input.count())) |index| {
        const scalar = try cast.load(input, index);
        const column = @mod(index, features);

        try cast.store(output, index, imputed(&imputation, scalar, column), false);
    }
}

fn column_of(context: *const Context, names: *const ColumnNames) Error!Column {
    assert(names.floats.len > 0);
    assert(names.tensor.len > 0);

    if (context.has(names.tensor)) return .{ .tensor = try context.tensor(names.tensor) };

    const floats = try context.floats(names.floats, &.{});

    if (floats.len > 0) return .{ .floats = floats };

    const integers = try context.ints(names.integers, &.{});

    if (integers.len > 0) return .{ .integers = integers };

    const strings = try context.strings(names.strings, &.{});

    if (strings.len > 0) return .{ .strings = strings };

    return error.AttributeInvalid;
}

fn encoding_default(context: *const Context, values: *const Column) Error!Entry {
    assert(values.count() <= Tensor.bytes_max);
    assert(context.opset >= 2);

    switch (values.*) {
        .floats => return .{ .number = .{ .float = try context.float("default_float", -0.0) } },
        .integers => return .{ .number = .{ .signed = try context.int("default_int64", -1) } },
        .strings => return .{
            .text = try context.string(&.{ .name = "default_string", .default = "_Unused" }),
        },
        .tensor => |tensor| {
            if (context.has("default_tensor")) {
                const found = try context.tensor("default_tensor");

                if (found.count() == 0) return error.AttributeInvalid;

                return tensor_entry(found, 0);
            }

            if (tensor.data_type == .string) return .{ .text = "_Unused" };
            if (tensor.data_type.is_float()) return .{ .number = .{ .float = -0.0 } };

            return .{ .number = .{ .signed = -1 } };
        },
    }
}

fn encoding_of(context: *const Context) Error!Encoding {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 2);

    const keys = try column_of(context, &key_names);
    const values = try column_of(context, &value_names);

    if (keys.count() != values.count()) return error.AttributeInvalid;

    const result: Encoding = .{
        .default = try encoding_default(context, &values),
        .keys = keys,
        .values = values,
    };

    assert(result.keys.count() == result.values.count());

    return result;
}

fn scalars_equal(pair: [2]cast.Scalar) bool {
    assert(@backingInt(pair[0]) <= 2);
    assert(@backingInt(pair[1]) <= 2);

    const floating = pair[0] == .float or pair[1] == .float;

    if (floating) {
        const left = cast.as_float(pair[0]);
        const right = cast.as_float(pair[1]);
        const missing = std.math.isNan(left) and std.math.isNan(right);

        return missing or left == right;
    }

    const left: i128 = switch (pair[0]) {
        .signed => |value| value,
        .unsigned => |value| value,
        .float => unreachable,
    };

    const right: i128 = switch (pair[1]) {
        .signed => |value| value,
        .unsigned => |value| value,
        .float => unreachable,
    };

    return left == right;
}

fn entries_equal(pair: *const [2]Entry) bool {
    assert(@backingInt(pair[0]) <= 1);
    assert(@backingInt(pair[1]) <= 1);

    switch (pair[0]) {
        .text => |left| {
            if (pair[1] != .text) return false;

            return std.mem.eql(u8, left, pair[1].text);
        },
        .number => |left| {
            if (pair[1] != .number) return false;

            return scalars_equal(.{ left, pair[1].number });
        },
    }
}

fn encoding_lookup(encoding: *const Encoding, entry: *const Entry) Error!Entry {
    assert(encoding.keys.count() == encoding.values.count());
    assert(@backingInt(entry.*) <= 1);

    const count = encoding.keys.count();

    for (0..@intCast(count)) |offset| {
        const position = count - 1 - offset;
        const key = try encoding.keys.entry(position);

        if (entries_equal(&.{ key, entry.* })) return encoding.values.entry(position);
    }

    return encoding.default;
}

fn entry_store(output: *Tensor, index: u64, entry: *const Entry) Error!void {
    assert(index < output.count());
    assert(output.data_type != .undefined);

    switch (entry.*) {
        .text => |text| {
            if (output.data_type != .string) return error.TypeUnsupported;

            output.items([]const u8)[@intCast(index)] = text;
        },
        .number => |scalar| {
            if (output.data_type == .string) return error.TypeUnsupported;

            try cast.store(output, @intCast(index), scalar, false);
        },
    }
}

fn infer_label_encoder(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);

    if (context.opset < 2) {
        switch (input.data_type) {
            .string => outputs[0].set(.int64, input.shape),
            .int64 => outputs[0].set(.string, input.shape),
            else => return error.TypeUnsupported,
        }

        return;
    }

    const encoding = try encoding_of(context);
    const keys_text = encoding.keys.data_type() == .string;
    const input_text = input.data_type == .string;

    if (keys_text != input_text) return error.TypeUnsupported;

    outputs[0].set(encoding.values.data_type(), input.shape);
}

fn execute_label_encoder(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    if (context.opset < 2) {
        const mapping = try legacy_mapping_of(context);

        return mapping_execute(&mapping, inputs, outputs);
    }

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const encoding = try encoding_of(context);

    for (0..@intCast(input.count())) |index| {
        const entry = try tensor_entry(input, index);
        const encoded = try encoding_lookup(&encoding, &entry);

        try entry_store(output, index, &encoded);
    }
}

fn linear_of(context: *const Context, features: u64) Error!Linear {
    assert(features <= Shape.count_max);
    assert(context.opset >= 0);

    const coefficients = try context.floats("coefficients", &.{});
    const intercepts = try context.floats("intercepts", &.{});

    const labels = try labels_of(context, &.{
        .integers = "classlabels_ints",
        .strings = "classlabels_strings",
    });

    if (features == 0) return error.ShapeInvalid;
    if (coefficients.len == 0) return error.AttributeInvalid;
    if (@mod(coefficients.len, features) != 0) return error.AttributeInvalid;

    const sets = @divExact(coefficients.len, features);

    if (intercepts.len > 0) {
        if (intercepts.len != sets) return error.AttributeInvalid;
    }

    const binary = sets == 1 and labels.count() == 2;

    const result: Linear = .{
        .coefficients = coefficients,
        .features = features,
        .intercepts = intercepts,
        .labels = labels,
        .sets = sets,
        .transform = try transform_of(context),
        .width = if (binary) 2 else sets,
    };

    assert(result.width >= result.sets);

    return result;
}

fn linear_scores(linear: *const Linear, sample: *const Sample, scores: []f64) Error!void {
    assert(scores.len == linear.width);
    assert(sample.features == linear.features);

    for (0..@intCast(linear.sets)) |set| {
        const weights = linear.coefficients[@intCast(set * linear.features)..][0..@intCast(
            linear.features,
        )];

        var total: f64 = 0;

        for (weights, 0..) |weight, column| total += weight * try sample.feature(column);

        if (linear.intercepts.len > 0) total += linear.intercepts[set];

        scores[set] = total;
    }

    if (linear.width > linear.sets) {
        scores[1] = scores[0];
        scores[0] = -scores[1];
    }
}

fn linear_choice(linear: *const Linear, scores: []const f64) Choice {
    assert(scores.len == linear.width);
    assert(scores.len > 0);

    if (scores.len > 1) return .{ .class = argmax(f64, scores) };

    const threshold: f64 = if (linear.transform == .none) 0 else 0.5;
    const passed = scores[0] >= threshold;

    switch (linear.labels) {
        .integers => |integers| {
            if (!passed) return .{ .raw = 0 };
            if (integers.len == 0) return .{ .raw = 1 };

            return .{ .raw = integers[0] };
        },
        .strings => {
            if (passed) return .{ .class = 0 };

            return .{ .raw = -1 };
        },
    }
}

fn infer_linear_classifier(
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try features_operand(inputs, 0);
    const matrix = try matrix_of(input.shape);
    const linear = try linear_of(context, matrix.columns);

    outputs[0].set(linear.labels.data_type(), try Shape.init(&.{matrix.rows}));

    if (outputs.len > 1) outputs[1].set(.float, try Shape.init(&.{ matrix.rows, linear.width }));

    context.scratch_request(linear.width * @sizeOf(f64));
}

fn execute_linear_classifier(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const labels_output = try context_module.tensor_output(outputs, 0);
    const scores_output = context_module.tensor_output_optional(outputs, 1);
    const matrix = try matrix_of(input.shape);
    const linear = try linear_of(context, matrix.columns);
    const scores = try context.scratch_take(f64, linear.width);

    for (0..@intCast(matrix.rows)) |row| {
        const sample: Sample = .{ .features = matrix.columns, .index = row, .tensor = input };

        try linear_scores(&linear, &sample, scores);
        transform_apply(linear.transform, scores);
        try label_store(&linear.labels, labels_output, row, linear_choice(&linear, scores));

        if (scores_output) |output| scores_write(output, row, scores);
    }
}

fn regression_of(context: *const Context, features: u64) Error!Regression {
    assert(features <= Shape.count_max);
    assert(context.opset >= 0);

    const targets = try context.int("targets", 1);
    const coefficients = try context.floats("coefficients", &.{});
    const intercepts = try context.floats("intercepts", &.{});

    if (targets <= 0) return error.AttributeInvalid;
    if (features == 0) return error.ShapeInvalid;
    if (coefficients.len != @as(u64, @intCast(targets)) * features) return error.AttributeInvalid;

    if (intercepts.len > 0) {
        if (intercepts.len != targets) return error.AttributeInvalid;
    }

    const result: Regression = .{
        .coefficients = coefficients,
        .features = features,
        .intercepts = intercepts,
        .targets = @intCast(targets),
        .transform = try transform_of(context),
    };

    assert(result.targets > 0);

    return result;
}

fn infer_linear_regressor(
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try features_operand(inputs, 0);
    const matrix = try matrix_of(input.shape);
    const regression = try regression_of(context, matrix.columns);

    outputs[0].set(.float, try Shape.init(&.{ matrix.rows, regression.targets }));
    context.scratch_request(regression.targets * @sizeOf(f64));
}

fn execute_linear_regressor(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const matrix = try matrix_of(input.shape);
    const regression = try regression_of(context, matrix.columns);
    const scores = try context.scratch_take(f64, regression.targets);

    for (0..@intCast(matrix.rows)) |row| {
        const sample: Sample = .{ .features = matrix.columns, .index = row, .tensor = input };

        for (scores, 0..) |*score, target| {
            const start = target * regression.features;

            const weights = regression.coefficients[@intCast(start)..][0..@intCast(
                regression.features,
            )];

            var total: f64 = 0;

            for (weights, 0..) |weight, column| total += weight * try sample.feature(column);

            if (regression.intercepts.len > 0) total += regression.intercepts[target];

            score.* = total;
        }

        transform_apply(regression.transform, scores);
        scores_write(output, row, scores);
    }
}

fn execute_normalizer(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const matrix = try matrix_of(input.shape);
    const norm = try context.string(&.{ .name = "norm", .default = "MAX" });
    const targets = output.items(f32);

    for (0..@intCast(matrix.rows)) |row| {
        const sample: Sample = .{ .features = matrix.columns, .index = row, .tensor = input };

        var divisor: f64 = 0;

        for (0..@intCast(matrix.columns)) |column| {
            const value = try sample.feature(column);

            if (std.mem.eql(u8, norm, "MAX")) {
                divisor = @max(divisor, @abs(value));
            } else if (std.mem.eql(u8, norm, "L1")) {
                divisor += @abs(value);
            } else if (std.mem.eql(u8, norm, "L2")) {
                divisor += value * value;
            } else {
                return error.AttributeInvalid;
            }
        }

        if (std.mem.eql(u8, norm, "L2")) divisor = @sqrt(divisor);

        divisor = @max(divisor, 1.0e-30);

        for (0..@intCast(matrix.columns)) |column| {
            const value = try sample.feature(column);

            targets[@intCast(row * matrix.columns + column)] = @floatCast(value / divisor);
        }
    }
}

fn infer_one_hot_encoder(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const count = try categories_count(context, input.data_type);

    if (input.shape.rank == Shape.rank_max) return error.RankExceeded;

    var shape = input.shape;

    shape.dimensions[shape.rank] = count;
    shape.rank += 1;

    outputs[0].set(.float, shape);
}

fn categories_count(context: *const Context, data_type: DataType) Error!u64 {
    assert(data_type != .undefined);
    assert(context.opset >= 0);

    const result: u64 = switch (data_type) {
        .string => (try context.strings("cats_strings", &.{})).len,
        .int64, .int32, .float, .double => (try context.ints("cats_int64s", &.{})).len,
        else => return error.TypeUnsupported,
    };

    if (result == 0) return error.AttributeInvalid;

    return result;
}

fn category_integer(scalar: cast.Scalar) ?i64 {
    assert(@backingInt(scalar) <= 2);
    assert(std.math.maxInt(i64) > 0);

    const value = switch (scalar) {
        .signed => |value| return value,
        .unsigned => |value| return std.math.cast(i64, value),
        .float => |value| value,
    };

    if (!std.math.isFinite(value)) return null;

    const truncated = @trunc(value);

    if (@abs(truncated) >= 0x1p63) return null;

    const result: i64 = @intFromFloat(truncated);

    assert(@abs(value - @as(f64, @floatFromInt(result))) < 1 or @abs(value) >= 0x1p52);

    return result;
}

fn category_position(context: *const Context, input: *const Tensor, index: u64) Error!u64 {
    assert(index < input.count());
    assert(input.data_type != .undefined);

    if (input.data_type == .string) {
        const categories = try context.strings("cats_strings", &.{});
        const text = input.items([]const u8)[@intCast(index)];

        for (0..categories.len) |offset| {
            const position = categories.len - 1 - offset;
            const found = std.mem.eql(u8, categories[position], text);

            if (found) {
                assert(position < categories.len);

                return position;
            }
        }

        return categories.len;
    }

    const categories = try context.ints("cats_int64s", &.{});

    const value = category_integer(try cast.load(input, @intCast(index))) orelse {
        return categories.len;
    };

    for (0..categories.len) |offset| {
        const position = categories.len - 1 - offset;

        if (categories[position] == value) {
            assert(position < categories.len);

            return position;
        }
    }

    return categories.len;
}

fn execute_one_hot_encoder(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const count = try categories_count(context, input.data_type);
    const zeros = try context.int("zeros", 1) != 0;
    const targets = output.items(f32);

    @memset(targets, 0);

    for (0..@intCast(input.count())) |index| {
        const position = try category_position(context, input, index);

        if (position < count) {
            targets[@intCast(index * count + position)] = 1;

            continue;
        }

        if (!zeros) return error.ValueInvalid;
    }
}

fn execute_scaler(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const offsets = try context.floats("offset", &.{});
    const scales = try context.floats("scale", &.{});
    const features = dimension_last(input.shape);
    const targets = output.items(f32);

    for ([_]u64{ offsets.len, scales.len }) |length| {
        if (length == 0) return error.AttributeInvalid;
        if (length == 1) continue;
        if (length != features) return error.AttributeInvalid;
    }

    for (targets, 0..) |*target, index| {
        const column = @mod(index, features);
        const offset = offsets[@min(column, offsets.len - 1)];
        const scale = scales[@min(column, scales.len - 1)];
        const value = try number(input, index);

        target.* = @floatCast((value - offset) * scale);
    }
}

fn kernel_of(context: *const Context) Error!Kernel {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 0);

    const name = try context.string(&.{ .name = "kernel_type", .default = "LINEAR" });
    const parameters = try context.floats("kernel_params", &.{});
    const names = [_][]const u8{ "LINEAR", "POLY", "RBF", "SIGMOID" };
    const kinds = [_]Kernel.Kind{ .linear, .polynomial, .radial, .sigmoid };

    var kind: ?Kernel.Kind = null;

    for (names, kinds) |candidate, candidate_kind| {
        if (std.ascii.eqlIgnoreCase(candidate, name)) kind = candidate_kind;
    }

    const chosen = kind orelse return error.AttributeInvalid;

    if (parameters.len == 0) {
        return .{ .coefficient = 0, .degree = 0, .gamma = 0, .kind = chosen };
    }

    if (parameters.len < 3) return error.AttributeInvalid;

    return .{
        .coefficient = parameters[1],
        .degree = @trunc(parameters[2]),
        .gamma = parameters[0],
        .kind = chosen,
    };
}

fn row_load(sample: *const Sample, row: []f32) Error!void {
    assert(row.len == sample.features);
    assert(sample.index * sample.features + row.len <= sample.tensor.count());

    const start = sample.index * sample.features;
    const tensor = sample.tensor;

    for (row, 0..) |*value, column| value.* = @floatCast(try number(tensor, start + column));
}

fn machine_of(context: *const Context, features: u64) Error!Machine {
    assert(features <= Shape.count_max);
    assert(context.opset >= 0);

    const labels = try labels_of(context, &.{
        .integers = "classlabels_ints",
        .strings = "classlabels_strings",
    });

    const coefficients = try context.floats("coefficients", &.{});
    const vectors_per_class = try context.ints("vectors_per_class", &.{});

    var vector_count: u64 = 0;

    for (vectors_per_class) |count| {
        if (count < 0) return error.AttributeInvalid;

        vector_count += @intCast(count);
    }

    if (coefficients.len == 0) return error.AttributeInvalid;

    const result: Machine = .{
        .class_count = @max(labels.count(), 1),
        .coefficients = coefficients,
        .features = features,
        .kernel = try kernel_of(context),
        .labels = labels,
        .positive = std.mem.min(f32, coefficients) >= 0,
        .probability_a = try context.floats("prob_a", &.{}),
        .probability_b = try context.floats("prob_b", &.{}),
        .rho = try context.floats("rho", &.{}),
        .support_vectors = try context.floats("support_vectors", &.{}),
        .transform = try transform_of(context),
        .vector_count = vector_count,
        .vectors_per_class = vectors_per_class,
    };

    try machine_validate(&result);

    return result;
}

fn machine_validate(machine: *const Machine) Error!void {
    assert(machine.class_count > 0);
    assert(machine.coefficients.len > 0);

    if (machine.features == 0) return error.ShapeInvalid;
    if (machine.score_count() == 0) return error.AttributeInvalid;
    if (machine.rho.len == 0) return error.AttributeInvalid;

    const classes = machine.class_count;

    if (machine.vector_count == 0) {
        if (machine.coefficients.len != classes * machine.features) return error.AttributeInvalid;

        return;
    }

    const pairs = machine.pair_count();
    const vectors = machine.vector_count;

    if (machine.support_vectors.len != vectors * machine.features) return error.AttributeInvalid;
    if (machine.vectors_per_class.len < classes) return error.AttributeInvalid;
    if (machine.coefficients.len < (classes - 1) * vectors) return error.AttributeInvalid;
    if (machine.rho.len < pairs) return error.AttributeInvalid;
    if (machine.probability_a.len == 0) return;
    if (machine.probability_a.len < pairs) return error.AttributeInvalid;
    if (machine.probability_b.len < pairs) return error.AttributeInvalid;
}

fn machine_space(carver: *Carver, machine: *const Machine) Error!MachineSpace {
    assert(machine.class_count > 0);
    assert(machine.features > 0);

    const classes = machine.class_count;

    return .{
        .coupling = try carver.take(f32, classes * classes),
        .gradient = try carver.take(f32, classes),
        .kernels = try carver.take(f32, machine.vector_count),
        .pairwise = try carver.take(f32, classes * classes),
        .probabilities = try carver.take(f32, classes),
        .raw = try carver.take(f32, machine.raw_count()),
        .row = try carver.take(f32, machine.features),
        .scores = try carver.take(f64, @max(machine.score_count(), 2)),
        .votes = try carver.take(f32, classes),
    };
}

fn machine_linear(machine: *const Machine, space: *const MachineSpace) void {
    assert(machine.vector_count == 0);
    assert(space.raw.len == machine.class_count);

    const features: usize = @intCast(machine.features);

    for (space.raw, 0..) |*score, class| {
        const weights = machine.coefficients[class * features ..][0..features];
        const linear: Kernel = .{ .coefficient = 0, .degree = 0, .gamma = 0, .kind = .linear };

        score.* = machine.rho[0] + linear.dot(&.{ .left = space.row, .right = weights });
    }
}

fn machine_duel(machine: *const Machine, space: *const MachineSpace, duel: *const Duel) f32 {
    assert(duel.first < duel.second);
    assert(duel.second < machine.class_count);

    const vectors = machine.vector_count;
    const vectors_first: u64 = @intCast(machine.vectors_per_class[@intCast(duel.first)]);
    const vectors_second: u64 = @intCast(machine.vectors_per_class[@intCast(duel.second)]);
    const row_first = (duel.second - 1) * vectors + duel.start_first;
    const row_second = duel.first * vectors + duel.start_second;

    var total: f32 = 0;

    for (0..@intCast(vectors_first)) |offset| {
        const weight = machine.coefficients[@intCast(row_first + offset)];

        total += weight * space.kernels[@intCast(duel.start_first + offset)];
    }

    var other: f32 = 0;

    for (0..@intCast(vectors_second)) |offset| {
        const weight = machine.coefficients[@intCast(row_second + offset)];

        other += weight * space.kernels[@intCast(duel.start_second + offset)];
    }

    const result = total + other;

    assert(std.math.isNan(result) or @abs(result) <= @abs(total) + @abs(other));

    return result;
}

fn machine_votes(machine: *const Machine, space: *const MachineSpace) void {
    assert(machine.vector_count > 0);
    assert(space.raw.len == machine.pair_count());

    const features: usize = @intCast(machine.features);

    for (space.kernels, 0..) |*kernel, vector| {
        const support = machine.support_vectors[vector * features ..][0..features];

        kernel.* = machine.kernel.dot(&.{ .left = space.row, .right = support });
    }

    @memset(space.votes, 0);

    var evaluation: u64 = 0;
    var start_first: u64 = 0;

    for (0..@intCast(machine.class_count)) |first| {
        var start_second = start_first + @as(u64, @intCast(machine.vectors_per_class[first]));

        for (first + 1..@intCast(machine.class_count)) |second| {
            const duel: Duel = .{
                .first = first,
                .start_first = start_first,
                .second = second,
                .start_second = start_second,
            };

            const score = machine.rho[@intCast(evaluation)] + machine_duel(machine, space, &duel);

            space.raw[@intCast(evaluation)] = score;

            if (score > 0) {
                space.votes[first] += 1;
            } else {
                space.votes[second] += 1;
            }

            evaluation += 1;
            start_second += @intCast(machine.vectors_per_class[second]);
        }

        start_first += @intCast(machine.vectors_per_class[first]);
    }

    assert(evaluation == space.raw.len);
}

fn machine_pairwise(machine: *const Machine, space: *const MachineSpace) void {
    assert(machine.probabilistic());
    assert(space.pairwise.len == machine.class_count * machine.class_count);

    const classes: u32 = @intCast(machine.class_count);

    @memset(space.pairwise, 0);

    var index: u32 = 0;

    for (0..classes) |first| {
        for (first + 1..classes) |second| {
            const slope = machine.probability_a[index];
            const value = space.raw[index] * slope + machine.probability_b[index];
            const probability = 1 - logistic_narrow(value);
            const clamped = std.math.clamp(probability, probability_floor, 1 - probability_floor);

            space.pairwise[first * classes + second] = clamped;
            space.pairwise[second * classes + first] = 1 - clamped;
            index += 1;
        }
    }
}

fn coupling_setup(space: *const MachineSpace, classes: u64) void {
    assert(classes > 1);
    assert(space.coupling.len == classes * classes);

    const count: u32 = @intCast(classes);
    const pairwise = space.pairwise;
    const coupling = space.coupling;

    for (0..count) |row| {
        space.probabilities[row] = 1.0 / @as(f32, @floatFromInt(count));
        coupling[row * count + row] = 0;

        for (0..count) |column| {
            if (column == row) continue;

            const entry = pairwise[column * count + row];

            coupling[row * count + row] += entry * entry;

            if (column < row) {
                coupling[row * count + column] = coupling[column * count + row];
            } else {
                coupling[row * count + column] = -entry * pairwise[row * count + column];
            }
        }
    }
}

fn coupling_solve(space: *const MachineSpace, classes: u64) void {
    assert(classes > 1);
    assert(space.gradient.len == classes);

    const count: u32 = @intCast(classes);
    const iterations = @max(100, count);
    const tolerance: f32 = 0.005 / @as(f32, @floatFromInt(count));
    const coupling = space.coupling;
    const gradient = space.gradient;
    const probabilities = space.probabilities;

    for (0..iterations) |_| {
        var energy: f32 = 0;

        for (0..count) |row| {
            var total: f32 = 0;

            for (0..count) |column| total += coupling[row * count + column] * probabilities[column];

            gradient[row] = total;
            energy += probabilities[row] * total;
        }

        var error_max: f32 = 0;

        for (gradient) |value| error_max = @max(error_max, @abs(value - energy));

        if (error_max < tolerance) break;

        for (0..count) |row| {
            const diagonal: f32 = coupling[row * count + row];
            const step: f32 = (energy - gradient[row]) / diagonal;
            const grown: f32 = 1 + step;
            const growth: f32 = grown * grown;
            const numerator: f32 = energy + step * (step * diagonal + 2 * gradient[row]);

            probabilities[row] += step;
            energy = numerator / growth;

            for (0..count) |column| {
                const shifted: f32 = gradient[column] + step * coupling[row * count + column];

                gradient[column] = shifted / grown;
                probabilities[column] /= grown;
            }
        }
    }
}

fn machine_choice(machine: *const Machine, evidence: *const Evidence) Choice {
    assert(evidence.scores.len > 0);
    assert(evidence.votes.len <= machine.class_count);

    const source = if (evidence.votes.len > 0) evidence.votes else evidence.scores;
    const best = argmax(f32, source);
    const weight = source[@intCast(best)];

    if (machine.rho.len != 1) return .{ .class = best };

    if (machine.labels.count() != 2) {
        if (weight > 0) return .{ .raw = 1 };

        return .{ .raw = 0 };
    }

    if (machine.probabilistic()) return .{ .class = best };

    if (machine.positive) {
        if (weight >= 0.5) return .{ .class = 1 };
    }

    return .{ .class = best };
}

fn machine_final(machine: *const Machine, scores: []const f32, final: []f64) []f64 {
    assert(scores.len > 0);
    assert(final.len >= @max(scores.len, 2));

    if (scores.len >= 2) {
        const result = final[0..scores.len];

        for (result, scores) |*target, score| target.* = score;

        transform_apply(machine.transform, result);

        return result;
    }

    const first: f64 = scores[0];

    if (machine.transform == .probit) {
        final[0] = probit(first);

        return final[0..1];
    }

    if (!machine.binary()) {
        final[0] = first;

        return final[0..1];
    }

    final[0] = -first;
    final[1] = first;
    transform_apply(machine.transform, final[0..2]);

    return final[0..2];
}

fn infer_svm_classifier(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try features_operand(inputs, 0);
    const matrix = try matrix_of(input.shape);
    const machine = try machine_of(context, matrix.columns);

    var carver = Carver.measure;

    _ = try machine_space(&carver, &machine);

    outputs[0].set(machine.labels.data_type(), try Shape.init(&.{matrix.rows}));

    if (outputs.len > 1) outputs[1].set(.float, try Shape.init(&.{ matrix.rows, machine.width() }));

    context.scratch_request(carver.used);
}

fn execute_svm_classifier(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const labels_output = try context_module.tensor_output(outputs, 0);
    const scores_output = context_module.tensor_output_optional(outputs, 1);
    const matrix = try matrix_of(input.shape);
    const machine = try machine_of(context, matrix.columns);

    var measure = Carver.measure;

    _ = try machine_space(&measure, &machine);

    var carver = try carver_scratch(context, measure.used);

    const space = try machine_space(&carver, &machine);

    for (0..@intCast(matrix.rows)) |row| {
        const sample: Sample = .{ .features = matrix.columns, .index = row, .tensor = input };

        try row_load(&sample, space.row);

        if (machine.vector_count == 0) {
            machine_linear(&machine, &space);
        } else {
            machine_votes(&machine, &space);
        }

        var scores: []const f32 = space.raw;

        if (machine.probabilistic()) {
            machine_pairwise(&machine, &space);
            coupling_setup(&space, machine.class_count);
            coupling_solve(&space, machine.class_count);
            scores = space.probabilities;
        }

        const votes: []const f32 = if (machine.vector_count == 0) &.{} else space.votes;
        const choice = machine_choice(&machine, &.{ .scores = scores, .votes = votes });
        const final = machine_final(&machine, scores, space.scores);

        try label_store(&machine.labels, labels_output, row, choice);

        if (scores_output) |output| scores_write(output, row, final);
    }
}

fn carver_scratch(context: *const Context, bytes: u64) Error!Carver {
    assert(bytes <= Tensor.bytes_max);
    assert(context.scratch.len <= Tensor.bytes_max);

    return .{ .bytes = try context.scratch_take(u8, bytes), .measuring = false, .used = 0 };
}

fn vector_regression_of(context: *const Context, features: u64) Error!VectorRegression {
    assert(features <= Shape.count_max);
    assert(context.opset >= 0);

    const support_count = try context.int("n_supports", 0);

    const result: VectorRegression = .{
        .coefficients = try context.floats("coefficients", &.{}),
        .features = features,
        .kernel = try kernel_of(context),
        .one_class = try context.int("one_class", 0) != 0,
        .rho = try context.floats("rho", &.{}),
        .support_count = if (support_count > 0) @intCast(support_count) else 0,
        .support_vectors = try context.floats("support_vectors", &.{}),
        .transform = try transform_of(context),
    };

    if (features == 0) return error.ShapeInvalid;
    if (result.rho.len == 0) return error.AttributeInvalid;

    if (result.support_count == 0) {
        if (result.coefficients.len != features) return error.AttributeInvalid;

        return result;
    }

    const vectors = result.support_count * features;

    if (result.support_vectors.len != vectors) return error.AttributeInvalid;
    if (result.coefficients.len < result.support_count) return error.AttributeInvalid;

    return result;
}

fn vector_regression_score(
    regression: *const VectorRegression,
    row: []const f32,
    scores: []f64,
) void {
    assert(row.len == regression.features);
    assert(regression.rho.len > 0);
    assert(scores.len == 1);

    var total: f32 = 0;

    if (regression.support_count == 0) {
        const linear: Kernel = .{ .coefficient = 0, .degree = 0, .gamma = 0, .kind = .linear };

        total = linear.dot(&.{ .left = row, .right = regression.coefficients });
    } else {
        const features: u32 = @intCast(regression.features);

        for (0..@intCast(regression.support_count)) |vector| {
            const support = regression.support_vectors[vector * features ..][0..features];
            const kernel = regression.kernel.dot(&.{ .left = row, .right = support });

            total += regression.coefficients[vector] * kernel;
        }
    }

    total += regression.rho[0];

    const sign: f32 = if (total > 0) 1 else -1;

    scores[0] = if (regression.one_class) sign else total;
}

fn infer_svm_regressor(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try features_operand(inputs, 0);
    const matrix = try matrix_of(input.shape);
    const regression = try vector_regression_of(context, matrix.columns);

    outputs[0].set(.float, try Shape.init(&.{ matrix.rows, 1 }));
    context.scratch_request(regression.features * @sizeOf(f32));
}

fn execute_svm_regressor(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const matrix = try matrix_of(input.shape);
    const regression = try vector_regression_of(context, matrix.columns);
    const row_values = try context.scratch_take(f32, regression.features);

    for (0..@intCast(matrix.rows)) |row| {
        const sample: Sample = .{ .features = matrix.columns, .index = row, .tensor = input };

        try row_load(&sample, row_values);

        var scores: [1]f64 = undefined;

        vector_regression_score(&regression, row_values, &scores);
        transform_apply(regression.transform, &scores);
        scores_write(output, row, &scores);
    }
}

fn key_compare(order: *const KeyOrder, index: u32, key: Key) std.math.Order {
    assert(index < order.trees.len);
    assert(order.trees.len == order.nodes.len);

    assert(key.tree > std.math.minInt(i64));

    const tree = std.math.order(order.trees[index], key.tree);

    if (tree != .eq) return tree;

    return std.math.order(order.nodes[index], key.node);
}

fn key_before(order: KeyOrder, left: u32, right: u32) bool {
    assert(left < order.trees.len);
    assert(right < order.trees.len);

    const key: Key = .{ .node = order.nodes[right], .tree = order.trees[right] };

    return key_compare(&order, left, key) == .lt;
}

fn key_lower_bound(order: *const KeyOrder, sorted: []const u32, key: Key) u64 {
    assert(sorted.len == order.trees.len);
    assert(sorted.len < leaf_flag);
    assert(key.node > std.math.minInt(i64));

    var low: u64 = 0;
    var high: u64 = sorted.len;

    for (0..64) |_| {
        if (low >= high) break;

        const middle = low + @divFloor(high - low, 2);

        if (key_compare(order, sorted[@intCast(middle)], key) == .lt) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }

    assert(low == high);

    return low;
}

fn mode_named(name: []const u8) Error!Mode {
    assert(name.len < std.math.maxInt(u32));
    assert(@backingInt(Mode.leaf) == 7);

    const names = [_][]const u8{
        "BRANCH_LEQ",
        "BRANCH_LT",
        "BRANCH_GTE",
        "BRANCH_GT",
        "BRANCH_EQ",
        "BRANCH_NEQ",
        "BRANCH_MEMBER",
        "LEAF",
    };

    for (names, 0..) |candidate, code| {
        if (std.mem.eql(u8, candidate, name)) return @fromBackingInt(@intCast(code));
    }

    return error.AttributeInvalid;
}

fn node_encode(modes: []const Mode, index: u32) u32 {
    assert(index < modes.len);
    assert(index < leaf_flag);

    const result = if (modes[index] == .leaf) index | leaf_flag else index;

    assert(result & ~leaf_flag == index);

    return result;
}

fn member_contains(members: *const Members, index: u32, value: f64) Error!bool {
    assert(index < members.starts.len);
    assert(std.math.isNan(value) or @abs(value) >= 0);

    const values = members.values orelse return error.ValueInvalid;

    var position: u64 = members.starts[index];

    while (position < values.count()) : (position += 1) {
        const member = try number(values, position);

        if (std.math.isNan(member)) return false;
        if (member == value) return true;
    }

    return false;
}

fn node_compare(forest: *const Forest, index: u32, value: f64) Error!bool {
    assert(index < forest.modes.len);
    assert(std.math.isNan(value) or @abs(value) >= 0);

    const mode = forest.modes[index];

    if (mode == .member) return member_contains(&forest.members, index, value);
    if (mode == .leaf) return error.ValueInvalid;

    const threshold = try forest.thresholds.at(index);

    return switch (mode) {
        .less_equal => value <= threshold,
        .less => value < threshold,
        .greater_equal => value >= threshold,
        .greater => value > threshold,
        .equal => value == threshold,
        .not_equal => value != threshold,
        .member, .leaf => unreachable,
    };
}

fn node_decision(forest: *const Forest, sample: *const Sample, index: u32) Error!bool {
    assert(index < forest.modes.len);
    assert(sample.index * sample.features <= sample.tensor.count());

    const feature = forest.features[index];

    if (feature < 0) return error.ValueInvalid;
    if (feature >= sample.features) return error.ValueInvalid;

    const value = try sample.feature(@intCast(feature));
    const missing_true = index < forest.missing.len and forest.missing[index] >= 1;
    const missing = std.math.isNan(value);

    if (missing) {
        if (forest.strict_missing) return missing_true;
    }

    if (try node_compare(forest, index, value)) return true;

    return missing and missing_true;
}

fn forest_leaf(forest: *const Forest, sample: *const Sample, root: u32) Error!u32 {
    assert(forest.children_true.len == forest.modes.len);
    assert(forest.children_false.len == forest.modes.len);
    assert(sample.index * sample.features <= sample.tensor.count());
    assert(root & leaf_flag != 0 or root < forest.modes.len);

    var cursor = root;
    var steps: u64 = 0;

    while (steps <= forest.modes.len) : (steps += 1) {
        if (cursor & leaf_flag != 0) {
            const leaf = cursor & ~leaf_flag;

            assert(leaf < forest.leaf_starts.len);

            return leaf;
        }

        const taken = try node_decision(forest, sample, cursor);

        cursor = if (taken) forest.children_true[cursor] else forest.children_false[cursor];
    }

    return error.ValueInvalid;
}

fn forest_tally(forest: *const Forest, tally: *const Tally, sample: *const Sample) Error!void {
    assert(forest.leaf_starts.len == forest.leaf_counts.len);
    assert(tally.scores.len > 0);
    assert(sample.index * sample.features <= sample.tensor.count());

    for (forest.roots) |root| {
        const leaf = try forest_leaf(forest, sample, root);
        const start = forest.leaf_starts[leaf];
        const count = forest.leaf_counts[leaf];

        for (forest.votes[start..][0..count]) |vote| {
            const target = tally.targets[vote];

            if (target < 0) return error.ValueInvalid;
            if (target >= tally.scores.len) return error.ValueInvalid;

            const weight = try tally.weights.at(vote);
            const slot = &tally.scores[@intCast(target)];

            switch (tally.aggregate) {
                .sum, .average => slot.* += weight,
                .minimum => slot.* = @min(slot.*, weight),
                .maximum => slot.* = @max(slot.*, weight),
            }
        }
    }
}

fn aggregate_start(aggregate: Aggregate, extreme: f64) f64 {
    assert(extreme > 0);
    assert(!std.math.isInf(extreme));

    return switch (aggregate) {
        .sum, .average => 0,
        .minimum => extreme,
        .maximum => -extreme,
    };
}

fn aggregate_named(name: []const u8) Error!Aggregate {
    assert(name.len < std.math.maxInt(u32));
    assert(@backingInt(Aggregate.maximum) == 3);

    const names = [_][]const u8{ "AVERAGE", "SUM", "MIN", "MAX" };

    for (names, 0..) |candidate, code| {
        if (std.mem.eql(u8, candidate, name)) return @fromBackingInt(@intCast(code));
    }

    return error.AttributeInvalid;
}

fn legacy_of(context: *const Context, names: *const VoteNames) Error!Legacy {
    assert(names.ids.len > 0);
    assert(names.weights.len > 0);

    const result: Legacy = .{
        .false_ids = try context.ints("nodes_falsenodeids", &.{}),
        .features = try context.ints("nodes_featureids", &.{}),
        .missing = try context.ints("nodes_missing_value_tracks_true", &.{}),
        .modes = try context.strings("nodes_modes", &.{}),
        .node_ids = try context.ints("nodes_nodeids", &.{}),
        .thresholds = try numbers_of(context, &.{
            .list = "nodes_values",
            .tensor = "nodes_values_as_tensor",
        }),
        .tree_ids = try context.ints("nodes_treeids", &.{}),
        .true_ids = try context.ints("nodes_truenodeids", &.{}),
        .vote_ids = try context.ints(names.ids, &.{}),
        .vote_nodes = try context.ints(names.nodes, &.{}),
        .vote_trees = try context.ints(names.trees, &.{}),
        .weights = try numbers_of(context, &.{
            .list = names.weights,
            .tensor = names.weights_tensor,
        }),
    };

    try legacy_validate(&result);

    return result;
}

fn legacy_validate(legacy: *const Legacy) Error!void {
    assert(legacy.node_ids.len < std.math.maxInt(u32));
    assert(legacy.vote_ids.len < std.math.maxInt(u32));

    const nodes: u64 = legacy.node_ids.len;
    const votes: u64 = legacy.vote_ids.len;

    const node_lengths = [_]u64{
        legacy.false_ids.len,
        legacy.features.len,
        legacy.modes.len,
        legacy.thresholds.count(),
        legacy.tree_ids.len,
        legacy.true_ids.len,
    };

    const vote_lengths = [_]u64{
        legacy.vote_nodes.len,
        legacy.vote_trees.len,
        legacy.weights.count(),
    };

    if (nodes == 0) return error.AttributeInvalid;
    if (nodes >= leaf_flag) return error.AttributeInvalid;

    for (node_lengths) |length| {
        if (length != nodes) return error.AttributeInvalid;
    }

    for (vote_lengths) |length| {
        if (length != votes) return error.AttributeInvalid;
    }

    if (legacy.missing.len == 0) return;
    if (legacy.missing.len != nodes) return error.AttributeInvalid;
}

fn legacy_space(carver: *Carver, legacy: *const Legacy) Error!LegacySpace {
    assert(legacy.node_ids.len > 0);
    assert(legacy.node_ids.len < leaf_flag);

    const nodes: u64 = legacy.node_ids.len;

    return .{
        .leaf_counts = try carver.take(u32, nodes),
        .leaf_starts = try carver.take(u32, nodes),
        .modes = try carver.take(Mode, nodes),
        .children_false = try carver.take(u32, nodes),
        .children_true = try carver.take(u32, nodes),
        .node_order = try carver.take(u32, nodes),
        .roots = try carver.take(u32, nodes),
        .vote_order = try carver.take(u32, legacy.vote_ids.len),
    };
}

fn legacy_link(legacy: *const Legacy, space: *const LegacySpace, key: Key) Error!u32 {
    assert(space.node_order.len == legacy.node_ids.len);
    assert(space.modes.len == legacy.node_ids.len);
    assert(key.node > std.math.minInt(i64));

    const order: KeyOrder = .{ .nodes = legacy.node_ids, .trees = legacy.tree_ids };
    const position = key_lower_bound(&order, space.node_order, key);

    if (position == space.node_order.len) return error.ValueInvalid;

    const target = space.node_order[@intCast(position)];

    if (key_compare(&order, target, key) != .eq) return error.ValueInvalid;

    return node_encode(space.modes, target);
}

fn legacy_roots(legacy: *const Legacy, space: *const LegacySpace) u32 {
    assert(space.node_order.len == legacy.node_ids.len);
    assert(space.roots.len == legacy.node_ids.len);

    var count: u32 = 0;
    var previous: i64 = 0;

    for (space.node_order) |index| {
        const tree = legacy.tree_ids[index];
        const fresh = count == 0 or tree != previous;

        if (fresh) {
            space.roots[count] = index;
            count += 1;
            previous = tree;

            continue;
        }

        space.roots[count - 1] = @min(space.roots[count - 1], index);
    }

    for (space.roots[0..count]) |*root| root.* = node_encode(space.modes, root.*);

    assert(count > 0);

    return count;
}

fn legacy_votes(legacy: *const Legacy, space: *const LegacySpace) void {
    assert(space.vote_order.len == legacy.vote_ids.len);
    assert(space.leaf_starts.len == legacy.node_ids.len);

    const order: KeyOrder = .{ .nodes = legacy.vote_nodes, .trees = legacy.vote_trees };

    for (space.vote_order, 0..) |*slot, index| slot.* = @intCast(index);

    std.sort.heap(u32, space.vote_order, order, key_before);

    for (space.modes, 0..) |mode, index| {
        space.leaf_starts[index] = 0;
        space.leaf_counts[index] = 0;

        if (mode != .leaf) continue;

        const key: Key = .{ .node = legacy.node_ids[index], .tree = legacy.tree_ids[index] };
        const start = key_lower_bound(&order, space.vote_order, key);

        var end = start;

        while (end < space.vote_order.len) : (end += 1) {
            if (key_compare(&order, space.vote_order[@intCast(end)], key) != .eq) break;
        }

        space.leaf_starts[index] = @intCast(start);
        space.leaf_counts[index] = @intCast(end - start);
    }
}

fn legacy_forest(legacy: *const Legacy, space: *const LegacySpace) Error!Forest {
    assert(space.modes.len == legacy.node_ids.len);
    assert(space.node_order.len == legacy.node_ids.len);

    const order: KeyOrder = .{ .nodes = legacy.node_ids, .trees = legacy.tree_ids };

    for (space.modes, legacy.modes) |*mode, name| {
        mode.* = try mode_named(name);

        if (mode.* == .member) return error.AttributeInvalid;
    }

    for (space.node_order, 0..) |*slot, index| slot.* = @intCast(index);

    std.sort.heap(u32, space.node_order, order, key_before);

    for (space.modes, 0..) |mode, index| {
        space.children_true[index] = 0;
        space.children_false[index] = 0;

        if (mode == .leaf) continue;

        const tree = legacy.tree_ids[index];

        space.children_true[index] = try legacy_link(legacy, space, .{
            .node = legacy.true_ids[index],
            .tree = tree,
        });

        space.children_false[index] = try legacy_link(legacy, space, .{
            .node = legacy.false_ids[index],
            .tree = tree,
        });
    }

    const tree_count = legacy_roots(legacy, space);

    legacy_votes(legacy, space);

    return .{
        .features = legacy.features,
        .leaf_counts = space.leaf_counts,
        .leaf_starts = space.leaf_starts,
        .members = .{ .starts = &.{}, .values = null },
        .missing = legacy.missing,
        .modes = space.modes,
        .children_false = space.children_false,
        .children_true = space.children_true,
        .roots = space.roots[0..tree_count],
        .strict_missing = true,
        .thresholds = legacy.thresholds,
        .votes = space.vote_order,
    };
}

fn legacy_layout(carver: *Carver, legacy: *const Legacy, width: u64) Error!LegacyLayout {
    assert(width > 0);
    assert(legacy.node_ids.len > 0);

    return .{
        .scores = try carver.take(f64, width),
        .space = try legacy_space(carver, legacy),
    };
}

fn legacy_scratch(context: *const Context, legacy: *const Legacy, width: u64) Error!LegacyLayout {
    assert(width > 0);
    assert(legacy.node_ids.len > 0);

    var measure = Carver.measure;

    _ = try legacy_layout(&measure, legacy, width);

    var carver = try carver_scratch(context, measure.used);

    return legacy_layout(&carver, legacy, width);
}

fn legacy_scratch_request(context: *Context, legacy: *const Legacy, width: u64) Error!void {
    assert(width > 0);
    assert(legacy.node_ids.len > 0);

    var measure = Carver.measure;

    _ = try legacy_layout(&measure, legacy, width);

    context.scratch_request(measure.used);
}

fn regressor_targets(context: *const Context) Error!u64 {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 0);

    const targets = try context.int("n_targets", 1);

    if (targets <= 0) return error.AttributeInvalid;

    const result: u64 = @intCast(targets);

    assert(result > 0);

    return result;
}

fn infer_tree_regressor(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try features_operand(inputs, 0);
    const matrix = try matrix_of(input.shape);
    const legacy = try legacy_of(context, &target_votes);
    const targets = try regressor_targets(context);

    try legacy_scratch_request(context, &legacy, targets);

    outputs[0].set(.float, try Shape.init(&.{ matrix.rows, targets }));
}

fn execute_tree_regressor(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const matrix = try matrix_of(input.shape);
    const legacy = try legacy_of(context, &target_votes);
    const targets = try regressor_targets(context);
    const name = try context.string(&.{ .name = "aggregate_function", .default = "SUM" });
    const aggregate = try aggregate_named(name);
    const transform = try transform_of(context);

    const base = try numbers_of(context, &.{
        .list = "base_values",
        .tensor = "base_values_as_tensor",
    });

    const layout = try legacy_scratch(context, &legacy, targets);
    const forest = try legacy_forest(&legacy, &layout.space);

    const tally: Tally = .{
        .aggregate = aggregate,
        .scores = layout.scores,
        .targets = legacy.vote_ids,
        .weights = legacy.weights,
    };

    if (base.count() > 0) {
        if (base.count() != targets) return error.AttributeInvalid;
    }

    for (0..@intCast(matrix.rows)) |row| {
        const sample: Sample = .{ .features = matrix.columns, .index = row, .tensor = input };
        const trees: f64 = @floatFromInt(forest.roots.len);

        @memset(layout.scores, aggregate_start(aggregate, std.math.floatMax(f32)));
        try forest_tally(&forest, &tally, &sample);

        for (layout.scores, 0..) |*score, target| {
            if (aggregate == .average) score.* /= trees;
            if (base.count() > 0) score.* += try base.at(target);
        }

        transform_apply(transform, layout.scores);
        scores_write(output, row, layout.scores);
    }
}

fn classification_of(context: *const Context, legacy: *const Legacy) Error!Classification {
    assert(legacy.node_ids.len > 0);
    assert(context.opset >= 0);

    const labels = try labels_of(context, &.{
        .integers = "classlabels_int64s",
        .strings = "classlabels_strings",
    });

    const base = try numbers_of(context, &.{
        .list = "base_values",
        .tensor = "base_values_as_tensor",
    });

    const classes = labels.count();

    if (classes == 0) return error.AttributeInvalid;
    if (legacy.vote_ids.len == 0) return error.AttributeInvalid;

    if (base.count() > 1) {
        if (base.count() != classes) return error.AttributeInvalid;
    }

    var binary = true;

    for (legacy.vote_ids) |identifier| {
        if (identifier != legacy.vote_ids[0]) binary = false;
    }

    const widened = binary and classes == 1;

    const result: Classification = .{
        .base = base,
        .binary = binary,
        .classes = classes,
        .labels = labels,
        .transform = try transform_of(context),
        .width = if (widened) 2 else classes,
    };

    assert(result.width >= result.classes);

    return result;
}

fn classification_scores(classification: *const Classification, scores: []f64) Error!void {
    assert(scores.len == classification.width);
    assert(classification.classes > 0);

    if (!classification.binary) return;

    if (classification.classes == 1) {
        scores[1] = scores[0];
    } else {
        scores[1] = scores[0];
    }

    switch (classification.transform) {
        .none, .probit => scores[0] = 1 - scores[1],
        else => scores[0] = -scores[1],
    }
}

fn classification_choice(classification: *const Classification, scores: []const f64) Error!Choice {
    assert(scores.len == classification.width);
    assert(scores.len > 0);

    const best = argmax(f64, scores);

    switch (classification.labels) {
        .integers => |integers| {
            if (integers.len != 1) return .{ .class = best };
            if (integers[0] != 1) return error.AttributeInvalid;
            if (best == 1) return .{ .raw = 1 };

            return .{ .raw = 0 };
        },
        .strings => |strings| {
            if (strings.len == 1) return error.AttributeInvalid;

            return .{ .class = best };
        },
    }
}

fn infer_tree_classifier(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try features_operand(inputs, 0);
    const matrix = try matrix_of(input.shape);
    const legacy = try legacy_of(context, &class_votes);
    const classification = try classification_of(context, &legacy);

    try legacy_scratch_request(context, &legacy, classification.width);

    outputs[0].set(classification.labels.data_type(), try Shape.init(&.{matrix.rows}));

    if (outputs.len > 1) {
        outputs[1].set(.float, try Shape.init(&.{ matrix.rows, classification.width }));
    }
}

fn execute_tree_classifier(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const labels_output = try context_module.tensor_output(outputs, 0);
    const scores_output = context_module.tensor_output_optional(outputs, 1);
    const matrix = try matrix_of(input.shape);
    const legacy = try legacy_of(context, &class_votes);
    const classification = try classification_of(context, &legacy);
    const layout = try legacy_scratch(context, &legacy, classification.width);
    const forest = try legacy_forest(&legacy, &layout.space);
    const classes: usize = @intCast(classification.classes);

    const tally: Tally = .{
        .aggregate = .sum,
        .scores = layout.scores[0..classes],
        .targets = legacy.vote_ids,
        .weights = legacy.weights,
    };

    for (0..@intCast(matrix.rows)) |row| {
        const sample: Sample = .{ .features = matrix.columns, .index = row, .tensor = input };
        const base = classification.base;

        @memset(layout.scores, 0);

        for (layout.scores[0..classes], 0..) |*score, class| {
            if (base.count() > 0) score.* = try base.at(@min(class, base.count() - 1));
        }

        try forest_tally(&forest, &tally, &sample);
        try classification_scores(&classification, layout.scores);
        transform_apply(classification.transform, layout.scores);

        const choice = try classification_choice(&classification, layout.scores);

        try label_store(&classification.labels, labels_output, row, choice);

        if (scores_output) |output| scores_write(output, row, layout.scores);
    }
}

fn ensemble_of(context: *const Context) Error!Ensemble {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 0);

    const aggregate = try context.int("aggregate_function", 1);
    const targets = try context.int("n_targets", 0);

    if (aggregate < 0) return error.AttributeInvalid;
    if (aggregate > @backingInt(Aggregate.maximum)) return error.AttributeInvalid;
    if (targets <= 0) return error.AttributeInvalid;

    const members: ?*const Tensor = if (context.has("membership_values"))
        try context.tensor("membership_values")
    else
        null;

    const result: Ensemble = .{
        .aggregate = @fromBackingInt(@intCast(aggregate)),
        .false_ids = try context.ints("nodes_falsenodeids", &.{}),
        .false_leaves = try context.ints("nodes_falseleafs", &.{}),
        .features = try context.ints("nodes_featureids", &.{}),
        .leaf_targets = try context.ints("leaf_targetids", &.{}),
        .leaf_weights = try context.tensor("leaf_weights"),
        .members = members,
        .missing = try context.ints("nodes_missing_value_tracks_true", &.{}),
        .modes = try context.tensor("nodes_modes"),
        .roots = try context.ints("tree_roots", &.{}),
        .splits = try context.tensor("nodes_splits"),
        .targets = @intCast(targets),
        .transform = try transform_numbered(try context.int("post_transform", 0)),
        .true_ids = try context.ints("nodes_truenodeids", &.{}),
        .true_leaves = try context.ints("nodes_trueleafs", &.{}),
    };

    try ensemble_validate(&result);

    return result;
}

fn ensemble_validate(ensemble: *const Ensemble) Error!void {
    assert(ensemble.features.len < std.math.maxInt(u32));
    assert(ensemble.targets > 0);

    const nodes: u64 = ensemble.features.len;

    if (nodes == 0) return error.AttributeInvalid;
    if (nodes >= leaf_flag) return error.AttributeInvalid;
    if (ensemble.roots.len == 0) return error.AttributeInvalid;
    if (ensemble.leaf_targets.len != ensemble.leaf_weights.count()) return error.AttributeInvalid;
    if (ensemble.leaf_targets.len >= leaf_flag) return error.AttributeInvalid;
    if (ensemble.modes.data_type == .string) return error.AttributeInvalid;
    if (ensemble.splits.data_type == .string) return error.AttributeInvalid;
    if (ensemble.leaf_weights.data_type == .string) return error.AttributeInvalid;

    const node_lengths = [_]u64{
        ensemble.false_ids.len,
        ensemble.false_leaves.len,
        ensemble.modes.count(),
        ensemble.splits.count(),
        ensemble.true_ids.len,
        ensemble.true_leaves.len,
    };

    for (node_lengths) |length| {
        if (length != nodes) return error.AttributeInvalid;
    }

    if (ensemble.missing.len == 0) return;
    if (ensemble.missing.len != nodes) return error.AttributeInvalid;
}

fn ensemble_space(carver: *Carver, ensemble: *const Ensemble) Error!EnsembleSpace {
    assert(ensemble.features.len > 0);
    assert(ensemble.targets > 0);

    const nodes: u64 = ensemble.features.len;
    const leaves: u64 = ensemble.leaf_targets.len;

    return .{
        .leaf_counts = try carver.take(u32, leaves),
        .leaf_starts = try carver.take(u32, leaves),
        .member_starts = try carver.take(u32, nodes),
        .modes = try carver.take(Mode, nodes),
        .children_false = try carver.take(u32, nodes),
        .children_true = try carver.take(u32, nodes),
        .roots = try carver.take(u32, ensemble.roots.len),
        .scores = try carver.take(f64, ensemble.targets),
        .votes = try carver.take(u32, leaves),
    };
}

fn ensemble_link(ensemble: *const Ensemble, link: Link) Error!u32 {
    assert(ensemble.features.len < leaf_flag);
    assert(link.identifier > std.math.minInt(i64));

    const limit: u64 = if (link.leaf) ensemble.leaf_targets.len else ensemble.features.len;

    if (link.identifier < 0) return error.AttributeInvalid;
    if (link.identifier >= limit) return error.AttributeInvalid;

    const index: u32 = @intCast(link.identifier);
    const result = if (link.leaf) index | leaf_flag else index;

    assert(result & ~leaf_flag == index);

    return result;
}

fn member_end(values: *const Tensor, start: u64) Error!u64 {
    assert(start <= values.count());
    assert(values.data_type != .string);

    var position = start;

    while (position < values.count()) : (position += 1) {
        if (std.math.isNan(try number(values, position))) return position;
    }

    return error.AttributeInvalid;
}

fn ensemble_members(ensemble: *const Ensemble, space: *const EnsembleSpace) Error!void {
    assert(space.member_starts.len == ensemble.features.len);
    assert(space.modes.len == ensemble.features.len);

    var position: u64 = 0;

    for (space.modes, space.member_starts) |mode, *start| {
        start.* = 0;

        if (mode != .member) continue;

        const values = ensemble.members orelse return error.AttributeInvalid;

        start.* = @intCast(position);
        position = try member_end(values, position) + 1;
    }
}

fn ensemble_forest(ensemble: *const Ensemble, space: *const EnsembleSpace) Error!Forest {
    assert(space.modes.len == ensemble.features.len);
    assert(space.roots.len == ensemble.roots.len);

    for (space.modes, 0..) |*mode, index| {
        const code = try integer(ensemble.modes, index);

        if (code < 0) return error.AttributeInvalid;
        if (code > @backingInt(Mode.member)) return error.AttributeInvalid;

        mode.* = @fromBackingInt(@intCast(code));

        space.children_true[index] = try ensemble_link(ensemble, .{
            .identifier = ensemble.true_ids[index],
            .leaf = ensemble.true_leaves[index] != 0,
        });

        space.children_false[index] = try ensemble_link(ensemble, .{
            .identifier = ensemble.false_ids[index],
            .leaf = ensemble.false_leaves[index] != 0,
        });
    }

    for (space.leaf_starts, space.leaf_counts, space.votes, 0..) |*start, *count, *vote, leaf| {
        start.* = @intCast(leaf);
        count.* = 1;
        vote.* = @intCast(leaf);
    }

    for (space.roots, ensemble.roots) |*slot, root| {
        if (root < 0) return error.AttributeInvalid;
        if (root >= ensemble.features.len) return error.AttributeInvalid;

        const index: u32 = @intCast(root);
        const same = space.children_true[index] == space.children_false[index];
        const degenerate = same and space.children_true[index] & leaf_flag != 0;

        slot.* = if (degenerate) space.children_true[index] else index;
    }

    try ensemble_members(ensemble, space);

    return ensemble_forest_of(ensemble, space);
}

fn ensemble_forest_of(ensemble: *const Ensemble, space: *const EnsembleSpace) Forest {
    assert(space.modes.len == ensemble.features.len);
    assert(space.votes.len == ensemble.leaf_targets.len);

    return .{
        .features = ensemble.features,
        .leaf_counts = space.leaf_counts,
        .leaf_starts = space.leaf_starts,
        .members = .{ .starts = space.member_starts, .values = ensemble.members },
        .missing = ensemble.missing,
        .modes = space.modes,
        .children_false = space.children_false,
        .children_true = space.children_true,
        .roots = space.roots,
        .strict_missing = false,
        .thresholds = .{ .tensor = ensemble.splits },
        .votes = space.votes,
    };
}

fn ensemble_extreme(data_type: DataType) Error!f64 {
    assert(data_type != .undefined);
    assert(std.math.floatMax(f16) > 0);

    return switch (data_type) {
        .float16 => std.math.floatMax(f16),
        .float => std.math.floatMax(f32),
        .double => std.math.floatMax(f64),
        else => error.TypeUnsupported,
    };
}

fn infer_tree_ensemble(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const matrix = try matrix_of(input.shape);
    const ensemble = try ensemble_of(context);

    _ = try ensemble_extreme(input.data_type);

    var measure = Carver.measure;

    _ = try ensemble_space(&measure, &ensemble);

    context.scratch_request(measure.used);
    outputs[0].set(input.data_type, try Shape.init(&.{ matrix.rows, ensemble.targets }));
}

fn execute_tree_ensemble(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const matrix = try matrix_of(input.shape);
    const ensemble = try ensemble_of(context);
    const extreme = try ensemble_extreme(input.data_type);

    var measure = Carver.measure;

    _ = try ensemble_space(&measure, &ensemble);

    var carver = try carver_scratch(context, measure.used);

    const space = try ensemble_space(&carver, &ensemble);
    const forest = try ensemble_forest(&ensemble, &space);

    const tally: Tally = .{
        .aggregate = ensemble.aggregate,
        .scores = space.scores,
        .targets = ensemble.leaf_targets,
        .weights = .{ .tensor = ensemble.leaf_weights },
    };

    const trees: f64 = @floatFromInt(forest.roots.len);

    for (0..@intCast(matrix.rows)) |row| {
        const sample: Sample = .{ .features = matrix.columns, .index = row, .tensor = input };

        @memset(space.scores, aggregate_start(ensemble.aggregate, extreme));
        try forest_tally(&forest, &tally, &sample);

        if (ensemble.aggregate == .average) {
            for (space.scores) |*score| score.* /= trees;
        }

        transform_apply(ensemble.transform, space.scores);

        for (space.scores, 0..) |score, target| {
            try number_store(output, row * ensemble.targets + target, score);
        }
    }
}

const trial_names = [_][]const u8{ "first", "second", "third", "fourth" };

const TrialStorage = struct {
    region: [1 << 16]u8 align(Tensor.alignment_bytes),
    scratch: [1 << 14]u8 align(Tensor.alignment_bytes),
};

const Trial = struct {
    attributes: []const Model.Attribute,
    inputs: []const Tensor,
    operator: Operator,
    opset: i64,
};

fn trial_run(trial: *const Trial, storage: *TrialStorage, outputs: []Value) Error!void {
    assert(trial.inputs.len <= trial_names.len);
    assert(outputs.len <= trial_names.len);

    const node: Model.Node = .{
        .attributes = trial.attributes,
        .domain = "ai.onnx.ml",
        .inputs = trial_names[0..trial.inputs.len],
        .name = "trial",
        .operator = @tagName(trial.operator),
        .outputs = trial_names[0..outputs.len],
    };

    var region = Region.of(&storage.region);
    var operands: [trial_names.len]Operand = undefined;
    var values: [trial_names.len]Value = undefined;
    var declared: [trial_names.len]Output = @splat(Output.unset);

    for (trial.inputs, 0..) |*tensor, index| {
        operands[index] = Operand.of_tensor(tensor);
        values[index] = .{ .tensor = tensor.* };
    }

    var context: Context = .{
        .callers = &.{},
        .node = &node,
        .opset = trial.opset,
        .region = &region,
        .scratch = &storage.scratch,
        .scratch_bytes = 0,
    };

    try infer(trial.operator, &context, operands[0..trial.inputs.len], declared[0..outputs.len]);

    for (outputs, declared[0..outputs.len]) |*value, output| {
        value.* = .{ .tensor = try context.region_tensor(output.data_type, output.shape) };
    }

    try execute(trial.operator, &context, values[0..trial.inputs.len], outputs);
}

fn trial_floats(name: []const u8, values: []const f32) Model.Attribute {
    assert(name.len > 0);
    assert(values.len < std.math.maxInt(u32));

    var result = Model.Attribute.empty;

    result.name = name;
    result.kind = .floats;
    result.floats = values;

    return result;
}

fn trial_ints(name: []const u8, values: []const i64) Model.Attribute {
    assert(name.len > 0);
    assert(values.len < std.math.maxInt(u32));

    var result = Model.Attribute.empty;

    result.name = name;
    result.kind = .ints;
    result.ints = values;

    return result;
}

fn trial_int(name: []const u8, value: i64) Model.Attribute {
    assert(name.len > 0);
    assert(value > std.math.minInt(i64));

    var result = Model.Attribute.empty;

    result.name = name;
    result.kind = .int;
    result.int = value;

    return result;
}

fn trial_strings(name: []const u8, values: []const []const u8) Model.Attribute {
    assert(name.len > 0);
    assert(values.len < std.math.maxInt(u32));

    var result = Model.Attribute.empty;

    result.name = name;
    result.kind = .strings;
    result.strings = values;

    return result;
}

fn trial_text(pair: *const [2][]const u8) Model.Attribute {
    assert(pair[0].len > 0);
    assert(pair[1].len > 0);

    var result = Model.Attribute.empty;

    result.name = pair[0];
    result.kind = .string;
    result.string = pair[1];

    return result;
}

const trial_values = [_]f32{ 1, 2, 3, -1, 0.5, 2, 0.3, -2, 1 };
const trial_supports = [_]f32{
    0.1,
    0.2,
    0.3,
    1.0,
    -1.0,
    0.5,
    -0.5,
    0.7,
    0.0,
    2.0,
    1.0,
    -1.0,
    0.0,
    0.0,
    1.0,
};

fn trial_input(features: *align(Tensor.alignment_bytes) [9]f32) Shape.Error!Tensor {
    assert(features.len == trial_values.len);
    assert(@intFromPtr(features) % Tensor.alignment_bytes == 0);

    features.* = trial_values;

    return .{
        .data_type = .float,
        .shape = try Shape.init(&.{ 3, 3 }),
        .bytes = std.mem.sliceAsBytes(features),
    };
}

fn expect_scores(expected: []const f32, output: *const Tensor) !void {
    assert(output.data_type == .float);
    assert(expected.len == output.count());

    for (expected, output.items(f32)) |want, have| {
        try std.testing.expectApproxEqAbs(want, have, 1.0e-5);
    }
}

test "linear classifier matches the reference for softmax and a binary logistic" {
    var storage: TrialStorage = undefined;
    var outputs: [2]Value = undefined;
    var features: [9]f32 align(Tensor.alignment_bytes) = undefined;

    const inputs = [_]Tensor{try trial_input(&features)};

    const multiclass = [_]Model.Attribute{
        trial_floats("coefficients", &.{ 0.5, -1, 0.25, -0.3, 0.8, 0.1, 1.2, 0.4, -0.7 }),
        trial_floats("intercepts", &.{ 0.1, -0.2, 0.3 }),
        trial_ints("classlabels_ints", &.{ 10, 20, 30 }),
        trial_text(&.{ "post_transform", "SOFTMAX" }),
    };

    const multiclass_trial: Trial = .{
        .attributes = &multiclass,
        .inputs = &inputs,
        .operator = .linear_classifier,
        .opset = 1,
    };

    const multiclass_scores = [_]f32{
        0.09002889,
        0.6993353,
        0.2106358,
        0.23884304,
        0.71752423,
        0.043632686,
        0.9531599,
        0.013062985,
        0.03377709,
    };

    try trial_run(&multiclass_trial, &storage, &outputs);
    try std.testing.expectEqualSlices(i64, &.{ 20, 20, 10 }, outputs[0].tensor.items(i64));
    try expect_scores(&multiclass_scores, &outputs[1].tensor);

    const binary = [_]Model.Attribute{
        trial_floats("coefficients", &.{ 0.5, -1, 0.25 }),
        trial_floats("intercepts", &.{0.1}),
        trial_strings("classlabels_strings", &.{ "no", "yes" }),
        trial_text(&.{ "post_transform", "LOGISTIC" }),
    };

    const binary_trial: Trial = .{
        .attributes = &binary,
        .inputs = &inputs,
        .operator = .linear_classifier,
        .opset = 1,
    };

    const binary_scores = [_]f32{
        0.65701044,
        0.34298956,
        0.59868765,
        0.40131235,
        0.07585818,
        0.9241418,
    };

    try trial_run(&binary_trial, &storage, &outputs);

    const labels = outputs[0].tensor.items([]const u8);

    try std.testing.expectEqualStrings("no", labels[0]);
    try std.testing.expectEqualStrings("no", labels[1]);
    try std.testing.expectEqualStrings("yes", labels[2]);
    try expect_scores(&binary_scores, &outputs[1].tensor);
}

test "svm classifier matches the reference for one against one votes" {
    var storage: TrialStorage = undefined;
    var outputs: [2]Value = undefined;
    var features: [9]f32 align(Tensor.alignment_bytes) = undefined;

    const inputs = [_]Tensor{try trial_input(&features)};

    const voting = [_]Model.Attribute{
        trial_ints("classlabels_ints", &.{ 0, 1, 2 }),
        trial_text(&.{ "kernel_type", "RBF" }),
        trial_floats("kernel_params", &.{ 0.3, 0, 0 }),
        trial_ints("vectors_per_class", &.{ 2, 1, 2 }),
        trial_floats("support_vectors", &trial_supports),
        trial_floats("coefficients", &.{ 0.5, -0.25, 1.0, 0.75, -0.5, -1.0, 0.3, 0.6, -0.2, 0.9 }),
        trial_floats("rho", &.{ -0.3, 0.2, 0.4 }),
    };

    const voting_trial: Trial = .{
        .attributes = &voting,
        .inputs = &inputs,
        .operator = .svm_classifier,
        .opset = 1,
    };

    const voting_scores = [_]f32{
        -0.26531374,
        0.13957,
        0.47194737,
        0.09883052,
        -0.31251723,
        1.0230614,
        -0.27985752,
        0.038105994,
        0.70333153,
    };

    try trial_run(&voting_trial, &storage, &outputs);
    try std.testing.expectEqualSlices(i64, &.{ 1, 0, 1 }, outputs[0].tensor.items(i64));
    try expect_scores(&voting_scores, &outputs[1].tensor);
}

test "svm classifier matches the reference for pairwise probabilities" {
    var storage: TrialStorage = undefined;
    var outputs: [2]Value = undefined;
    var features: [9]f32 align(Tensor.alignment_bytes) = undefined;

    const inputs = [_]Tensor{try trial_input(&features)};

    const probable = [_]Model.Attribute{
        trial_ints("classlabels_ints", &.{ 4, 9 }),
        trial_text(&.{ "kernel_type", "POLY" }),
        trial_floats("kernel_params", &.{ 0.5, 1, 2 }),
        trial_ints("vectors_per_class", &.{ 2, 2 }),
        trial_floats("support_vectors", trial_supports[0..12]),
        trial_floats("coefficients", &.{ 0.4, -0.3, 0.8, -0.6 }),
        trial_floats("rho", &.{0.3}),
        trial_floats("prob_a", &.{-1.5}),
        trial_floats("prob_b", &.{0.2}),
    };

    const probable_trial: Trial = .{
        .attributes = &probable,
        .inputs = &inputs,
        .operator = .svm_classifier,
        .opset = 1,
    };

    const probable_scores = [_]f32{
        0.85555756,
        0.14444244,
        0.9478566,
        0.052143414,
        0.14685564,
        0.85314435,
    };

    try trial_run(&probable_trial, &storage, &outputs);
    try std.testing.expectEqualSlices(i64, &.{ 4, 4, 9 }, outputs[0].tensor.items(i64));
    try expect_scores(&probable_scores, &outputs[1].tensor);
}

test "tree ensemble classifier matches the reference softmax scores" {
    var storage: TrialStorage = undefined;
    var outputs: [2]Value = undefined;
    var features: [9]f32 align(Tensor.alignment_bytes) = undefined;

    const inputs = [_]Tensor{try trial_input(&features)};

    const modes = [_][]const u8{
        "BRANCH_LEQ",
        "BRANCH_GT",
        "LEAF",
        "LEAF",
        "LEAF",
        "BRANCH_LT",
        "LEAF",
        "LEAF",
    };

    const attributes = [_]Model.Attribute{
        trial_ints("classlabels_int64s", &.{ 5, 6, 7 }),
        trial_text(&.{ "post_transform", "SOFTMAX" }),
        trial_ints("nodes_treeids", &.{ 0, 0, 0, 0, 0, 1, 1, 1 }),
        trial_ints("nodes_nodeids", &.{ 0, 1, 2, 3, 4, 0, 1, 2 }),
        trial_ints("nodes_featureids", &.{ 0, 1, 0, 0, 0, 2, 0, 0 }),
        trial_strings("nodes_modes", &modes),
        trial_floats("nodes_values", &.{ 0.5, 1.0, 0, 0, 0, 1.5, 0, 0 }),
        trial_ints("nodes_truenodeids", &.{ 1, 2, 0, 0, 0, 1, 0, 0 }),
        trial_ints("nodes_falsenodeids", &.{ 4, 3, 0, 0, 0, 2, 0, 0 }),
        trial_ints("class_treeids", &.{ 0, 0, 0, 0, 1, 1, 1 }),
        trial_ints("class_nodeids", &.{ 2, 3, 4, 4, 1, 2, 2 }),
        trial_ints("class_ids", &.{ 0, 1, 2, 0, 1, 2, 0 }),
        trial_floats("class_weights", &.{ 0.4, 0.7, 0.9, 0.1, 0.5, 0.3, 0.2 }),
        trial_floats("base_values", &.{ 0.1, 0.2, 0.3 }),
    };

    const trial: Trial = .{
        .attributes = &attributes,
        .inputs = &inputs,
        .operator = .tree_ensemble_classifier,
        .opset = 3,
    };

    const scores = [_]f32{
        0.20734425,
        0.16975914,
        0.6228966,
        0.23969449,
        0.4367518,
        0.32355368,
        0.16975914,
        0.6228966,
        0.2073443,
    };

    try trial_run(&trial, &storage, &outputs);
    try std.testing.expectEqualSlices(i64, &.{ 7, 6, 6 }, outputs[0].tensor.items(i64));
    try expect_scores(&scores, &outputs[1].tensor);
}

test "tree ensemble regressor averages the trees before adding the base values" {
    var storage: TrialStorage = undefined;
    var outputs: [1]Value = undefined;
    var features: [9]f32 align(Tensor.alignment_bytes) = undefined;

    const inputs = [_]Tensor{try trial_input(&features)};
    const modes = [_][]const u8{ "BRANCH_GTE", "LEAF", "LEAF", "BRANCH_EQ", "LEAF", "LEAF" };

    const attributes = [_]Model.Attribute{
        trial_int("n_targets", 2),
        trial_text(&.{ "aggregate_function", "AVERAGE" }),
        trial_ints("nodes_treeids", &.{ 0, 0, 0, 1, 1, 1 }),
        trial_ints("nodes_nodeids", &.{ 0, 1, 2, 0, 1, 2 }),
        trial_ints("nodes_featureids", &.{ 1, 0, 0, 2, 0, 0 }),
        trial_strings("nodes_modes", &modes),
        trial_floats("nodes_values", &.{ 0.5, 0, 0, 2.0, 0, 0 }),
        trial_ints("nodes_truenodeids", &.{ 1, 0, 0, 1, 0, 0 }),
        trial_ints("nodes_falsenodeids", &.{ 2, 0, 0, 2, 0, 0 }),
        trial_ints("target_treeids", &.{ 0, 0, 1, 1 }),
        trial_ints("target_nodeids", &.{ 1, 2, 1, 2 }),
        trial_ints("target_ids", &.{ 0, 1, 0, 1 }),
        trial_floats("target_weights", &.{ 1.5, -2.0, 3.0, 0.25 }),
        trial_floats("base_values", &.{ 0.5, -0.5 }),
    };

    const trial: Trial = .{
        .attributes = &attributes,
        .inputs = &inputs,
        .operator = .tree_ensemble_regressor,
        .opset = 3,
    };

    try trial_run(&trial, &storage, &outputs);
    try expect_scores(&.{ 1.25, -0.375, 2.75, -0.5, 0.5, -1.375 }, &outputs[0].tensor);
}

test "svm regressor matches the reference sigmoid kernel" {
    var storage: TrialStorage = undefined;
    var outputs: [1]Value = undefined;
    var features: [9]f32 align(Tensor.alignment_bytes) = undefined;

    const inputs = [_]Tensor{try trial_input(&features)};

    const attributes = [_]Model.Attribute{
        trial_text(&.{ "kernel_type", "SIGMOID" }),
        trial_floats("kernel_params", &.{ 0.2, 0.1, 0 }),
        trial_int("n_supports", 3),
        trial_floats("support_vectors", trial_supports[0..9]),
        trial_floats("coefficients", &.{ 0.7, -0.4, 1.1 }),
        trial_floats("rho", &.{0.25}),
    };

    const trial: Trial = .{
        .attributes = &attributes,
        .inputs = &inputs,
        .operator = .svm_regressor,
        .opset = 1,
    };

    try trial_run(&trial, &storage, &outputs);
    try expect_scores(&.{ 0.7251407, 0.69154996, -0.1489565 }, &outputs[0].tensor);
}

test "one hot encoder matches the reference for integers and strings" {
    var storage: TrialStorage = undefined;
    var outputs: [1]Value = undefined;
    var categories: [4]i64 align(Tensor.alignment_bytes) = .{ 1, 3, 7, 2 };
    var words: [4][]const u8 align(Tensor.alignment_bytes) = .{ "b", "c", "a", "zz" };

    const integers = [_]Tensor{.{
        .data_type = .int64,
        .shape = try Shape.init(&.{ 2, 2 }),
        .bytes = std.mem.sliceAsBytes(&categories),
    }};

    const integer_attributes = [_]Model.Attribute{trial_ints("cats_int64s", &.{ 1, 2, 3, 4 })};

    const integer_trial: Trial = .{
        .attributes = &integer_attributes,
        .inputs = &integers,
        .operator = .one_hot_encoder,
        .opset = 1,
    };

    const integer_scores = [_]f32{ 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0 };

    try trial_run(&integer_trial, &storage, &outputs);
    try std.testing.expect(outputs[0].tensor.shape.equal(&.{ 2, 2, 4 }));
    try expect_scores(&integer_scores, &outputs[0].tensor);

    const strings = [_]Tensor{.{
        .data_type = .string,
        .shape = try Shape.init(&.{4}),
        .bytes = std.mem.sliceAsBytes(&words),
    }};

    const categories_text = [_][]const u8{ "a", "b", "c" };
    const string_attributes = [_]Model.Attribute{trial_strings("cats_strings", &categories_text)};

    const string_trial: Trial = .{
        .attributes = &string_attributes,
        .inputs = &strings,
        .operator = .one_hot_encoder,
        .opset = 1,
    };

    try trial_run(&string_trial, &storage, &outputs);
    try expect_scores(&.{ 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0 }, &outputs[0].tensor);

    const strict = [_]Model.Attribute{
        trial_strings("cats_strings", &categories_text),
        trial_int("zeros", 0),
    };

    const strict_trial: Trial = .{
        .attributes = &strict,
        .inputs = &strings,
        .operator = .one_hot_encoder,
        .opset = 1,
    };

    try std.testing.expectError(error.ValueInvalid, trial_run(&strict_trial, &storage, &outputs));
}

test "the post transforms meet their closed forms" {
    var scores = [_]f64{ 1, 2, 3 };

    softmax(&scores);

    try std.testing.expectApproxEqAbs(@as(f64, 1), scores[0] + scores[1] + scores[2], 1.0e-12);
    try std.testing.expectApproxEqAbs(@exp(@as(f64, -1)), scores[1] / scores[2], 1.0e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), logistic(0), 1.0e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1), logistic(3) + logistic(-3), 1.0e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0), probit(0.5), 1.0e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.6449), probit(0.95), 2.0e-3);

    var zeros = [_]f64{ 0, 0 };

    softmax_zero(&zeros);

    try std.testing.expectEqualSlices(f64, &.{ 0.5, 0.5 }, &zeros);
}

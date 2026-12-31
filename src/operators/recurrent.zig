const std = @import("std");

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
const assert = std.debug.assert;

pub const operators = [_]Operator{
    .gru,
    .lstm,
    .rnn,
};

const activations_max = 6;
const directions_max = 2;
const inputs_max = 8;

const Activation = struct {
    alpha: f32,
    beta: f32,
    kind: Kind,

    const Kind = enum {
        affine,
        elu,
        hard_sigmoid,
        leaky_relu,
        relu,
        scaled_tanh,
        sigmoid,
        softplus,
        softsign,
        tanh,
        thresholded_relu,
    };

    fn activate(activation: Activation, comptime F: type, gate: GateType(F)) F {
        assert(gate.clip > 0);
        assert(!std.math.isNan(activation.alpha));

        const bound: F = gate.clip;
        const value = std.math.clamp(gate.value, -bound, bound);

        assert(std.math.isNan(gate.value) or @abs(value) <= bound);

        const alpha: F = activation.alpha;
        const beta: F = activation.beta;

        return switch (activation.kind) {
            .affine => alpha * value + beta,
            .elu => if (value >= 0) value else alpha * (@exp(value) - 1.0),
            .hard_sigmoid => std.math.clamp(alpha * value + beta, 0, 1),
            .leaky_relu => if (value >= 0) value else alpha * value,
            .relu => @max(value, 0),
            .scaled_tanh => alpha * std.math.tanh(beta * value),
            .sigmoid => 1.0 / (1.0 + @exp(-value)),
            .softplus => @log(1.0 + @exp(value)),
            .softsign => value / (1.0 + @abs(value)),
            .tanh => std.math.tanh(value),
            .thresholded_relu => if (value > alpha) value else 0,
        };
    }
};

const Entry = struct {
    alpha: ?f32,
    beta: ?f32,
    kind: Activation.Kind,
    name: []const u8,
};

const entries = [_]Entry{
    .{ .alpha = 1, .beta = 0, .kind = .affine, .name = "Affine" },
    .{ .alpha = 1, .beta = null, .kind = .elu, .name = "Elu" },
    .{ .alpha = 0.2, .beta = 0.5, .kind = .hard_sigmoid, .name = "HardSigmoid" },
    .{ .alpha = 0.01, .beta = null, .kind = .leaky_relu, .name = "LeakyRelu" },
    .{ .alpha = null, .beta = null, .kind = .relu, .name = "Relu" },
    .{ .alpha = 1, .beta = 1, .kind = .scaled_tanh, .name = "ScaledTanh" },
    .{ .alpha = null, .beta = null, .kind = .sigmoid, .name = "Sigmoid" },
    .{ .alpha = null, .beta = null, .kind = .softplus, .name = "Softplus" },
    .{ .alpha = null, .beta = null, .kind = .softsign, .name = "Softsign" },
    .{ .alpha = null, .beta = null, .kind = .tanh, .name = "Tanh" },
    .{ .alpha = 1, .beta = null, .kind = .thresholded_relu, .name = "ThresholdedRelu" },
};

const Plan = struct {
    activations: [activations_max]Activation,
    batch: u64,
    batch_first: bool,
    clip: f32,
    directions: u8,
    gates: u8,
    hidden: u64,
    input_forget: bool,
    input_size: u64,
    linear_before_reset: bool,
    operator: Operator,
    reverse: bool,
    sequence: u64,

    fn input_offset(plan: *const Plan, position: *const Position) u64 {
        assert(position.time < plan.sequence);
        assert(position.batch < plan.batch);

        const row = if (plan.batch_first)
            position.batch * plan.sequence + position.time
        else
            position.time * plan.batch + position.batch;
        const result = row * plan.input_size;

        assert(result + plan.input_size <= plan.sequence * plan.batch * plan.input_size);

        return result;
    }

    fn output_offset(plan: *const Plan, position: *const Position) u64 {
        assert(position.time < plan.sequence);
        assert(position.direction < plan.directions);

        const directions: u64 = plan.directions;
        const row = if (plan.batch_first)
            (position.batch * plan.sequence + position.time) * directions + position.direction
        else
            (position.time * directions + position.direction) * plan.batch + position.batch;
        const result = row * plan.hidden;

        assert(result + plan.hidden <= plan.sequence * directions * plan.batch * plan.hidden);

        return result;
    }

    fn state_offset(plan: *const Plan, position: *const Position) u64 {
        assert(position.batch < plan.batch);
        assert(position.direction < plan.directions);

        const directions: u64 = plan.directions;
        const row = if (plan.batch_first)
            position.batch * directions + position.direction
        else
            position.direction * plan.batch + position.batch;
        const result = row * plan.hidden;

        assert(result + plan.hidden <= directions * plan.batch * plan.hidden);

        return result;
    }

    fn state_shape(plan: *const Plan) Error!Shape {
        assert(plan.directions <= directions_max);
        assert(plan.hidden > 0);

        if (plan.batch_first) return Shape.init(&.{ plan.batch, plan.directions, plan.hidden });

        return Shape.init(&.{ plan.directions, plan.batch, plan.hidden });
    }

    fn output_shape(plan: *const Plan) Error!Shape {
        assert(plan.directions <= directions_max);
        assert(plan.hidden > 0);

        if (plan.batch_first) {
            return Shape.init(&.{ plan.batch, plan.sequence, plan.directions, plan.hidden });
        }

        return Shape.init(&.{ plan.sequence, plan.directions, plan.batch, plan.hidden });
    }

    fn scratch_count(plan: *const Plan) u64 {
        assert(plan.gates > 0);
        assert(plan.hidden > 0);

        const states = 2 * plan.batch * plan.hidden;
        const rows = plan.gates * plan.hidden + 2 * plan.hidden;
        const result = states + rows + plan.input_size;

        assert(result > states);

        return result;
    }
};

const Position = struct {
    batch: u64,
    direction: u64,
    time: u64,
};

const Shapes = struct {
    input: *const Shape,
    recurrence: *const Shape,
    weight: *const Shape,
};

const Check = struct {
    data_type: DataType,
    index: u32,
    inputs: []const Operand,
    shape: *const Shape,
};

const Window = struct {
    count: u64,
    start: u64,
};

fn GateType(comptime F: type) type {
    comptime assert(@typeInfo(F) == .float);
    comptime assert(@bitSizeOf(F) >= 32);

    return struct {
        clip: f32,
        value: F,
    };
}

fn BuffersType(comptime F: type) type {
    comptime assert(@typeInfo(F) == .float);
    comptime assert(@bitSizeOf(F) >= 32);

    return struct {
        cell: []F,
        extra: []F,
        gates: []F,
        hidden: []F,
        input_row: []F,
        reset: []F,
    };
}

fn TensorsType(comptime T: type) type {
    comptime assert(@typeInfo(T) == .float);
    comptime assert(@bitSizeOf(T) >= 16);

    return struct {
        bias: ?[]const T,
        cell_initial: ?[]const T,
        cell_output: ?[]T,
        hidden_initial: ?[]const T,
        hidden_output: ?[]T,
        input: []const T,
        lengths: ?*const Tensor,
        output: ?[]T,
        peephole: ?[]const T,
        recurrence: []const T,
        weight: []const T,
    };
}

fn CellType(comptime T: type) type {
    comptime assert(@typeInfo(T) == .float);
    comptime assert(@bitSizeOf(T) >= 16);

    return struct {
        activations: []const Activation,
        bias_recurrence: ?[]const T,
        bias_weight: ?[]const T,
        buffers: *const BuffersType(ComputeType(T)),
        cell_row: []ComputeType(T),
        hidden_row: []ComputeType(T),
        peephole: ?[]const T,
        plan: *const Plan,
        recurrence: []const T,
        weight: []const T,
    };
}

fn DirectionType(comptime T: type) type {
    comptime assert(@typeInfo(T) == .float);
    comptime assert(@bitSizeOf(T) >= 16);

    return struct {
        buffers: *const BuffersType(ComputeType(T)),
        direction: u64,
        plan: *const Plan,
        tensors: *const TensorsType(T),
    };
}

fn StepType(comptime T: type) type {
    comptime assert(@typeInfo(T) == .float);
    comptime assert(@bitSizeOf(T) >= 16);

    return struct {
        cell: *const CellType(T),
        pass: *const DirectionType(T),
        position: Position,
    };
}

fn ProductType(comptime T: type) type {
    comptime assert(@typeInfo(T) == .float);
    comptime assert(@bitSizeOf(T) >= 16);

    return struct {
        matrix: []const T,
        target: []ComputeType(T),
        vector: []const ComputeType(T),
    };
}

fn ComputeType(comptime T: type) type {
    comptime assert(@typeInfo(T) == .float);
    comptime assert(@bitSizeOf(T) <= 64);

    return if (T == f64) f64 else f32;
}

pub fn infer(
    operator: Operator,
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(std.mem.findScalar(Operator, &operators, operator) != null);
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    try infer_recurrent(operator, context, inputs, outputs);
}

pub fn execute(
    operator: Operator,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(std.mem.findScalar(Operator, &operators, operator) != null);
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const input = try context_module.tensor_input(inputs, 0);

    switch (input.data_type) {
        .double => try run(f64, operator, context, inputs, outputs),
        .float => try run(f32, operator, context, inputs, outputs),
        .float16 => try run(f16, operator, context, inputs, outputs),
        else => return error.TypeUnsupported,
    }
}

fn gate_count(operator: Operator) u8 {
    assert(std.mem.findScalar(Operator, &operators, operator) != null);

    const result: u8 = switch (operator) {
        .gru => 3,
        .lstm => 4,
        .rnn => 1,
        else => unreachable,
    };

    assert(result <= 4);

    return result;
}

fn activation_defaults(operator: Operator) []const []const u8 {
    assert(std.mem.findScalar(Operator, &operators, operator) != null);

    const result: []const []const u8 = switch (operator) {
        .gru => &.{ "Sigmoid", "Tanh" },
        .lstm => &.{ "Sigmoid", "Tanh", "Tanh" },
        .rnn => &.{"Tanh"},
        else => unreachable,
    };

    assert(result.len * directions_max <= activations_max);

    return result;
}

fn entry_of(name: []const u8) Error!Entry {
    assert(name.len < std.math.maxInt(u32));
    assert(entries.len > 0);

    for (entries) |entry| {
        if (std.ascii.eqlIgnoreCase(entry.name, name)) return entry;
    }

    return error.AttributeInvalid;
}

fn activations_of(
    operator: Operator,
    context: *const Context,
    directions: u8,
) Error![activations_max]Activation {
    assert(std.mem.findScalar(Operator, &operators, operator) != null);
    assert(directions >= 1);
    assert(directions <= directions_max);
    assert(context.opset >= 0);

    const count: u32 = @intCast(activation_defaults(operator).len);
    const total: u32 = count * directions;
    const requested = try context.strings("activations", &.{});
    const names = if (requested.len == 0) activation_defaults(operator) else requested;
    const alphas = try context.floats("activation_alpha", &.{});
    const betas = try context.floats("activation_beta", &.{});

    if (names.len != count) {
        if (names.len != total) return error.AttributeInvalid;
    }

    var result: [activations_max]Activation = undefined;
    var alpha_index: u32 = 0;
    var beta_index: u32 = 0;

    for (names, 0..) |name, index| {
        const entry = try entry_of(name);

        result[index] = .{ .alpha = 0, .beta = 0, .kind = entry.kind };

        if (entry.alpha) |alpha| {
            result[index].alpha = if (alpha_index < alphas.len) alphas[alpha_index] else alpha;
            alpha_index += 1;
        }

        if (entry.beta) |beta| {
            result[index].beta = if (beta_index < betas.len) betas[beta_index] else beta;
            beta_index += 1;
        }
    }

    for (names.len..total) |index| result[index] = result[index - count];

    assert(total <= activations_max);

    return result;
}

fn directions_of(direction: []const u8) Error!u8 {
    assert(direction.len < std.math.maxInt(u32));
    assert(directions_max == 2);

    if (std.mem.eql(u8, direction, "forward")) return 1;
    if (std.mem.eql(u8, direction, "reverse")) return 1;
    if (std.mem.eql(u8, direction, "bidirectional")) return 2;

    return error.AttributeInvalid;
}

fn plan_of(operator: Operator, context: *const Context, shapes: *const Shapes) Error!Plan {
    assert(std.mem.findScalar(Operator, &operators, operator) != null);
    assert(shapes.input.rank <= Shape.rank_max);
    assert(context.opset >= 0);

    if (shapes.input.rank != 3) return error.ShapeInvalid;
    if (shapes.weight.rank != 3) return error.ShapeInvalid;
    if (shapes.recurrence.rank != 3) return error.ShapeInvalid;

    const direction = try context.string(&.{ .default = "forward", .name = "direction" });
    const directions = try directions_of(direction);
    const layout = if (context.opset >= 14) try context.int("layout", 0) else 0;

    if (layout < 0) return error.AttributeInvalid;
    if (layout > 1) return error.AttributeInvalid;

    const batch_first = layout == 1;
    const dimensions = shapes.input.dimensions;

    const plan: Plan = .{
        .activations = try activations_of(operator, context, directions),
        .batch = if (batch_first) dimensions[0] else dimensions[1],
        .batch_first = batch_first,
        .clip = try context.float("clip", std.math.inf(f32)),
        .directions = directions,
        .gates = gate_count(operator),
        .hidden = shapes.recurrence.dimensions[2],
        .input_forget = try context.int("input_forget", 0) != 0,
        .input_size = dimensions[2],
        .linear_before_reset = try context.int("linear_before_reset", 0) != 0,
        .operator = operator,
        .reverse = std.mem.eql(u8, direction, "reverse"),
        .sequence = if (batch_first) dimensions[1] else dimensions[0],
    };

    try plan_validate(&plan, context, shapes);

    return plan;
}

fn plan_validate(plan: *const Plan, context: *const Context, shapes: *const Shapes) Error!void {
    assert(plan.gates > 0);
    assert(context.opset >= 0);
    assert(shapes.weight.rank == 3);

    const rows = plan.gates * plan.hidden;
    const weight = shapes.weight.dimensions;
    const recurrence = shapes.recurrence.dimensions;

    if (plan.hidden == 0) return error.ShapeInvalid;
    if (weight[0] != plan.directions) return error.ShapeInvalid;
    if (weight[1] != rows) return error.ShapeInvalid;
    if (weight[2] != plan.input_size) return error.ShapeInvalid;
    if (recurrence[0] != plan.directions) return error.ShapeInvalid;
    if (recurrence[1] != rows) return error.ShapeInvalid;
    if (!(plan.clip > 0)) return error.AttributeInvalid;

    const hidden_size = try context.int("hidden_size", @intCast(plan.hidden));

    if (hidden_size != plan.hidden) return error.ShapeInvalid;
}

fn infer_recurrent(
    operator: Operator,
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(std.mem.findScalar(Operator, &operators, operator) != null);
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const weight = try context_module.input(inputs, 1);
    const recurrence = try context_module.input(inputs, 2);

    switch (input.data_type) {
        .double, .float, .float16 => {},
        else => return error.TypeUnsupported,
    }

    if (weight.data_type != input.data_type) return error.InputInvalid;
    if (recurrence.data_type != input.data_type) return error.InputInvalid;

    const plan = try plan_of(operator, context, &.{
        .input = &input.shape,
        .recurrence = &recurrence.shape,
        .weight = &weight.shape,
    });

    try optional_validate(&plan, inputs, input.data_type);

    const state = try plan.state_shape();

    outputs[0].set(input.data_type, try plan.output_shape());

    if (outputs.len > 1) outputs[1].set(input.data_type, state);

    if (outputs.len > 2) {
        if (operator != .lstm) return error.InputInvalid;

        outputs[2].set(input.data_type, state);
    }

    const size: u64 = if (input.data_type == .double) 8 else 4;

    context.scratch_request(plan.scratch_count() * size);
}

fn optional_validate(plan: *const Plan, inputs: []const Operand, data_type: DataType) Error!void {
    assert(plan.hidden > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const state = try plan.state_shape();
    const bias = try Shape.init(&.{ plan.directions, 2 * plan.gates * plan.hidden });

    try operand_validate(
        &.{ .data_type = data_type, .index = 3, .inputs = inputs, .shape = &bias },
    );

    try operand_validate(&.{
        .data_type = data_type,
        .index = 5,
        .inputs = inputs,
        .shape = &state,
    });

    if (context_module.input_optional(inputs, 4)) |operand| {
        if (!operand.shape.equal(&.{plan.batch})) return error.ShapeInvalid;

        switch (operand.data_type) {
            .int32, .int64 => {},
            else => return error.InputInvalid,
        }
    }

    if (plan.operator != .lstm) return;

    const peephole = try Shape.init(&.{ plan.directions, 3 * plan.hidden });

    try operand_validate(&.{
        .data_type = data_type,
        .index = 6,
        .inputs = inputs,
        .shape = &state,
    });

    try operand_validate(&.{
        .data_type = data_type,
        .index = 7,
        .inputs = inputs,
        .shape = &peephole,
    });
}

fn operand_validate(check: *const Check) Error!void {
    assert(check.index < inputs_max);
    assert(check.shape.rank <= Shape.rank_max);

    const operand = context_module.input_optional(check.inputs, check.index) orelse return;

    if (operand.data_type != check.data_type) return error.InputInvalid;
    if (!operand.shape.equal(check.shape.slice())) return error.ShapeInvalid;
}

fn items_optional(comptime T: type, inputs: []const Value, index: u32) ?[]const T {
    assert(inputs.len < std.math.maxInt(u32));
    assert(index < inputs_max);

    const tensor = context_module.tensor_input_optional(inputs, index) orelse return null;

    return tensor.items(T);
}

fn output_optional(comptime T: type, outputs: []Value, index: u32) ?[]T {
    assert(outputs.len < std.math.maxInt(u32));
    assert(index < 3);

    const tensor = context_module.tensor_output_optional(outputs, index) orelse return null;

    return tensor.items(T);
}

fn run(
    comptime T: type,
    operator: Operator,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(std.mem.findScalar(Operator, &operators, operator) != null);
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const weight = try context_module.tensor_input(inputs, 1);
    const recurrence = try context_module.tensor_input(inputs, 2);

    const plan = try plan_of(operator, context, &.{
        .input = &input.shape,
        .recurrence = &recurrence.shape,
        .weight = &weight.shape,
    });

    const lstm = operator == .lstm;

    const tensors: TensorsType(T) = .{
        .bias = items_optional(T, inputs, 3),
        .cell_initial = if (lstm) items_optional(T, inputs, 6) else null,
        .cell_output = if (lstm) output_optional(T, outputs, 2) else null,
        .hidden_initial = items_optional(T, inputs, 5),
        .hidden_output = output_optional(T, outputs, 1),
        .input = input.items(T),
        .lengths = context_module.tensor_input_optional(inputs, 4),
        .output = output_optional(T, outputs, 0),
        .peephole = if (lstm) items_optional(T, inputs, 7) else null,
        .recurrence = recurrence.items(T),
        .weight = weight.items(T),
    };

    const scratch = try context.scratch_take(ComputeType(T), plan.scratch_count());
    const buffers = buffers_of(ComputeType(T), &plan, scratch);

    for (0..plan.directions) |direction| {
        try run_direction(T, &.{
            .buffers = &buffers,
            .direction = direction,
            .plan = &plan,
            .tensors = &tensors,
        });
    }
}

fn buffers_of(comptime F: type, plan: *const Plan, scratch: []F) BuffersType(F) {
    assert(scratch.len == plan.scratch_count());
    assert(plan.hidden > 0);

    const state: usize = @intCast(plan.batch * plan.hidden);
    const hidden: usize = @intCast(plan.hidden);
    const gates: usize = @intCast(plan.gates * plan.hidden);
    const input_size: usize = @intCast(plan.input_size);
    const rows = scratch[2 * state + gates ..];

    return .{
        .cell = scratch[state..][0..state],
        .extra = rows[input_size..][0..hidden],
        .gates = scratch[2 * state ..][0..gates],
        .hidden = scratch[0..state],
        .input_row = rows[0..input_size],
        .reset = rows[input_size + hidden ..][0..hidden],
    };
}

fn window_of(comptime T: type, values: []const T, window: Window) []const T {
    assert(window.start + window.count <= values.len);
    assert(window.count > 0);

    return values[@intCast(window.start)..][0..@intCast(window.count)];
}

fn cell_of(comptime T: type, pass: *const DirectionType(T)) CellType(T) {
    assert(pass.direction < pass.plan.directions);
    assert(pass.plan.hidden > 0);

    const plan = pass.plan;
    const tensors = pass.tensors;
    const per_direction = activation_defaults(plan.operator).len;
    const rows = plan.gates * plan.hidden;
    const bias_start = pass.direction * 2 * rows;
    const peephole_count = 3 * plan.hidden;
    const recurrence_count = rows * plan.hidden;
    const weight_count = rows * plan.input_size;
    const activation_start: usize = @intCast(pass.direction * per_direction);

    return .{
        .activations = plan.activations[activation_start..][0..per_direction],
        .bias_recurrence = if (tensors.bias) |bias|
            window_of(T, bias, .{ .count = rows, .start = bias_start + rows })
        else
            null,
        .bias_weight = if (tensors.bias) |bias|
            window_of(T, bias, .{ .count = rows, .start = bias_start })
        else
            null,
        .buffers = pass.buffers,
        .cell_row = pass.buffers.cell[0..0],
        .hidden_row = pass.buffers.hidden[0..0],
        .peephole = if (tensors.peephole) |peephole|
            window_of(T, peephole, .{
                .count = peephole_count,
                .start = pass.direction * peephole_count,
            })
        else
            null,
        .plan = plan,
        .recurrence = window_of(T, tensors.recurrence, .{
            .count = recurrence_count,
            .start = pass.direction * recurrence_count,
        }),
        .weight = window_of(T, tensors.weight, .{
            .count = weight_count,
            .start = pass.direction * weight_count,
        }),
    };
}

fn run_direction(comptime T: type, pass: *const DirectionType(T)) Error!void {
    assert(pass.direction < pass.plan.directions);
    assert(pass.buffers.hidden.len == pass.plan.batch * pass.plan.hidden);

    const plan = pass.plan;
    const reverse = plan.reverse or pass.direction == 1;
    const cell = cell_of(T, pass);

    state_load(T, pass);

    for (0..@intCast(plan.sequence)) |step| {
        const time: u64 = if (reverse) plan.sequence - 1 - step else step;

        for (0..@intCast(plan.batch)) |batch| {
            try time_step(T, &.{
                .cell = &cell,
                .pass = pass,
                .position = .{ .batch = batch, .direction = pass.direction, .time = time },
            });
        }
    }

    try state_store(T, pass);
}

fn time_step(comptime T: type, step: *const StepType(T)) Error!void {
    assert(step.position.batch < step.pass.plan.batch);
    assert(step.position.time < step.pass.plan.sequence);

    const plan = step.pass.plan;
    const tensors = step.pass.tensors;
    const hidden: usize = @intCast(plan.hidden);
    const row: usize = @intCast(step.position.batch * plan.hidden);
    const length = try sequence_length(plan, tensors.lengths, step.position.batch);

    const output_row: ?[]T = if (tensors.output) |output|
        output[@intCast(plan.output_offset(&step.position))..][0..hidden]
    else
        null;

    if (step.position.time >= length) {
        if (output_row) |target| @memset(target, 0);

        return;
    }

    const input = window_of(T, tensors.input, .{
        .count = plan.input_size,
        .start = plan.input_offset(&step.position),
    });

    for (step.pass.buffers.input_row, input) |*target, source| target.* = @floatCast(source);

    var cell = step.cell.*;

    cell.hidden_row = step.pass.buffers.hidden[row..][0..hidden];
    cell.cell_row = step.pass.buffers.cell[row..][0..hidden];

    switch (plan.operator) {
        .gru => gru_cell(T, &cell),
        .lstm => lstm_cell(T, &cell),
        .rnn => rnn_cell(T, &cell),
        else => unreachable,
    }

    if (output_row) |target| {
        for (target, cell.hidden_row) |*result, source| result.* = @floatCast(source);
    }
}

fn sequence_length(plan: *const Plan, tensor: ?*const Tensor, batch: u64) Error!u64 {
    assert(batch < plan.batch);
    assert(plan.sequence < std.math.maxInt(u64));

    if (tensor) |lengths| assert(lengths.count() == plan.batch);

    const lengths = tensor orelse return plan.sequence;
    const index: usize = @intCast(batch);

    const value: i64 = switch (lengths.data_type) {
        .int32 => lengths.items(i32)[index],
        .int64 => lengths.items(i64)[index],
        else => return error.InputInvalid,
    };

    if (value < 0) return error.ValueInvalid;
    if (value > plan.sequence) return error.ValueInvalid;

    const result: u64 = @intCast(value);

    assert(result <= plan.sequence);

    return result;
}

fn state_load(comptime T: type, pass: *const DirectionType(T)) void {
    assert(pass.direction < pass.plan.directions);
    assert(pass.buffers.cell.len == pass.buffers.hidden.len);

    const plan = pass.plan;
    const hidden: usize = @intCast(plan.hidden);

    for (0..@intCast(plan.batch)) |batch| {
        const offset = plan.state_offset(&.{
            .batch = batch,
            .direction = pass.direction,
            .time = 0,
        });

        const hidden_row = pass.buffers.hidden[batch * hidden ..][0..hidden];
        const cell_row = pass.buffers.cell[batch * hidden ..][0..hidden];

        row_load(T, hidden_row, pass.tensors.hidden_initial, offset);
        row_load(T, cell_row, pass.tensors.cell_initial, offset);
    }
}

fn row_load(comptime T: type, target: []ComputeType(T), source: ?[]const T, offset: u64) void {
    assert(target.len > 0);

    if (source) |values| assert(offset + target.len <= values.len);

    const values = source orelse return @memset(target, 0);
    const start: usize = @intCast(offset);

    for (target, values[start..][0..target.len]) |*result, value| result.* = @floatCast(value);
}

fn state_store(comptime T: type, pass: *const DirectionType(T)) Error!void {
    assert(pass.direction < pass.plan.directions);
    assert(pass.buffers.cell.len == pass.buffers.hidden.len);

    const plan = pass.plan;
    const hidden: usize = @intCast(plan.hidden);

    for (0..@intCast(plan.batch)) |batch| {
        const offset = plan.state_offset(&.{
            .batch = batch,
            .direction = pass.direction,
            .time = 0,
        });

        const hidden_row = pass.buffers.hidden[batch * hidden ..][0..hidden];
        const cell_row = pass.buffers.cell[batch * hidden ..][0..hidden];

        if (try sequence_length(plan, pass.tensors.lengths, batch) == 0) {
            @memset(hidden_row, 0);
            @memset(cell_row, 0);
        }

        row_store(T, pass.tensors.hidden_output, hidden_row, offset);
        row_store(T, pass.tensors.cell_output, cell_row, offset);
    }
}

fn row_store(comptime T: type, target: ?[]T, source: []const ComputeType(T), offset: u64) void {
    assert(source.len > 0);

    if (target) |values| assert(offset + source.len <= values.len);

    const values = target orelse return;
    const start: usize = @intCast(offset);

    for (values[start..][0..source.len], source) |*result, value| result.* = @floatCast(value);
}

fn accumulate(comptime T: type, product: *const ProductType(T)) void {
    assert(product.matrix.len == product.target.len * product.vector.len);
    assert(product.vector.len > 0);

    const F = ComputeType(T);
    const width = product.vector.len;

    for (product.target, 0..) |*result, row| {
        const weights = product.matrix[row * width ..][0..width];
        var sum: F = 0;

        for (product.vector, weights) |value, weight| sum += value * @as(F, @floatCast(weight));

        result.* += sum;
    }
}

fn bias_add(comptime T: type, target: []ComputeType(T), bias: ?[]const T) void {
    assert(target.len > 0);

    if (bias) |values| assert(values.len >= target.len);

    const values = bias orelse return;

    for (target, values[0..target.len]) |*result, value| result.* += @floatCast(value);
}

fn projection(comptime T: type, cell: *const CellType(T), rows: u64) void {
    assert(rows <= cell.plan.gates * cell.plan.hidden);
    assert(cell.hidden_row.len == cell.plan.hidden);

    const gates = cell.buffers.gates;
    const recurrent: usize = @intCast(rows);
    const hidden: usize = @intCast(cell.plan.hidden);

    @memset(gates, 0);

    accumulate(T, &.{ .matrix = cell.weight, .target = gates, .vector = cell.buffers.input_row });
    bias_add(T, gates, cell.bias_weight);

    accumulate(T, &.{
        .matrix = cell.recurrence[0 .. recurrent * hidden],
        .target = gates[0..recurrent],
        .vector = cell.hidden_row,
    });

    if (cell.bias_recurrence) |bias| bias_add(T, gates[0..recurrent], bias[0..recurrent]);

    assert(gates.len == cell.plan.gates * cell.plan.hidden);
}

fn rnn_cell(comptime T: type, cell: *const CellType(T)) void {
    assert(cell.plan.gates == 1);
    assert(cell.activations.len == 1);

    const F = ComputeType(T);

    projection(T, cell, cell.plan.hidden);

    for (cell.hidden_row, cell.buffers.gates) |*result, gate| {
        result.* = cell.activations[0].activate(F, .{ .clip = cell.plan.clip, .value = gate });
    }
}

fn gru_cell(comptime T: type, cell: *const CellType(T)) void {
    assert(cell.plan.gates == 3);
    assert(cell.activations.len == 2);

    const F = ComputeType(T);
    const hidden: usize = @intCast(cell.plan.hidden);
    const gates = cell.buffers.gates;
    const extra = cell.buffers.extra;
    const clip = cell.plan.clip;

    projection(T, cell, 2 * cell.plan.hidden);

    for (gates[0 .. 2 * hidden]) |*gate| {
        gate.* = cell.activations[0].activate(F, .{ .clip = clip, .value = gate.* });
    }

    const update = gates[0..hidden];
    const reset = gates[hidden..][0..hidden];
    const candidate = gates[2 * hidden ..][0..hidden];
    const matrix = cell.recurrence[2 * hidden * hidden ..][0 .. hidden * hidden];
    const bias = if (cell.bias_recurrence) |values| values[2 * hidden ..][0..hidden] else null;

    @memset(extra, 0);

    if (cell.plan.linear_before_reset) {
        accumulate(T, &.{ .matrix = matrix, .target = extra, .vector = cell.hidden_row });
        bias_add(T, extra, bias);

        for (candidate, reset, extra) |*value, gate, part| value.* += gate * part;
    } else {
        for (cell.buffers.reset, reset, cell.hidden_row) |*value, gate, state| {
            value.* = gate * state;
        }

        accumulate(T, &.{ .matrix = matrix, .target = extra, .vector = cell.buffers.reset });
        bias_add(T, extra, bias);

        for (candidate, extra) |*value, part| value.* += part;
    }

    for (cell.hidden_row, update, candidate) |*state, gate, value| {
        const activated = cell.activations[1].activate(F, .{ .clip = clip, .value = value });

        state.* = (1.0 - gate) * activated + gate * state.*;
    }
}

fn peepholes_at(comptime T: type, cell: *const CellType(T), index: usize) [3]ComputeType(T) {
    assert(index < cell.plan.hidden);
    assert(cell.plan.gates == 4);

    const values = cell.peephole orelse return @splat(0);
    const hidden: usize = @intCast(cell.plan.hidden);

    assert(values.len == 3 * hidden);

    return .{
        @floatCast(values[index]),
        @floatCast(values[hidden + index]),
        @floatCast(values[2 * hidden + index]),
    };
}

fn lstm_cell(comptime T: type, cell: *const CellType(T)) void {
    assert(cell.plan.gates == 4);
    assert(cell.activations.len == 3);

    const F = ComputeType(T);
    const hidden: usize = @intCast(cell.plan.hidden);
    const gates = cell.buffers.gates;
    const clip = cell.plan.clip;
    const gate_function = cell.activations[0];
    const cell_function = cell.activations[1];
    const hidden_function = cell.activations[2];

    projection(T, cell, 4 * cell.plan.hidden);

    for (0..hidden) |index| {
        const peepholes = peepholes_at(T, cell, index);
        const previous = cell.cell_row[index];

        const input_gate = gate_function.activate(F, .{
            .clip = clip,
            .value = gates[index] + peepholes[0] * previous,
        });

        const forget_computed = gate_function.activate(F, .{
            .clip = clip,
            .value = gates[2 * hidden + index] + peepholes[2] * previous,
        });

        const forget_gate = if (cell.plan.input_forget) 1.0 - input_gate else forget_computed;

        const candidate = cell_function.activate(F, .{
            .clip = clip,
            .value = gates[3 * hidden + index],
        });

        const state = forget_gate * previous + input_gate * candidate;

        const output_gate = gate_function.activate(F, .{
            .clip = clip,
            .value = gates[hidden + index] + peepholes[1] * state,
        });

        cell.cell_row[index] = state;

        cell.hidden_row[index] = output_gate * hidden_function.activate(F, .{
            .clip = std.math.inf(f32),
            .value = state,
        });
    }
}

const Fixture = struct {
    buffers: BuffersType(f32),
    plan: Plan,
};

fn fixture_of(operator: Operator, storage: []f32) Fixture {
    assert(storage.len >= 16);
    assert(std.mem.findScalar(Operator, &operators, operator) != null);

    const plan: Plan = .{
        .activations = .{
            .{ .alpha = 0, .beta = 0, .kind = .sigmoid },
            .{ .alpha = 0, .beta = 0, .kind = .tanh },
            .{ .alpha = 0, .beta = 0, .kind = .tanh },
            .{ .alpha = 0, .beta = 0, .kind = .sigmoid },
            .{ .alpha = 0, .beta = 0, .kind = .tanh },
            .{ .alpha = 0, .beta = 0, .kind = .tanh },
        },
        .batch = 1,
        .batch_first = false,
        .clip = std.math.inf(f32),
        .directions = 1,
        .gates = gate_count(operator),
        .hidden = 1,
        .input_forget = false,
        .input_size = 1,
        .linear_before_reset = false,
        .operator = operator,
        .reverse = false,
        .sequence = 1,
    };

    const result: Fixture = .{
        .buffers = buffers_of(f32, &plan, storage[0..@intCast(plan.scratch_count())]),
        .plan = plan,
    };

    assert(result.buffers.gates.len == plan.gates);

    return result;
}

test "every activation name parses without regard to case" {
    for (entries) |entry| {
        var upper: [32]u8 = undefined;
        const name = std.ascii.upperString(&upper, entry.name);
        const parsed = try entry_of(name);

        try std.testing.expectEqual(entry.kind, parsed.kind);
    }

    try std.testing.expectError(error.AttributeInvalid, entry_of("Swish"));
}

test "activations match their closed forms and clip bounds the input" {
    const inf = std.math.inf(f32);
    const sigmoid: Activation = .{ .alpha = 0, .beta = 0, .kind = .sigmoid };
    const hard: Activation = .{ .alpha = 0.2, .beta = 0.5, .kind = .hard_sigmoid };
    const affine: Activation = .{ .alpha = 2, .beta = 3, .kind = .affine };
    const half = sigmoid.activate(f32, .{ .clip = inf, .value = 0 });

    try std.testing.expectApproxEqAbs(0.5, half, 1e-7);
    try std.testing.expectEqual(1.0, hard.activate(f32, .{ .clip = inf, .value = 10 }));
    try std.testing.expectEqual(0.0, hard.activate(f32, .{ .clip = inf, .value = -10 }));
    try std.testing.expectEqual(7.0, affine.activate(f32, .{ .clip = inf, .value = 2 }));
    try std.testing.expectEqual(5.0, affine.activate(f32, .{ .clip = 1, .value = 2 }));
}

test "a saturated update gate leaves the gru state unchanged" {
    var storage: [32]f32 = @splat(0);
    const fixture = fixture_of(.gru, &storage);
    const weight = [_]f32{ 0, 0.5, 0.7 };
    const recurrence = [_]f32{ 0, 0.3, -0.9 };
    const bias = [_]f32{ 100, 0, 0, 0, 0, 0 };

    fixture.buffers.hidden[0] = 0.25;
    fixture.buffers.input_row[0] = 1.5;

    const cell: CellType(f32) = .{
        .activations = fixture.plan.activations[0..2],
        .bias_recurrence = bias[3..6],
        .bias_weight = bias[0..3],
        .buffers = &fixture.buffers,
        .cell_row = fixture.buffers.cell[0..1],
        .hidden_row = fixture.buffers.hidden[0..1],
        .peephole = null,
        .plan = &fixture.plan,
        .recurrence = &recurrence,
        .weight = &weight,
    };

    gru_cell(f32, &cell);

    try std.testing.expectApproxEqAbs(0.25, fixture.buffers.hidden[0], 1e-6);
}

test "an lstm step matches the gate equations written out by hand" {
    var storage: [32]f32 = @splat(0);
    const fixture = fixture_of(.lstm, &storage);
    const weight = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
    const recurrence = [_]f32{ -0.1, 0.5, -0.2, 0.6 };
    const peephole = [_]f32{ 0.05, 0.07, 0.09 };
    const input: f32 = 0.8;
    const hidden: f32 = -0.4;
    const previous: f32 = 0.3;

    fixture.buffers.input_row[0] = input;
    fixture.buffers.hidden[0] = hidden;
    fixture.buffers.cell[0] = previous;

    const cell: CellType(f32) = .{
        .activations = fixture.plan.activations[0..3],
        .bias_recurrence = null,
        .bias_weight = null,
        .buffers = &fixture.buffers,
        .cell_row = fixture.buffers.cell[0..1],
        .hidden_row = fixture.buffers.hidden[0..1],
        .peephole = &peephole,
        .plan = &fixture.plan,
        .recurrence = &recurrence,
        .weight = &weight,
    };

    lstm_cell(f32, &cell);

    const input_gate = 1.0 / (1.0 + @exp(-(0.1 * input - 0.1 * hidden + 0.05 * previous)));
    const forget_gate = 1.0 / (1.0 + @exp(-(0.3 * input - 0.2 * hidden + 0.09 * previous)));
    const candidate = std.math.tanh(0.4 * input + 0.6 * hidden);
    const state = forget_gate * previous + input_gate * candidate;
    const output_gate = 1.0 / (1.0 + @exp(-(0.2 * input + 0.5 * hidden + 0.07 * state)));
    const expected = output_gate * std.math.tanh(state);

    try std.testing.expectApproxEqAbs(state, fixture.buffers.cell[0], 1e-6);
    try std.testing.expectApproxEqAbs(expected, fixture.buffers.hidden[0], 1e-6);
}

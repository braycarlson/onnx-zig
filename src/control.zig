const std = @import("std");

const DataType = @import("data_type.zig").DataType;
const Model = @import("model.zig");
const Operator = @import("operator.zig").Operator;
const operators = @import("operators.zig");
const Session = @import("session.zig");
const Shape = @import("shape.zig");
const Tensor = @import("tensor.zig");
const value_module = @import("value.zig");

const Error = operators.Error;
const Value = value_module.Value;
const assert = std.debug.assert;

pub const Frame = struct {
    accumulators: []Accumulator,
    batch_length: u64,
    carried: u32,
    condition: bool,
    count: u64,
    cursor: u32,
    iteration: u64,
    kind: Kind,
    owner: ?*const Session.Step,
    scope: u32,

    pub const Kind = enum {
        branch,
        call,
        loop,
        map,
        root,
        scan,
        scan_batched,
    };

    pub fn root() Frame {
        return .{
            .accumulators = &.{},
            .batch_length = 0,
            .carried = 0,
            .condition = true,
            .count = 1,
            .cursor = 0,
            .iteration = 0,
            .kind = .root,
            .owner = null,
            .scope = 0,
        };
    }
};

pub const Accumulator = struct {
    count: u32,
    values: []Value,
};

const Stack = struct {
    axis: u8,
    reverse: bool,
    values: []const Value,
};

pub const frames_max: u32 = 32;
pub const accumulator_initial: u32 = 16;

pub fn is_control(operator: Operator) bool {
    return switch (operator) {
        .conditional, .loop, .scan, .sequence_map => true,
        else => false,
    };
}

pub fn begin(session: *Session, step: *const Session.Step, depth: u32) Error!u32 {
    assert(depth > 0);

    if (step.call == null) assert(is_control(step.operator));

    if (depth == frames_max) return error.CapacityExceeded;

    const frame = &session.frames[depth];

    frame.* = .{
        .accumulators = &.{},
        .batch_length = 0,
        .carried = 0,
        .condition = true,
        .count = 0,
        .cursor = 0,
        .iteration = 0,
        .kind = .root,
        .owner = step,
        .scope = 0,
    };

    if (step.call) |scope| {
        frame.kind = .call;
        frame.scope = scope;
        frame.count = 1;
    } else switch (step.operator) {
        .conditional => try branch_begin(session, frame),
        .loop => try loop_begin(session, frame),
        .scan => {
            if (step.opset < 9) {
                try batched_begin(session, frame);
            } else {
                try scan_begin(session, frame);
            }
        },
        .sequence_map => try map_begin(session, frame),
        else => unreachable,
    }

    if (frame.count == 0) {
        try finish_owner(session, frame);

        return depth;
    }

    try iteration_bind(session, frame);

    const result = depth + 1;

    assert(result <= frames_max);

    return result;
}

pub fn callers_fill(session: *Session, depth: u32) u32 {
    assert(depth > 0);
    assert(depth <= frames_max);

    var count: u32 = 0;
    var level = depth;

    while (level > 0) : (level -= 1) {
        const frame = &session.frames[level - 1];

        if (frame.kind != .call) continue;

        const scope = &session.scopes[frame.scope];
        const function = scope.function orelse continue;

        session.callers[count] = .{
            .defaults = function.attribute_defaults,
            .node = frame.owner.?.node,
        };

        count += 1;
    }

    assert(count <= depth);

    return count;
}

pub fn finish(session: *Session, depth: u32) Error!u32 {
    assert(depth > 0);
    assert(depth <= frames_max);

    const frame = &session.frames[depth - 1];
    const parent = depth - 1;

    assert(parent < frames_max);

    if (frame.kind == .root) return parent;

    try iteration_collect(session, frame);

    frame.iteration += 1;

    if (frame.iteration < frame.count) {
        if (frame.condition) {
            frame.cursor = 0;

            try iteration_bind(session, frame);

            return depth;
        }
    }

    try finish_owner(session, frame);

    assert(parent > 0);

    return parent;
}

fn input_value(session: *const Session, step: *const Session.Step, index: u32) Value {
    assert(step.inputs.len < std.math.maxInt(u32));
    assert(index < std.math.maxInt(u16));
    assert(session.values.len > 0);

    if (index >= step.inputs.len) return .absent;

    const slot = step.inputs[index] orelse return .absent;

    return session.values[slot];
}

fn input_tensor(session: *const Session, step: *const Session.Step, index: u32) ?Tensor {
    assert(step.inputs.len < std.math.maxInt(u32));
    assert(index < std.math.maxInt(u16));
    assert(session.values.len > 0);

    return switch (input_value(session, step, index)) {
        .tensor => |tensor| tensor,
        .absent, .map, .sequence => null,
    };
}

fn output_set(session: *Session, step: *const Session.Step, index: u32, value: Value) void {
    assert(index < step.outputs.len);
    assert(session.values.len > 0);

    const slot = step.outputs[index] orelse return;

    session.values[slot] = value;
}

fn scope_of(session: *const Session, step: *const Session.Step, name: []const u8) Error!u32 {
    assert(name.len > 0);
    assert(step.node.operator.len > 0);

    const attribute = step.node.attribute(name) orelse return error.AttributeInvalid;
    const graph = attribute.graph orelse return error.AttributeInvalid;
    const result = session.model.graph_index(graph);

    assert(result < session.scopes.len);

    return result;
}

fn boolean_of(tensor: ?Tensor) Error!bool {
    if (tensor) |present| assert(present.data_type != .undefined);

    const value = tensor orelse return true;

    if (value.data_type != .bool) return error.TypeUnsupported;
    if (value.count() != 1) return error.ShapeInvalid;

    return value.items(bool)[0];
}

fn branch_begin(session: *Session, frame: *Frame) Error!void {
    assert(frame.owner != null);
    assert(frame.kind == .root);

    const step = frame.owner.?;
    const tensor = input_tensor(session, step, 0) orelse return error.InputMissing;
    const condition = try boolean_of(tensor);
    const name = if (condition) "then_branch" else "else_branch";

    frame.kind = .branch;
    frame.scope = try scope_of(session, step, name);
    frame.count = 1;
}

fn loop_begin(session: *Session, frame: *Frame) Error!void {
    assert(frame.owner != null);
    assert(frame.kind == .root);

    const step = frame.owner.?;
    const carried: u32 = @intCast(step.inputs.len -| 2);

    frame.kind = .loop;
    frame.scope = try scope_of(session, step, "body");
    frame.carried = carried;
    frame.count = std.math.maxInt(u64);
    frame.condition = try boolean_of(input_tensor(session, step, 1));

    if (input_tensor(session, step, 0)) |trip| {
        frame.count = @intCast(@max(0, (trip.integer_scalar() orelse return error.ShapeInvalid)));
    }

    if (!frame.condition) frame.count = 0;

    const scope = &session.scopes[frame.scope];

    if (scope.outputs.len < 1 + carried) return error.InputInvalid;

    try accumulators_reserve(session, frame, @intCast(scope.outputs.len - 1 - carried));
}

fn scan_begin(session: *Session, frame: *Frame) Error!void {
    assert(frame.owner != null);
    assert(frame.kind == .root);

    const step = frame.owner.?;
    const scan_inputs = try step_int(step, "num_scan_inputs");
    const scope_index = try scope_of(session, step, "body");

    if (scan_inputs <= 0) return error.AttributeInvalid;
    if (scan_inputs > step.inputs.len) return error.AttributeInvalid;

    frame.kind = .scan;
    frame.scope = scope_index;
    frame.carried = @intCast(step.inputs.len - @as(u64, @intCast(scan_inputs)));
    frame.count = try scan_length(session, frame);

    const scope = &session.scopes[scope_index];

    try accumulators_reserve(session, frame, @intCast(scope.outputs.len - frame.carried));
}

fn map_begin(session: *Session, frame: *Frame) Error!void {
    assert(frame.owner != null);
    assert(frame.kind == .root);

    const step = frame.owner.?;
    const scope_index = try scope_of(session, step, "body");

    const sequence = switch (input_value(session, step, 0)) {
        .sequence => |value| value,
        else => return error.InputInvalid,
    };

    frame.kind = .map;
    frame.scope = scope_index;
    frame.count = sequence.tensors.len;

    try accumulators_reserve(session, frame, @intCast(step.outputs.len));
}

fn step_int(step: *const Session.Step, name: []const u8) Error!i64 {
    assert(name.len > 0);
    assert(step.node.operator.len > 0);

    const attribute = step.node.attribute(name) orelse return error.AttributeInvalid;

    if (attribute.kind != .int) return error.AttributeInvalid;

    return attribute.int;
}

fn step_ints(step: *const Session.Step, name: []const u8) []const i64 {
    assert(name.len > 0);
    assert(step.node.operator.len > 0);

    const attribute = step.node.attribute(name) orelse return &.{};

    return attribute.ints;
}

fn scan_axis(step: *const Session.Step, position: u32, rank: u8) Error!u8 {
    assert(rank <= Shape.rank_max);
    assert(position < std.math.maxInt(u32));

    const axes = step_ints(step, "scan_input_axes");
    const raw: i64 = if (position < axes.len) axes[position] else 0;

    return Shape.axis_normalize(rank, raw) orelse error.AttributeInvalid;
}

fn batched_begin(session: *Session, frame: *Frame) Error!void {
    assert(frame.owner != null);
    assert(frame.kind == .root);

    const step = frame.owner.?;
    const scan_inputs: u64 = @intCast(try step_int(step, "num_scan_inputs"));
    const scope_index = try scope_of(session, step, "body");

    if (scan_inputs == 0) return error.AttributeInvalid;
    if (scan_inputs + 1 > step.inputs.len) return error.AttributeInvalid;

    const first = input_tensor(session, step, @intCast(step.inputs.len - scan_inputs)) orelse
        return error.InputMissing;

    if (first.shape.rank < 2) return error.ShapeInvalid;

    frame.kind = .scan_batched;
    frame.scope = scope_index;
    frame.carried = @intCast(step.inputs.len - 1 - scan_inputs);
    frame.batch_length = first.shape.dimensions[1];
    frame.count = first.shape.dimensions[0] * frame.batch_length;

    if (input_tensor(session, step, 0)) |lengths| try lengths_check(&lengths, frame.batch_length);

    const scope = &session.scopes[scope_index];

    try accumulators_reserve(session, frame, @intCast(scope.outputs.len));
}

fn lengths_check(lengths: *const Tensor, length: u64) Error!void {
    assert(lengths.data_type != .undefined);
    assert(length < Shape.count_max);

    if (lengths.data_type != .int32) return error.TypeUnsupported;

    for (lengths.items(i32)) |value| {
        if (value != length) return error.OperatorUnsupported;
    }
}

fn batched_bind(session: *Session, frame: *const Frame) Error!void {
    assert(frame.kind == .scan_batched);
    assert(frame.batch_length > 0);

    const step = frame.owner.?;
    const batch = @divFloor(frame.iteration, frame.batch_length);
    const time = frame.iteration % frame.batch_length;

    if (time == 0) {
        for (0..frame.carried) |index| {
            const state = input_tensor(session, step, @intCast(index + 1)) orelse
                return error.InputMissing;
            const slice = try tensor_slice(session, &state, .{ .axis = 0, .index = batch });

            bind(session, .{ .index = index, .scope = frame.scope }, .{ .tensor = slice });
        }
    }

    const directions = step_ints(step, "directions");

    for (frame.carried + 1..step.inputs.len) |index| {
        const source = input_tensor(session, step, @intCast(index)) orelse
            return error.InputMissing;
        const position = index - frame.carried - 1;
        const reverse = position < directions.len and directions[position] == 1;
        const row = try tensor_slice(session, &source, .{ .axis = 0, .index = batch });
        const step_index = if (reverse) frame.batch_length - 1 - time else time;
        const slice = try tensor_slice(session, &row, .{ .axis = 0, .index = step_index });

        bind(session, .{ .index = index - 1, .scope = frame.scope }, .{ .tensor = slice });
    }
}

fn batched_collect(session: *Session, frame: *const Frame) Error!void {
    assert(frame.kind == .scan_batched);
    assert(frame.accumulators.len >= frame.carried);

    const time = frame.iteration % frame.batch_length;

    for (0..frame.carried) |index| {
        const value = scope_output(session, frame.scope, index);

        bind(session, .{ .index = index, .scope = frame.scope }, value);

        if (time + 1 == frame.batch_length) {
            try accumulate(session, &frame.accumulators[index], value);
        }
    }

    for (frame.accumulators[frame.carried..], frame.carried..) |*accumulator, index| {
        try accumulate(session, accumulator, scope_output(session, frame.scope, index));
    }
}

fn batched_finish(session: *Session, frame: *const Frame) Error!void {
    assert(frame.kind == .scan_batched);
    assert(frame.owner != null);

    const step = frame.owner.?;
    const outputs = session.scopes[frame.scope].graph.outputs;

    for (frame.accumulators, 0..) |*accumulator, index| {
        const stack: Stack = .{
            .axis = 0,
            .reverse = false,
            .values = accumulator.values[0..accumulator.count],
        };

        const stacked = try stack_values(session, &stack, &outputs[index]);

        if (index < frame.carried) {
            output_set(session, step, @intCast(index), stacked);

            continue;
        }

        output_set(session, step, @intCast(index), try batched_shape(stacked, frame.batch_length));
    }
}

fn batched_shape(value: Value, length: u64) Error!Value {
    assert(length > 0);
    assert(length < Shape.count_max);

    const tensor = value_tensor(value) orelse return value;

    if (tensor.shape.rank == Shape.rank_max) return error.RankExceeded;
    if (tensor.shape.rank == 0) return error.ShapeInvalid;

    var shape: Shape = .{ .rank = tensor.shape.rank + 1, .dimensions = @splat(0) };

    shape.dimensions[0] = @divExact(tensor.shape.dimensions[0], length);
    shape.dimensions[1] = length;

    for (tensor.shape.slice()[1..], 2..) |dimension, axis| shape.dimensions[axis] = dimension;

    return .{ .tensor = tensor.reshaped(shape) };
}

fn scan_length(session: *const Session, frame: *const Frame) Error!u64 {
    assert(frame.kind == .scan);
    assert(frame.owner != null);

    const step = frame.owner.?;

    var result: ?u64 = null;

    for (frame.carried..step.inputs.len) |index| {
        const tensor = input_tensor(session, step, @intCast(index)) orelse
            return error.InputMissing;
        const position: u32 = @intCast(index - frame.carried);
        const axis = try scan_axis(step, position, tensor.shape.rank);
        const length = tensor.shape.dimensions[axis];

        if (result) |known| {
            if (known != length) return error.ShapeInvalid;
        }

        result = length;
    }

    return result orelse error.InputMissing;
}

fn accumulators_reserve(session: *Session, frame: *Frame, count: u32) Error!void {
    assert(count < std.math.maxInt(u16));
    assert(frame.accumulators.len == 0);

    const bytes = try session.dynamic.take(@as(u64, count) * @sizeOf(Accumulator));
    const aligned: []align(@alignOf(Accumulator)) u8 = @alignCast(bytes);
    const accumulators = std.mem.bytesAsSlice(Accumulator, aligned);

    for (accumulators) |*accumulator| {
        accumulator.* = .{ .count = 0, .values = &.{} };
    }

    frame.accumulators = accumulators;

    assert(frame.accumulators.len == count);
}

fn accumulate(session: *Session, accumulator: *Accumulator, value: Value) Error!void {
    assert(accumulator.count <= accumulator.values.len);
    assert(session.dynamic.used <= session.dynamic.buffer.len);

    if (accumulator.count == accumulator.values.len) {
        const capacity: u32 = @max(accumulator_initial, 2 * accumulator.count);
        const bytes = try session.dynamic.take(@as(u64, capacity) * @sizeOf(Value));
        const aligned: []align(@alignOf(Value)) u8 = @alignCast(bytes);
        const grown = std.mem.bytesAsSlice(Value, aligned);

        @memcpy(grown[0..accumulator.count], accumulator.values[0..accumulator.count]);

        accumulator.values = grown;
    }

    accumulator.values[accumulator.count] = value;
    accumulator.count += 1;
}

const Formal = struct {
    index: u64,
    scope: u32,
};

fn bind(session: *Session, formal: Formal, value: Value) void {
    assert(formal.scope < session.scopes.len);
    assert(formal.index < std.math.maxInt(u16));

    const inputs = session.scopes[formal.scope].inputs;

    if (formal.index >= inputs.len) return;

    session.values[inputs[@intCast(formal.index)]] = value;
}

fn scalar_tensor(session: *Session, data_type: DataType) Error!Tensor {
    assert(data_type != .undefined);
    assert(data_type != .string);

    const bytes = try session.dynamic.take(data_type.size());

    return .{ .data_type = data_type, .shape = Shape.scalar, .bytes = bytes };
}

fn iteration_bind(session: *Session, frame: *Frame) Error!void {
    assert(frame.owner != null);
    assert(frame.iteration < frame.count);

    switch (frame.kind) {
        .branch => {},
        .call => {
            const step = frame.owner.?;

            for (0..step.inputs.len) |index| {
                const value = input_value(session, step, @intCast(index));

                bind(session, .{ .index = index, .scope = frame.scope }, value);
            }
        },
        .loop => try loop_bind(session, frame),
        .scan => try scan_bind(session, frame),
        .scan_batched => try batched_bind(session, frame),
        .map => try map_bind(session, frame),
        .root => unreachable,
    }
}

fn loop_bind(session: *Session, frame: *const Frame) Error!void {
    assert(frame.kind == .loop);
    assert(frame.owner != null);

    const iteration = try scalar_tensor(session, .int64);
    const condition = try scalar_tensor(session, .bool);

    iteration.items(i64)[0] = @intCast(frame.iteration);
    condition.items(bool)[0] = frame.condition;

    bind(session, .{ .index = 0, .scope = frame.scope }, .{ .tensor = iteration });
    bind(session, .{ .index = 1, .scope = frame.scope }, .{ .tensor = condition });

    if (frame.iteration > 0) return;

    const step = frame.owner.?;

    for (0..frame.carried) |index| {
        const value = input_value(session, step, @intCast(index + 2));

        bind(session, .{ .index = index + 2, .scope = frame.scope }, value);
    }
}

fn scan_bind(session: *Session, frame: *const Frame) Error!void {
    assert(frame.kind == .scan);
    assert(frame.owner != null);

    const step = frame.owner.?;

    if (frame.iteration == 0) {
        for (0..frame.carried) |index| {
            const value = input_value(session, step, @intCast(index));

            bind(session, .{ .index = index, .scope = frame.scope }, value);
        }
    }

    for (frame.carried..step.inputs.len) |index| {
        const source = input_tensor(session, step, @intCast(index)) orelse
            return error.InputMissing;
        const position: u32 = @intCast(index - frame.carried);
        const axis = try scan_axis(step, position, source.shape.rank);
        const directions = step_ints(step, "scan_input_directions");
        const reverse = position < directions.len and directions[position] == 1;
        const slice_index = if (reverse) frame.count - 1 - frame.iteration else frame.iteration;
        const slice = try tensor_slice(session, &source, .{ .axis = axis, .index = slice_index });

        bind(session, .{ .index = index, .scope = frame.scope }, .{ .tensor = slice });
    }
}

const Selection = struct {
    axis: u8,
    index: u64,
};

fn tensor_slice(session: *Session, source: *const Tensor, selection: Selection) Error!Tensor {
    assert(selection.axis < source.shape.rank);
    assert(selection.index < source.shape.dimensions[selection.axis]);

    var shape: Shape = .{ .rank = source.shape.rank - 1, .dimensions = @splat(0) };

    for (source.shape.slice(), 0..) |dimension, axis| {
        if (axis < selection.axis) shape.dimensions[axis] = dimension;
        if (axis > selection.axis) shape.dimensions[axis - 1] = dimension;
    }

    const size = source.data_type.size();
    const bytes = try session.dynamic.take(shape.count() * size);
    const result: Tensor = .{ .data_type = source.data_type, .shape = shape, .bytes = bytes };
    const block = block_of(&source.shape, selection.axis);
    const piece = block.inner * size;

    for (0..@intCast(block.outer)) |outer| {
        const from = (outer * source.shape.dimensions[selection.axis] + selection.index) * piece;

        @memcpy(
            result.bytes[@intCast(outer * piece)..][0..@intCast(piece)],
            source.bytes[@intCast(from)..][0..@intCast(piece)],
        );
    }

    return result;
}

const Block = struct {
    inner: u64,
    outer: u64,
};

fn block_of(shape: *const Shape, axis: u8) Block {
    assert(axis < shape.rank);
    assert(shape.rank <= Shape.rank_max);

    var result: Block = .{ .inner = 1, .outer = 1 };

    for (shape.slice()[0..axis]) |dimension| result.outer *= dimension;
    for (shape.slice()[axis + 1 ..]) |dimension| result.inner *= dimension;

    return result;
}

fn map_bind(session: *Session, frame: *const Frame) Error!void {
    assert(frame.kind == .map);
    assert(frame.owner != null);

    const step = frame.owner.?;

    for (0..step.inputs.len) |index| {
        const value = input_value(session, step, @intCast(index));

        const bound: Value = switch (value) {
            .sequence => |sequence| element: {
                if (frame.iteration >= sequence.tensors.len) return error.ShapeInvalid;

                break :element .{ .tensor = sequence.tensors[@intCast(frame.iteration)] };
            },
            .tensor, .absent, .map => value,
        };

        bind(session, .{ .index = index, .scope = frame.scope }, bound);
    }
}

fn scope_output(session: *const Session, scope: u32, index: u64) Value {
    assert(scope < session.scopes.len);
    assert(index < session.scopes[scope].outputs.len);

    return session.values[session.scopes[scope].outputs[@intCast(index)]];
}

fn iteration_collect(session: *Session, frame: *Frame) Error!void {
    assert(frame.owner != null);
    assert(frame.kind != .root);

    switch (frame.kind) {
        .branch, .call => {},
        .loop => {
            const condition = scope_output(session, frame.scope, 0);

            frame.condition = try boolean_of(value_tensor(condition));

            try carried_collect(session, frame, .{ .formal = 2, .output = 1 });
        },
        .scan => try carried_collect(session, frame, .{ .formal = 0, .output = 0 }),
        .scan_batched => try batched_collect(session, frame),
        .map => try carried_collect(session, frame, .{ .formal = 0, .output = 0 }),
        .root => unreachable,
    }
}

const Offsets = struct {
    formal: u32,
    output: u32,
};

fn carried_collect(session: *Session, frame: *const Frame, offsets: Offsets) Error!void {
    assert(frame.owner != null);
    assert(offsets.output <= offsets.formal);

    for (0..frame.carried) |index| {
        const value = scope_output(session, frame.scope, offsets.output + index);

        bind(session, .{ .index = offsets.formal + index, .scope = frame.scope }, value);
    }

    for (frame.accumulators, 0..) |*accumulator, index| {
        const value = scope_output(session, frame.scope, offsets.output + frame.carried + index);

        try accumulate(session, accumulator, value);
    }
}

fn value_tensor(value: Value) ?Tensor {
    return switch (value) {
        .tensor => |tensor| tensor,
        .absent, .map, .sequence => null,
    };
}

fn finish_owner(session: *Session, frame: *const Frame) Error!void {
    assert(frame.owner != null);
    assert(frame.kind != .root);

    const step = frame.owner.?;

    switch (frame.kind) {
        .branch, .call => for (0..step.outputs.len) |index| {
            output_set(session, step, @intCast(index), scope_output(session, frame.scope, index));
        },
        .loop => try loop_finish(session, frame),
        .scan => try scan_finish(session, frame),
        .scan_batched => try batched_finish(session, frame),
        .map => try map_finish(session, frame),
        .root => unreachable,
    }
}

fn loop_finish(session: *Session, frame: *const Frame) Error!void {
    assert(frame.kind == .loop);
    assert(frame.owner != null);

    const step = frame.owner.?;

    for (0..frame.carried) |index| {
        const value = if (frame.iteration == 0)
            input_value(session, step, @intCast(index + 2))
        else
            session.values[session.scopes[frame.scope].inputs[index + 2]];

        output_set(session, step, @intCast(index), value);
    }

    for (frame.accumulators, 0..) |*accumulator, index| {
        const declaration = &session.scopes[frame.scope].graph.outputs[1 + frame.carried + index];

        const stack: Stack = .{
            .axis = 0,
            .reverse = false,
            .values = accumulator.values[0..accumulator.count],
        };

        const stacked = try stack_values(session, &stack, declaration);

        output_set(session, step, @intCast(frame.carried + index), stacked);
    }
}

fn scan_finish(session: *Session, frame: *const Frame) Error!void {
    assert(frame.kind == .scan);
    assert(frame.owner != null);

    const step = frame.owner.?;

    for (0..frame.carried) |index| {
        const value = if (frame.iteration == 0)
            input_value(session, step, @intCast(index))
        else
            session.values[session.scopes[frame.scope].inputs[index]];

        output_set(session, step, @intCast(index), value);
    }

    const axes = step_ints(step, "scan_output_axes");
    const directions = step_ints(step, "scan_output_directions");

    for (frame.accumulators, 0..) |*accumulator, index| {
        const declaration = &session.scopes[frame.scope].graph.outputs[frame.carried + index];
        const values = accumulator.values[0..accumulator.count];
        const rank = try stacked_rank(values);
        const raw: i64 = if (index < axes.len) axes[index] else 0;
        const axis = Shape.axis_normalize(rank, raw) orelse return error.AttributeInvalid;
        const reverse = index < directions.len and directions[index] == 1;
        const stack: Stack = .{ .axis = axis, .reverse = reverse, .values = values };
        const stacked = try stack_values(session, &stack, declaration);

        output_set(session, step, @intCast(frame.carried + index), stacked);
    }
}

fn map_finish(session: *Session, frame: *const Frame) Error!void {
    assert(frame.kind == .map);
    assert(frame.owner != null);

    const step = frame.owner.?;

    for (frame.accumulators, 0..) |*accumulator, index| {
        const bytes = try session.dynamic.take(@as(u64, accumulator.count) * @sizeOf(Tensor));
        const aligned: []align(@alignOf(Tensor)) u8 = @alignCast(bytes);
        const tensors = std.mem.bytesAsSlice(Tensor, aligned);

        for (tensors, accumulator.values[0..accumulator.count]) |*target, value| {
            target.* = value_tensor(value) orelse return error.TypeUnsupported;
        }

        const declaration = &session.scopes[frame.scope].graph.outputs[index];
        const declared = declaration.type.element orelse &declaration.type;
        const fallback: DataType = if (declared.element_type == .undefined)
            .float
        else
            declared.element_type;
        const element_type: DataType = if (tensors.len > 0) tensors[0].data_type else fallback;
        const sequence: value_module.Sequence = .of_tensors(element_type, tensors);

        output_set(session, step, @intCast(index), .{ .sequence = sequence });
    }
}

fn stacked_rank(values: []const Value) Error!u8 {
    assert(values.len < std.math.maxInt(u32));

    if (values.len == 0) return 1;

    const first = value_tensor(values[0]) orelse return error.TypeUnsupported;
    const result = first.shape.rank + 1;

    assert(result <= Shape.rank_max + 1);

    return result;
}

fn stack_values(
    session: *Session,
    stack: *const Stack,
    declaration: *const Model.ValueInfo,
) Error!Value {
    assert(stack.values.len < std.math.maxInt(u32));
    assert(declaration.name.len > 0);

    if (stack.values.len == 0) return empty_stack(session, declaration);

    const first = value_tensor(stack.values[0]) orelse return error.TypeUnsupported;

    if (first.shape.rank == Shape.rank_max) return error.RankExceeded;
    if (stack.axis > first.shape.rank) return error.AttributeInvalid;

    var shape: Shape = .{ .rank = first.shape.rank + 1, .dimensions = @splat(0) };

    for (0..shape.rank) |axis| {
        if (axis < stack.axis) shape.dimensions[axis] = first.shape.dimensions[axis];
        if (axis == stack.axis) shape.dimensions[axis] = stack.values.len;
        if (axis > stack.axis) shape.dimensions[axis] = first.shape.dimensions[axis - 1];
    }

    const size = first.data_type.size();
    const bytes = try session.dynamic.take(shape.count() * size);
    const result: Tensor = .{ .data_type = first.data_type, .shape = shape, .bytes = bytes };
    const block = block_of(&shape, stack.axis);
    const piece = block.inner * size;

    for (stack.values, 0..) |value, position| {
        const tensor = value_tensor(value) orelse return error.TypeUnsupported;

        if (!tensor.shape.equal(first.shape.slice())) return error.ShapeInvalid;

        const index = if (stack.reverse) stack.values.len - 1 - position else position;

        for (0..@intCast(block.outer)) |outer| {
            const target = (outer * stack.values.len + index) * piece;

            @memcpy(
                result.bytes[@intCast(target)..][0..@intCast(piece)],
                tensor.bytes[@intCast(outer * piece)..][0..@intCast(piece)],
            );
        }
    }

    return .{ .tensor = result };
}

fn empty_stack(session: *Session, declaration: *const Model.ValueInfo) Error!Value {
    assert(declaration.name.len > 0);
    assert(session.dynamic.used <= session.dynamic.buffer.len);

    const element_type = declaration.type.element_type;

    if (element_type == .undefined) return .absent;

    var shape: Shape = .{ .rank = 1, .dimensions = @splat(0) };

    if (declaration.type.shape) |dimensions| {
        if (dimensions.len > 0) {
            shape.rank = @intCast(dimensions.len);

            for (dimensions[1..], 1..) |dimension, axis| {
                shape.dimensions[axis] = @intCast(@max(0, dimension.value orelse 0));
            }
        }
    }

    return .{ .tensor = .{ .data_type = element_type, .shape = shape, .bytes = &.{} } };
}

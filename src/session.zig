const std = @import("std");

const DataType = @import("data_type.zig").DataType;
const Model = @import("model.zig");
const operator_module = @import("operator.zig");
const operators = @import("operators.zig");
const Planner = @import("planner.zig");
const Region = @import("region.zig");
const Shape = @import("shape.zig");
const Tensor = @import("tensor.zig");
const value_module = @import("value.zig");

const control = @import("control.zig");

const Allocator = std.mem.Allocator;
const Operator = operator_module.Operator;
const Value = value_module.Value;
const assert = std.debug.assert;

const Session = @This();

activation: []align(Tensor.alignment_bytes) u8,
arena: std.heap.ArenaAllocator,
bound: []Value,
callers: []operators.Caller,
callers_used: u32,
constants: Region,
diagnostic: Diagnostic,
dynamic: Region,
edges: []?u32,
edges_used: u32,
frames: []control.Frame,
inputs: []u32,
inputs_used: u32,
model: *const Model,
operands: []operators.Operand,
planning: u32,
results: []operators.Output,
scratch: []align(Tensor.alignment_bytes) u8,
scratch_bytes: u64,
scopes: []Scope,
slots: []Slot,
slots_used: u32,
step_inputs: []Value,
step_outputs: []Value,
steps: []Step,
steps_max: u64,
steps_used: u32,
values: []Value,

pub const InitError = Model.Error || operators.Error || Allocator.Error || error{
    GraphInvalid,
    InputShapeUnknown,
    OpsetMissing,
};

pub const RunError = operators.Error;

pub const Options = struct {
    constant_bytes: u64,
    dynamic_bytes: u64,
    inputs: []const Input,
    scratch_bytes: u64,
    steps_max: u64,

    pub const default: Options = .{
        .constant_bytes = 64 << 20,
        .dynamic_bytes = 64 << 20,
        .inputs = &.{},
        .scratch_bytes = 16 << 20,
        .steps_max = 1 << 32,
    };
};

pub const Input = struct {
    name: []const u8,
    shape: Shape,
};

pub const Diagnostic = struct {
    node: ?u32,
    operator: []const u8,
    value: []const u8,

    pub const empty: Diagnostic = .{ .node = null, .operator = "", .value = "" };
};

const Slot = struct {
    data_type: DataType,
    kind: Kind,
    name: []const u8,
    offset: u64,
    shape: Shape,
    tensor: ?Tensor,

    const Kind = enum {
        bound,
        constant,
        deferred,
        input,
        planned,
    };
};

pub const Scope = struct {
    function: ?*const Model.Function,
    graph: *const Model.Graph,
    inputs: []u32,
    names: std.StringHashMapUnmanaged(u32),
    outputs: []u32,
    parent: ?u32,
    planned: bool,
    steps: []Step,

    pub const Source = union(enum) {
        function: *const Model.Function,
        graph: *const Model.Graph,
    };

    fn reserve(scope: *Scope, allocator: Allocator, source: Source) InitError!void {
        assert(@intFromPtr(scope) != 0);
        assert(source == .graph or source.function.nodes.len < slots_max);

        const graph = switch (source) {
            .graph => |graph| graph,
            .function => |function| graph: {
                const synthetic = try allocator.create(Model.Graph);
                const formals = try allocator.alloc(Model.ValueInfo, function.inputs.len);
                const results = try allocator.alloc(Model.ValueInfo, function.outputs.len);

                for (formals, function.inputs) |*target, name| {
                    target.* = .{ .name = name, .type = .unknown };
                }

                for (results, function.outputs) |*target, name| {
                    target.* = .{ .name = name, .type = .unknown };
                }

                synthetic.* = .{
                    .initializers = &.{},
                    .inputs = formals,
                    .name = function.name,
                    .nodes = function.nodes,
                    .outputs = results,
                    .value_infos = &.{},
                };

                break :graph synthetic;
            },
        };

        const declared = graph.initializers.len + graph.inputs.len;

        scope.* = .{
            .function = if (source == .function) source.function else null,
            .graph = graph,
            .inputs = try allocator.alloc(u32, graph.inputs.len),
            .names = .empty,
            .outputs = try allocator.alloc(u32, graph.outputs.len),
            .parent = null,
            .planned = false,
            .steps = &.{},
        };

        try scope.names.ensureTotalCapacity(allocator, @intCast(declared + outputs_of(graph)));
    }
};

pub const Step = struct {
    call: ?u32,
    inputs: []const ?u32,
    node: *const Model.Node,
    operator: Operator,
    opset: i64,
    outputs: []const ?u32,
    scratch_bytes: u64,
    state: State,

    const State = enum {
        deferred,
        folded,
        planned,
    };
};

const Counts = struct {
    arity_max: u32,
    edges: u32,
    inputs: u32,
    slots: u32,
    steps: u32,
};

pub const InputKind = enum {
    tensor,
    value,
};

pub const slots_max: u32 = 1 << 24;

pub fn init(
    session: *Session,
    allocator: Allocator,
    model: *const Model,
    options: *const Options,
) InitError!void {
    assert(options.dynamic_bytes <= Tensor.bytes_max);
    assert(options.constant_bytes <= Tensor.bytes_max);

    const counts = counts_of(model);

    if (counts.slots > slots_max) return error.GraphInvalid;

    session.arena = .init(allocator);
    errdefer session.arena.deinit();

    session.model = model;
    session.diagnostic = .empty;
    session.callers_used = 0;

    try session.reserve(session.arena.allocator(), &counts, options);
    try session.plan(options);
    try session.setup(session.arena.allocator(), options);

    assert(session.slots_used <= session.slots.len);
    assert(session.steps_used <= session.steps.len);
}

pub fn deinit(session: *Session) void {
    assert(session.slots_used <= session.slots.len);

    session.arena.deinit();
    session.* = undefined;
}

pub fn input_count(session: *const Session) u32 {
    assert(session.inputs_used <= session.inputs.len);

    return session.inputs_used;
}

pub fn input_kind(session: *const Session, index: u32) InputKind {
    assert(index < session.inputs_used);

    const slot = &session.slots[session.inputs[index]];

    return switch (slot.kind) {
        .input => .tensor,
        .bound => .value,
        .constant, .deferred, .planned => unreachable,
    };
}

pub fn input(session: *Session, index: u32) *Tensor {
    assert(index < session.inputs_used);

    const slot = &session.slots[session.inputs[index]];

    assert(slot.kind == .input);

    return &slot.tensor.?;
}

pub fn input_bind(session: *Session, index: u32, value: Value) void {
    assert(index < session.inputs_used);
    assert(session.slots[session.inputs[index]].kind == .bound);

    session.bound[index] = value;
}

pub fn input_name(session: *const Session, index: u32) []const u8 {
    assert(index < session.inputs_used);

    const result = session.slots[session.inputs[index]].name;

    assert(result.len > 0);

    return result;
}

pub fn output(session: *const Session, index: u32) *const Value {
    assert(index < session.scopes[0].outputs.len);
    assert(session.values.len == session.slots_used);

    return &session.values[session.scopes[0].outputs[index]];
}

pub fn run(session: *Session) RunError!void {
    assert(session.values.len == session.slots_used);
    assert(session.frames.len == control.frames_max);

    session.dynamic.reset();

    for (session.slots[0..session.slots_used], session.values) |*slot, *value| {
        value.* = switch (slot.kind) {
            .constant, .input, .planned => .{ .tensor = slot.tensor.? },
            .bound, .deferred => .absent,
        };
    }

    for (session.inputs[0..session.inputs_used], session.bound) |slot, value| {
        if (session.slots[slot].kind == .bound) session.values[slot] = value;
    }

    session.frames[0] = control.Frame.root();

    var depth: u32 = 1;
    var executed: u64 = 0;

    while (depth > 0) : (executed += 1) {
        if (executed == session.steps_max) return error.CapacityExceeded;

        depth = try session.run_next(depth);
    }

    session.diagnostic = .empty;
}

fn run_next(session: *Session, depth: u32) RunError!u32 {
    assert(depth > 0);
    assert(depth <= control.frames_max);

    const frame = &session.frames[depth - 1];
    const scope = &session.scopes[frame.scope];

    if (frame.cursor == scope.steps.len) return control.finish(session, depth);

    const step = &scope.steps[frame.cursor];

    frame.cursor += 1;

    if (step.state == .folded) return depth;

    session.diagnostic = .{ .node = frame.cursor - 1, .operator = step.node.operator, .value = "" };

    if (step.call != null) return control.begin(session, step, depth);
    if (control.is_control(step.operator)) return control.begin(session, step, depth);

    session.callers_used = control.callers_fill(session, depth);

    try session.run_step(step);

    return depth;
}

fn run_step(session: *Session, step: *const Step) RunError!void {
    assert(step.state != .folded);
    assert(step.inputs.len <= session.step_inputs.len);

    const inputs = session.step_inputs[0..step.inputs.len];
    const outputs = session.step_outputs[0..step.outputs.len];

    for (inputs, step.inputs) |*target, slot| {
        target.* = if (slot) |index| session.values[index] else .absent;
    }

    var context: operators.Context = .{
        .callers = session.callers[0..session.callers_used],
        .node = step.node,
        .opset = step.opset,
        .region = &session.dynamic,
        .scratch = session.scratch,
        .scratch_bytes = 0,
    };

    switch (step.state) {
        .deferred => try session.run_infer(step, &context),
        .planned => for (outputs, step.outputs) |*target, slot| {
            target.* = if (slot) |index| session.values[index] else .absent;
        },
        .folded => unreachable,
    }

    try operators.execute(step.operator, &context, inputs, outputs);

    for (outputs, step.outputs) |value, slot| {
        if (slot) |index| session.values[index] = value;
    }
}

fn run_infer(session: *Session, step: *const Step, context: *operators.Context) RunError!void {
    assert(step.state == .deferred);
    assert(step.outputs.len <= session.results.len);

    const operands = session.operands[0..step.inputs.len];
    const results = session.results[0..step.outputs.len];
    const outputs = session.step_outputs[0..step.outputs.len];

    for (operands, session.step_inputs[0..step.inputs.len]) |*operand, *value| {
        operand.* = .of_value(value);
    }

    for (results) |*result| result.* = .unset;

    try operators.infer(step.operator, context, operands, results);

    if (context.scratch_bytes > session.scratch.len) return error.CapacityExceeded;

    for (outputs, results, step.outputs) |*target, *result, slot| {
        target.* = .absent;

        if (slot == null) continue;

        target.* = switch (result.kind) {
            .absent => .absent,
            .sequence => .{ .sequence = .of_tensors(result.data_type, &.{}) },
            .map => .absent,
            .tensor => .{ .tensor = try region_tensor(&session.dynamic, result) },
        };
    }
}

fn region_tensor(region: *Region, result: *const operators.Output) operators.Error!Tensor {
    assert(result.kind == .tensor);
    assert(result.data_type != .undefined);

    const count = try result.shape.count_checked();
    const bytes = try region.take(@intCast(count * result.data_type.size()));

    @memset(bytes, 0);

    if (result.data_type == .string) @memset(std.mem.bytesAsSlice([]const u8, bytes), "");

    return .{ .data_type = result.data_type, .shape = result.shape, .bytes = bytes };
}

fn counts_of(model: *const Model) Counts {
    assert(model.graphs.len > 0);
    assert(model.graph.inputs.len < slots_max);

    var result: Counts = .{
        .arity_max = 1,
        .edges = 0,
        .inputs = @intCast(model.graph.inputs.len),
        .slots = 0,
        .steps = 0,
    };

    for (model.graphs) |*graph| {
        result.slots += @intCast(graph.initializers.len + graph.inputs.len);

        counts_nodes(&result, graph.nodes);
    }

    for (model.functions) |*function| {
        result.slots += @intCast(function.inputs.len);

        counts_nodes(&result, function.nodes);
    }

    assert(result.slots >= result.inputs);

    return result;
}

fn counts_nodes(counts: *Counts, nodes: []const Model.Node) void {
    assert(nodes.len < slots_max);
    assert(counts.slots < slots_max);

    counts.steps += @intCast(nodes.len);

    for (nodes) |*node| {
        const arity: u32 = @intCast(@max(node.inputs.len, node.outputs.len));

        counts.arity_max = @max(counts.arity_max, arity);
        counts.edges += @intCast(node.inputs.len + node.outputs.len);
        counts.slots += @intCast(node.outputs.len);
    }
}

fn reserve(
    session: *Session,
    allocator: Allocator,
    counts: *const Counts,
    options: *const Options,
) InitError!void {
    assert(counts.arity_max > 0);
    assert(options.scratch_bytes <= Tensor.bytes_max);
    assert(counts.slots < slots_max);

    session.slots = try allocator.alloc(Slot, counts.slots);
    session.slots_used = 0;
    session.steps = try allocator.alloc(Step, counts.steps);
    session.steps_used = 0;
    session.steps_max = options.steps_max;
    session.frames = try allocator.alloc(control.Frame, control.frames_max);
    session.callers = try allocator.alloc(operators.Caller, control.frames_max);
    const scopes_count = session.model.graphs.len + session.model.functions.len;

    session.scopes = try allocator.alloc(Scope, scopes_count);
    session.planning = 0;

    for (session.scopes[0..session.model.graphs.len], session.model.graphs) |*scope, *graph| {
        try scope.reserve(allocator, .{ .graph = graph });
    }

    const function_scopes = session.scopes[session.model.graphs.len..];

    for (function_scopes, session.model.functions) |*scope, *function| {
        try scope.reserve(allocator, .{ .function = function });
    }

    session.edges = try allocator.alloc(?u32, counts.edges);
    session.edges_used = 0;
    session.inputs = try allocator.alloc(u32, counts.inputs);
    session.inputs_used = 0;
    session.bound = try allocator.alloc(Value, counts.inputs);

    @memset(session.bound, .absent);

    session.operands = try allocator.alloc(operators.Operand, counts.arity_max);
    session.results = try allocator.alloc(operators.Output, counts.arity_max);
    session.step_inputs = try allocator.alloc(Value, counts.arity_max);
    session.step_outputs = try allocator.alloc(Value, counts.arity_max);

    const alignment = Tensor.alignment_bytes;
    const constant_bytes = std.mem.alignForward(u64, options.constant_bytes, alignment);
    const scratch_bytes = std.mem.alignForward(u64, options.scratch_bytes, alignment);

    const constants = try allocator.alignedAlloc(u8, Tensor.alignment, @intCast(constant_bytes));

    session.constants = .of(constants);
    session.scratch = try allocator.alignedAlloc(u8, Tensor.alignment, @intCast(scratch_bytes));
    session.scratch_bytes = 0;
}

fn setup(session: *Session, allocator: Allocator, options: *const Options) InitError!void {
    assert(session.slots_used <= session.slots.len);
    assert(options.dynamic_bytes <= Tensor.bytes_max);
    assert(session.scratch_bytes <= Tensor.bytes_max);

    const lifetimes = try allocator.alloc(u32, session.slots_used);
    const blocks = try allocator.alloc(Planner.Block, session.slots_used + 1);
    const total = session.memory_plan(lifetimes, blocks);

    if (total > Tensor.bytes_max) return error.TensorTooLarge;

    session.activation = try allocator.alignedAlloc(u8, Tensor.alignment, @intCast(total));
    session.values = try allocator.alloc(Value, session.slots_used);

    @memset(session.values, .absent);

    const deferred = steps_deferred(session.steps[0..session.steps_used]);
    const textual = slots_textual(session.slots[0..session.slots_used]);
    const dynamic_needed = deferred or textual;
    const dynamic_requested: u64 = if (dynamic_needed) options.dynamic_bytes else 0;
    const dynamic_bytes = std.mem.alignForward(u64, dynamic_requested, Tensor.alignment_bytes);

    const dynamic = try allocator.alignedAlloc(u8, Tensor.alignment, @intCast(dynamic_bytes));

    session.dynamic = .of(dynamic);

    if (session.scratch_bytes > session.scratch.len) {
        const alignment = Tensor.alignment_bytes;
        const scratch_bytes = std.mem.alignForward(u64, session.scratch_bytes, alignment);

        session.scratch = try allocator.alignedAlloc(u8, Tensor.alignment, @intCast(scratch_bytes));
    }

    activation_assign(session.slots[0..session.slots_used], session.activation);
}

fn steps_deferred(steps: []const Step) bool {
    assert(steps.len < slots_max);

    for (steps) |*step| {
        if (step.state == .deferred) return true;
    }

    return false;
}

fn slots_textual(slots: []const Slot) bool {
    assert(slots.len < slots_max);

    for (slots) |*slot| {
        if (slot.data_type == .string) return true;
    }

    return false;
}

const persistent: u32 = std.math.maxInt(u32);

fn memory_plan(session: *Session, lifetimes: []u32, blocks: []Planner.Block) u64 {
    assert(lifetimes.len == session.slots_used);
    assert(blocks.len > session.slots_used);

    session.lifetimes_fill(lifetimes);

    var planner: Planner = .of(blocks);

    for (session.slots[0..session.slots_used]) |*slot| {
        if (slot.kind == .input) slot.offset = planner.take(slot_size(slot));
    }

    for (session.scopes[0].steps, 0..) |*step, index| {
        const position: u32 = @intCast(index);

        for (step.outputs) |produced| {
            const slot = produced orelse continue;

            if (session.slots[slot].kind != .planned) continue;

            session.slots[slot].offset = planner.take(slot_size(&session.slots[slot]));
        }

        session.release(&planner, lifetimes, step.inputs, position);
        session.release(&planner, lifetimes, step.outputs, position);
    }

    const result = std.mem.alignForward(u64, planner.high, Tensor.alignment_bytes);

    assert(result >= planner.extent);

    return result;
}

fn slot_size(slot: *const Slot) u64 {
    assert(slot.data_type != .undefined);
    assert(slot.shape.rank <= Shape.rank_max);

    return slot.shape.count() * slot.data_type.size();
}

fn release(
    session: *Session,
    planner: *Planner,
    lifetimes: []u32,
    slots: []const ?u32,
    position: u32,
) void {
    assert(lifetimes.len == session.slots_used);
    assert(position < persistent);
    assert(slots.len < slots_max);

    for (slots) |entry| {
        const slot = entry orelse continue;

        if (lifetimes[slot] != position) continue;
        if (!slot_buffered(&session.slots[slot])) continue;

        const size = slot_size(&session.slots[slot]);

        planner.give(.{ .offset = session.slots[slot].offset, .size = size });
        lifetimes[slot] = persistent;
    }
}

fn lifetimes_fill(session: *const Session, lifetimes: []u32) void {
    assert(lifetimes.len == session.slots_used);
    assert(session.scopes.len > 0);

    @memset(lifetimes, 0);

    for (session.scopes[0].steps, 0..) |*step, index| {
        for (step.inputs) |entry| {
            const slot = entry orelse continue;

            lifetimes[slot] = @max(lifetimes[slot], @as(u32, @intCast(index)));
        }

        for (step.outputs) |entry| {
            const slot = entry orelse continue;

            lifetimes[slot] = @max(lifetimes[slot], @as(u32, @intCast(index)));
        }
    }

    for (session.scopes[1..]) |*scope| {
        for (scope.steps) |*step| {
            for (step.inputs) |entry| {
                if (entry) |slot| lifetimes[slot] = persistent;
            }
        }

        for (scope.outputs) |slot| lifetimes[slot] = persistent;
    }

    for (session.scopes[0].outputs) |slot| lifetimes[slot] = persistent;

    for (session.slots[0..session.slots_used], lifetimes) |*slot, *lifetime| {
        if (slot.kind == .input) lifetime.* = persistent;
    }
}

fn slot_buffered(slot: *const Slot) bool {
    assert(slot.name.len > 0);

    return switch (slot.kind) {
        .planned, .input => true,
        .bound, .constant, .deferred => false,
    };
}

fn activation_assign(slots: []Slot, activation: []align(Tensor.alignment_bytes) u8) void {
    assert(slots.len < slots_max);
    assert(activation.len % Tensor.alignment_bytes == 0);

    @memset(activation, 0);

    for (slots) |*slot| {
        if (!slot_buffered(slot)) continue;

        const size = slot_size(slot);

        assert(slot.offset + size <= activation.len);

        const chosen = activation[@intCast(slot.offset)..][0..@intCast(size)];
        const bytes: []align(Tensor.alignment_bytes) u8 = @alignCast(chosen);

        slot.tensor = .{ .data_type = slot.data_type, .shape = slot.shape, .bytes = bytes };
    }
}

fn outputs_of(graph: *const Model.Graph) u64 {
    assert(graph.nodes.len < slots_max);

    var result: u64 = 0;

    for (graph.nodes) |*node| result += node.outputs.len;

    assert(result <= slots_max);

    return result;
}

fn plan(session: *Session, options: *const Options) InitError!void {
    assert(session.slots_used == 0);
    assert(options.inputs.len < slots_max);
    assert(session.edges_used == 0);

    try session.plan_scope(0, options);

    var pass: u32 = 0;

    while (pass < session.scopes.len) : (pass += 1) {
        const planned = try session.plan_reachable(options);

        if (planned == 0) break;
    }

    session.diagnostic = .empty;
    session.planning = 0;
}

fn plan_reachable(session: *Session, options: *const Options) InitError!u32 {
    assert(session.scopes.len > 0);
    assert(options.inputs.len < slots_max);
    assert(session.scopes[0].planned);

    var result: u32 = 0;

    for (session.scopes, 0..) |*scope, index| {
        if (scope.planned) continue;
        if (scope.parent == null) continue;

        try session.plan_scope(@intCast(index), options);

        result += 1;
    }

    assert(result < session.scopes.len);

    return result;
}

fn plan_scope(session: *Session, index: u32, options: *const Options) InitError!void {
    assert(index < session.scopes.len);
    assert(options.inputs.len < slots_max);
    assert(session.steps_used <= session.steps.len);

    const scope = &session.scopes[index];
    const graph = scope.graph;

    assert(!scope.planned);

    scope.planned = true;
    session.planning = index;
    scope.steps = session.steps[session.steps_used..][0..graph.nodes.len];
    session.steps_used += @intCast(graph.nodes.len);

    try names_check(graph);

    for (graph.initializers) |*initializer| {
        const slot = try session.slot_add(initializer.name);

        session.slots[slot] = .{
            .data_type = initializer.tensor.data_type,
            .kind = .constant,
            .name = initializer.name,
            .offset = 0,
            .shape = initializer.tensor.shape,
            .tensor = initializer.tensor,
        };
    }

    try session.plan_formals(scope, options);

    for (graph.nodes, scope.steps) |*node, *step| {
        session.diagnostic = .{ .node = null, .operator = node.operator, .value = node.name };

        try session.plan_step(node, step);
    }

    for (graph.outputs, scope.outputs) |*declaration, *target| {
        session.diagnostic = .{ .node = null, .operator = "", .value = declaration.name };

        target.* = session.name_find(declaration.name) orelse return error.GraphInvalid;
    }
}

fn names_check(graph: *const Model.Graph) InitError!void {
    assert(graph.nodes.len < slots_max);
    assert(graph.inputs.len < slots_max);

    for (graph.initializers) |*initializer| {
        if (initializer.name.len == 0) return error.GraphInvalid;
    }

    for (graph.inputs) |*declaration| {
        if (declaration.name.len == 0) return error.GraphInvalid;
    }

    for (graph.outputs) |*declaration| {
        if (declaration.name.len == 0) return error.GraphInvalid;
    }
}

fn arity_check(session: *const Session, step: *const Step) InitError!void {
    assert(step.node.operator.len > 0);
    assert(session.scopes.len > 0);

    const produced: u64 = step.outputs.len;

    if (step.call) |scope| {
        if (session.scopes[scope].graph.outputs.len < produced) return error.GraphInvalid;

        return;
    }

    const node = step.node;

    switch (step.operator) {
        .conditional => {
            for ([_][]const u8{ "then_branch", "else_branch" }) |name| {
                const outputs = try subgraph_outputs(node, name);

                if (outputs < produced) return error.GraphInvalid;
            }
        },
        .loop => {
            const outputs = try subgraph_outputs(node, "body");
            const carried: u64 = step.inputs.len -| 2;

            if (outputs < 1 + carried) return error.GraphInvalid;
            if (outputs - 1 < produced) return error.GraphInvalid;
        },
        .scan, .sequence_map => {
            if (try subgraph_outputs(node, "body") < produced) return error.GraphInvalid;
        },
        else => {},
    }
}

fn subgraph_outputs(node: *const Model.Node, name: []const u8) InitError!u64 {
    assert(name.len > 0);
    assert(node.operator.len > 0);

    const attribute = node.attribute(name) orelse return error.GraphInvalid;
    const graph = attribute.graph orelse return error.GraphInvalid;

    return graph.outputs.len;
}

fn plan_formals(session: *Session, scope: *Scope, options: *const Options) InitError!void {
    assert(scope.inputs.len == scope.graph.inputs.len);
    assert(options.inputs.len < slots_max);

    for (scope.graph.inputs, scope.inputs) |*declaration, *formal| {
        session.diagnostic = .{ .node = null, .operator = "", .value = declaration.name };

        if (session.planning == 0) {
            if (scope.names.get(declaration.name)) |existing| {
                formal.* = existing;

                continue;
            }

            try session.plan_input(declaration, options);

            formal.* = session.inputs[session.inputs_used - 1];

            continue;
        }

        formal.* = try session.slot_add(declaration.name);
        session.slots[formal.*].kind = .bound;
        session.slots[formal.*].data_type = declaration.type.element_type;
    }
}

fn name_find(session: *const Session, name: []const u8) ?u32 {
    assert(name.len > 0);
    assert(session.planning < session.scopes.len);

    var scope: ?u32 = session.planning;
    var depth: u32 = 0;

    while (scope) |index| : (depth += 1) {
        assert(depth <= session.scopes.len);

        if (session.scopes[index].names.get(name)) |slot| return slot;
        if (session.scopes[index].function != null) return null;

        scope = session.scopes[index].parent;
    }

    return null;
}

fn plan_input(
    session: *Session,
    declaration: *const Model.ValueInfo,
    options: *const Options,
) InitError!void {
    assert(declaration.name.len > 0);
    assert(session.inputs_used < session.inputs.len);
    assert(options.inputs.len < slots_max);

    if (declaration.type.kind != .tensor) return session.plan_bound(declaration);
    if (declaration.type.element_type == .undefined) return error.TypeUnsupported;

    const shape = try input_shape(declaration, options);
    const index = try session.slot_add(declaration.name);

    session.slots[index] = .{
        .data_type = declaration.type.element_type,
        .kind = .input,
        .name = declaration.name,
        .offset = 0,
        .shape = shape,
        .tensor = null,
    };

    session.inputs[session.inputs_used] = index;
    session.inputs_used += 1;
}

fn plan_bound(session: *Session, declaration: *const Model.ValueInfo) InitError!void {
    assert(declaration.type.kind != .tensor);
    assert(session.inputs_used < session.inputs.len);

    const element = declaration.type.element;
    const data_type: DataType = if (element) |inner| inner.element_type else .undefined;
    const index = try session.slot_add(declaration.name);

    session.slots[index] = .{
        .data_type = data_type,
        .kind = .bound,
        .name = declaration.name,
        .offset = 0,
        .shape = Shape.scalar,
        .tensor = null,
    };

    session.inputs[session.inputs_used] = index;
    session.inputs_used += 1;
}

fn input_shape(declaration: *const Model.ValueInfo, options: *const Options) InitError!Shape {
    assert(declaration.type.kind == .tensor);
    assert(options.inputs.len < slots_max);

    for (options.inputs) |override| {
        if (std.mem.eql(u8, override.name, declaration.name)) return override.shape;
    }

    const dimensions = declaration.type.shape orelse return error.InputShapeUnknown;

    var result: Shape = .{ .rank = @intCast(dimensions.len), .dimensions = @splat(0) };

    for (dimensions, 0..) |dimension, axis| {
        const value = dimension.value orelse return error.InputShapeUnknown;

        if (value < 0) return error.InputShapeUnknown;

        result.dimensions[axis] = @intCast(value);
    }

    _ = try result.count_checked();

    return result;
}

fn slot_add(session: *Session, name: []const u8) InitError!u32 {
    assert(name.len > 0);
    assert(session.slots_used <= session.slots.len);

    const names = &session.scopes[session.planning].names;

    if (names.get(name) != null) return error.GraphInvalid;
    if (session.slots_used == session.slots.len) return error.GraphInvalid;

    const index = session.slots_used;

    session.slots[index] = .{
        .data_type = .undefined,
        .kind = .deferred,
        .name = name,
        .offset = 0,
        .shape = Shape.scalar,
        .tensor = null,
    };

    session.slots_used += 1;
    names.putAssumeCapacityNoClobber(name, index);

    assert(index < session.slots_used);

    return index;
}

fn edges_take(session: *Session, count: u32) []?u32 {
    assert(session.edges_used <= session.edges.len);
    assert(count <= session.edges.len - session.edges_used);

    const result = session.edges[session.edges_used..][0..count];

    session.edges_used += count;

    assert(result.len == count);

    return result;
}

fn plan_step(session: *Session, node: *const Model.Node, step: *Step) InitError!void {
    assert(node.operator.len > 0);
    assert(session.edges_used <= session.edges.len);

    if (node.outputs.len == 0) return error.GraphInvalid;

    const call = session.function_find(node);
    const operator = if (call == null) try operator_of(node) else .identity;
    const opset = session.opset_of(node) orelse return error.OpsetMissing;

    if (opset < 1) return error.OpsetMissing;

    if (call == null) {
        const counts: operator_module.Arity.Counts = .{
            .inputs = node.inputs.len,
            .outputs = node.outputs.len,
        };

        if (!operator_module.arity_of(operator).admits(counts)) return error.GraphInvalid;
    }
    const inputs = session.edges_take(@intCast(node.inputs.len));

    for (inputs, node.inputs) |*target, name| {
        target.* = null;

        if (name.len == 0) continue;

        session.diagnostic.value = name;
        target.* = session.name_find(name) orelse return error.GraphInvalid;
    }

    const outputs = session.edges_take(@intCast(node.outputs.len));

    for (outputs, node.outputs) |*target, name| {
        target.* = if (name.len == 0) null else try session.slot_add(name);
    }

    step.* = .{
        .call = call,
        .inputs = inputs,
        .node = node,
        .operator = operator,
        .opset = opset,
        .outputs = outputs,
        .scratch_bytes = 0,
        .state = .planned,
    };

    try session.arity_check(step);
    try session.plan_subgraphs(node);

    if (call) |index| {
        session.scopes[index].parent = session.planning;

        return session.plan_defer(step);
    }

    try session.plan_infer(step);
}

fn operator_of(node: *const Model.Node) InitError!Operator {
    assert(node.operator.len > 0);
    assert(node.domain.len < std.math.maxInt(u32));

    const domain = operator_module.domain_of(node.domain) orelse return error.OperatorUnsupported;

    return operator_module.lookup(domain, node.operator) orelse error.OperatorUnsupported;
}

fn function_find(session: *const Session, node: *const Model.Node) ?u32 {
    assert(node.operator.len > 0);
    assert(session.scopes.len >= session.model.graphs.len);

    for (session.model.functions, 0..) |*function, index| {
        if (!std.mem.eql(u8, function.name, node.operator)) continue;
        if (!Model.domain_equal(&.{ .left = function.domain, .right = node.domain })) continue;

        const result: u32 = @intCast(session.model.graphs.len + index);

        assert(result < session.scopes.len);

        return result;
    }

    return null;
}

fn opset_of(session: *const Session, node: *const Model.Node) ?i64 {
    assert(node.operator.len > 0);
    assert(session.planning < session.scopes.len);

    if (session.scopes[session.planning].function) |function| {
        if (Model.opset_version(function.opsets, node.domain)) |version| return version;
    }

    if (Model.opset_version(session.model.opsets, node.domain)) |version| return version;
    if (session.function_find(node) != null) return 1;

    return null;
}

fn plan_subgraphs(session: *Session, node: *const Model.Node) InitError!void {
    assert(node.operator.len > 0);
    assert(session.planning < session.scopes.len);

    for (node.attributes) |*attribute| {
        if (attribute.graph) |graph| {
            session.scopes[session.model.graph_index(graph)].parent = session.planning;
        }

        for (attribute.graphs) |graph| {
            session.scopes[session.model.graph_index(graph)].parent = session.planning;
        }
    }
}

fn plan_infer(session: *Session, step: *Step) InitError!void {
    assert(step.state == .planned);
    assert(step.inputs.len <= session.operands.len);

    const operands = session.operands[0..step.inputs.len];
    const results = session.results[0..step.outputs.len];

    if (session.planning != 0) return session.plan_defer(step);
    if (control.is_control(step.operator)) return session.plan_defer(step);

    for (operands, step.inputs) |*operand, slot| {
        operand.* = .absent;

        const index = slot orelse continue;

        switch (session.slots[index].kind) {
            .bound, .deferred => return session.plan_defer(step),
            .constant, .input, .planned => {},
        }

        operand.* = operand_of(&session.slots[index]);
    }

    for (results) |*result| result.* = .unset;

    var context: operators.Context = .{
        .callers = &.{},
        .node = step.node,
        .opset = step.opset,
        .region = &session.constants,
        .scratch = session.scratch,
        .scratch_bytes = 0,
    };

    operators.infer(step.operator, &context, operands, results) catch |err| switch (err) {
        error.ShapeDeferred => return session.plan_defer(step),
        else => return err,
    };

    step.scratch_bytes = context.scratch_bytes;

    for (results, step.outputs) |*result, slot| {
        const index = slot orelse continue;

        if (result.kind != .tensor) return session.plan_defer(step);

        session.slots[index].data_type = result.data_type;
        session.slots[index].kind = .planned;
        session.slots[index].shape = result.shape;
    }

    if (session.foldable(step, operands)) {
        session.plan_fold(step, operands) catch |err| switch (err) {
            error.CapacityExceeded => {},
            else => return err,
        };
    }

    if (step.state == .planned) {
        session.scratch_bytes = @max(session.scratch_bytes, step.scratch_bytes);
    }
}

fn operand_of(slot: *const Slot) operators.Operand {
    assert(slot.kind != .deferred);
    assert(slot.kind != .bound);

    return .{
        .data_type = slot.data_type,
        .kind = .tensor,
        .map = null,
        .sequence = null,
        .shape = slot.shape,
        .value = if (slot.kind == .constant) &slot.tensor.? else null,
    };
}

fn foldable(session: *const Session, step: *const Step, operands: []const operators.Operand) bool {
    assert(step.state == .planned);
    assert(operands.len == step.inputs.len);

    if (!operators.deterministic(step.operator)) return false;
    if (step.scratch_bytes > session.scratch.len) return false;
    if (operators.shape_only(step.operator)) return true;

    for (operands) |*operand| {
        if (operand.kind == .absent) continue;
        if (operand.value == null) return false;
    }

    return true;
}

fn plan_defer(session: *Session, step: *Step) InitError!void {
    assert(step.state == .planned);
    assert(session.slots_used <= session.slots.len);

    step.state = .deferred;

    for (step.outputs) |slot| {
        const index = slot orelse continue;

        session.slots[index].kind = .deferred;
    }

    session.scratch_bytes = @max(session.scratch_bytes, session.scratch.len);
}

fn plan_fold(session: *Session, step: *Step, operands: []const operators.Operand) InitError!void {
    assert(step.state == .planned);
    assert(operands.len == step.inputs.len);

    const inputs = session.step_inputs[0..step.inputs.len];
    const outputs = session.step_outputs[0..step.outputs.len];
    const mark = session.constants.used;

    errdefer session.constants.used = mark;

    for (inputs, operands) |*target, *operand| target.* = operand_value(operand);

    for (outputs, step.outputs) |*target, slot| {
        target.* = .absent;

        const index = slot orelse continue;

        const result: operators.Output = .{
            .data_type = session.slots[index].data_type,
            .kind = .tensor,
            .sequence_count = 0,
            .shape = session.slots[index].shape,
        };

        target.* = .{ .tensor = try region_tensor(&session.constants, &result) };
    }

    const context: operators.Context = .{
        .callers = &.{},
        .node = step.node,
        .opset = step.opset,
        .region = &session.constants,
        .scratch = session.scratch,
        .scratch_bytes = step.scratch_bytes,
    };

    try operators.execute(step.operator, &context, inputs, outputs);

    for (outputs, step.outputs) |value, slot| {
        const index = slot orelse continue;

        session.slots[index].kind = .constant;
        session.slots[index].tensor = value.tensor;
    }

    step.state = .folded;
}

fn operand_value(operand: *const operators.Operand) Value {
    assert(operand.kind != .sequence);

    if (operand.kind == .absent) return .absent;

    const known = operand.value orelse return .{ .tensor = .{
        .data_type = operand.data_type,
        .shape = operand.shape,
        .bytes = &.{},
    } };

    return .{ .tensor = known.* };
}

test "a nested model-local function resolves its attribute references through every caller" {
    const bytes = @embedFile("fixtures/function_call.onnx");

    var model: Model = undefined;

    try model.init(std.testing.allocator, bytes, .embedded);
    defer model.deinit();

    var options = Options.default;

    options.constant_bytes = 1 << 16;
    options.dynamic_bytes = 1 << 16;
    options.scratch_bytes = 1 << 16;

    var session: Session = undefined;

    try session.init(std.testing.allocator, &model, &options);
    defer session.deinit();

    @memcpy(session.input(0).items(f32), &[_]f32{ 1, 2, -3, 0.5 });

    try session.run();

    const result = session.output(0).tensor_of().?;

    try std.testing.expectEqualSlices(f32, &.{ 4, 8, -12, 2 }, result.items(f32));
}

test "initializers stored in an external file load, including packed int4" {
    const io = std.testing.io;

    var directory = try std.Io.Dir.cwd().openDir(io, "src/fixtures/external", .{
        .iterate = false,
    });

    defer directory.close(io);

    const limit: std.Io.Limit = .limited(1 << 20);
    const bytes = try directory.readFileAlloc(io, "model.onnx", std.testing.allocator, limit);
    defer std.testing.allocator.free(bytes);

    var model: Model = undefined;

    try model.init(std.testing.allocator, bytes, .{ .directory = directory, .io = io });
    defer model.deinit();

    var options = Options.default;

    options.constant_bytes = 1 << 16;
    options.dynamic_bytes = 1 << 16;
    options.scratch_bytes = 1 << 16;

    var session: Session = undefined;

    try session.init(std.testing.allocator, &model, &options);
    defer session.deinit();

    @memcpy(session.input(0).items(f32), &[_]f32{ 1, 0, -1, 2, 0.5, 0.5, 0.5, 0.5 });

    try session.run();

    const result = session.output(0).tensor_of().?;

    const expected = [_]f32{ 6.25, 7.25, 8.25, 4.75, 5.75, 6.75 };

    try std.testing.expectEqualSlices(f32, &expected, result.items(f32));
}

const std = @import("std");

const DataType = @import("../data_type.zig").DataType;
const Model = @import("../model.zig");
const Region = @import("../region.zig");
const Shape = @import("../shape.zig");
const Tensor = @import("../tensor.zig");
const value_module = @import("../value.zig");

const Map = value_module.Map;
const Sequence = value_module.Sequence;
const Value = value_module.Value;
const assert = std.debug.assert;

pub const Error = Shape.Error || error{
    AttributeInvalid,
    CapacityExceeded,
    InputInvalid,
    InputMissing,
    OperatorUnsupported,
    ShapeDeferred,
    ShapeInvalid,
    TypeUnsupported,
    ValueInvalid,
};

pub const Caller = struct {
    defaults: []const Model.Attribute,
    node: *const Model.Node,

    pub fn resolve(caller: *const Caller, name: []const u8) ?*const Model.Attribute {
        assert(name.len > 0);
        assert(caller.node.operator.len > 0);

        if (caller.node.attribute(name)) |supplied| return supplied;

        for (caller.defaults) |*default| {
            if (std.mem.eql(u8, default.name, name)) return default;
        }

        return null;
    }
};

pub const Text = struct {
    default: []const u8,
    name: []const u8,
};

pub const Context = struct {
    callers: []const Caller,
    node: *const Model.Node,
    opset: i64,
    region: *Region,
    scratch: []align(Tensor.alignment_bytes) u8,
    scratch_bytes: u64,

    pub fn attribute(context: *const Context, name: []const u8) ?*const Model.Attribute {
        assert(name.len > 0);
        assert(context.opset >= 0);

        const found = context.node.attribute(name) orelse return null;

        var current = found;

        for (context.callers) |*caller| {
            if (current.reference.len == 0) return current;

            current = caller.resolve(current.reference) orelse return null;
        }

        if (current.reference.len > 0) return null;

        return current;
    }

    pub fn has(context: *const Context, name: []const u8) bool {
        assert(name.len > 0);
        assert(context.opset >= 0);

        return context.attribute(name) != null;
    }

    pub fn int(context: *const Context, name: []const u8, default: i64) Error!i64 {
        assert(name.len > 0);
        assert(default > std.math.minInt(i64));

        const found = context.attribute(name) orelse return default;

        if (found.kind != .int) return error.AttributeInvalid;

        return found.int;
    }

    pub fn int_required(context: *const Context, name: []const u8) Error!i64 {
        assert(name.len > 0);
        assert(context.opset >= 0);

        const found = context.attribute(name) orelse return error.AttributeInvalid;

        if (found.kind != .int) return error.AttributeInvalid;

        return found.int;
    }

    pub fn float(context: *const Context, name: []const u8, default: f32) Error!f32 {
        assert(name.len > 0);
        assert(!std.math.isNan(default));

        const found = context.attribute(name) orelse return default;

        if (found.kind != .float) return error.AttributeInvalid;

        return found.float;
    }

    pub fn string(context: *const Context, text: *const Text) Error![]const u8 {
        assert(text.name.len > 0);
        assert(text.default.len < std.math.maxInt(u32));

        const found = context.attribute(text.name) orelse return text.default;

        if (found.kind != .string) return error.AttributeInvalid;

        return found.string;
    }

    pub fn ints(context: *const Context, name: []const u8, default: []const i64) Error![]const i64 {
        assert(name.len > 0);
        assert(default.len < std.math.maxInt(u32));

        const found = context.attribute(name) orelse return default;

        if (found.kind != .ints) return error.AttributeInvalid;

        return found.ints;
    }

    pub fn floats(
        context: *const Context,
        name: []const u8,
        default: []const f32,
    ) Error![]const f32 {
        assert(name.len > 0);
        assert(default.len < std.math.maxInt(u32));

        const found = context.attribute(name) orelse return default;

        if (found.kind != .floats) return error.AttributeInvalid;

        return found.floats;
    }

    pub fn strings(
        context: *const Context,
        name: []const u8,
        default: []const []const u8,
    ) Error![]const []const u8 {
        assert(name.len > 0);
        assert(default.len < std.math.maxInt(u32));

        const found = context.attribute(name) orelse return default;

        if (found.kind != .strings) return error.AttributeInvalid;

        return found.strings;
    }

    pub fn tensor(context: *const Context, name: []const u8) Error!*const Tensor {
        assert(name.len > 0);
        assert(context.opset >= 0);

        const found = context.attribute(name) orelse return error.AttributeInvalid;

        switch (found.kind) {
            .tensor, .sparse_tensor => {},
            else => return error.AttributeInvalid,
        }

        if (found.tensor) |*result| return result;

        return error.AttributeInvalid;
    }

    pub fn graph(context: *const Context, name: []const u8) Error!*const Model.Graph {
        assert(name.len > 0);
        assert(context.opset >= 0);

        const found = context.attribute(name) orelse return error.AttributeInvalid;

        if (found.kind != .graph) return error.AttributeInvalid;

        return found.graph orelse error.AttributeInvalid;
    }

    pub fn region_tensor(context: *const Context, data_type: DataType, shape: Shape) Error!Tensor {
        assert(data_type != .undefined);
        assert(shape.rank <= Shape.rank_max);

        const size = (try shape.count_checked()) * data_type.size();
        const bytes = try context.region.take(size);

        @memset(bytes, 0);

        if (data_type == .string) @memset(std.mem.bytesAsSlice([]const u8, bytes), "");

        const result: Tensor = .{ .data_type = data_type, .shape = shape, .bytes = bytes };

        assert(result.bytes.len == size);

        return result;
    }

    pub fn region_tensors(context: *const Context, count: u32) Error![]Tensor {
        comptime assert(@alignOf(Tensor) <= Tensor.alignment_bytes);

        assert(count <= Region.tensors_max);

        const bytes = try context.region.take(@as(u64, count) * @sizeOf(Tensor));
        const aligned: []align(@alignOf(Tensor)) u8 = @alignCast(bytes);
        const result = std.mem.bytesAsSlice(Tensor, aligned);

        assert(result.len == count);

        return result;
    }

    pub fn region_text(context: *const Context, length: u64) Error![]u8 {
        assert(length <= Tensor.bytes_max);
        assert(context.region.used <= context.region.buffer.len);

        const result = try context.region.take(length);

        assert(result.len == length);

        return result;
    }

    pub fn scratch_request(context: *Context, bytes: u64) void {
        assert(bytes <= Tensor.bytes_max);
        assert(context.scratch_bytes <= Tensor.bytes_max);

        context.scratch_bytes = @max(context.scratch_bytes, bytes);
    }

    pub fn scratch_take(context: *const Context, comptime T: type, count: u64) Error![]T {
        comptime assert(@alignOf(T) <= Tensor.alignment_bytes);

        assert(count <= Tensor.bytes_max);

        const size = count * @sizeOf(T);

        if (size > context.scratch.len) return error.CapacityExceeded;

        const bytes: []align(@alignOf(T)) u8 = @alignCast(context.scratch[0..@intCast(size)]);
        const result = std.mem.bytesAsSlice(T, bytes);

        assert(result.len == count);

        return result;
    }
};

pub const Operand = struct {
    data_type: DataType,
    kind: Kind,
    map: ?*const Map,
    sequence: ?*const Sequence,
    shape: Shape,
    value: ?*const Tensor,

    pub const Kind = enum {
        absent,
        map,
        sequence,
        tensor,
    };

    pub const absent: Operand = .{
        .data_type = .undefined,
        .kind = .absent,
        .map = null,
        .sequence = null,
        .shape = Shape.scalar,
        .value = null,
    };

    pub fn of_tensor(tensor_value: *const Tensor) Operand {
        assert(tensor_value.data_type != .undefined);
        assert(tensor_value.shape.rank <= Shape.rank_max);

        return .{
            .data_type = tensor_value.data_type,
            .kind = .tensor,
            .map = null,
            .sequence = null,
            .shape = tensor_value.shape,
            .value = tensor_value,
        };
    }

    pub fn of_value(value: *const Value) Operand {
        assert(@intFromPtr(value) != 0);

        return switch (value.*) {
            .absent => absent,
            .tensor => |*tensor_value| of_tensor(tensor_value),
            .map => |*map| .{
                .data_type = map.values.data_type,
                .kind = .map,
                .map = map,
                .sequence = null,
                .shape = Shape.scalar,
                .value = null,
            },
            .sequence => |*sequence| .{
                .data_type = sequence.element_type,
                .kind = .sequence,
                .map = null,
                .sequence = sequence,
                .shape = Shape.scalar,
                .value = null,
            },
        };
    }

    pub fn known(operand: *const Operand) Error!*const Tensor {
        assert(operand.kind != .sequence);
        assert(operand.kind != .absent);

        const result = operand.value orelse return error.ShapeDeferred;

        assert(result.data_type == operand.data_type);

        return result;
    }
};

pub const Output = struct {
    data_type: DataType,
    kind: Operand.Kind,
    sequence_count: u32,
    shape: Shape,

    pub const unset: Output = .{
        .data_type = .undefined,
        .kind = .absent,
        .sequence_count = 0,
        .shape = Shape.scalar,
    };

    pub fn set(output: *Output, data_type: DataType, shape: Shape) void {
        assert(data_type != .undefined);
        assert(shape.rank <= Shape.rank_max);

        output.* = .{
            .data_type = data_type,
            .kind = .tensor,
            .sequence_count = 0,
            .shape = shape,
        };
    }
};

pub fn input(inputs: []const Operand, index: u32) Error!*const Operand {
    assert(inputs.len < std.math.maxInt(u32));
    assert(index < std.math.maxInt(u32));

    if (index >= inputs.len) return error.InputMissing;
    if (inputs[index].kind == .absent) return error.InputMissing;

    return &inputs[index];
}

pub fn input_optional(inputs: []const Operand, index: u32) ?*const Operand {
    assert(inputs.len < std.math.maxInt(u32));
    assert(index < std.math.maxInt(u32));

    if (index >= inputs.len) return null;
    if (inputs[index].kind == .absent) return null;

    return &inputs[index];
}

pub fn tensor_input(inputs: []const Value, index: u32) Error!*const Tensor {
    assert(inputs.len < std.math.maxInt(u32));
    assert(index < std.math.maxInt(u32));

    if (index >= inputs.len) return error.InputMissing;

    return switch (inputs[index]) {
        .tensor => |*tensor_value| tensor_value,
        .absent => error.InputMissing,
        .map, .sequence => error.InputInvalid,
    };
}

pub fn tensor_input_optional(inputs: []const Value, index: u32) ?*const Tensor {
    assert(inputs.len < std.math.maxInt(u32));
    assert(index < std.math.maxInt(u32));

    if (index >= inputs.len) return null;

    return switch (inputs[index]) {
        .tensor => |*tensor_value| tensor_value,
        .absent, .map, .sequence => null,
    };
}

pub fn tensor_output(outputs: []Value, index: u32) Error!*Tensor {
    assert(outputs.len < std.math.maxInt(u32));
    assert(index < std.math.maxInt(u32));

    if (index >= outputs.len) return error.InputMissing;

    return switch (outputs[index]) {
        .tensor => |*tensor_value| tensor_value,
        .absent => error.InputMissing,
        .map, .sequence => error.InputInvalid,
    };
}

pub fn tensor_output_optional(outputs: []Value, index: u32) ?*Tensor {
    assert(outputs.len < std.math.maxInt(u32));
    assert(index < std.math.maxInt(u32));

    if (index >= outputs.len) return null;

    return switch (outputs[index]) {
        .tensor => |*tensor_value| tensor_value,
        .absent, .map, .sequence => null,
    };
}

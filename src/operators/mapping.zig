const std = @import("std");

const cast = @import("cast.zig");
const context_module = @import("context.zig");
const DataType = @import("../data_type.zig").DataType;
const Operator = @import("../operator.zig").Operator;
const Shape = @import("../shape.zig");
const Tensor = @import("../tensor.zig");
const value_module = @import("../value.zig");

const Context = context_module.Context;
const Error = context_module.Error;
const Map = value_module.Map;
const Operand = context_module.Operand;
const Output = context_module.Output;
const Value = value_module.Value;
const assert = std.debug.assert;

pub const operators = [_]Operator{
    .cast_map,
    .dictionary_vectorizer,
    .zip_map,
};

const Labels = union(enum) {
    integers: []const i64,
    texts: []const []const u8,

    fn count(labels: *const Labels) u64 {
        const result: u64 = switch (labels.*) {
            .integers => |values| values.len,
            .texts => |values| values.len,
        };

        assert(result < std.math.maxInt(u32));

        return result;
    }
};

const Form = enum {
    dense,
    sparse,
};

const Lookup = struct {
    key: u64,
    labels: Labels,
    map: *const Map,
};

pub fn infer(
    operator: Operator,
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    switch (operator) {
        .zip_map => {
            const input = try context_module.input(inputs, 0);

            if (input.data_type != .float) return error.TypeUnsupported;
            if (input.shape.rank > 2) return error.ShapeInvalid;

            outputs[0] = .{
                .data_type = .float,
                .kind = .sequence,
                .sequence_count = 0,
                .shape = Shape.scalar,
            };
        },
        .dictionary_vectorizer => try infer_vectorizer(context, inputs, outputs),
        .cast_map => try infer_cast_map(context, inputs, outputs),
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
    assert(inputs.len > 0);

    switch (operator) {
        .zip_map => try execute_zip_map(context, inputs, outputs),
        .dictionary_vectorizer => try execute_vectorizer(context, inputs, outputs),
        .cast_map => try execute_cast_map(context, inputs, outputs),
        else => unreachable,
    }
}

fn labels_of(context: *const Context, prefix: *const Prefix) Error!Labels {
    assert(context.node.operator.len > 0);
    assert(prefix.integers.len > 0);

    const integers = try context.ints(prefix.integers, &.{});
    const texts = try context.strings(prefix.texts, &.{});

    if (integers.len > 0) {
        if (texts.len > 0) return error.AttributeInvalid;

        return .{ .integers = integers };
    }

    if (texts.len == 0) return error.AttributeInvalid;

    return .{ .texts = texts };
}

const Prefix = struct {
    integers: []const u8,
    texts: []const u8,
};

fn map_input(inputs: []const Value) Error!*const Map {
    assert(inputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    return switch (inputs[0]) {
        .map => |*map| map,
        .absent => error.InputMissing,
        .sequence, .tensor => error.InputInvalid,
    };
}

fn execute_zip_map(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const input = try context_module.tensor_input(inputs, 0);

    const labels = try labels_of(context, &.{
        .integers = "classlabels_int64s",
        .texts = "classlabels_strings",
    });

    const rank = input.shape.rank;
    const columns: u64 = if (rank == 0) 1 else input.shape.dimensions[rank - 1];
    const rows: u64 = if (columns == 0) 0 else @divExact(input.count(), columns);

    if (columns != labels.count()) return error.ShapeInvalid;

    const keys = try keys_tensor(context, &labels);
    const bytes = try context.region.take(rows * @sizeOf(Map));
    const aligned: []align(@alignOf(Map)) u8 = @alignCast(bytes);
    const maps = std.mem.bytesAsSlice(Map, aligned);
    const row_shape = try Shape.init(&.{columns});
    const row_bytes = columns * @sizeOf(f32);

    for (maps, 0..) |*map, row| {
        const start = row * row_bytes;
        const values = try context.region_tensor(.float, row_shape);

        @memcpy(values.bytes, input.bytes[@intCast(start)..][0..@intCast(row_bytes)]);

        map.* = .{ .keys = keys, .values = values };
    }

    outputs[0] = .{ .sequence = .of_maps(maps) };
}

fn keys_tensor(context: *const Context, labels: *const Labels) Error!Tensor {
    assert(labels.count() > 0);
    assert(context.node.operator.len > 0);

    const shape = try Shape.init(&.{labels.count()});

    switch (labels.*) {
        .integers => |values| {
            const result = try context.region_tensor(.int64, shape);

            @memcpy(result.items(i64), values);

            return result;
        },
        .texts => |values| {
            const result = try context.region_tensor(.string, shape);

            @memcpy(result.items([]const u8), values);

            return result;
        },
    }
}

fn infer_vectorizer(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const input = try context_module.input(inputs, 0);

    const labels = try labels_of(context, &.{
        .integers = "int64_vocabulary",
        .texts = "string_vocabulary",
    });

    if (input.kind != .map) return error.InputInvalid;

    outputs[0].set(input.data_type, try Shape.init(&.{labels.count()}));
}

fn execute_vectorizer(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const map = try map_input(inputs);
    const output = try context_module.tensor_output(outputs, 0);

    const labels = try labels_of(context, &.{
        .integers = "int64_vocabulary",
        .texts = "string_vocabulary",
    });

    const size = output.data_type.size();

    @memset(output.bytes, 0);

    if (output.data_type == .string) @memset(output.items([]const u8), "");

    for (0..@intCast(map.count())) |entry| {
        const found = try vocabulary_find(&.{ .key = entry, .labels = labels, .map = map });

        const column = switch (found) {
            .column => |value| value,
            .missing => continue,
        };

        const source = map.values.bytes[entry * size ..][0..size];

        @memcpy(output.bytes[@intCast(column * size)..][0..size], source);
    }
}

const Found = union(enum) {
    column: u64,
    missing,
};

fn vocabulary_find(lookup: *const Lookup) Error!Found {
    assert(lookup.key < lookup.map.count());
    assert(lookup.labels.count() < std.math.maxInt(u32));

    const keys = &lookup.map.keys;
    const index: usize = @intCast(lookup.key);

    switch (lookup.labels) {
        .integers => |values| {
            if (keys.data_type != .int64) return error.TypeUnsupported;

            const key = keys.items(i64)[index];

            for (values, 0..) |candidate, column| {
                if (candidate == key) return .{ .column = column };
            }
        },
        .texts => |values| {
            if (keys.data_type != .string) return error.TypeUnsupported;

            const key = keys.items([]const u8)[index];

            for (values, 0..) |candidate, column| {
                if (std.mem.eql(u8, candidate, key)) return .{ .column = column };
            }
        },
    }

    return .missing;
}

fn form_of(context: *const Context) Error!Form {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 0);

    const text = try context.string(&.{ .name = "map_form", .default = "DENSE" });

    if (std.mem.eql(u8, text, "DENSE")) return .dense;
    if (std.mem.eql(u8, text, "SPARSE")) return .sparse;

    return error.AttributeInvalid;
}

fn target_of(context: *const Context) Error!DataType {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 0);

    const text = try context.string(&.{ .name = "cast_to", .default = "TO_FLOAT" });

    if (std.mem.eql(u8, text, "TO_FLOAT")) return .float;
    if (std.mem.eql(u8, text, "TO_INT64")) return .int64;
    if (std.mem.eql(u8, text, "TO_STRING")) return .string;

    return error.AttributeInvalid;
}

fn infer_cast_map(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const input = try context_module.input(inputs, 0);

    if (input.kind != .map) return error.InputInvalid;

    const map = input.map orelse return error.ShapeDeferred;

    const width: u64 = switch (try form_of(context)) {
        .dense => map.count(),
        .sparse => @intCast(@max(1, try context.int("max_map", 1))),
    };

    outputs[0].set(try target_of(context), try Shape.init(&.{ 1, width }));
}

fn execute_cast_map(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const map = try map_input(inputs);
    const output = try context_module.tensor_output(outputs, 0);
    const form = try form_of(context);

    if (map.keys.data_type != .int64) return error.TypeUnsupported;

    try zeros_fill(output);

    const keys = map.keys.items(i64);
    const count: u64 = map.count();

    var previous: ?i64 = null;
    var written: u64 = 0;

    while (written < count) : (written += 1) {
        const entry = smallest_after(keys, previous) orelse break;
        const key = keys[entry];

        const column: u64 = switch (form) {
            .dense => written,
            .sparse => std.math.cast(u64, key) orelse return error.ValueInvalid,
        };

        if (column >= output.shape.dimensions[1]) return error.ValueInvalid;

        const placement: Placement = .{
            .column = column,
            .entry = entry,
            .map = map,
            .output = output,
        };

        try element_cast(context, &placement);

        previous = key;
    }
}

fn zeros_fill(output: *Tensor) Error!void {
    assert(output.data_type != .undefined);
    assert(output.shape.rank == 2);

    if (output.data_type == .string) {
        @memset(output.items([]const u8), "0");

        return;
    }

    @memset(output.bytes, 0);
}

fn smallest_after(keys: []const i64, previous: ?i64) ?usize {
    assert(keys.len < std.math.maxInt(u32));
    assert(previous == null or previous.? > std.math.minInt(i64));

    var result: ?usize = null;

    for (keys, 0..) |key, index| {
        if (previous) |bound| {
            if (key <= bound) continue;
        }

        if (result) |chosen| {
            if (key >= keys[chosen]) continue;
        }

        result = index;
    }

    return result;
}

const Placement = struct {
    column: u64,
    entry: usize,
    map: *const Map,
    output: *Tensor,
};

fn element_cast(context: *const Context, placement: *const Placement) Error!void {
    assert(placement.entry < placement.map.count());
    assert(placement.column < placement.output.count());

    const values = &placement.map.values;
    const output = placement.output;

    if (values.data_type == .string) {
        const text = values.items([]const u8)[placement.entry];

        if (output.data_type == .string) {
            output.items([]const u8)[@intCast(placement.column)] = text;

            return;
        }

        const number = std.fmt.parseFloat(f64, std.mem.trim(u8, text, " ")) catch
            return error.ValueInvalid;

        return cast.store_float(output, .{ .index = placement.column, .value = number });
    }

    const number = try cast.load_float(values, placement.entry);

    if (output.data_type != .string) {
        return cast.store_float(output, .{ .index = placement.column, .value = number });
    }

    var buffer: [cast.text_bytes_max]u8 = undefined;

    const formatted = try cast.float_text(&buffer, number, 16);
    const copied = try context.region_text(formatted.len);

    @memcpy(copied, formatted);

    output.items([]const u8)[@intCast(placement.column)] = copied;
}

const Model = @import("../model.zig");
const Session = @import("../session.zig");

const Trial = struct {
    model: Model,
    session: Session,

    fn init(trial: *Trial, bytes: []const u8) !void {
        assert(bytes.len > 0);
        assert(@intFromPtr(trial) != 0);

        try trial.model.init(std.testing.allocator, bytes, .embedded);
        errdefer trial.model.deinit();

        var options = Session.Options.default;

        options.constant_bytes = 1 << 16;
        options.dynamic_bytes = 1 << 16;
        options.scratch_bytes = 1 << 16;

        try trial.session.init(std.testing.allocator, &trial.model, &options);
    }

    fn deinit(trial: *Trial) void {
        assert(trial.model.graphs.len > 0);

        trial.session.deinit();
        trial.model.deinit();
    }
};

fn map_of(keys: []i64, values: []f32) !Map {
    assert(keys.len == values.len);
    assert(keys.len > 0);

    const shape = try Shape.init(&.{keys.len});

    const key_bytes: []align(Tensor.alignment_bytes) u8 = @alignCast(std.mem.sliceAsBytes(keys));
    const value_raw = std.mem.sliceAsBytes(values);
    const value_bytes: []align(Tensor.alignment_bytes) u8 = @alignCast(value_raw);

    return .{
        .keys = .{ .data_type = .int64, .shape = shape, .bytes = key_bytes },
        .values = .{ .data_type = .float, .shape = shape, .bytes = value_bytes },
    };
}

test "ZipMap turns each row into a map keyed by the class labels" {
    var trial: Trial = undefined;

    try trial.init(@embedFile("../fixtures/zip_map.onnx"));
    defer trial.deinit();

    @memcpy(trial.session.input(0).items(f32), &[_]f32{ 0.1, 0.2, 0.7, 0.5, 0.3, 0.2 });

    try trial.session.run();

    const maps = trial.session.output(0).sequence.maps;

    try std.testing.expectEqual(@as(usize, 2), maps.len);
    try std.testing.expectEqualSlices(i64, &.{ 10, 20, 30 }, maps[1].keys.items(i64));
    try std.testing.expectEqualSlices(f32, &.{ 0.5, 0.3, 0.2 }, maps[1].values.items(f32));
}

test "DictVectorizer places each value at its vocabulary column and zeros the rest" {
    var trial: Trial = undefined;

    try trial.init(@embedFile("../fixtures/dictionary_vectorizer.onnx"));
    defer trial.deinit();

    var keys align(Tensor.alignment_bytes) = [_]i64{ 3, 7, 9 };
    var values align(Tensor.alignment_bytes) = [_]f32{ 1.5, 2.5, 4.0 };

    trial.session.input_bind(0, .{ .map = try map_of(&keys, &values) });

    try trial.session.run();

    const dense = trial.session.output(0).tensor_of().?;

    try std.testing.expectEqualSlices(f32, &.{ 2.5, 1.5, 0 }, dense.items(f32));
}

test "CastMap in sparse form writes each value at its key" {
    var trial: Trial = undefined;

    try trial.init(@embedFile("../fixtures/cast_map.onnx"));
    defer trial.deinit();

    var keys align(Tensor.alignment_bytes) = [_]i64{ 4, 1 };
    var values align(Tensor.alignment_bytes) = [_]f32{ 1.0, 2.0 };

    trial.session.input_bind(0, .{ .map = try map_of(&keys, &values) });

    try trial.session.run();

    const dense = trial.session.output(0).tensor_of().?;

    try std.testing.expectEqualSlices(u64, &.{ 1, 6 }, dense.shape.slice());
    try std.testing.expectEqualSlices(f32, &.{ 0, 2, 0, 0, 1, 0 }, dense.items(f32));
}

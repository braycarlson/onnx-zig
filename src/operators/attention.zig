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
    .attention,
    .rotary_embedding,
};

const inputs_max = 7;
const modes_max = 3;

const Geometry = struct {
    batch: u64,
    head_size: u64,
    head_size_value: u64,
    heads_kv: u64,
    heads_query: u64,
    rank: u8,
    sequence_kv: u64,
    sequence_past: u64,
    sequence_query: u64,
    sequence_total: u64,

    fn output_shape(geometry: *const Geometry) Error!Shape {
        assert(geometry.batch > 0);
        assert(geometry.heads_query > 0);

        if (geometry.rank == 3) {
            return Shape.init(&.{
                geometry.batch,
                geometry.sequence_query,
                geometry.heads_query * geometry.head_size_value,
            });
        }

        return Shape.init(&.{
            geometry.batch,
            geometry.heads_query,
            geometry.sequence_query,
            geometry.head_size_value,
        });
    }

    fn present_shape(geometry: *const Geometry, size: u64) Error!Shape {
        assert(size > 0);
        assert(geometry.heads_kv > 0);

        return Shape.init(&.{ geometry.batch, geometry.heads_kv, geometry.sequence_total, size });
    }

    fn scores_shape(geometry: *const Geometry) Error!Shape {
        assert(geometry.batch > 0);
        assert(geometry.heads_query > 0);

        return Shape.init(&.{
            geometry.batch,
            geometry.heads_query,
            geometry.sequence_query,
            geometry.sequence_total,
        });
    }

    fn scratch_count(geometry: *const Geometry) u64 {
        assert(geometry.head_size > 0);
        assert(geometry.sequence_total > 0);

        const result = geometry.head_size + geometry.head_size_value + geometry.sequence_total;

        assert(result > geometry.sequence_total);

        return result;
    }

    fn strides(geometry: *const Geometry, extent: *const Extent) Strides {
        assert(extent.size > 0);
        assert(extent.heads > 0);

        if (geometry.rank == 3) {
            return .{
                .batch = extent.sequence * extent.heads * extent.size,
                .head = extent.size,
                .sequence = extent.heads * extent.size,
            };
        }

        return .{
            .batch = extent.heads * extent.sequence * extent.size,
            .head = extent.sequence * extent.size,
            .sequence = extent.size,
        };
    }
};

const Extent = struct {
    heads: u64,
    sequence: u64,
    size: u64,
};

const Strides = struct {
    batch: u64,
    head: u64,
    sequence: u64,

    fn offset(strides: *const Strides, position: *const Position) u64 {
        assert(strides.sequence > 0);
        assert(position.batch < Shape.count_max);
        assert(position.sequence < Shape.count_max);

        return position.batch * strides.batch + position.head * strides.head +
            position.sequence * strides.sequence;
    }
};

const Position = struct {
    batch: u64,
    head: u64,
    sequence: u64,
};

const Shapes = struct {
    key: *const Shape,
    key_past: ?*const Shape,
    query: *const Shape,
    value: *const Shape,
    value_past: ?*const Shape,
};

const Settings = struct {
    causal: bool,
    mode: u8,
    scale: f32,
    softcap: f32,
};

const Mask = struct {
    length: u64,
    strides: [4]u64,
    tensor: *const Tensor,
};

const Rotary = struct {
    batch: u64,
    half: u64,
    head_size: u64,
    heads: u64,
    interleaved: bool,
    rank: u8,
    sequence: u64,

    fn strides(rotary: *const Rotary) Strides {
        assert(rotary.head_size > 0);
        assert(rotary.heads > 0);

        if (rotary.rank == 4) {
            return .{
                .batch = rotary.heads * rotary.sequence * rotary.head_size,
                .head = rotary.sequence * rotary.head_size,
                .sequence = rotary.head_size,
            };
        }

        return .{
            .batch = rotary.sequence * rotary.heads * rotary.head_size,
            .head = rotary.head_size,
            .sequence = rotary.heads * rotary.head_size,
        };
    }
};

const RotaryShapes = struct {
    cache: *const Shape,
    input: *const Shape,
    positions: ?*const Shape,
};

fn ComputeType(comptime T: type) type {
    comptime assert(@typeInfo(T) == .float);
    comptime assert(@bitSizeOf(T) <= 64);

    return if (T == f64) f64 else f32;
}

fn CacheType(comptime T: type) type {
    comptime assert(@typeInfo(T) == .float);
    comptime assert(@bitSizeOf(T) >= 16);

    return struct {
        current: []const T,
        geometry: *const Geometry,
        past: ?[]const T,
        size: u64,
    };
}

fn SourcesType(comptime T: type) type {
    comptime assert(@typeInfo(T) == .float);
    comptime assert(@bitSizeOf(T) >= 16);

    return struct {
        key: CacheType(T),
        lengths: ?[]const i64,
        mask: ?Mask,
        query: []const T,
        value: CacheType(T),
    };
}

fn TargetsType(comptime T: type) type {
    comptime assert(@typeInfo(T) == .float);
    comptime assert(@bitSizeOf(T) >= 16);

    return struct {
        output: []T,
        scores: ?[]T,
    };
}

fn WorkType(comptime F: type) type {
    comptime assert(@typeInfo(F) == .float);
    comptime assert(@bitSizeOf(F) >= 32);

    return struct {
        accumulator: []F,
        query: []F,
        scores: []F,
    };
}

fn RowType(comptime T: type) type {
    comptime assert(@typeInfo(T) == .float);
    comptime assert(@bitSizeOf(T) >= 16);

    return struct {
        geometry: *const Geometry,
        position: Position,
        settings: *const Settings,
        sources: *const SourcesType(T),
        targets: *const TargetsType(T),
        work: *const WorkType(ComputeType(T)),
    };
}

fn RotationType(comptime T: type) type {
    comptime assert(@typeInfo(T) == .float);
    comptime assert(@bitSizeOf(T) >= 16);

    return struct {
        cosine: []const T,
        input: []const T,
        interleaved: bool,
        output: []T,
        sine: []const T,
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
    assert(context.opset >= 0);

    switch (operator) {
        .attention => try infer_attention(context, inputs, outputs),
        .rotary_embedding => try infer_rotary(context, inputs, outputs),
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

    const input = try context_module.tensor_input(inputs, 0);

    switch (operator) {
        .attention => switch (input.data_type) {
            .double => try attention_run(f64, context, inputs, outputs),
            .float => try attention_run(f32, context, inputs, outputs),
            .float16 => try attention_run(f16, context, inputs, outputs),
            else => return error.TypeUnsupported,
        },
        .rotary_embedding => switch (input.data_type) {
            .double => try rotary_run(f64, context, inputs, outputs),
            .float => try rotary_run(f32, context, inputs, outputs),
            .float16 => try rotary_run(f16, context, inputs, outputs),
            else => return error.TypeUnsupported,
        },
        else => unreachable,
    }
}

fn type_supported(data_type: DataType) bool {
    return switch (data_type) {
        .double, .float, .float16 => true,
        else => false,
    };
}

fn heads_attribute(context: *const Context, name: []const u8) Error!u64 {
    assert(name.len > 0);
    assert(context.opset >= 0);

    const heads = try context.int(name, 0);

    if (heads <= 0) return error.AttributeInvalid;

    const result: u64 = @intCast(heads);

    assert(result > 0);

    return result;
}

fn geometry_of(context: *const Context, shapes: *const Shapes) Error!Geometry {
    assert(shapes.query.rank <= Shape.rank_max);
    assert(context.opset >= 0);

    const rank = shapes.query.rank;

    if (rank != 3) {
        if (rank != 4) return error.ShapeInvalid;
    }

    if (shapes.key.rank != rank) return error.ShapeInvalid;
    if (shapes.value.rank != rank) return error.ShapeInvalid;

    var geometry = if (rank == 4)
        geometry_four(shapes)
    else
        try geometry_three(context, shapes);

    try geometry_validate(&geometry, shapes);
    try geometry_past(&geometry, shapes);

    geometry.sequence_total = geometry.sequence_past + geometry.sequence_kv;

    if (geometry.sequence_total == 0) return error.ShapeInvalid;

    assert(geometry.sequence_total >= geometry.sequence_kv);

    return geometry;
}

fn geometry_four(shapes: *const Shapes) Geometry {
    assert(shapes.query.rank == 4);
    assert(shapes.key.rank == 4);

    const query = shapes.query.dimensions;
    const key = shapes.key.dimensions;

    return .{
        .batch = query[0],
        .head_size = query[3],
        .head_size_value = shapes.value.dimensions[3],
        .heads_kv = key[1],
        .heads_query = query[1],
        .rank = 4,
        .sequence_kv = key[2],
        .sequence_past = 0,
        .sequence_query = query[2],
        .sequence_total = 0,
    };
}

fn geometry_three(context: *const Context, shapes: *const Shapes) Error!Geometry {
    assert(shapes.query.rank == 3);
    assert(context.opset >= 0);

    const heads_query = try heads_attribute(context, "q_num_heads");
    const heads_kv = try heads_attribute(context, "kv_num_heads");
    const query = shapes.query.dimensions;
    const key = shapes.key.dimensions;
    const value = shapes.value.dimensions;

    if (query[2] % heads_query != 0) return error.ShapeInvalid;
    if (key[2] % heads_kv != 0) return error.ShapeInvalid;
    if (value[2] % heads_kv != 0) return error.ShapeInvalid;
    if (value[1] != key[1]) return error.ShapeInvalid;

    return .{
        .batch = query[0],
        .head_size = @divExact(query[2], heads_query),
        .head_size_value = @divExact(value[2], heads_kv),
        .heads_kv = heads_kv,
        .heads_query = heads_query,
        .rank = 3,
        .sequence_kv = key[1],
        .sequence_past = 0,
        .sequence_query = query[1],
        .sequence_total = 0,
    };
}

fn geometry_validate(geometry: *const Geometry, shapes: *const Shapes) Error!void {
    assert(geometry.rank >= 3);
    assert(shapes.key.rank == geometry.rank);

    if (geometry.batch == 0) return error.ShapeInvalid;
    if (geometry.heads_query == 0) return error.ShapeInvalid;
    if (geometry.heads_kv == 0) return error.ShapeInvalid;
    if (geometry.head_size == 0) return error.ShapeInvalid;
    if (geometry.head_size_value == 0) return error.ShapeInvalid;
    if (geometry.heads_query % geometry.heads_kv != 0) return error.ShapeInvalid;

    const key = shapes.key.dimensions;
    const value = shapes.value.dimensions;

    if (key[0] != geometry.batch) return error.ShapeInvalid;
    if (value[0] != geometry.batch) return error.ShapeInvalid;

    if (geometry.rank == 4) {
        if (key[3] != geometry.head_size) return error.ShapeInvalid;
        if (value[1] != geometry.heads_kv) return error.ShapeInvalid;
        if (value[2] != geometry.sequence_kv) return error.ShapeInvalid;
    } else {
        if (key[2] != geometry.heads_kv * geometry.head_size) return error.ShapeInvalid;
    }
}

fn geometry_past(geometry: *Geometry, shapes: *const Shapes) Error!void {
    assert(geometry.heads_kv > 0);
    assert(geometry.sequence_past == 0);
    assert(shapes.key.rank == geometry.rank);

    const key_past = shapes.key_past orelse {
        if (shapes.value_past != null) return error.InputInvalid;

        return;
    };

    const value_past = shapes.value_past orelse return error.InputInvalid;
    const past = if (key_past.rank == 4) key_past.dimensions[2] else 0;
    const key_expected = [_]u64{ geometry.batch, geometry.heads_kv, past, geometry.head_size };

    const value_expected = [_]u64{
        geometry.batch,
        geometry.heads_kv,
        past,
        geometry.head_size_value,
    };

    if (!key_past.equal(&key_expected)) return error.ShapeInvalid;
    if (!value_past.equal(&value_expected)) return error.ShapeInvalid;

    geometry.sequence_past = past;
}

fn shape_optional(inputs: []const Operand, index: u32) ?*const Shape {
    assert(inputs.len < std.math.maxInt(u32));
    assert(index < inputs_max);

    const operand = context_module.input_optional(inputs, index) orelse return null;

    return &operand.shape;
}

fn infer_attention(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const query = try context_module.input(inputs, 0);
    const key = try context_module.input(inputs, 1);
    const value = try context_module.input(inputs, 2);

    if (!type_supported(query.data_type)) return error.TypeUnsupported;
    if (key.data_type != query.data_type) return error.InputInvalid;
    if (value.data_type != query.data_type) return error.InputInvalid;

    const geometry = try geometry_of(context, &.{
        .key = &key.shape,
        .key_past = shape_optional(inputs, 4),
        .query = &query.shape,
        .value = &value.shape,
        .value_past = shape_optional(inputs, 5),
    });

    if (shape_optional(inputs, 3)) |mask| _ = try mask_strides(&geometry, mask);

    if (context_module.input_optional(inputs, 6)) |lengths| {
        if (lengths.data_type != .int64) return error.InputInvalid;
        if (!lengths.shape.equal(&.{geometry.batch})) return error.ShapeInvalid;
    }

    _ = try settings_of(context, &geometry);

    const data_type = query.data_type;

    outputs[0].set(data_type, try geometry.output_shape());

    if (outputs.len > 1) outputs[1].set(data_type, try geometry.present_shape(geometry.head_size));

    if (outputs.len > 2) {
        outputs[2].set(data_type, try geometry.present_shape(geometry.head_size_value));
    }

    if (outputs.len > 3) outputs[3].set(data_type, try geometry.scores_shape());

    const size: u64 = if (data_type == .double) 8 else 4;

    context.scratch_request(geometry.scratch_count() * size);
}

fn settings_of(context: *const Context, geometry: *const Geometry) Error!Settings {
    assert(geometry.head_size > 0);
    assert(context.opset >= 0);

    const size: f32 = @floatFromInt(geometry.head_size);
    const mode = try context.int("qk_matmul_output_mode", 0);

    if (mode < 0) return error.AttributeInvalid;
    if (mode > modes_max) return error.AttributeInvalid;

    const settings: Settings = .{
        .causal = try context.int("is_causal", 0) != 0,
        .mode = @intCast(mode),
        .scale = try context.float("scale", 1.0 / @sqrt(size)),
        .softcap = try context.float("softcap", 0),
    };

    if (settings.softcap < 0) return error.AttributeInvalid;

    assert(settings.mode <= modes_max);

    return settings;
}

fn mask_strides(geometry: *const Geometry, mask: *const Shape) Error![4]u64 {
    assert(geometry.sequence_total > 0);
    assert(mask.rank <= Shape.rank_max);

    if (mask.rank == 0) return error.ShapeInvalid;
    if (mask.rank > 4) return error.ShapeInvalid;

    const target = [4]u64{
        geometry.batch,
        geometry.heads_query,
        geometry.sequence_query,
        geometry.sequence_total,
    };

    const offset: u8 = 4 - mask.rank;
    const source = mask.strides();
    var result: [4]u64 = @splat(0);

    for (0..mask.rank) |axis| {
        const dimension = mask.dimensions[axis];
        const index = axis + offset;

        if (index == 3) {
            if (dimension > target[3]) return error.ShapeInvalid;

            result[3] = source[axis];
        } else if (dimension == 1) {
            result[index] = 0;
        } else {
            if (dimension != target[index]) return error.ShapeInvalid;

            result[index] = source[axis];
        }
    }

    assert(result[3] <= 1);

    return result;
}

fn mask_of(geometry: *const Geometry, mask: *const Tensor) Error!Mask {
    assert(geometry.sequence_total > 0);
    assert(mask.shape.rank > 0);

    switch (mask.data_type) {
        .bool, .double, .float, .float16 => {},
        else => return error.TypeUnsupported,
    }

    const result: Mask = .{
        .length = mask.shape.dimensions[mask.shape.rank - 1],
        .strides = try mask_strides(geometry, &mask.shape),
        .tensor = mask,
    };

    assert(result.length <= geometry.sequence_total);

    return result;
}

fn slice_optional(comptime T: type, inputs: []const Value, index: u32) ?[]const T {
    assert(inputs.len < std.math.maxInt(u32));
    assert(index < inputs_max);

    const tensor = context_module.tensor_input_optional(inputs, index) orelse return null;

    return tensor.items(T);
}

fn attention_run(
    comptime T: type,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const F = ComputeType(T);
    const query = try context_module.tensor_input(inputs, 0);
    const key = try context_module.tensor_input(inputs, 1);
    const value = try context_module.tensor_input(inputs, 2);
    const key_past = context_module.tensor_input_optional(inputs, 4);
    const value_past = context_module.tensor_input_optional(inputs, 5);
    const mask_tensor = context_module.tensor_input_optional(inputs, 3);
    const scores_tensor = context_module.tensor_output_optional(outputs, 3);

    const geometry = try geometry_of(context, &.{
        .key = &key.shape,
        .key_past = if (key_past) |tensor| &tensor.shape else null,
        .query = &query.shape,
        .value = &value.shape,
        .value_past = if (value_past) |tensor| &tensor.shape else null,
    });

    const sources: SourcesType(T) = .{
        .key = .{
            .current = key.items(T),
            .geometry = &geometry,
            .past = slice_optional(T, inputs, 4),
            .size = geometry.head_size,
        },
        .lengths = slice_optional(i64, inputs, 6),
        .mask = if (mask_tensor) |tensor| try mask_of(&geometry, tensor) else null,
        .query = query.items(T),
        .value = .{
            .current = value.items(T),
            .geometry = &geometry,
            .past = slice_optional(T, inputs, 5),
            .size = geometry.head_size_value,
        },
    };

    const targets: TargetsType(T) = .{
        .output = (try context_module.tensor_output(outputs, 0)).items(T),
        .scores = if (scores_tensor) |tensor| tensor.items(T) else null,
    };

    const settings = try settings_of(context, &geometry);
    const scratch = try context.scratch_take(F, geometry.scratch_count());
    const work = work_of(F, &geometry, scratch);

    try attention_heads(T, &.{
        .geometry = &geometry,
        .position = .{ .batch = 0, .head = 0, .sequence = 0 },
        .settings = &settings,
        .sources = &sources,
        .targets = &targets,
        .work = &work,
    });

    present_write(T, &sources.key, context_module.tensor_output_optional(outputs, 1));
    present_write(T, &sources.value, context_module.tensor_output_optional(outputs, 2));
}

fn work_of(comptime F: type, geometry: *const Geometry, scratch: []F) WorkType(F) {
    assert(scratch.len == geometry.scratch_count());
    assert(geometry.head_size_value > 0);

    const head_size: usize = @intCast(geometry.head_size);
    const head_size_value: usize = @intCast(geometry.head_size_value);

    return .{
        .accumulator = scratch[head_size..][0..head_size_value],
        .query = scratch[0..head_size],
        .scores = scratch[head_size + head_size_value ..],
    };
}

fn attention_heads(comptime T: type, template: *const RowType(T)) Error!void {
    assert(template.geometry.heads_query > 0);
    assert(template.work.scores.len == template.geometry.sequence_total);

    const geometry = template.geometry;

    for (0..@intCast(geometry.batch)) |batch| {
        for (0..@intCast(geometry.heads_query)) |head| {
            for (0..@intCast(geometry.sequence_query)) |sequence| {
                var row = template.*;

                row.position = .{ .batch = batch, .head = head, .sequence = sequence };

                try attention_row(T, &row);
            }
        }
    }
}

fn attention_row(comptime T: type, row: *const RowType(T)) Error!void {
    assert(row.position.batch < row.geometry.batch);
    assert(row.position.head < row.geometry.heads_query);

    const F = ComputeType(T);
    const geometry = row.geometry;

    const query_strides = geometry.strides(&.{
        .heads = geometry.heads_query,
        .sequence = geometry.sequence_query,
        .size = geometry.head_size,
    });

    const query_offset: usize = @intCast(query_strides.offset(&row.position));
    const query = row.sources.query[query_offset..][0..row.work.query.len];

    for (row.work.query, query) |*target, source| target.* = @floatCast(source);

    scores_compute(T, row);
    scores_store(T, row, 0);
    try bias_add(T, row);
    scores_store(T, row, 1);

    if (row.settings.softcap > 0) {
        const cap: F = row.settings.softcap;
        const inverse: F = 1.0 / cap;

        for (row.work.scores) |*score| score.* = cap * std.math.tanh(score.* * inverse);
    }

    scores_store(T, row, 2);
    softmax(F, row.work.scores);
    scores_store(T, row, 3);
    output_compute(T, row);
}

fn kv_position(row_position: *const Position, geometry: *const Geometry, time: u64) Position {
    assert(row_position.head < geometry.heads_query);
    assert(time < geometry.sequence_total);

    const group = @divExact(geometry.heads_query, geometry.heads_kv);

    const result: Position = .{
        .batch = row_position.batch,
        .head = @divFloor(row_position.head, group),
        .sequence = time,
    };

    assert(result.head < geometry.heads_kv);

    return result;
}

fn cache_row(comptime T: type, cache: *const CacheType(T), position: *const Position) []const T {
    assert(position.sequence < cache.geometry.sequence_total);
    assert(position.head < cache.geometry.heads_kv);

    const geometry = cache.geometry;
    const size: usize = @intCast(cache.size);

    if (position.sequence < geometry.sequence_past) {
        const past = cache.past orelse unreachable;
        const block = position.batch * geometry.heads_kv + position.head;
        const offset = (block * geometry.sequence_past + position.sequence) * cache.size;

        return past[@intCast(offset)..][0..size];
    }

    const strides = geometry.strides(&.{
        .heads = geometry.heads_kv,
        .sequence = geometry.sequence_kv,
        .size = cache.size,
    });

    const offset = strides.offset(&.{
        .batch = position.batch,
        .head = position.head,
        .sequence = position.sequence - geometry.sequence_past,
    });

    return cache.current[@intCast(offset)..][0..size];
}

fn scores_compute(comptime T: type, row: *const RowType(T)) void {
    assert(row.work.scores.len == row.geometry.sequence_total);
    assert(row.work.query.len == row.geometry.head_size);

    const F = ComputeType(T);
    const scale: F = row.settings.scale;

    for (row.work.scores, 0..) |*score, time| {
        const position = kv_position(&row.position, row.geometry, time);
        const key = cache_row(T, &row.sources.key, &position);
        var sum: F = 0;

        for (row.work.query, key) |left, right| sum += left * @as(F, @floatCast(right));

        score.* = sum * scale;
    }
}

fn scores_store(comptime T: type, row: *const RowType(T), mode: u8) void {
    assert(mode <= modes_max);
    assert(row.settings.mode <= modes_max);

    if (row.settings.mode != mode) return;

    const scores = row.targets.scores orelse return;
    const geometry = row.geometry;
    const block = row.position.batch * geometry.heads_query + row.position.head;
    const offset = (block * geometry.sequence_query + row.position.sequence) *
        geometry.sequence_total;
    const target = scores[@intCast(offset)..][0..row.work.scores.len];

    for (target, row.work.scores) |*result, score| result.* = @floatCast(score);
}

fn kv_length(comptime T: type, row: *const RowType(T)) u64 {
    assert(row.position.batch < row.geometry.batch);
    assert(row.geometry.sequence_total > 0);

    const lengths = row.sources.lengths orelse return row.geometry.sequence_total;
    const total: i64 = @intCast(row.geometry.sequence_total);
    const length = std.math.clamp(lengths[@intCast(row.position.batch)], 0, total);
    const result: u64 = @intCast(length);

    assert(result <= row.geometry.sequence_total);

    return result;
}

fn bias_add(comptime T: type, row: *const RowType(T)) Error!void {
    assert(row.work.scores.len == row.geometry.sequence_total);
    assert(row.position.sequence < row.geometry.sequence_query);

    const F = ComputeType(T);
    const infinity = std.math.inf(F);
    const limit = row.position.sequence + row.geometry.sequence_past;
    const length = kv_length(T, row);

    if (row.sources.mask != null) try mask_add(T, row);

    for (row.work.scores, 0..) |*score, time| {
        if (row.settings.causal) {
            if (time > limit) score.* -= infinity;
        }

        if (time >= length) score.* -= infinity;
    }
}

fn mask_add(comptime T: type, row: *const RowType(T)) Error!void {
    assert(row.sources.mask != null);
    assert(row.work.scores.len == row.geometry.sequence_total);

    const F = ComputeType(T);
    const mask = row.sources.mask orelse unreachable;
    const infinity = std.math.inf(F);
    const position = row.position;

    const base = position.batch * mask.strides[0] + position.head * mask.strides[1] +
        position.sequence * mask.strides[2];

    const start: usize = @intCast(base);
    const length: usize = @intCast(mask.length);
    const scores = row.work.scores[0..length];

    for (row.work.scores[length..]) |*score| score.* -= infinity;

    switch (mask.tensor.data_type) {
        .bool => for (scores, mask.tensor.items(bool)[start..][0..length]) |*score, keep| {
            if (!keep) score.* -= infinity;
        },
        inline .double, .float, .float16 => |data_type| {
            const values = mask.tensor.items(data_type.NativeType())[start..][0..length];

            for (scores, values) |*score, value| score.* += @floatCast(value);
        },
        else => return error.TypeUnsupported,
    }
}

fn softmax(comptime F: type, scores: []F) void {
    assert(scores.len > 0);
    assert(scores.len < std.math.maxInt(u32));

    var maximum = -std.math.inf(F);

    for (scores) |score| maximum = @max(maximum, score);

    var sum = @as(F, 0);

    for (scores) |*score| {
        score.* = @exp(score.* - maximum);
        sum += score.*;
    }

    if (!std.math.isNan(sum)) assert(sum >= 1.0);

    for (scores) |*score| score.* /= sum;
}

fn output_compute(comptime T: type, row: *const RowType(T)) void {
    assert(row.work.accumulator.len == row.geometry.head_size_value);
    assert(row.work.scores.len == row.geometry.sequence_total);

    const F = ComputeType(T);
    const geometry = row.geometry;

    @memset(row.work.accumulator, 0);

    for (row.work.scores, 0..) |weight, time| {
        const position = kv_position(&row.position, geometry, time);
        const value = cache_row(T, &row.sources.value, &position);

        for (row.work.accumulator, value) |*sum, element| {
            sum.* += weight * @as(F, @floatCast(element));
        }
    }

    const strides = geometry.strides(&.{
        .heads = geometry.heads_query,
        .sequence = geometry.sequence_query,
        .size = geometry.head_size_value,
    });

    const offset: usize = @intCast(strides.offset(&row.position));
    const target = row.targets.output[offset..][0..row.work.accumulator.len];

    for (target, row.work.accumulator) |*result, sum| result.* = @floatCast(sum);
}

fn present_write(comptime T: type, cache: *const CacheType(T), tensor: ?*Tensor) void {
    assert(cache.size > 0);
    assert(cache.geometry.heads_kv > 0);

    if (tensor) |present| assert(present.data_type.size() == @sizeOf(T));

    const present = tensor orelse return;
    const geometry = cache.geometry;
    const target = present.items(T);
    const size: usize = @intCast(cache.size);

    assert(target.len == geometry.batch * geometry.heads_kv * geometry.sequence_total * size);

    for (0..@intCast(geometry.batch)) |batch| {
        for (0..@intCast(geometry.heads_kv)) |head| {
            const block = (batch * geometry.heads_kv + head) * geometry.sequence_total;

            for (0..@intCast(geometry.sequence_total)) |time| {
                const position: Position = .{ .batch = batch, .head = head, .sequence = time };

                @memcpy(target[(block + time) * size ..][0..size], cache_row(T, cache, &position));
            }
        }
    }
}

fn rotary_of(context: *const Context, shapes: *const RotaryShapes) Error!Rotary {
    assert(shapes.input.rank <= Shape.rank_max);
    assert(context.opset >= 0);

    const input = shapes.input.dimensions;
    const rank = shapes.input.rank;
    const heads_requested = try context.int("num_heads", 0);
    const dimension_requested = try context.int("rotary_embedding_dim", 0);

    if (heads_requested < 0) return error.AttributeInvalid;
    if (dimension_requested < 0) return error.AttributeInvalid;

    if (rank != 3) {
        if (rank != 4) return error.ShapeInvalid;
    }

    const heads: u64 = if (rank == 4) input[1] else @intCast(heads_requested);

    if (heads == 0) return error.AttributeInvalid;

    if (rank == 3) {
        if (input[2] % heads != 0) return error.ShapeInvalid;
    }

    const head_size = if (rank == 4) input[3] else @divExact(input[2], heads);
    const dimension: u64 = if (dimension_requested > 0)
        @intCast(dimension_requested)
    else
        head_size;

    if (dimension > head_size) return error.AttributeInvalid;
    if (dimension % 2 != 0) return error.AttributeInvalid;

    const result: Rotary = .{
        .batch = input[0],
        .half = @divExact(dimension, 2),
        .head_size = head_size,
        .heads = heads,
        .interleaved = try context.int("interleaved", 0) != 0,
        .rank = rank,
        .sequence = if (rank == 4) input[2] else input[1],
    };

    try rotary_validate(&result, shapes);

    return result;
}

fn rotary_validate(rotary: *const Rotary, shapes: *const RotaryShapes) Error!void {
    assert(rotary.heads > 0);
    assert(shapes.cache.rank <= Shape.rank_max);

    const cache = shapes.cache;

    if (cache.rank == 0) return error.ShapeInvalid;
    if (cache.dimensions[cache.rank - 1] != rotary.half) return error.ShapeInvalid;
    if (rotary.half == 0) return error.ShapeInvalid;

    if (shapes.positions) |positions| {
        if (!positions.equal(&.{ rotary.batch, rotary.sequence })) return error.ShapeInvalid;
        if (cache.rank != 2) return error.ShapeInvalid;

        return;
    }

    if (!cache.equal(&.{ rotary.batch, rotary.sequence, rotary.half })) return error.ShapeInvalid;
}

fn infer_rotary(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const cosine = try context_module.input(inputs, 1);
    const sine = try context_module.input(inputs, 2);
    const positions = context_module.input_optional(inputs, 3);

    if (!type_supported(input.data_type)) return error.TypeUnsupported;
    if (cosine.data_type != input.data_type) return error.InputInvalid;
    if (sine.data_type != input.data_type) return error.InputInvalid;
    if (!sine.shape.equal(cosine.shape.slice())) return error.ShapeInvalid;

    if (positions) |operand| {
        if (operand.data_type != .int64) return error.InputInvalid;
    }

    _ = try rotary_of(context, &.{
        .cache = &cosine.shape,
        .input = &input.shape,
        .positions = if (positions) |operand| &operand.shape else null,
    });

    outputs[0].set(input.data_type, input.shape);
}

fn rotary_run(
    comptime T: type,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const cosine = try context_module.tensor_input(inputs, 1);
    const sine = try context_module.tensor_input(inputs, 2);
    const positions = context_module.tensor_input_optional(inputs, 3);
    const output = try context_module.tensor_output(outputs, 0);

    const rotary = try rotary_of(context, &.{
        .cache = &cosine.shape,
        .input = &input.shape,
        .positions = if (positions) |tensor| &tensor.shape else null,
    });

    const strides = rotary.strides();
    const half: usize = @intCast(rotary.half);
    const size: usize = @intCast(rotary.head_size);

    for (0..@intCast(rotary.batch)) |batch| {
        for (0..@intCast(rotary.sequence)) |sequence| {
            const flat = batch * rotary.sequence + sequence;
            const row = if (positions) |tensor|
                try cache_index(tensor, &cosine.shape, flat)
            else
                flat;

            const cache_offset: usize = @intCast(row * rotary.half);

            for (0..@intCast(rotary.heads)) |head| {
                const position: Position = .{ .batch = batch, .head = head, .sequence = sequence };
                const offset: usize = @intCast(strides.offset(&position));

                rotate(T, &.{
                    .cosine = cosine.items(T)[cache_offset..][0..half],
                    .input = input.items(T)[offset..][0..size],
                    .interleaved = rotary.interleaved,
                    .output = output.items(T)[offset..][0..size],
                    .sine = sine.items(T)[cache_offset..][0..half],
                });
            }
        }
    }
}

fn cache_index(positions: *const Tensor, cache: *const Shape, flat: u64) Error!u64 {
    assert(flat < positions.count());
    assert(cache.rank == 2);

    const cache_rows = cache.dimensions[0];
    const position = positions.items(i64)[@intCast(flat)];

    if (position < 0) return error.ValueInvalid;
    if (position >= cache_rows) return error.ValueInvalid;

    const result: u64 = @intCast(position);

    assert(result < cache_rows);

    return result;
}

fn rotate(comptime T: type, rotation: *const RotationType(T)) void {
    assert(rotation.cosine.len == rotation.sine.len);
    assert(rotation.input.len == rotation.output.len);
    assert(2 * rotation.cosine.len <= rotation.input.len);

    const F = ComputeType(T);
    const half = rotation.cosine.len;

    @memcpy(rotation.output[2 * half ..], rotation.input[2 * half ..]);

    for (0..half) |index| {
        const real_index = if (rotation.interleaved) 2 * index else index;
        const imaginary_index = if (rotation.interleaved) 2 * index + 1 else index + half;
        const real: F = @floatCast(rotation.input[real_index]);
        const imaginary: F = @floatCast(rotation.input[imaginary_index]);
        const cosine: F = @floatCast(rotation.cosine[index]);
        const sine: F = @floatCast(rotation.sine[index]);

        rotation.output[real_index] = @floatCast(cosine * real - sine * imaginary);
        rotation.output[imaginary_index] = @floatCast(sine * real + cosine * imaginary);
    }
}

test "softmax sums to one and ignores a constant shift" {
    var scores = [_]f32{ 0.5, -1.25, 3, 2 };
    var shifted = [_]f32{ 100.5, 98.75, 103, 102 };

    softmax(f32, &scores);
    softmax(f32, &shifted);

    var sum: f32 = 0;

    for (scores, shifted) |score, other| {
        sum += score;

        try std.testing.expectApproxEqAbs(score, other, 1e-6);
    }

    try std.testing.expectApproxEqAbs(1.0, sum, 1e-6);
    try std.testing.expect(scores[2] > scores[3]);
}

test "a rotation preserves each pair's length and its inverse restores the input" {
    const input = [_]f32{ 0.3, -1.2, 2.5, 0.7, 9, -4 };
    const angles = [_]f32{ 0.4, -1.3 };

    var cosine: [2]f32 = undefined;
    var sine: [2]f32 = undefined;
    var sine_inverse: [2]f32 = undefined;

    for (angles, 0..) |angle, index| {
        cosine[index] = @cos(angle);
        sine[index] = @sin(angle);
        sine_inverse[index] = -@sin(angle);
    }

    for ([_]bool{ false, true }) |interleaved| {
        var rotated: [6]f32 = undefined;
        var restored: [6]f32 = undefined;

        rotate(f32, &.{
            .cosine = &cosine,
            .input = &input,
            .interleaved = interleaved,
            .output = &rotated,
            .sine = &sine,
        });

        rotate(f32, &.{
            .cosine = &cosine,
            .input = &rotated,
            .interleaved = interleaved,
            .output = &restored,
            .sine = &sine_inverse,
        });

        const before = input[0] * input[0] + input[1] * input[1] + input[2] * input[2] +
            input[3] * input[3];
        const after = rotated[0] * rotated[0] + rotated[1] * rotated[1] +
            rotated[2] * rotated[2] + rotated[3] * rotated[3];

        try std.testing.expectApproxEqAbs(before, after, 1e-5);
        try std.testing.expectEqualSlices(f32, input[4..], rotated[4..]);

        for (input, restored) |expected, actual| {
            try std.testing.expectApproxEqAbs(expected, actual, 1e-5);
        }
    }
}

test "mask strides broadcast unit axes and right align short masks" {
    const geometry: Geometry = .{
        .batch = 2,
        .head_size = 8,
        .head_size_value = 8,
        .heads_kv = 3,
        .heads_query = 3,
        .rank = 4,
        .sequence_kv = 6,
        .sequence_past = 12,
        .sequence_query = 4,
        .sequence_total = 18,
    };

    const square = try Shape.init(&.{ 4, 18 });
    const batched = try Shape.init(&.{ 2, 1, 4, 10 });
    const wrong = try Shape.init(&.{ 3, 1, 4, 18 });

    try std.testing.expectEqual([4]u64{ 0, 0, 18, 1 }, try mask_strides(&geometry, &square));
    try std.testing.expectEqual([4]u64{ 40, 0, 10, 1 }, try mask_strides(&geometry, &batched));
    try std.testing.expectError(error.ShapeInvalid, mask_strides(&geometry, &wrong));
}

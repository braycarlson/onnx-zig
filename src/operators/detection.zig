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
    .non_max_suppression,
};

const Candidate = struct {
    index: u64,
    score: f64,
};

const Box = struct {
    x_max: f64,
    x_min: f64,
    y_max: f64,
    y_min: f64,
};

const Suppression = struct {
    batches: u64,
    boxes: *const Tensor,
    boxes_count: u64,
    center_point: bool,
    classes: u64,
    iou_threshold: f64,
    output_per_class_max: u64,
    score_threshold: f64,
    score_threshold_present: bool,
    scores: *const Tensor,
};

const Workspace = struct {
    candidates: []Candidate,
    selected: []u64,
};

const Selection = struct {
    suppression: *const Suppression,
    target: ?[]i64,
    workspace: *const Workspace,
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
        .non_max_suppression => try infer_suppression(context, inputs, outputs),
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
        .non_max_suppression => try execute_suppression(context, inputs, outputs),
        else => unreachable,
    }
}

fn workspace_bytes(boxes_count: u64) u64 {
    assert(boxes_count <= Shape.count_max);
    assert(@sizeOf(Candidate) >= @sizeOf(u64));

    const result = boxes_count * (@sizeOf(Candidate) + @sizeOf(u64));

    assert(result >= boxes_count);

    return result;
}

fn workspace_take(context: *const Context, boxes_count: u64) Error!Workspace {
    assert(boxes_count <= Shape.count_max);
    assert(context.opset >= 0);

    const candidate_bytes = boxes_count * @sizeOf(Candidate);
    const bytes = workspace_bytes(boxes_count);

    if (bytes > context.scratch.len) return error.CapacityExceeded;

    const candidates = try context.scratch_take(Candidate, boxes_count);
    const tail = context.scratch[@intCast(candidate_bytes)..@intCast(bytes)];
    const aligned: []align(@alignOf(u64)) u8 = @alignCast(tail);

    const result: Workspace = .{
        .candidates = candidates,
        .selected = std.mem.bytesAsSlice(u64, aligned),
    };

    assert(result.selected.len == boxes_count);

    return result;
}

fn scalar_optional(inputs: []const Value, index: u32) ?*const Tensor {
    assert(inputs.len < std.math.maxInt(u32));
    assert(index < std.math.maxInt(u32));

    const tensor = context_module.tensor_input_optional(inputs, index) orelse return null;

    if (tensor.count() == 0) return null;

    return tensor;
}

fn suppression_of(context: *const Context, inputs: []const Value) Error!Suppression {
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.opset >= 0);

    const boxes = try context_module.tensor_input(inputs, 0);
    const scores = try context_module.tensor_input(inputs, 1);
    const output_max = scalar_optional(inputs, 2);

    if (boxes.shape.rank != 3) return error.ShapeInvalid;
    if (scores.shape.rank != 3) return error.ShapeInvalid;
    if (boxes.shape.dimensions[2] != 4) return error.ShapeInvalid;
    if (scores.shape.dimensions[0] != boxes.shape.dimensions[0]) return error.ShapeInvalid;
    if (scores.shape.dimensions[2] != boxes.shape.dimensions[1]) return error.ShapeInvalid;

    const output_raw: i64 = if (output_max) |tensor| switch (try cast.load(tensor, 0)) {
        .signed => |value| value,
        else => return error.TypeUnsupported,
    } else 0;

    const center_point = try context.int("center_point_box", 0);

    if (center_point != 0) {
        if (center_point != 1) return error.AttributeInvalid;
    }

    const iou = scalar_optional(inputs, 3);
    const score = scalar_optional(inputs, 4);

    const result: Suppression = .{
        .batches = boxes.shape.dimensions[0],
        .boxes = boxes,
        .boxes_count = boxes.shape.dimensions[1],
        .center_point = center_point == 1,
        .classes = scores.shape.dimensions[1],
        .iou_threshold = if (iou) |tensor| try cast.load_float(tensor, 0) else 0,
        .output_per_class_max = @intCast(@max(output_raw, 0)),
        .score_threshold = if (score) |tensor| try cast.load_float(tensor, 0) else 0,
        .score_threshold_present = score != null,
        .scores = scores,
    };

    if (std.math.isNan(result.iou_threshold)) return error.ValueInvalid;

    assert(result.batches * result.boxes_count * 4 == boxes.count());

    return result;
}

fn infer_suppression(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const boxes = try context_module.input(inputs, 0);
    const scores = try context_module.input(inputs, 1);

    if (!data_type_module.contains(&data_type_module.floats, boxes.data_type)) {
        return error.TypeUnsupported;
    }

    if (scores.data_type != boxes.data_type) return error.InputInvalid;
    if (boxes.shape.rank != 3) return error.ShapeInvalid;

    var values: [5]Value = @splat(.absent);

    for (inputs[0..@min(inputs.len, values.len)], 0..) |*operand, index| {
        if (operand.kind == .absent) continue;

        values[index] = .{ .tensor = (try operand.known()).* };
    }

    const bytes = workspace_bytes(boxes.shape.dimensions[1]);

    if (bytes > context.scratch.len) return error.ShapeDeferred;

    context.scratch_request(bytes);

    const suppression = try suppression_of(context, values[0..@min(inputs.len, values.len)]);
    const workspace = try workspace_take(context, suppression.boxes_count);

    const count = try select(&.{
        .suppression = &suppression,
        .target = null,
        .workspace = &workspace,
    });

    outputs[0].set(.int64, try Shape.init(&.{ count, 3 }));
}

fn execute_suppression(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const output = try context_module.tensor_output(outputs, 0);
    const suppression = try suppression_of(context, inputs);
    const workspace = try workspace_take(context, suppression.boxes_count);

    const count = try select(&.{
        .suppression = &suppression,
        .target = output.items(i64),
        .workspace = &workspace,
    });

    assert(output.shape.equal(&.{ count, 3 }));
}

fn select(selection: *const Selection) Error!u64 {
    assert(selection.workspace.candidates.len == selection.suppression.boxes_count);
    assert(selection.workspace.selected.len == selection.suppression.boxes_count);

    if (selection.target) |rows| assert(@mod(rows.len, 3) == 0);

    const suppression = selection.suppression;
    const workspace = selection.workspace;

    var count: u64 = 0;

    for (0..@intCast(suppression.batches)) |batch| {
        for (0..@intCast(suppression.classes)) |class| {
            const selected = try select_class(suppression, workspace, .{ batch, class });

            if (selection.target) |rows| {
                try rows_write(rows, &.{
                    .batch = batch,
                    .boxes = workspace.selected[0..@intCast(selected)],
                    .class = class,
                    .offset = count,
                });
            }

            count += selected;
        }
    }

    if (selection.target) |rows| assert(rows.len == 3 * count);

    return count;
}

const Rows = struct {
    batch: u64,
    boxes: []const u64,
    class: u64,
    offset: u64,
};

fn rows_write(rows: []i64, selection: *const Rows) Error!void {
    assert(@mod(rows.len, 3) == 0);
    assert(selection.boxes.len <= std.math.maxInt(u32));

    if (3 * (selection.offset + selection.boxes.len) > rows.len) return error.ShapeInvalid;

    for (selection.boxes, 0..) |box, index| {
        const row: u64 = 3 * (selection.offset + index);

        rows[@intCast(row)] = @intCast(selection.batch);
        rows[@intCast(row + 1)] = @intCast(selection.class);
        rows[@intCast(row + 2)] = @intCast(box);
    }
}

fn candidate_before(context: void, left: Candidate, right: Candidate) bool {
    _ = context;

    assert(left.index != right.index);

    if (left.score != right.score) return left.score > right.score;

    return left.index < right.index;
}

fn select_class(
    suppression: *const Suppression,
    workspace: *const Workspace,
    pair: [2]u64,
) Error!u64 {
    assert(pair[0] < suppression.batches);
    assert(pair[1] < suppression.classes);
    assert(workspace.selected.len == suppression.boxes_count);

    const score_base = (pair[0] * suppression.classes + pair[1]) * suppression.boxes_count;

    var candidate_count: u64 = 0;

    for (0..@intCast(suppression.boxes_count)) |box| {
        const score = try cast.load_float(suppression.scores, score_base + box);
        const passes = !suppression.score_threshold_present or score > suppression.score_threshold;

        if (passes) {
            workspace.candidates[@intCast(candidate_count)] = .{ .index = box, .score = score };
            candidate_count += 1;
        }
    }

    const candidates = workspace.candidates[0..@intCast(candidate_count)];

    std.sort.pdq(Candidate, candidates, {}, candidate_before);

    var selected_count: u64 = 0;

    for (candidates) |candidate| {
        if (selected_count >= suppression.output_per_class_max) break;

        const box = try box_of(suppression, .{ pair[0], candidate.index });

        var kept = true;

        for (workspace.selected[0..@intCast(selected_count)]) |other_index| {
            const other = try box_of(suppression, .{ pair[0], other_index });

            const overlap: Overlap = .{
                .box = box,
                .other = other,
                .threshold = suppression.iou_threshold,
            };

            if (overlaps(&overlap)) {
                kept = false;

                break;
            }
        }

        if (kept) {
            workspace.selected[@intCast(selected_count)] = candidate.index;
            selected_count += 1;
        }
    }

    assert(selected_count <= candidate_count);

    return selected_count;
}

fn box_of(suppression: *const Suppression, pair: [2]u64) Error!Box {
    assert(pair[0] < suppression.batches);
    assert(pair[1] < suppression.boxes_count);

    const base = (pair[0] * suppression.boxes_count + pair[1]) * 4;
    const first = try cast.load_float(suppression.boxes, base);
    const second = try cast.load_float(suppression.boxes, base + 1);
    const third = try cast.load_float(suppression.boxes, base + 2);
    const fourth = try cast.load_float(suppression.boxes, base + 3);

    if (suppression.center_point) {
        return .{
            .x_max = first + third / 2.0,
            .x_min = first - third / 2.0,
            .y_max = second + fourth / 2.0,
            .y_min = second - fourth / 2.0,
        };
    }

    return .{
        .x_max = @max(second, fourth),
        .x_min = @min(second, fourth),
        .y_max = @max(first, third),
        .y_min = @min(first, third),
    };
}

const Overlap = struct {
    box: Box,
    other: Box,
    threshold: f64,
};

fn overlaps(overlap: *const Overlap) bool {
    assert(!std.math.isNan(overlap.threshold));
    assert(overlap.threshold <= std.math.inf(f64));

    const box = overlap.box;
    const other = overlap.other;
    const x_min = @max(box.x_min, other.x_min);
    const x_max = @min(box.x_max, other.x_max);
    const y_min = @max(box.y_min, other.y_min);
    const y_max = @min(box.y_max, other.y_max);

    if (x_max <= x_min) return false;
    if (y_max <= y_min) return false;

    const intersection: f64 = (x_max - x_min) * (y_max - y_min);
    const area = (box.x_max - box.x_min) * (box.y_max - box.y_min);
    const area_other = (other.x_max - other.x_min) * (other.y_max - other.y_min);
    const union_area: f64 = area + area_other - intersection;

    if (area <= 0) return false;
    if (area_other <= 0) return false;
    if (union_area <= 0) return false;

    const ratio: f64 = intersection / union_area;

    return ratio > overlap.threshold;
}

test "identical boxes overlap fully and disjoint boxes do not" {
    const box: Box = .{ .x_max = 1, .x_min = 0, .y_max = 1, .y_min = 0 };
    const shifted: Box = .{ .x_max = 3, .x_min = 2, .y_max = 1, .y_min = 0 };
    const half: Box = .{ .x_max = 1.5, .x_min = 0.5, .y_max = 1, .y_min = 0 };

    try std.testing.expect(overlaps(&.{ .box = box, .other = box, .threshold = 0.99 }));
    try std.testing.expect(!overlaps(&.{ .box = box, .other = shifted, .threshold = 0 }));
    try std.testing.expect(overlaps(&.{ .box = box, .other = half, .threshold = 0.3 }));
    try std.testing.expect(!overlaps(&.{ .box = box, .other = half, .threshold = 0.34 }));
}

test "candidates order by descending score and then ascending index" {
    var candidates = [_]Candidate{
        .{ .index = 0, .score = 0.5 },
        .{ .index = 1, .score = 0.9 },
        .{ .index = 2, .score = 0.5 },
        .{ .index = 3, .score = 0.1 },
    };

    std.sort.pdq(Candidate, &candidates, {}, candidate_before);

    var order: [4]u64 = undefined;

    for (candidates, &order) |candidate, *index| index.* = candidate.index;

    try std.testing.expectEqualSlices(u64, &.{ 1, 0, 2, 3 }, &order);
}

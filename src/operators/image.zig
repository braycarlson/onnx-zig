const std = @import("std");

const cast = @import("cast.zig");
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
    .affine_grid,
    .grid_sample,
    .resize,
    .upsample,
};

const taps_max = 64;
const inputs_max = 4;
const index_outside: i64 = -1;

const Mode = enum {
    cubic,
    linear,
    nearest,
};

const Transform = enum {
    align_corners,
    asymmetric,
    half_pixel,
    half_pixel_symmetric,
    pytorch_half_pixel,
    tf_crop_and_resize,
};

const Rounding = enum {
    ceil,
    floor,
    round_prefer_ceil,
    round_prefer_floor,
};

const Padding = enum {
    border,
    reflection,
    zeros,
};

const Taps = struct {
    count: u32,
    indices: [taps_max]i64,
    weights: [taps_max]f64,

    const empty: Taps = .{ .count = 0, .indices = @splat(0), .weights = @splat(0) };

    fn record(taps: *Taps, tap: Tap) Error!void {
        assert(taps.count <= taps_max);
        assert(tap.index >= index_outside);

        if (taps.count == taps_max) return error.CapacityExceeded;

        taps.indices[taps.count] = tap.index;
        taps.weights[taps.count] = tap.weight;
        taps.count += 1;

        assert(taps.count <= taps_max);
    }
};

const Tap = struct {
    index: i64,
    weight: f64,
};

const Resize = struct {
    antialias: bool,
    cubic_coefficient: f64,
    exclude_outside: bool,
    extrapolation: f64,
    mode: Mode,
    output: Shape,
    region_end: [Shape.rank_max]f64,
    region_start: [Shape.rank_max]f64,
    rounding: Rounding,
    scales: [Shape.rank_max]f64,
    transform: Transform,
};

const Axis = struct {
    coordinate: u64,
    index: u8,
    width: u64,
};

const Gather = struct {
    base: u64,
    rank: u8,
    source: *const Tensor,
    strides: [Shape.rank_max]u64,
};

const Sampler = struct {
    align_corners: bool,
    mode: Mode,
    padding: Padding,
};

const Interval = struct {
    maximum: f64,
    minimum: f64,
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

    switch (operator) {
        .resize, .upsample => {
            const source = try context_module.input(inputs, 0);

            if (!numeric_supported(source.data_type)) return error.TypeUnsupported;

            const resize = try resize_plan(operator, context, inputs);

            outputs[0].set(source.data_type, resize.output);
        },
        .grid_sample => try infer_grid_sample(inputs, outputs),
        .affine_grid => try infer_affine_grid(inputs, outputs),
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

    const target = try context_module.tensor_output(outputs, 0);

    switch (operator) {
        .resize, .upsample => {
            if (inputs.len > inputs_max) return error.InputInvalid;

            var operands: [inputs_max]Operand = @splat(Operand.absent);

            for (inputs, 0..) |*value, index| operands[index] = .of_value(value);

            const resize = try resize_plan(operator, context, operands[0..inputs.len]);
            const source = try context_module.tensor_input(inputs, 0);

            try resize_execute(&resize, source, target);
        },
        .grid_sample => try execute_grid_sample(context, inputs, target),
        .affine_grid => try execute_affine_grid(context, inputs, target),
        else => unreachable,
    }
}

fn numeric_supported(data_type: DataType) bool {
    return switch (data_type) {
        .float, .double, .float16, .bfloat16 => true,
        .int8, .int16, .int32, .int64 => true,
        .uint8, .uint16, .uint32, .uint64 => true,
        else => false,
    };
}

fn element_store(tensor: *Tensor, tap: Tap) Error!void {
    assert(tap.index >= 0);
    assert(tap.index < tensor.count());

    const rounding = !tensor.data_type.is_float() and std.math.isFinite(tap.weight);
    const value = if (rounding) cast.round_even(tap.weight) else tap.weight;

    try cast.store(tensor, @intCast(tap.index), .{ .float = value }, true);
}

fn mode_of(text: []const u8) Error!Mode {
    assert(text.len < std.math.maxInt(u32));

    if (std.mem.eql(u8, text, "nearest")) return .nearest;
    if (std.mem.eql(u8, text, "linear")) return .linear;
    if (std.mem.eql(u8, text, "bilinear")) return .linear;
    if (std.mem.eql(u8, text, "cubic")) return .cubic;
    if (std.mem.eql(u8, text, "bicubic")) return .cubic;

    return error.AttributeInvalid;
}

fn enum_of(comptime E: type, text: []const u8) Error!E {
    comptime assert(@typeInfo(E) == .@"enum");

    assert(text.len < std.math.maxInt(u32));

    return std.meta.stringToEnum(E, text) orelse error.AttributeInvalid;
}

fn resize_plan(operator: Operator, context: *const Context, inputs: []const Operand) Error!Resize {
    assert(inputs.len < std.math.maxInt(u32));
    assert(operator == .resize or operator == .upsample);

    const source = try context_module.input(inputs, 0);
    const modern = operator == .resize and context.opset >= 11;
    const mode = try mode_of(try context.string(&.{ .name = "mode", .default = "nearest" }));

    var result: Resize = .{
        .antialias = try context.int("antialias", 0) != 0,
        .cubic_coefficient = try context.float("cubic_coeff_a", -0.75),
        .exclude_outside = try context.int("exclude_outside", 0) != 0,
        .extrapolation = try context.float("extrapolation_value", 0),
        .mode = mode,
        .output = source.shape,
        .region_end = @splat(1),
        .region_start = @splat(0),
        .rounding = .floor,
        .scales = @splat(1),
        .transform = .asymmetric,
    };

    if (modern) {
        const transform: context_module.Text = .{
            .default = "half_pixel",
            .name = "coordinate_transformation_mode",
        };

        const rounding: context_module.Text = .{
            .default = "round_prefer_floor",
            .name = "nearest_mode",
        };

        result.transform = try enum_of(Transform, try context.string(&transform));
        result.rounding = try enum_of(Rounding, try context.string(&rounding));
    }

    if (result.mode == .nearest) result.antialias = false;

    try resize_dimensions(operator, context, inputs, &result);

    if (modern) {
        if (result.transform == .tf_crop_and_resize) try resize_region(context, inputs, &result);
    }

    assert(result.output.rank == source.shape.rank);

    return result;
}

fn resize_axes(context: *const Context, rank: u8, buffer: *[Shape.rank_max]u8) Error![]const u8 {
    assert(rank <= Shape.rank_max);
    assert(context.opset >= 0);

    if (context.opset < 18) {
        for (0..rank) |axis| buffer[axis] = @intCast(axis);

        return buffer[0..rank];
    }

    if (!context.has("axes")) {
        for (0..rank) |axis| buffer[axis] = @intCast(axis);

        return buffer[0..rank];
    }

    const axes = try context.ints("axes", &.{});

    if (axes.len > rank) return error.AttributeInvalid;

    for (axes, 0..) |axis_raw, position| {
        buffer[position] = Shape.axis_normalize(rank, axis_raw) orelse
            return error.AttributeInvalid;
    }

    const result = buffer[0..axes.len];

    assert(result.len <= rank);

    return result;
}

fn scales_tensor(
    operator: Operator,
    context: *const Context,
    inputs: []const Operand,
) Error!Scales {
    assert(inputs.len > 0);
    assert(context.opset >= 0);

    const modern = operator == .resize and context.opset >= 11;
    const index: u32 = if (modern) 2 else 1;
    const operand = context_module.input_optional(inputs, index) orelse return .absent;
    const tensor = try operand.known();

    if (tensor.count() == 0) return .absent;

    assert(tensor.count() > 0);

    return .{ .tensor = tensor };
}

fn resize_dimensions(
    operator: Operator,
    context: *const Context,
    inputs: []const Operand,
    resize: *Resize,
) Error!void {
    assert(inputs.len > 0);
    assert(resize.output.rank <= Shape.rank_max);

    const source = try context_module.input(inputs, 0);
    const rank = source.shape.rank;

    var axes_buffer: [Shape.rank_max]u8 = undefined;

    const axes = try resize_axes(context, rank, &axes_buffer);

    const attribute_scales = operator == .upsample and context.opset < 9;

    if (attribute_scales) {
        const scales = try context.floats("scales", &.{});

        if (scales.len != rank) return error.AttributeInvalid;

        for (scales, 0..) |scale, axis| {
            const width = source.shape.dimensions[axis];
            const axis_value: Axis = .{ .coordinate = 0, .index = @intCast(axis), .width = width };

            try resize_scale(resize, &axis_value, scale);
        }

        return;
    }

    const scales_found = try scales_tensor(operator, context, inputs);

    if (scales_found == .tensor) {
        const scales = scales_found.tensor;

        if (scales.count() != axes.len) return error.ShapeInvalid;

        for (axes, 0..) |axis, position| {
            const scale = try cast.load_float(scales, position);
            const width = source.shape.dimensions[axis];

            try resize_scale(resize, &.{ .coordinate = 0, .index = axis, .width = width }, scale);
        }

        return;
    }

    if (operator != .resize) return error.InputMissing;
    if (context.opset < 11) return error.InputMissing;

    const sizes_operand = try context_module.input(inputs, 3);
    const sizes = try sizes_operand.known();

    try resize_sizes(context, &.{ .axes = axes, .shape = &source.shape, .sizes = sizes }, resize);
}

fn resize_scale(resize: *Resize, axis: *const Axis, scale: f64) Error!void {
    assert(axis.index < Shape.rank_max);
    assert(axis.width <= Shape.count_max);

    if (!(scale > 0)) return error.ValueInvalid;

    const width: f64 = @floatFromInt(axis.width);

    resize.scales[axis.index] = scale;
    resize.output.dimensions[axis.index] = @intFromFloat(@floor(scale * width));
}

const Sizes = struct {
    axes: []const u8,
    shape: *const Shape,
    sizes: *const Tensor,
};

fn resize_sizes(context: *const Context, sizes: *const Sizes, resize: *Resize) Error!void {
    assert(sizes.axes.len <= sizes.shape.rank);
    assert(context.opset >= 0);

    if (sizes.sizes.count() != sizes.axes.len) return error.ShapeInvalid;

    var buffer: [Shape.rank_max]i64 = undefined;

    const requested = sizes.sizes.integers(&buffer) catch return error.ShapeInvalid;

    const policy_text: context_module.Text = .{
        .default = "stretch",
        .name = "keep_aspect_ratio_policy",
    };

    const policy = try context.string(&policy_text);
    const stretch = std.mem.eql(u8, policy, "stretch");
    const smaller = std.mem.eql(u8, policy, "not_smaller");
    const larger = std.mem.eql(u8, policy, "not_larger");
    const known = stretch or smaller or larger;

    if (!known) return error.AttributeInvalid;

    var chosen: f64 = if (smaller) 0 else std.math.inf(f64);

    for (sizes.axes, requested) |axis, size| {
        if (size < 0) return error.ShapeInvalid;

        const width: f64 = @floatFromInt(sizes.shape.dimensions[axis]);
        const scale = @as(f64, @floatFromInt(size)) / width;

        resize.scales[axis] = scale;
        resize.output.dimensions[axis] = @intCast(size);
        chosen = if (smaller) @max(chosen, scale) else @min(chosen, scale);
    }

    if (stretch) return;

    for (sizes.axes) |axis| {
        const width: f64 = @floatFromInt(sizes.shape.dimensions[axis]);

        resize.scales[axis] = chosen;
        resize.output.dimensions[axis] = @intFromFloat(@floor(chosen * width + 0.5));
    }
}

fn resize_region(context: *const Context, inputs: []const Operand, resize: *Resize) Error!void {
    assert(inputs.len > 0);
    assert(resize.transform == .tf_crop_and_resize);

    const operand = context_module.input_optional(inputs, 1) orelse return;
    const region = try operand.known();
    const rank = resize.output.rank;

    var axes_buffer: [Shape.rank_max]u8 = undefined;

    const axes = try resize_axes(context, rank, &axes_buffer);

    if (region.count() == 0) return;
    if (region.count() != axes.len * 2) return error.ShapeInvalid;

    for (axes, 0..) |axis, position| {
        resize.region_start[axis] = try cast.load_float(region, position);
        resize.region_end[axis] = try cast.load_float(region, position + axes.len);
    }
}

fn resize_execute(resize: *const Resize, source: *const Tensor, target: *Tensor) Error!void {
    assert(target.shape.equal(resize.output.slice()));
    assert(source.shape.rank == target.shape.rank);

    const rank = source.shape.rank;
    const total = target.count();

    if (total == 0) return;

    var taps: [Shape.rank_max]Taps = @splat(Taps.empty);
    var computed: [Shape.rank_max]u64 = @splat(std.math.maxInt(u64));
    var outside: [Shape.rank_max]bool = @splat(false);
    var coordinate: [Shape.rank_max]u64 = @splat(0);

    const gather: Gather = .{
        .base = 0,
        .rank = rank,
        .source = source,
        .strides = source.shape.strides(),
    };

    for (0..@intCast(total)) |index| {
        for (0..rank) |axis| {
            if (computed[axis] == coordinate[axis]) continue;

            const axis_value: Axis = .{
                .coordinate = coordinate[axis],
                .index = @intCast(axis),
                .width = source.shape.dimensions[axis],
            };

            outside[axis] = try resize_taps(resize, &axis_value, &taps[axis]);
            computed[axis] = coordinate[axis];
        }

        const extrapolate = std.mem.findScalar(bool, outside[0..rank], true) != null;
        const value = if (extrapolate) resize.extrapolation else try gather_sum(&gather, &taps);

        try element_store(target, .{ .index = @intCast(index), .weight = value });
        coordinate_step(&target.shape, &coordinate);
    }
}

fn coordinate_step(shape: *const Shape, coordinate: *[Shape.rank_max]u64) void {
    assert(shape.rank <= Shape.rank_max);
    assert(shape.count() > 0);

    var axis: u32 = shape.rank;

    while (axis > 0) {
        axis -= 1;
        coordinate[axis] += 1;

        if (coordinate[axis] < shape.dimensions[axis]) return;

        coordinate[axis] = 0;
    }
}

fn resize_origin(resize: *const Resize, axis: *const Axis) f64 {
    assert(axis.index < Shape.rank_max);
    assert(axis.width > 0);

    const scale = resize.scales[axis.index];
    const width: f64 = @floatFromInt(axis.width);
    const position: f64 = @floatFromInt(axis.coordinate);
    const output_width = scale * width;
    const output_count: f64 = @floatFromInt(resize.output.dimensions[axis.index]);
    const single = output_width == 1;

    const result = switch (resize.transform) {
        .align_corners => if (single) 0 else position * (width - 1.0) / (output_width - 1.0),
        .asymmetric => position / scale,
        .tf_crop_and_resize => crop: {
            const start = resize.region_start[axis.index];
            const span = resize.region_end[axis.index] - start;
            const offset = start * (width - 1);

            if (single) break :crop span * (width - 1.0) * 0.5 + offset;

            break :crop position * span * (width - 1.0) / (output_width - 1.0) + offset;
        },
        .pytorch_half_pixel => if (single) -0.5 else (position + 0.5) / scale - 0.5,
        .half_pixel => (position + 0.5) / scale - 0.5,
        .half_pixel_symmetric => symmetric: {
            const adjustment = output_count / output_width;
            const offset = width * 0.5 * (1 - adjustment);

            break :symmetric offset + (position + 0.5) / scale - 0.5;
        },
    };

    assert(!std.math.isInf(result) or std.math.isInf(scale));

    return result;
}

fn resize_taps(resize: *const Resize, axis: *const Axis, taps: *Taps) Error!bool {
    assert(axis.index < Shape.rank_max);
    assert(axis.width > 0);

    const origin = resize_origin(resize, axis);

    if (resize.transform == .tf_crop_and_resize) {
        const width: f64 = @floatFromInt(axis.width);

        if (origin < 0) return true;
        if (origin > width - 1) return true;
    }

    const integral = origin == @floor(origin);
    const ratio = if (integral) 1 else origin - @floor(origin);

    var weights: [taps_max]f64 = undefined;

    const fraction: Fraction = .{ .ratio = ratio, .scale = resize.scales[axis.index] };
    const count = try resize_coefficients(resize, fraction, &weights);

    assert(count % 2 == 0);

    const pad: i64 = @intCast(@divExact(count, 2));
    const limit: i64 = @as(i64, @intCast(axis.width)) + 2 * pad;
    const center: i64 = @intFromFloat(@ceil(origin + @as(f64, @floatFromInt(pad))));
    const start = std.math.clamp(center - pad, 0, limit - @as(i64, count));
    const width_signed: i64 = @intCast(axis.width);

    var total: f64 = 0;

    for (weights[0..count], 0..) |*weight, position| {
        const original = start + @as(i64, @intCast(position)) - pad;
        const inside = original >= 0 and original < width_signed;
        const excluded = resize.exclude_outside and !inside;

        if (excluded) weight.* = 0;

        total += weight.*;
    }

    taps.* = Taps.empty;

    for (weights[0..count], 0..) |weight, position| {
        const original = start + @as(i64, @intCast(position)) - pad;
        const normalized = if (resize.exclude_outside) weight / total else weight;

        if (normalized == 0) continue;

        const index = std.math.clamp(original, 0, width_signed - 1);

        try taps.record(.{ .index = index, .weight = normalized });
    }

    return false;
}

const Scales = union(enum) {
    absent,
    tensor: *const Tensor,
};

const Fraction = struct {
    ratio: f64,
    scale: f64,
};

fn resize_coefficients(
    resize: *const Resize,
    fraction: Fraction,
    weights: *[taps_max]f64,
) Error!u32 {
    assert(fraction.ratio > 0);
    assert(fraction.ratio <= 1);

    const ratio = fraction.ratio;

    switch (resize.mode) {
        .nearest => {
            const choice = nearest_choice(resize.rounding, ratio);

            weights[0] = if (choice) 0 else 1;
            weights[1] = if (choice) 1 else 0;

            return 2;
        },
        .linear => {
            if (resize.antialias) return linear_antialias(fraction, weights);

            weights[0] = 1 - ratio;
            weights[1] = ratio;

            return 2;
        },
        .cubic => {
            const coefficient = resize.cubic_coefficient;

            if (resize.antialias) return cubic_antialias(coefficient, fraction, weights);

            weights[0] = cubic_kernel(.{ .coefficient = coefficient, .distance = ratio + 1 });
            weights[1] = cubic_kernel(.{ .coefficient = coefficient, .distance = ratio });
            weights[2] = cubic_kernel(.{ .coefficient = coefficient, .distance = 1 - ratio });
            weights[3] = cubic_kernel(.{ .coefficient = coefficient, .distance = 2 - ratio });

            return 4;
        },
    }
}

fn nearest_choice(rounding: Rounding, ratio: f64) bool {
    assert(ratio > 0);
    assert(ratio <= 1);

    if (ratio == 1) return true;

    return switch (rounding) {
        .round_prefer_floor => ratio > 0.5,
        .round_prefer_ceil => ratio >= 0.5,
        .floor => false,
        .ceil => true,
    };
}

const Cubic = struct {
    coefficient: f64,
    distance: f64,
};

fn cubic_kernel(cubic: Cubic) f64 {
    assert(!std.math.isNan(cubic.coefficient));
    assert(!std.math.isNan(cubic.distance));

    const coefficient = cubic.coefficient;
    const distance = @abs(cubic.distance);
    const square = distance * distance;
    const cube = square * distance;
    const near = (coefficient + 2) * cube - (coefficient + 3) * square + 1;
    const far = coefficient * cube - 5 * coefficient * square + 8 * coefficient * distance -
        4 * coefficient;
    const result = if (distance <= 1) near else if (distance < 2) far else 0;

    assert(!std.math.isNan(result));

    return result;
}

fn linear_antialias(fraction: Fraction, weights: *[taps_max]f64) Error!u32 {
    assert(fraction.scale > 0);
    assert(fraction.ratio <= 1);

    const scale = @min(fraction.scale, 1);
    const start: i64 = @as(i64, @intFromFloat(@floor(-1.0 / scale))) + 1;
    const footprint = 2 - 2 * start;

    if (footprint > taps_max) return error.CapacityExceeded;

    const count: u32 = @intCast(footprint);

    var total: f64 = 0;

    for (weights[0..count], 0..) |*weight, position| {
        const offset: f64 = @floatFromInt(start + @as(i64, @intCast(position)));
        const argument = (offset - fraction.ratio) * scale;

        weight.* = std.math.clamp(1 - @abs(argument), 0, 1);
        total += weight.*;
    }

    for (weights[0..count]) |*weight| weight.* /= total;

    assert(count % 2 == 0);

    return count;
}

fn cubic_antialias(coefficient: f64, fraction: Fraction, weights: *[taps_max]f64) Error!u32 {
    assert(fraction.scale > 0);
    assert(!std.math.isNan(coefficient));

    const scale = @min(fraction.scale, 1);
    const start: i64 = @as(i64, @intFromFloat(@floor(-2.0 / scale))) + 1;
    const footprint = 2 - 2 * start;

    if (footprint > taps_max) return error.CapacityExceeded;

    const count: u32 = @intCast(footprint);

    var total: f64 = 0;

    for (weights[0..count], 0..) |*weight, position| {
        const offset: f64 = @floatFromInt(start + @as(i64, @intCast(position)));

        weight.* = cubic_kernel(.{
            .coefficient = coefficient,
            .distance = scale * (offset - fraction.ratio),
        });

        total += weight.*;
    }

    for (weights[0..count]) |*weight| weight.* /= total;

    assert(count % 2 == 0);

    return count;
}

fn gather_sum(gather: *const Gather, taps: *const [Shape.rank_max]Taps) Error!f64 {
    assert(gather.rank <= Shape.rank_max);
    assert(gather.base < gather.source.count() or gather.source.count() == 0);

    var combinations: u64 = 1;

    for (taps[0..gather.rank]) |*axis_taps| combinations *= axis_taps.count;

    assert(combinations > 0);

    var loaded = false;
    var position: [Shape.rank_max]u32 = @splat(0);
    var result: f64 = 0;

    for (0..@intCast(combinations)) |_| {
        var weight: f64 = 1;
        var offset: u64 = gather.base;
        var outside = false;

        for (0..gather.rank) |axis| {
            const index = taps[axis].indices[position[axis]];

            weight *= taps[axis].weights[position[axis]];

            if (index == index_outside) {
                outside = true;
            } else {
                offset += @as(u64, @intCast(index)) * gather.strides[axis];
            }
        }

        if (!outside) {
            result += weight * try cast.load_float(gather.source, offset);
            loaded = true;
        }

        tap_step(gather.rank, taps, &position);
    }

    if (!loaded) assert(result == 0);

    return result;
}

fn tap_step(rank: u8, taps: *const [Shape.rank_max]Taps, position: *[Shape.rank_max]u32) void {
    assert(rank <= Shape.rank_max);
    assert(position.len == Shape.rank_max);

    var axis: u32 = rank;

    while (axis > 0) {
        axis -= 1;
        position[axis] += 1;

        if (position[axis] < taps[axis].count) return;

        position[axis] = 0;
    }
}

fn infer_grid_sample(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const source = try context_module.input(inputs, 0);
    const grid = try context_module.input(inputs, 1);
    const rank = source.shape.rank;

    if (!numeric_supported(source.data_type)) return error.TypeUnsupported;
    if (!grid.data_type.is_float()) return error.TypeUnsupported;
    if (rank < 3) return error.ShapeInvalid;
    if (grid.shape.rank != rank) return error.ShapeInvalid;
    if (grid.shape.dimensions[0] != source.shape.dimensions[0]) return error.ShapeInvalid;
    if (grid.shape.dimensions[rank - 1] != rank - 2) return error.ShapeInvalid;

    var shape = source.shape;

    for (2..rank) |axis| shape.dimensions[axis] = grid.shape.dimensions[axis - 1];

    outputs[0].set(source.data_type, shape);
}

fn sampler_of(context: *const Context) Error!Sampler {
    assert(context.opset >= 0);
    assert(context.node.operator.len > 0);

    const default_mode = if (context.opset >= 20) "linear" else "bilinear";
    const mode = try context.string(&.{ .name = "mode", .default = default_mode });
    const padding = try context.string(&.{ .name = "padding_mode", .default = "zeros" });

    const result: Sampler = .{
        .align_corners = try context.int("align_corners", 0) != 0,
        .mode = try mode_of(mode),
        .padding = try enum_of(Padding, padding),
    };

    assert(padding.len > 0);

    return result;
}

fn execute_grid_sample(context: *const Context, inputs: []const Value, target: *Tensor) Error!void {
    assert(inputs.len > 0);
    assert(target.data_type != .undefined);

    const source = try context_module.tensor_input(inputs, 0);
    const grid = try context_module.tensor_input(inputs, 1);
    const sampler = try sampler_of(context);
    const rank = source.shape.rank;
    const spatial: u8 = rank - 2;
    const batches = source.shape.dimensions[0];
    const channels = source.shape.dimensions[1];
    const plane = @divExact(source.count(), @max(batches * channels, 1));
    const points = @divExact(target.count(), @max(batches * channels, 1));

    var strides: [Shape.rank_max]u64 = @splat(0);

    const source_strides = source.shape.strides();

    @memcpy(strides[0..spatial], source_strides[2..rank]);

    var taps: [Shape.rank_max]Taps = @splat(Taps.empty);

    for (0..@intCast(batches)) |batch| {
        for (0..@intCast(points)) |point| {
            const grid_base = (batch * points + point) * spatial;

            for (0..spatial) |axis| {
                const normalized = try cast.load_float(grid, grid_base + spatial - 1 - axis);
                const width = source.shape.dimensions[2 + axis];

                if (std.math.isInf(normalized)) return error.ValueInvalid;
                if (width == 0) return error.ShapeInvalid;

                const axis_value: Axis = .{ .coordinate = 0, .index = 0, .width = width };

                try sample_taps(sampler, &axis_value, normalized, &taps[axis]);
            }

            for (0..@intCast(channels)) |channel| {
                const plane_index = batch * channels + channel;

                const gather: Gather = .{
                    .base = plane_index * plane,
                    .rank = spatial,
                    .source = source,
                    .strides = strides,
                };

                const value = try gather_sum(&gather, &taps);

                const index: i64 = @intCast(plane_index * points + point);

                try element_store(target, .{ .index = index, .weight = value });
            }
        }
    }
}

fn sample_taps(sampler: Sampler, axis: *const Axis, normalized: f64, taps: *Taps) Error!void {
    assert(axis.width > 0);
    assert(!std.math.isInf(normalized));

    const width: f64 = @floatFromInt(axis.width);
    const interval: Interval = if (sampler.align_corners)
        .{ .maximum = width - 1, .minimum = 0 }
    else
        .{ .maximum = width - 0.5, .minimum = -0.5 };
    const denormalized: f64 = denormalize(sampler, axis, @floatCast(normalized));
    const nearest = sampler.mode == .nearest and std.math.isFinite(denormalized);
    const rounded = if (nearest) cast.round_even(denormalized) else denormalized;
    const origin = sample_pad(sampler, axis, interval, rounded);
    const floor = @floor(origin);
    const base: i64 = @intFromFloat(floor);
    const fraction = origin - floor;

    taps.* = Taps.empty;

    switch (sampler.mode) {
        .nearest => {
            const tap: Tap = .{ .index = @intFromFloat(@trunc(origin)), .weight = 1 };

            try taps.record(sample_tap(sampler, axis, interval, tap));
        },
        .linear => {
            const low: Tap = .{ .index = base, .weight = 1 - fraction };
            const high: Tap = .{ .index = base + 1, .weight = fraction };

            try taps.record(sample_tap(sampler, axis, interval, low));
            try taps.record(sample_tap(sampler, axis, interval, high));
        },
        .cubic => {
            const distances = [4]f64{ fraction + 1, fraction, 1 - fraction, 2 - fraction };

            for (distances, 0..) |distance, position| {
                const index = base - 1 + @as(i64, @intCast(position));
                const weight = cubic_kernel(.{ .coefficient = -0.75, .distance = distance });
                const tap: Tap = .{ .index = index, .weight = weight };

                try taps.record(sample_tap(sampler, axis, interval, tap));
            }
        },
    }
}

fn denormalize(sampler: Sampler, axis: *const Axis, grid: f32) f32 {
    assert(axis.width > 0);
    assert(!std.math.isNan(grid));

    const width: f32 = @floatFromInt(axis.width);
    const result = if (sampler.align_corners)
        (grid + 1.0) * 0.5 * (width - 1.0)
    else
        ((grid + 1.0) * width - 1.0) * 0.5;

    assert(!std.math.isNan(result));

    return result;
}

fn sample_pad(sampler: Sampler, axis: *const Axis, interval: Interval, position: f64) f64 {
    assert(axis.width > 0);
    assert(interval.maximum >= interval.minimum);
    assert(!std.math.isNan(position));

    const below = position < interval.minimum;
    const above = position > interval.maximum;
    const outside = below or above;

    if (!outside) return position;

    const limit: f64 = @floatFromInt(axis.width - 1);

    const narrowed: f32 = switch (sampler.padding) {
        .border => @floatCast(std.math.clamp(position, 0, limit)),
        .reflection => @floatCast(reflect(position, interval)),
        .zeros => @floatCast(position),
    };

    assert(!std.math.isNan(narrowed));

    return narrowed;
}

fn sample_tap(sampler: Sampler, axis: *const Axis, interval: Interval, tap: Tap) Tap {
    assert(axis.width > 0);
    assert(interval.maximum >= interval.minimum);

    assert(!std.math.isNan(tap.weight));

    const width: i64 = @intCast(axis.width);
    const inside = tap.index >= 0 and tap.index < width;

    const index = switch (sampler.padding) {
        .zeros => if (inside) tap.index else index_outside,
        .border => std.math.clamp(tap.index, 0, width - 1),
        .reflection => reflected: {
            const value = reflect(@floatFromInt(tap.index), interval);

            break :reflected std.math.clamp(@as(i64, @intFromFloat(@trunc(value))), 0, width - 1);
        },
    };

    assert(index >= index_outside);

    return .{ .index = index, .weight = tap.weight };
}

fn reflect(value: f64, interval: Interval) f64 {
    assert(interval.maximum >= interval.minimum);
    assert(!std.math.isNan(value));

    const span = interval.maximum - interval.minimum;

    if (span == 0) return interval.minimum;

    const below = value < interval.minimum;
    const above = value > interval.maximum;
    const distance = if (below) interval.minimum - value else value - interval.maximum;
    const turns = @divTrunc(distance, span);
    const remainder = distance - turns * span;
    const even = @mod(turns, 2) == 0;
    const toward_minimum = interval.minimum + remainder;
    const toward_maximum = interval.maximum - remainder;
    const reflected_below = if (even) toward_minimum else toward_maximum;
    const reflected_above = if (even) toward_maximum else toward_minimum;
    const result = if (below) reflected_below else if (above) reflected_above else value;

    assert(result >= interval.minimum - span);

    return result;
}

fn infer_affine_grid(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const theta = try context_module.input(inputs, 0);
    const size_operand = try context_module.input(inputs, 1);
    const size = try size_operand.known();

    var buffer: [Shape.rank_max]i64 = undefined;

    const dimensions = size.integers(&buffer) catch return error.ShapeInvalid;

    if (!theta.data_type.is_float()) return error.TypeUnsupported;
    if (dimensions.len < 4) return error.ShapeInvalid;
    if (dimensions.len > 5) return error.ShapeInvalid;
    if (theta.shape.rank != 3) return error.ShapeInvalid;

    const spatial = dimensions.len - 2;

    if (theta.shape.dimensions[1] != spatial) return error.ShapeInvalid;
    if (theta.shape.dimensions[2] != spatial + 1) return error.ShapeInvalid;

    var shape_signed: [Shape.rank_max]i64 = undefined;

    shape_signed[0] = dimensions[0];
    @memcpy(shape_signed[1 .. spatial + 1], dimensions[2..]);
    shape_signed[spatial + 1] = @intCast(spatial);

    outputs[0].set(theta.data_type, try Shape.from_signed(shape_signed[0 .. spatial + 2]));
}

fn execute_affine_grid(context: *const Context, inputs: []const Value, target: *Tensor) Error!void {
    assert(inputs.len > 0);
    assert(target.shape.rank >= 4);

    const theta = try context_module.tensor_input(inputs, 0);
    const align_corners = try context.int("align_corners", 0) != 0;
    const rank = target.shape.rank;
    const spatial: u8 = rank - 2;
    const batches = target.shape.dimensions[0];
    const points = @divExact(target.count(), @max(batches * spatial, 1));

    var coordinate: [Shape.rank_max]u64 = @splat(0);

    const grid_shape = try Shape.init(target.shape.dimensions[1 .. rank - 1]);

    for (0..@intCast(batches)) |batch| {
        coordinate = @splat(0);

        for (0..@intCast(points)) |point| {
            var homogeneous: [Shape.rank_max]f64 = @splat(1);

            for (0..spatial) |axis| {
                const dimension = spatial - 1 - axis;
                const length = grid_shape.dimensions[dimension];

                homogeneous[axis] = affine_base(&.{
                    .align_corners = align_corners,
                    .index = coordinate[dimension],
                    .length = length,
                });
            }

            for (0..spatial) |row| {
                var sum: f64 = 0;

                for (0..spatial + 1) |column| {
                    const theta_index = (batch * spatial + row) * (spatial + 1) + column;

                    sum += try cast.load_float(theta, theta_index) * homogeneous[column];
                }

                const index = (batch * points + point) * spatial + row;

                try element_store(target, .{ .index = @intCast(index), .weight = sum });
            }

            coordinate_step(&grid_shape, &coordinate);
        }
    }
}

const Base = struct {
    align_corners: bool,
    index: u64,
    length: u64,
};

fn affine_base(base: *const Base) f64 {
    assert(base.index < base.length);
    assert(base.length > 0);

    const position: f64 = @floatFromInt(base.index);
    const count: f64 = @floatFromInt(base.length);
    const single = base.length == 1;
    const step = 2.0 / count;
    const centered = -1.0 + step * 0.5 + position * step;
    const cornered = if (single) -1.0 else -1.0 + position * (2.0 / (count - 1.0));
    const result = if (base.align_corners) cornered else centered;

    assert(result >= -1.0);
    assert(result <= 1.0 + 1e-9);

    return result;
}

test "cubic and linear coefficients form a partition of unity" {
    var resize: Resize = .{
        .antialias = false,
        .cubic_coefficient = -0.75,
        .exclude_outside = false,
        .extrapolation = 0,
        .mode = .cubic,
        .output = Shape.scalar,
        .region_end = @splat(1),
        .region_start = @splat(0),
        .rounding = .round_prefer_floor,
        .scales = @splat(1),
        .transform = .half_pixel,
    };

    var weights: [taps_max]f64 = undefined;

    for ([_]f64{ 0.1, 0.25, 0.5, 0.9, 1 }) |ratio| {
        for ([_]bool{ false, true }) |antialias| {
            resize.antialias = antialias;

            for ([_]Mode{ .cubic, .linear }) |mode| {
                resize.mode = mode;

                const fraction: Fraction = .{ .ratio = ratio, .scale = 0.4 };
                const count = try resize_coefficients(&resize, fraction, &weights);

                var sum: f64 = 0;

                for (weights[0..count]) |weight| sum += weight;

                assert(count >= 2);

                try std.testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-12);
            }
        }
    }
}

test "resize at unit scale reproduces its input" {
    var storage: [24]u8 align(Tensor.alignment_bytes) = @splat(0);
    var result_storage: [24]u8 align(Tensor.alignment_bytes) = @splat(0);

    const shape = try Shape.init(&.{ 2, 3 });
    const source: Tensor = .{ .data_type = .float, .shape = shape, .bytes = &storage };

    var target: Tensor = .{ .data_type = .float, .shape = shape, .bytes = &result_storage };

    @memcpy(source.items(f32), &[_]f32{ 1, -2, 6, 3, 0.5, 9 });

    var resize: Resize = .{
        .antialias = false,
        .cubic_coefficient = -0.75,
        .exclude_outside = true,
        .extrapolation = 0,
        .mode = .cubic,
        .output = shape,
        .region_end = @splat(1),
        .region_start = @splat(0),
        .rounding = .round_prefer_floor,
        .scales = @splat(1),
        .transform = .half_pixel,
    };

    for ([_]Mode{ .nearest, .linear, .cubic }) |mode| {
        resize.mode = mode;
        @memset(target.items(f32), 0);

        try resize_execute(&resize, &source, &target);

        assert(target.count() == source.count());

        try std.testing.expectEqualSlices(f32, source.items(f32), target.items(f32));
    }
}

test "reflection folds a coordinate back inside its interval" {
    const interval: Interval = .{ .maximum = 2.5, .minimum = -0.5 };

    for ([_]f64{ -7.25, -3.5, -0.75, 0, 1.25, 2.75, 6, 11.5 }) |value| {
        const result = reflect(value, interval);
        const period = 2 * (interval.maximum - interval.minimum);
        const folded = @mod(value - interval.minimum, period);
        const expected = interval.minimum + @min(folded, period - folded);

        assert(period > 0);

        try std.testing.expect(result >= interval.minimum);
        try std.testing.expect(result <= interval.maximum);
        try std.testing.expectApproxEqAbs(expected, result, 1e-12);
    }
}

test "affine base coordinates are symmetric about zero" {
    for ([_]bool{ false, true }) |align_corners| {
        for (2..6) |length| {
            for (0..length) |index| {
                const low = affine_base(&.{
                    .align_corners = align_corners,
                    .index = index,
                    .length = length,
                });

                const high = affine_base(&.{
                    .align_corners = align_corners,
                    .index = length - 1 - index,
                    .length = length,
                });

                assert(low >= -1);

                try std.testing.expectApproxEqAbs(@as(f64, 0), low + high, 1e-12);
            }
        }
    }
}

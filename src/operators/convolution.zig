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
    .column_to_image,
    .convolution,
    .convolution_integer,
    .convolution_transpose,
    .deformable_convolution,
    .quantized_convolution,
};

pub const spatial_max: u8 = Shape.rank_max - 2;

const chunk_budget: u64 = 1 << 18;
const chunk_minimum: u64 = 64;
const scratch_slack: u64 = 64;

pub const AutoPad = enum {
    not_set,
    same_lower,
    same_upper,
    valid,
};

pub const Window = struct {
    dilations: [spatial_max]u64,
    kernel: [spatial_max]u64,
    pads_begin: [spatial_max]u64,
    pads_end: [spatial_max]u64,
    rank: u8,
    strides: [spatial_max]u64,

    pub fn extent(window: *const Window, axis: u8) u64 {
        assert(axis < window.rank);
        assert(window.kernel[axis] > 0);

        const result = (window.kernel[axis] - 1) * window.dilations[axis] + 1;

        assert(result >= window.kernel[axis]);

        return result;
    }
};

pub const Geometry = struct {
    base: [spatial_max]u64,
    image: [spatial_max]u64,
    window: Window,

    pub fn base_count(geometry: *const Geometry) u64 {
        assert(geometry.window.rank > 0);
        assert(geometry.window.rank <= spatial_max);

        return product_of(geometry.base[0..geometry.window.rank]);
    }

    pub fn image_count(geometry: *const Geometry) u64 {
        assert(geometry.window.rank > 0);
        assert(geometry.window.rank <= spatial_max);

        return product_of(geometry.image[0..geometry.window.rank]);
    }

    pub fn kernel_count(geometry: *const Geometry) u64 {
        assert(geometry.window.rank > 0);
        assert(geometry.window.rank <= spatial_max);

        return product_of(geometry.window.kernel[0..geometry.window.rank]);
    }
};

pub const Counter = struct {
    coordinates: [spatial_max]u64,
    limits: [spatial_max]u64,
    rank: u8,

    pub fn init(limits: []const u64) Counter {
        assert(limits.len > 0);
        assert(limits.len <= spatial_max);

        var result: Counter = .{
            .coordinates = @splat(0),
            .limits = @splat(1),
            .rank = @intCast(limits.len),
        };

        @memcpy(result.limits[0..limits.len], limits);

        assert(result.rank == limits.len);

        return result;
    }

    pub fn seek(counter: *Counter, flat: u64) void {
        assert(counter.rank > 0);
        assert(flat < product_of(counter.limits[0..counter.rank]));

        var remaining = flat;
        var axis: u8 = counter.rank;

        while (axis > 0) {
            axis -= 1;
            counter.coordinates[axis] = @mod(remaining, counter.limits[axis]);
            remaining = @divFloor(remaining, counter.limits[axis]);
        }
    }

    pub fn step(counter: *Counter) void {
        assert(counter.rank > 0);
        assert(counter.rank <= spatial_max);

        var axis: u8 = counter.rank;

        while (axis > 0) {
            axis -= 1;
            counter.coordinates[axis] += 1;

            if (counter.coordinates[axis] < counter.limits[axis]) return;

            counter.coordinates[axis] = 0;
        }
    }
};

pub const Place = struct {
    base: *const [spatial_max]u64,
    kernel: *const [spatial_max]u64,
};

pub const WindowRequest = struct {
    kernel: []const u64,
    rank: u8,
};

pub const Resolve = struct {
    auto_pad: AutoPad,
    ceil_mode: bool,
    image: []const u64,
};

const AxisRequest = struct {
    auto_pad: AutoPad,
    axis: u8,
    ceil_mode: bool,
    size: u64,
};

const Span = struct {
    ceil_mode: bool,
    length: u64,
    stride: u64,
};

const TransposeAxis = struct {
    auto_pad: AutoPad,
    axis: u8,
    padding: u64,
    pads_given: bool,
    requested: ?u64,
    size: u64,
};

const Layout = struct {
    batch: u64,
    channels_input: u64,
    channels_output: u64,
    geometry: Geometry,
    group: u64,

    fn depth(layout: *const Layout) u64 {
        assert(layout.group > 0);
        assert(@mod(layout.channels_input, layout.group) == 0);

        return layout.group_input() * layout.geometry.kernel_count();
    }

    fn group_input(layout: *const Layout) u64 {
        assert(layout.group > 0);
        assert(@mod(layout.channels_input, layout.group) == 0);

        return @divExact(layout.channels_input, layout.group);
    }

    fn group_output(layout: *const Layout) u64 {
        assert(layout.group > 0);
        assert(@mod(layout.channels_output, layout.group) == 0);

        return @divExact(layout.channels_output, layout.group);
    }

    fn pointwise(layout: *const Layout) bool {
        assert(layout.geometry.window.rank > 0);
        assert(layout.geometry.window.rank <= spatial_max);

        const window = &layout.geometry.window;

        for (0..window.rank) |axis| {
            if (window.kernel[axis] != 1) return false;
            if (window.strides[axis] != 1) return false;
            if (window.pads_begin[axis] != 0) return false;
            if (window.pads_end[axis] != 0) return false;
        }

        return true;
    }
};

const Shapes = struct {
    input: *const Shape,
    weight: *const Shape,
};

const ImageRequest = struct {
    block: []const i64,
    image: []const i64,
    input: *const Shape,
};

const Plan = struct {
    chunk: u64,
    columns: u64,
    input: u64,
    staging: u64,
    weights: u64,

    fn total(plan: *const Plan) u64 {
        assert(plan.chunk > 0);
        assert(plan.columns <= Tensor.bytes_max);

        return plan.columns + plan.input + plan.staging + plan.weights;
    }
};

const Flags = struct {
    input_direct: bool,
    output_direct: bool,
    weights_direct: bool,
};

const Variant = struct {
    input: DataType,
    output: DataType,
    weight: DataType,
};

const Chunk = struct {
    count: u64,
    depth: u64,
};

const Deformation = struct {
    mask: ?*const Tensor,
    offset: *const Tensor,
    offset_group: u64,
};

const Quantization = struct {
    scale_input: f32,
    scale_output: f32,
    scale_weight: *const Tensor,
    zero_output: i32,
};

const Forward = struct {
    bias: ?*const Tensor,
    deformation: ?Deformation,
    input: *const Tensor,
    layout: *const Layout,
    output: *Tensor,
    quantization: ?Quantization,
    weight: *const Tensor,
    zero_input: i32,
    zero_weight: ?*const Tensor,
};

const Transpose = struct {
    bias: ?*const Tensor,
    input: *const Tensor,
    layout: *const Layout,
    output: *Tensor,
    weight: *const Tensor,
};

const Image = struct {
    input: *const Tensor,
    layout: *const Layout,
    output: *Tensor,
};

const Interval = struct {
    start: u64,
    width: u64,
};

const Requantize = struct {
    channel: u64,
    value: i32,
};

fn ArenaType(comptime Element: type) type {
    return struct {
        buffer: []Element,
        used: u64,

        fn take(arena: *@This(), count: u64) []Element {
            assert(arena.used <= arena.buffer.len);
            assert(arena.used + count <= arena.buffer.len);

            const result = arena.buffer[arena.used..][0..count];

            arena.used += count;

            assert(result.len == count);

            return result;
        }
    };
}

fn ProductType(comptime Element: type) type {
    return struct {
        columns: u64,
        depth: u64,
        destination: []Element,
        destination_stride: u64,
        left: []const Element,
        left_stride_depth: u64,
        left_stride_row: u64,
        right: []const Element,
        right_stride: u64,
        rows: u64,
    };
}

fn GatherType(comptime data_type: DataType) type {
    return struct {
        base_start: u64,
        channels: u64,
        destination: []AccumulatorType(data_type),
        geometry: *const Geometry,
        shift: AccumulatorType(data_type),
        source: []const data_type.NativeType(),
        width: u64,
    };
}

fn RowType(comptime data_type: DataType) type {
    return struct {
        base_start: u64,
        geometry: *const Geometry,
        kernel: *const [spatial_max]u64,
        plane: []const data_type.NativeType(),
        row: []AccumulatorType(data_type),
        shift: AccumulatorType(data_type),
    };
}

fn ScatterType(comptime data_type: DataType) type {
    return struct {
        base_start: u64,
        channels: u64,
        destination: []AccumulatorType(data_type),
        geometry: *const Geometry,
        source: []const data_type.NativeType(),
        source_stride: u64,
        width: u64,
    };
}

fn DeformType(comptime data_type: DataType) type {
    return struct {
        base_start: u64,
        batch_index: u64,
        channel_start: u64,
        deformation: *const Deformation,
        destination: []AccumulatorType(data_type),
        input: []const data_type.NativeType(),
        layout: *const Layout,
        width: u64,
    };
}

fn DeformRowType(comptime data_type: DataType) type {
    return struct {
        base_start: u64,
        deform: *const DeformType(data_type),
        kernel: *const [spatial_max]u64,
        offset_index: u64,
        plane: []const data_type.NativeType(),
        row: []AccumulatorType(data_type),
    };
}

fn SampleType(comptime data_type: DataType) type {
    return struct {
        geometry: *const Geometry,
        plane: []const data_type.NativeType(),
        position: *const [spatial_max]AccumulatorType(data_type),
    };
}

fn GroupType(comptime Element: type) type {
    return struct {
        batch_index: u64,
        columns: []Element,
        group_index: u64,
        plan: *const Plan,
        request: *const Forward,
        staging: []Element,
        weights: []const Element,
    };
}

fn TransposeGroupType(comptime Element: type) type {
    return struct {
        batch_index: u64,
        columns: []Element,
        group_index: u64,
        input: []Element,
        plan: *const Plan,
        request: *const Transpose,
        staging: []Element,
        weights: []const Element,
    };
}

fn RightType(comptime Element: type) type {
    return struct {
        stride: u64,
        values: []const Element,
    };
}

fn EntryType(comptime Element: type) type {
    return struct {
        index: u64,
        value: Element,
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
        .convolution => try infer_convolution(context, inputs, outputs),
        .convolution_integer => try infer_integer(context, inputs, outputs),
        .quantized_convolution => try infer_quantized(context, inputs, outputs),
        .convolution_transpose => try infer_transpose(context, inputs, outputs),
        .deformable_convolution => try infer_deformable(context, inputs, outputs),
        .column_to_image => try infer_image(context, inputs, outputs),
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

    switch (operator) {
        .convolution => try execute_convolution(context, inputs, outputs),
        .convolution_integer => try execute_integer(context, inputs, outputs),
        .quantized_convolution => try execute_quantized(context, inputs, outputs),
        .convolution_transpose => try execute_transpose(context, inputs, outputs),
        .deformable_convolution => try execute_deformable(context, inputs, outputs),
        .column_to_image => try execute_image(context, inputs, outputs),
        else => unreachable,
    }
}

pub fn window_read(context: *const Context, request: *const WindowRequest) Error!Window {
    assert(request.rank <= spatial_max);
    assert(request.kernel.len <= spatial_max);

    if (request.rank == 0) return error.ShapeInvalid;

    var result: Window = .{
        .dilations = @splat(1),
        .kernel = @splat(1),
        .pads_begin = @splat(0),
        .pads_end = @splat(0),
        .rank = request.rank,
        .strides = @splat(1),
    };

    const kernel = try context.ints("kernel_shape", &.{});

    if (kernel.len > 0) {
        try positive_copy(result.kernel[0..request.rank], kernel);
    } else if (request.kernel.len == request.rank) {
        for (request.kernel) |size| {
            if (size == 0) return error.ShapeInvalid;
        }

        @memcpy(result.kernel[0..request.rank], request.kernel);
    } else {
        return error.AttributeInvalid;
    }

    try positive_copy(result.strides[0..request.rank], try context.ints("strides", &.{}));
    try positive_copy(result.dilations[0..request.rank], try context.ints("dilations", &.{}));
    try pads_copy(&result, try context.ints("pads", &.{}));

    assert(result.rank == request.rank);

    return result;
}

pub fn auto_pad_read(context: *const Context) Error!AutoPad {
    assert(context.opset >= 0);
    assert(context.node.operator.len > 0);

    const text = try context.string(&.{ .default = "NOTSET", .name = "auto_pad" });

    if (std.mem.eql(u8, text, "NOTSET")) return .not_set;
    if (std.mem.eql(u8, text, "")) return .not_set;
    if (std.mem.eql(u8, text, "SAME_UPPER")) return .same_upper;
    if (std.mem.eql(u8, text, "SAME_LOWER")) return .same_lower;
    if (std.mem.eql(u8, text, "VALID")) return .valid;

    return error.AttributeInvalid;
}

pub fn resolve(window: *Window, request: *const Resolve) Error![spatial_max]u64 {
    assert(window.rank > 0);
    assert(request.image.len == window.rank);

    var result: [spatial_max]u64 = @splat(1);

    for (0..window.rank) |axis| {
        result[axis] = try resolve_axis(window, .{
            .auto_pad = request.auto_pad,
            .axis = @intCast(axis),
            .ceil_mode = request.ceil_mode,
            .size = request.image[axis],
        });
    }

    assert(result[0] > 0);

    return result;
}

pub fn image_coordinates(
    geometry: *const Geometry,
    place: Place,
    coordinates: *[spatial_max]u64,
) bool {
    assert(geometry.window.rank > 0);
    assert(place.kernel[0] < geometry.window.kernel[0]);
    assert(coordinates.len == spatial_max);

    const window = &geometry.window;

    for (0..window.rank) |axis| {
        const offset = place.base[axis] * window.strides[axis] +
            place.kernel[axis] * window.dilations[axis];

        if (offset < window.pads_begin[axis]) return false;

        const position = offset - window.pads_begin[axis];

        if (position >= geometry.image[axis]) return false;

        coordinates[axis] = position;
    }

    return true;
}

pub fn image_index(geometry: *const Geometry, place: Place) ?u64 {
    assert(geometry.window.rank > 0);
    assert(place.kernel[0] < geometry.window.kernel[0]);

    var coordinates: [spatial_max]u64 = undefined;

    if (!image_coordinates(geometry, place, &coordinates)) return null;

    var result: u64 = 0;

    for (0..geometry.window.rank) |axis| {
        result = result * geometry.image[axis] + coordinates[axis];
    }

    assert(result < geometry.image_count());

    return result;
}

pub fn product_of(values: []const u64) u64 {
    assert(values.len <= Shape.rank_max);
    assert(values.len < std.math.maxInt(u8));

    var result: u64 = 1;

    for (values) |value| {
        result *= value;
    }

    assert(values.len > 0 or result == 1);

    return result;
}

fn positive_copy(target: []u64, source: []const i64) Error!void {
    assert(target.len > 0);
    assert(target.len <= spatial_max);
    assert(source.len < std.math.maxInt(u32));

    if (source.len == 0) return;
    if (source.len != target.len) return error.AttributeInvalid;

    for (target, source) |*result, value| {
        if (value <= 0) return error.AttributeInvalid;

        result.* = @intCast(value);
    }
}

fn pads_copy(window: *Window, pads: []const i64) Error!void {
    assert(window.rank > 0);
    assert(window.rank <= spatial_max);
    assert(pads.len < std.math.maxInt(u32));

    if (pads.len == 0) return;
    if (pads.len != 2 * @as(u64, window.rank)) return error.AttributeInvalid;

    for (0..window.rank) |axis| {
        const begin = pads[axis];
        const end = pads[axis + window.rank];

        if (begin < 0) return error.AttributeInvalid;
        if (end < 0) return error.AttributeInvalid;

        window.pads_begin[axis] = @intCast(begin);
        window.pads_end[axis] = @intCast(end);
    }
}

fn span(request: *const Span) u64 {
    assert(request.stride > 0);
    assert(request.length <= Shape.count_max);

    const result = if (request.ceil_mode)
        @divCeil(request.length, request.stride)
    else
        @divFloor(request.length, request.stride);

    assert(result <= request.length);

    return result;
}

fn resolve_axis(window: *Window, request: AxisRequest) Error!u64 {
    assert(request.axis < window.rank);
    assert(window.strides[request.axis] > 0);

    const extent = window.extent(request.axis);

    switch (request.auto_pad) {
        .same_lower, .same_upper => return same_axis(window, request),
        .valid => {
            window.pads_begin[request.axis] = 0;
            window.pads_end[request.axis] = 0;

            if (request.size < extent) return error.ShapeInvalid;

            const result = span(&.{
                .ceil_mode = request.ceil_mode,
                .length = request.size - extent,
                .stride = window.strides[request.axis],
            }) + 1;

            assert(result > 0);

            return result;
        },
        .not_set => {
            const begin = window.pads_begin[request.axis];
            const padded = request.size + begin + window.pads_end[request.axis];

            if (padded < extent) return error.ShapeInvalid;

            const stride = window.strides[request.axis];

            var result = span(&.{
                .ceil_mode = request.ceil_mode,
                .length = padded - extent,
                .stride = stride,
            }) + 1;

            if (request.ceil_mode) {
                if ((result - 1) * stride >= request.size + begin) result -= 1;
            }

            assert(result > 0);

            return result;
        },
    }
}

fn same_axis(window: *Window, request: AxisRequest) Error!u64 {
    assert(request.axis < window.rank);
    assert(request.auto_pad != .not_set);

    if (request.size == 0) return error.ShapeInvalid;

    const stride = window.strides[request.axis];
    const result = std.math.divCeil(u64, request.size, stride) catch return error.ShapeInvalid;
    const needed = (result - 1) * stride + window.extent(request.axis);
    const total = needed -| request.size;
    const half = @divFloor(total, 2);

    if (request.auto_pad == .same_upper) {
        window.pads_begin[request.axis] = half;
        window.pads_end[request.axis] = total - half;
    } else {
        window.pads_begin[request.axis] = total - half;
        window.pads_end[request.axis] = half;
    }

    assert(result > 0);

    return result;
}

fn group_read(context: *const Context) Error!u64 {
    assert(context.opset >= 0);
    assert(context.node.operator.len > 0);

    const group = try context.int("group", 1);

    if (group <= 0) return error.AttributeInvalid;

    const result: u64 = @intCast(group);

    assert(result > 0);

    return result;
}

fn layout_forward(context: *const Context, shapes: Shapes) Error!Layout {
    assert(shapes.input.rank <= Shape.rank_max);
    assert(shapes.weight.rank <= Shape.rank_max);

    if (shapes.input.rank < 3) return error.ShapeInvalid;
    if (shapes.weight.rank != shapes.input.rank) return error.ShapeInvalid;

    const group = try group_read(context);
    const spatial: u8 = shapes.input.rank - 2;
    const channels_input = shapes.input.dimensions[1];
    const channels_output = shapes.weight.dimensions[0];
    const kernel = shapes.weight.dimensions[2..shapes.weight.rank];

    if (@mod(channels_input, group) != 0) return error.ShapeInvalid;
    if (@mod(channels_output, group) != 0) return error.ShapeInvalid;
    if (shapes.weight.dimensions[1] * group != channels_input) return error.ShapeInvalid;

    var window = try window_read(context, &.{ .kernel = kernel, .rank = spatial });

    if (!std.mem.eql(u64, window.kernel[0..spatial], kernel)) return error.ShapeInvalid;

    const image = shapes.input.dimensions[2..shapes.input.rank];

    const base = try resolve(&window, &.{
        .auto_pad = try auto_pad_read(context),
        .ceil_mode = false,
        .image = image,
    });

    var result: Layout = .{
        .batch = shapes.input.dimensions[0],
        .channels_input = channels_input,
        .channels_output = channels_output,
        .geometry = .{ .base = base, .image = @splat(1), .window = window },
        .group = group,
    };

    @memcpy(result.geometry.image[0..spatial], image);

    assert(result.geometry.window.rank == spatial);

    return result;
}

fn layout_transpose(context: *const Context, shapes: Shapes) Error!Layout {
    assert(shapes.input.rank <= Shape.rank_max);
    assert(shapes.weight.rank <= Shape.rank_max);

    if (shapes.input.rank < 3) return error.ShapeInvalid;
    if (shapes.weight.rank != shapes.input.rank) return error.ShapeInvalid;

    const group = try group_read(context);
    const spatial: u8 = shapes.input.rank - 2;
    const channels_input = shapes.input.dimensions[1];
    const kernel = shapes.weight.dimensions[2..shapes.weight.rank];

    if (shapes.weight.dimensions[0] != channels_input) return error.ShapeInvalid;
    if (@mod(channels_input, group) != 0) return error.ShapeInvalid;

    var window = try window_read(context, &.{ .kernel = kernel, .rank = spatial });

    if (!std.mem.eql(u64, window.kernel[0..spatial], kernel)) return error.ShapeInvalid;

    const base = shapes.input.dimensions[2..shapes.input.rank];

    var result: Layout = .{
        .batch = shapes.input.dimensions[0],
        .channels_input = channels_input,
        .channels_output = shapes.weight.dimensions[1] * group,
        .geometry = .{
            .base = @splat(1),
            .image = try transpose_resolve(context, &window, base),
            .window = window,
        },
        .group = group,
    };

    @memcpy(result.geometry.base[0..spatial], base);

    assert(result.geometry.window.rank == spatial);

    return result;
}

fn transpose_resolve(
    context: *const Context,
    window: *Window,
    base: []const u64,
) Error![spatial_max]u64 {
    assert(base.len == window.rank);
    assert(window.rank > 0);

    const auto_pad = try auto_pad_read(context);
    const padding = try context.ints("output_padding", &.{});
    const requested = try context.ints("output_shape", &.{});
    const pads_given = context.has("pads");

    if (padding.len != 0) {
        if (padding.len != window.rank) return error.AttributeInvalid;
    }

    const requested_offset: u64 = if (requested.len == window.rank + 2) 2 else 0;

    if (requested.len != 0) {
        if (requested.len != window.rank + requested_offset) return error.AttributeInvalid;
    }

    var result: [spatial_max]u64 = @splat(1);

    for (0..window.rank) |axis| {
        const padding_axis: i64 = if (padding.len == 0) 0 else padding[axis];
        const requested_axis: ?i64 = if (requested.len == 0)
            null
        else
            requested[requested_offset + axis];

        if (padding_axis < 0) return error.AttributeInvalid;

        result[axis] = try transpose_axis(window, &.{
            .auto_pad = auto_pad,
            .axis = @intCast(axis),
            .padding = @intCast(padding_axis),
            .pads_given = pads_given,
            .requested = if (requested_axis) |value| try positive(value) else null,
            .size = base[axis],
        });
    }

    assert(result[0] > 0);

    return result;
}

fn positive(value: i64) Error!u64 {
    assert(value > std.math.minInt(i64));
    assert(value < std.math.maxInt(i64));

    if (value <= 0) return error.AttributeInvalid;

    const result: u64 = @intCast(value);

    assert(result > 0);

    return result;
}

fn transpose_axis(window: *Window, request: *const TransposeAxis) Error!u64 {
    assert(request.axis < window.rank);
    assert(window.strides[request.axis] > 0);

    if (request.size == 0) return error.ShapeInvalid;

    const stride = window.strides[request.axis];
    const natural = stride * (request.size - 1) + request.padding + window.extent(request.axis);

    if (!request.pads_given) {
        if (request.auto_pad == .same_upper) return transpose_same(window, request, natural);
        if (request.auto_pad == .same_lower) return transpose_same(window, request, natural);
    }

    if (request.requested) |value| return value;

    const pads = window.pads_begin[request.axis] + window.pads_end[request.axis];

    if (pads >= natural) return error.ShapeInvalid;

    const result = natural - pads;

    assert(result > 0);

    return result;
}

fn transpose_same(window: *Window, request: *const TransposeAxis, natural: u64) Error!u64 {
    assert(request.axis < window.rank);
    assert(natural > 0);

    const result = request.requested orelse request.size * window.strides[request.axis];

    if (natural < result) return error.ShapeInvalid;

    const total = natural - result;
    const half = @divFloor(total, 2);

    if (request.auto_pad == .same_upper) {
        window.pads_begin[request.axis] = half;
        window.pads_end[request.axis] = total - half;
    } else {
        window.pads_begin[request.axis] = total - half;
        window.pads_end[request.axis] = half;
    }

    assert(result > 0);

    return result;
}

fn layout_image(context: *const Context, request: *const ImageRequest) Error!Layout {
    assert(request.input.rank <= Shape.rank_max);
    assert(request.image.len < std.math.maxInt(u32));

    if (request.input.rank != 3) return error.ShapeInvalid;
    if (request.image.len != request.block.len) return error.InputInvalid;
    if (request.image.len == 0) return error.InputInvalid;
    if (request.image.len > spatial_max) return error.InputInvalid;

    const spatial: u8 = @intCast(request.image.len);

    var block: [spatial_max]u64 = @splat(1);
    var image: [spatial_max]u64 = @splat(1);

    for (0..spatial) |axis| {
        block[axis] = positive(request.block[axis]) catch return error.InputInvalid;
        image[axis] = positive(request.image[axis]) catch return error.InputInvalid;
    }

    var window = try window_read(context, &.{ .kernel = block[0..spatial], .rank = spatial });
    const kernel_count = product_of(block[0..spatial]);

    if (@mod(request.input.dimensions[1], kernel_count) != 0) return error.ShapeInvalid;

    const base = try resolve(&window, &.{
        .auto_pad = .not_set,
        .ceil_mode = false,
        .image = image[0..spatial],
    });

    if (product_of(base[0..spatial]) != request.input.dimensions[2]) return error.ShapeInvalid;

    const channels = @divExact(request.input.dimensions[1], kernel_count);

    const result: Layout = .{
        .batch = request.input.dimensions[0],
        .channels_input = channels,
        .channels_output = channels,
        .geometry = .{ .base = base, .image = image, .window = window },
        .group = 1,
    };

    assert(result.geometry.kernel_count() == kernel_count);

    return result;
}

fn layout_shape(layout: *const Layout, spatial: *const [spatial_max]u64) Error!Shape {
    assert(layout.geometry.window.rank > 0);
    assert(spatial.len == spatial_max);

    var dimensions: [Shape.rank_max]u64 = @splat(0);

    dimensions[0] = layout.batch;
    dimensions[1] = layout.channels_output;

    const rank = layout.geometry.window.rank;

    @memcpy(dimensions[2..][0..rank], spatial[0..rank]);

    return Shape.init(dimensions[0 .. rank + 2]);
}

fn chunk_choose(request: Chunk) u64 {
    assert(request.depth > 0);
    assert(request.count > 0);

    if (request.depth * request.count <= chunk_budget) return request.count;

    const fitted = @divFloor(@divFloor(chunk_budget, request.depth), chunk_minimum) * chunk_minimum;
    const result = @min(@max(fitted, chunk_minimum), request.count);

    assert(result > 0);

    return result;
}

fn plan_forward(layout: *const Layout, flags: Flags) Plan {
    assert(layout.group > 0);
    assert(layout.geometry.window.rank > 0);

    const depth = layout.depth();
    const count = layout.geometry.base_count();
    const chunk = chunk_choose(.{ .count = @max(count, 1), .depth = @max(depth, 1) });
    const pointwise = flags.input_direct and layout.pointwise();

    return .{
        .chunk = chunk,
        .columns = if (pointwise) 0 else depth * chunk,
        .input = 0,
        .staging = if (flags.output_direct) 0 else layout.group_output() * chunk,
        .weights = if (flags.weights_direct) 0 else layout.channels_output * depth,
    };
}

fn plan_transpose(layout: *const Layout, native: bool) Plan {
    assert(layout.group > 0);
    assert(layout.geometry.window.rank > 0);

    const rows = layout.group_output() * layout.geometry.kernel_count();
    const count = layout.geometry.base_count();
    const chunk = chunk_choose(.{ .count = @max(count, 1), .depth = @max(rows, 1) });
    const image = layout.group_output() * layout.geometry.image_count();
    const weights = layout.channels_input * rows;

    return .{
        .chunk = chunk,
        .columns = rows * chunk,
        .input = if (native) 0 else layout.group_input() * count,
        .staging = if (native) 0 else image,
        .weights = if (native) 0 else weights,
    };
}

fn plan_image(layout: *const Layout, native: bool) Plan {
    assert(layout.group == 1);
    assert(layout.geometry.window.rank > 0);

    return .{
        .chunk = 1,
        .columns = 0,
        .input = 0,
        .staging = if (native) 0 else layout.channels_output * layout.geometry.image_count(),
        .weights = 0,
    };
}

fn scratch_bytes(plan: *const Plan, element_size: u64) u64 {
    assert(element_size > 0);
    assert(element_size <= 8);

    return plan.total() * element_size + scratch_slack;
}

fn accumulator_type(comptime data_type: DataType) DataType {
    comptime assert(data_type != .undefined);

    return switch (data_type) {
        .double => .double,
        .float, .float16, .bfloat16 => .float,
        else => .int32,
    };
}

fn AccumulatorType(comptime data_type: DataType) type {
    comptime assert(data_type != .undefined);

    return accumulator_type(data_type).NativeType();
}

fn flags_of(comptime variant: Variant) Flags {
    comptime assert(variant.input != .undefined);

    const native = variant.input == accumulator_type(variant.input);

    return .{
        .input_direct = native,
        .output_direct = native or variant.output == .int32,
        .weights_direct = native,
    };
}

fn element_load(
    comptime data_type: DataType,
    values: []const data_type.NativeType(),
    index: u64,
) AccumulatorType(data_type) {
    assert(values.len > 0);
    assert(index < values.len);

    return switch (data_type) {
        .bfloat16 => cast.bfloat16_decode(values[index]),
        .float, .double, .float16 => @floatCast(values[index]),
        else => values[index],
    };
}

fn element_store(
    comptime data_type: DataType,
    values: []data_type.NativeType(),
    entry: EntryType(AccumulatorType(data_type)),
) void {
    assert(values.len > 0);
    assert(entry.index < values.len);

    values[entry.index] = switch (data_type) {
        .bfloat16 => cast.bfloat16_encode(entry.value),
        .float, .double, .float16 => @floatCast(entry.value),
        else => @intCast(entry.value),
    };
}

fn product(comptime Element: type, operands: *const ProductType(Element)) void {
    assert(operands.left_stride_row > 0 or operands.rows <= 1);
    assert(operands.columns <= operands.right_stride or operands.depth == 0);
    assert(operands.columns <= operands.destination_stride or operands.rows <= 1);

    const lanes = @divExact(64, @sizeOf(Element));

    var column: u64 = 0;

    while (column + 4 * lanes <= operands.columns) : (column += 4 * lanes) {
        product_block(Element, 4, operands, column);
    }

    while (column + lanes <= operands.columns) : (column += lanes) {
        product_block(Element, 1, operands, column);
    }

    while (column < operands.columns) : (column += 1) {
        product_column(Element, operands, column);
    }
}

fn product_block(
    comptime Element: type,
    comptime vectors: u32,
    operands: *const ProductType(Element),
    column: u64,
) void {
    assert(column < operands.columns);
    assert(vectors == 1 or vectors == 4);

    const lanes = @divExact(64, @sizeOf(Element));
    const Lane = @Vector(lanes, Element);

    for (0..operands.rows) |row| {
        var sums: [vectors]Lane = @splat(@splat(0));

        const left_base = row * operands.left_stride_row;

        for (0..operands.depth) |level| {
            const left_index = left_base + level * operands.left_stride_depth;
            const weight: Lane = @splat(operands.left[left_index]);
            const right_base = level * operands.right_stride + column;

            inline for (0..vectors) |vector| {
                const values: Lane = operands.right[right_base + vector * lanes ..][0..lanes].*;

                sums[vector] += weight * values;
            }
        }

        const destination_base = row * operands.destination_stride + column;

        inline for (0..vectors) |vector| {
            const target = operands.destination[destination_base + vector * lanes ..][0..lanes];

            target.* = sums[vector];
        }
    }
}

fn product_column(comptime Element: type, operands: *const ProductType(Element), column: u64) void {
    assert(column < operands.columns);
    assert(operands.rows <= operands.destination.len);

    for (0..operands.rows) |row| {
        var sum: Element = 0;

        const left_base = row * operands.left_stride_row;

        for (0..operands.depth) |level| {
            const weight = operands.left[left_base + level * operands.left_stride_depth];

            sum += weight * operands.right[level * operands.right_stride + column];
        }

        operands.destination[row * operands.destination_stride + column] = sum;
    }
}

fn gather(comptime data_type: DataType, request: *const GatherType(data_type)) void {
    assert(request.width > 0);
    assert(request.destination.len >= request.channels * request.width);

    const rank = request.geometry.window.rank;
    const kernel_count = request.geometry.kernel_count();
    const image_count = request.geometry.image_count();

    var kernel = Counter.init(request.geometry.window.kernel[0..rank]);

    for (0..request.channels) |channel| {
        const plane = request.source[channel * image_count ..][0..image_count];

        kernel.seek(0);

        for (0..kernel_count) |kernel_index| {
            const offset = (channel * kernel_count + kernel_index) * request.width;

            gather_row(data_type, &.{
                .base_start = request.base_start,
                .geometry = request.geometry,
                .kernel = &kernel.coordinates,
                .plane = plane,
                .row = request.destination[offset..][0..request.width],
                .shift = request.shift,
            });

            kernel.step();
        }
    }
}

fn gather_row(comptime data_type: DataType, request: *const RowType(data_type)) void {
    assert(request.row.len > 0);
    assert(request.plane.len == request.geometry.image_count());
    assert(request.base_start < request.geometry.base_count());

    var base = Counter.init(request.geometry.base[0..request.geometry.window.rank]);

    base.seek(request.base_start);

    for (request.row) |*target| {
        const place: Place = .{ .base = &base.coordinates, .kernel = request.kernel };

        if (image_index(request.geometry, place)) |index| {
            target.* = element_load(data_type, request.plane, index) - request.shift;
        } else {
            target.* = 0;
        }

        base.step();
    }
}

fn scatter(comptime data_type: DataType, request: *const ScatterType(data_type)) void {
    assert(request.width > 0);
    assert(request.destination.len == request.channels * request.geometry.image_count());
    assert(request.source_stride >= request.width);

    const rank = request.geometry.window.rank;
    const kernel_count = request.geometry.kernel_count();
    const image_count = request.geometry.image_count();

    var kernel = Counter.init(request.geometry.window.kernel[0..rank]);

    for (0..request.channels) |channel| {
        const plane = request.destination[channel * image_count ..][0..image_count];

        kernel.seek(0);

        for (0..kernel_count) |kernel_index| {
            const offset = (channel * kernel_count + kernel_index) * request.source_stride;
            const row = request.source[offset..][0..request.width];

            var base = Counter.init(request.geometry.base[0..rank]);

            base.seek(request.base_start);

            for (0..request.width) |column| {
                const place: Place = .{ .base = &base.coordinates, .kernel = &kernel.coordinates };

                if (image_index(request.geometry, place)) |index| {
                    plane[index] += element_load(data_type, row, column);
                }

                base.step();
            }

            kernel.step();
        }
    }
}

fn gather_deformable(comptime data_type: DataType, request: *const DeformType(data_type)) void {
    assert(request.width > 0);
    assert(request.deformation.offset_group > 0);
    assert(request.base_start < request.layout.geometry.base_count());

    const layout = request.layout;
    const rank = layout.geometry.window.rank;
    const kernel_count = layout.geometry.kernel_count();
    const image_count = layout.geometry.image_count();
    const per_offset_group = @divExact(layout.channels_input, request.deformation.offset_group);

    var kernel = Counter.init(layout.geometry.window.kernel[0..rank]);

    for (0..layout.group_input()) |channel| {
        const absolute = request.channel_start + channel;
        const offset_group = @divFloor(absolute, per_offset_group);
        const plane_index = request.batch_index * layout.channels_input + absolute;
        const plane = request.input[plane_index * image_count ..][0..image_count];
        const group_index = request.batch_index * request.deformation.offset_group + offset_group;

        kernel.seek(0);

        for (0..kernel_count) |kernel_index| {
            const offset = (channel * kernel_count + kernel_index) * request.width;

            deform_row(data_type, &.{
                .base_start = request.base_start,
                .deform = request,
                .kernel = &kernel.coordinates,
                .offset_index = group_index * kernel_count + kernel_index,
                .plane = plane,
                .row = request.destination[offset..][0..request.width],
            });

            kernel.step();
        }
    }
}

fn deform_row(comptime data_type: DataType, request: *const DeformRowType(data_type)) void {
    assert(request.row.len > 0);
    assert(request.plane.len > 0);

    const Element = AccumulatorType(data_type);
    const geometry = &request.deform.layout.geometry;
    const rank = geometry.window.rank;
    const count = geometry.base_count();
    const offsets = request.deform.deformation.offset.items(data_type.NativeType());

    var base = Counter.init(geometry.base[0..rank]);

    base.seek(request.base_start);

    for (request.row, 0..) |*target, column| {
        const position_flat = request.base_start + column;

        var position: [spatial_max]Element = @splat(0);

        for (0..rank) |axis| {
            const offset = base.coordinates[axis] * geometry.window.strides[axis] +
                request.kernel[axis] * geometry.window.dilations[axis];
            const shift_index = (request.offset_index * rank + axis) * count + position_flat;
            const origin: Element = @floatFromInt(offset);
            const pad: Element = @floatFromInt(geometry.window.pads_begin[axis]);

            position[axis] = origin - pad + element_load(data_type, offsets, shift_index);
        }

        var value = sample(data_type, &.{
            .geometry = geometry,
            .plane = request.plane,
            .position = &position,
        });

        if (request.deform.deformation.mask) |mask| {
            const mask_index = request.offset_index * count + position_flat;

            value *= element_load(data_type, mask.items(data_type.NativeType()), mask_index);
        }

        target.* = value;

        base.step();
    }
}

fn sample(
    comptime data_type: DataType,
    request: *const SampleType(data_type),
) AccumulatorType(data_type) {
    assert(request.geometry.window.rank > 0);
    assert(request.plane.len == request.geometry.image_count());

    const Element = AccumulatorType(data_type);
    const rank = request.geometry.window.rank;

    var lows: [spatial_max]Element = @splat(0);

    for (0..rank) |axis| {
        const size: Element = @floatFromInt(request.geometry.image[axis]);

        if (!(request.position[axis] > -1)) return 0;
        if (!(request.position[axis] < size)) return 0;

        lows[axis] = @floor(request.position[axis]);
    }

    var result: Element = 0;

    corners: for (0..@as(u64, 1) << @intCast(rank)) |corner| {
        var weight: Element = 1;
        var index: u64 = 0;

        for (0..rank) |axis| {
            const high = (corner >> @intCast(axis)) & 1 == 1;
            const fraction = request.position[axis] - lows[axis];
            const coordinate = lows[axis] + if (high) @as(Element, 1) else 0;
            const size: Element = @floatFromInt(request.geometry.image[axis]);

            if (coordinate < 0) continue :corners;
            if (coordinate >= size) continue :corners;

            weight *= if (high) fraction else 1 - fraction;
            index = index * request.geometry.image[axis] + @as(u64, @intFromFloat(coordinate));
        }

        result += weight * element_load(data_type, request.plane, index);
    }

    return result;
}

fn infer_convolution(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const weight = try context_module.input(inputs, 1);

    if (!float_supported(input.data_type)) return error.TypeUnsupported;
    if (weight.data_type != input.data_type) return error.TypeUnsupported;

    const layout = try layout_forward(context, .{ .input = &input.shape, .weight = &weight.shape });

    if (context_module.input_optional(inputs, 2)) |bias| {
        try bias_check(bias, .{ .channels = layout.channels_output, .data_type = input.data_type });
    }

    outputs[0].set(input.data_type, try layout_shape(&layout, &layout.geometry.base));

    const native = input.data_type == .float or input.data_type == .double;

    const flags: Flags = .{
        .input_direct = native,
        .output_direct = native,
        .weights_direct = native,
    };

    const plan = plan_forward(&layout, flags);

    context.scratch_request(scratch_bytes(&plan, accumulator_size(input.data_type)));
}

const BiasCheck = struct {
    channels: u64,
    data_type: DataType,
};

fn bias_check(bias: *const Operand, check: BiasCheck) Error!void {
    assert(bias.kind != .absent);
    assert(check.channels < Shape.count_max);

    if (bias.data_type != check.data_type) return error.TypeUnsupported;
    if (bias.shape.rank != 1) return error.ShapeInvalid;
    if (bias.shape.dimensions[0] != check.channels) return error.ShapeInvalid;
}

fn float_supported(data_type: DataType) bool {
    assert(data_type != .undefined);

    return switch (data_type) {
        .float, .double, .float16, .bfloat16 => true,
        else => false,
    };
}

fn quantized_supported(data_type: DataType) bool {
    assert(data_type != .undefined);

    return switch (data_type) {
        .uint8, .int8 => true,
        else => false,
    };
}

fn accumulator_size(data_type: DataType) u64 {
    assert(data_type != .undefined);

    const result: u64 = if (data_type == .double) 8 else 4;

    assert(result >= 4);

    return result;
}

fn execute_convolution(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const weight = try context_module.tensor_input(inputs, 1);
    const layout = try layout_forward(context, .{ .input = &input.shape, .weight = &weight.shape });

    try forward_float(context, &.{
        .bias = context_module.tensor_input_optional(inputs, 2),
        .deformation = null,
        .input = input,
        .layout = &layout,
        .output = try context_module.tensor_output(outputs, 0),
        .quantization = null,
        .weight = weight,
        .zero_input = 0,
        .zero_weight = null,
    });
}

fn forward_float(context: *const Context, request: *const Forward) Error!void {
    assert(request.layout.group > 0);
    assert(request.weight.data_type != .undefined);

    if (request.weight.data_type != request.input.data_type) return error.TypeUnsupported;

    switch (request.input.data_type) {
        inline .float, .double, .float16, .bfloat16 => |data_type| {
            const variant: Variant = .{
                .input = data_type,
                .output = data_type,
                .weight = data_type,
            };

            try forward(variant, context, request);
        },
        else => return error.TypeUnsupported,
    }
}

fn infer_integer(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const weight = try context_module.input(inputs, 1);

    if (!quantized_supported(input.data_type)) return error.TypeUnsupported;
    if (!quantized_supported(weight.data_type)) return error.TypeUnsupported;

    const layout = try layout_forward(context, .{ .input = &input.shape, .weight = &weight.shape });

    outputs[0].set(.int32, try layout_shape(&layout, &layout.geometry.base));

    const flags: Flags = .{ .input_direct = false, .output_direct = true, .weights_direct = false };
    const plan = plan_forward(&layout, flags);

    context.scratch_request(scratch_bytes(&plan, 4));
}

fn execute_integer(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const weight = try context_module.tensor_input(inputs, 1);
    const output = try context_module.tensor_output(outputs, 0);
    const layout = try layout_forward(context, .{ .input = &input.shape, .weight = &weight.shape });

    const request: Forward = .{
        .bias = null,
        .deformation = null,
        .input = input,
        .layout = &layout,
        .output = output,
        .quantization = null,
        .weight = weight,
        .zero_input = try zero_at(context_module.tensor_input_optional(inputs, 2), 0),
        .zero_weight = context_module.tensor_input_optional(inputs, 3),
    };

    try forward_integer(.int32, context, &request);
}

fn forward_integer(
    comptime output_type: DataType,
    context: *const Context,
    request: *const Forward,
) Error!void {
    assert(request.output.data_type == output_type);
    assert(request.layout.group > 0);

    switch (request.input.data_type) {
        inline .uint8, .int8 => |input_type| switch (request.weight.data_type) {
            inline .uint8, .int8 => |weight_type| {
                const variant: Variant = .{
                    .input = input_type,
                    .output = output_type,
                    .weight = weight_type,
                };

                try forward(variant, context, request);
            },
            else => return error.TypeUnsupported,
        },
        else => return error.TypeUnsupported,
    }
}

fn infer_quantized(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const weight = try context_module.input(inputs, 3);
    const zero_output = try context_module.input(inputs, 7);

    if (!quantized_supported(input.data_type)) return error.TypeUnsupported;
    if (!quantized_supported(weight.data_type)) return error.TypeUnsupported;
    if (!quantized_supported(zero_output.data_type)) return error.TypeUnsupported;

    const layout = try layout_forward(context, .{ .input = &input.shape, .weight = &weight.shape });

    if (context_module.input_optional(inputs, 8)) |bias| {
        try bias_check(bias, .{ .channels = layout.channels_output, .data_type = .int32 });
    }

    outputs[0].set(zero_output.data_type, try layout_shape(&layout, &layout.geometry.base));

    const flags: Flags = .{
        .input_direct = false,
        .output_direct = false,
        .weights_direct = false,
    };

    const plan = plan_forward(&layout, flags);

    context.scratch_request(scratch_bytes(&plan, 4));
}

fn execute_quantized(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const weight = try context_module.tensor_input(inputs, 3);
    const output = try context_module.tensor_output(outputs, 0);
    const layout = try layout_forward(context, .{ .input = &input.shape, .weight = &weight.shape });

    const request: Forward = .{
        .bias = context_module.tensor_input_optional(inputs, 8),
        .deformation = null,
        .input = input,
        .layout = &layout,
        .output = output,
        .quantization = .{
            .scale_input = try float_at(try context_module.tensor_input(inputs, 1), 0),
            .scale_output = try float_at(try context_module.tensor_input(inputs, 6), 0),
            .scale_weight = try context_module.tensor_input(inputs, 4),
            .zero_output = try zero_at(context_module.tensor_input_optional(inputs, 7), 0),
        },
        .weight = weight,
        .zero_input = try zero_at(context_module.tensor_input_optional(inputs, 2), 0),
        .zero_weight = context_module.tensor_input_optional(inputs, 5),
    };

    const scale_output = request.quantization.?.scale_output;

    if (scale_output == 0) return error.ValueInvalid;
    if (!std.math.isFinite(scale_output)) return error.ValueInvalid;

    switch (output.data_type) {
        inline .uint8, .int8 => |output_type| try forward_integer(output_type, context, &request),
        else => return error.TypeUnsupported,
    }
}

fn zero_at(tensor: ?*const Tensor, channel: u64) Error!i32 {
    assert(channel < Shape.count_max);

    if (tensor) |present| assert(present.data_type != .undefined);

    const found = tensor orelse return 0;
    const count = found.count();

    if (count == 0) return error.InputInvalid;

    const index = if (count == 1) 0 else channel;

    if (index >= count) return error.ShapeInvalid;

    const result: i32 = switch (try cast.load(found, @intCast(index))) {
        .signed => |value| @intCast(value),
        .unsigned => |value| @intCast(value),
        .float => return error.TypeUnsupported,
    };

    assert(result >= std.math.minInt(i16));

    return result;
}

fn float_at(tensor: *const Tensor, channel: u64) Error!f32 {
    assert(channel < Shape.count_max);
    assert(tensor.data_type != .undefined);

    const count = tensor.count();

    if (count == 0) return error.InputInvalid;

    const index = if (count == 1) 0 else channel;

    if (index >= count) return error.ShapeInvalid;

    const loaded = switch (try cast.load(tensor, @intCast(index))) {
        .float => |value| value,
        .signed, .unsigned => return error.TypeUnsupported,
    };

    const result: f32 = @floatCast(loaded);
    const exact = tensor.data_type != .double and !std.math.isNan(loaded);

    if (exact) assert(result == loaded);

    return result;
}

fn forward(comptime variant: Variant, context: *const Context, request: *const Forward) Error!void {
    assert(request.layout.group > 0);
    assert(request.output.data_type == variant.output);

    const Element = AccumulatorType(variant.input);
    var flags = comptime flags_of(variant);

    if (request.deformation != null) flags.input_direct = false;

    const plan = plan_forward(request.layout, flags);

    var arena: ArenaType(Element) = .{
        .buffer = try context.scratch_take(Element, plan.total()),
        .used = 0,
    };

    const weights = try weights_forward(variant, &arena, request);
    const columns = arena.take(plan.columns);
    const staging = arena.take(plan.staging);

    for (0..request.layout.batch) |batch_index| {
        for (0..request.layout.group) |group_index| {
            try forward_group(variant, &.{
                .batch_index = batch_index,
                .columns = columns,
                .group_index = group_index,
                .plan = &plan,
                .request = request,
                .staging = staging,
                .weights = weights,
            });
        }
    }
}

fn weights_forward(
    comptime variant: Variant,
    arena: *ArenaType(AccumulatorType(variant.input)),
    request: *const Forward,
) Error![]const AccumulatorType(variant.input) {
    assert(arena.used == 0);
    assert(request.weight.data_type == variant.weight);

    const source = request.weight.items(variant.weight.NativeType());

    if (comptime flags_of(variant).weights_direct) return source;

    const result = arena.take(source.len);

    if (comptime variant.input.is_float()) {
        for (result, 0..) |*target, index| {
            target.* = element_load(variant.weight, source, index);
        }
    } else {
        const depth = request.layout.depth();

        for (result, 0..) |*target, index| {
            const zero = try zero_at(request.zero_weight, @divFloor(index, depth));

            target.* = element_load(variant.weight, source, index) - zero;
        }
    }

    assert(result.len == source.len);

    return result;
}

fn forward_group(
    comptime variant: Variant,
    group: *const GroupType(AccumulatorType(variant.input)),
) Error!void {
    assert(group.group_index < group.request.layout.group);
    assert(group.batch_index < group.request.layout.batch);

    const Element = AccumulatorType(variant.input);
    const flags = comptime flags_of(variant);
    const layout = group.request.layout;
    const depth = layout.depth();
    const count = layout.geometry.base_count();
    const rows = layout.group_output();
    const weights = group.weights[group.group_index * rows * depth ..][0 .. rows * depth];
    const channel_output = group.batch_index * layout.channels_output + group.group_index * rows;

    var start: u64 = 0;

    while (start < count) : (start += group.plan.chunk) {
        const width = @min(group.plan.chunk, count - start);
        const interval: Interval = .{ .start = start, .width = width };
        const right = forward_right(variant, group, interval);

        var operands: ProductType(Element) = .{
            .columns = interval.width,
            .depth = depth,
            .destination = group.staging,
            .destination_stride = interval.width,
            .left = weights,
            .left_stride_depth = 1,
            .left_stride_row = depth,
            .right = right.values,
            .right_stride = right.stride,
            .rows = rows,
        };

        if (comptime flags.output_direct) {
            const output = group.request.output.items(Element);

            operands.destination = output[channel_output * count + start ..];
            operands.destination_stride = count;
        }

        product(Element, &operands);

        if (comptime !flags.output_direct) try forward_finish(variant, group, interval);
    }

    if (comptime flags.output_direct) try bias_add(variant, group);
}

fn forward_right(
    comptime variant: Variant,
    group: *const GroupType(AccumulatorType(variant.input)),
    interval: Interval,
) RightType(AccumulatorType(variant.input)) {
    assert(interval.width > 0);
    assert(interval.start < group.request.layout.geometry.base_count());

    const layout = group.request.layout;
    const image_count = layout.geometry.image_count();
    const channels = layout.group_input();
    const plane_index = group.batch_index * layout.channels_input + group.group_index * channels;
    const source = group.request.input.items(variant.input.NativeType());
    const plane = source[plane_index * image_count ..][0 .. channels * image_count];

    if (comptime variant.input.is_float()) {
        if (group.request.deformation) |*deformation| {
            gather_deformable(variant.input, &.{
                .base_start = interval.start,
                .batch_index = group.batch_index,
                .channel_start = group.group_index * channels,
                .deformation = deformation,
                .destination = group.columns,
                .input = source,
                .layout = layout,
                .width = interval.width,
            });

            return .{ .stride = interval.width, .values = group.columns };
        }
    }

    if (comptime flags_of(variant).input_direct) {
        if (layout.pointwise()) {
            return .{ .stride = image_count, .values = plane[interval.start..] };
        }
    }

    gather(variant.input, &.{
        .base_start = interval.start,
        .channels = channels,
        .destination = group.columns,
        .geometry = &layout.geometry,
        .shift = if (comptime variant.input.is_float()) 0 else group.request.zero_input,
        .source = plane,
        .width = interval.width,
    });

    return .{ .stride = interval.width, .values = group.columns };
}

fn forward_finish(
    comptime variant: Variant,
    group: *const GroupType(AccumulatorType(variant.input)),
    interval: Interval,
) Error!void {
    assert(interval.width > 0);
    assert(group.staging.len >= group.request.layout.group_output() * interval.width);

    const layout = group.request.layout;
    const count = layout.geometry.base_count();
    const rows = layout.group_output();
    const target = group.request.output.items(variant.output.NativeType());

    for (0..rows) |row| {
        const channel = group.group_index * rows + row;
        const bias = try bias_value(variant, group.request.bias, channel);
        const offset = (group.batch_index * layout.channels_output + channel) * count;

        for (0..interval.width) |column| {
            const value = group.staging[row * interval.width + column] + bias;
            const index = offset + interval.start + column;

            if (comptime variant.input.is_float()) {
                element_store(variant.output, target, .{ .index = index, .value = value });
            } else if (group.request.quantization) |*quantization| {
                target[index] = try requantize(variant.output, quantization, .{
                    .channel = channel,
                    .value = value,
                });
            } else {
                return error.InputInvalid;
            }
        }
    }
}

fn bias_value(
    comptime variant: Variant,
    bias: ?*const Tensor,
    channel: u64,
) Error!AccumulatorType(variant.input) {
    assert(channel < Shape.count_max);
    assert(variant.input != .undefined);

    if (bias) |present| assert(present.data_type != .undefined);

    const found = bias orelse return 0;

    if (channel >= found.count()) return error.ShapeInvalid;

    if (comptime variant.input.is_float()) {
        return element_load(variant.input, found.items(variant.input.NativeType()), channel);
    }

    if (found.data_type != .int32) return error.TypeUnsupported;

    return found.items(i32)[channel];
}

fn bias_add(
    comptime variant: Variant,
    group: *const GroupType(AccumulatorType(variant.input)),
) Error!void {
    assert(group.group_index < group.request.layout.group);
    assert(group.batch_index < group.request.layout.batch);

    if (group.request.bias == null) return;

    const Element = AccumulatorType(variant.input);
    const layout = group.request.layout;
    const count = layout.geometry.base_count();
    const rows = layout.group_output();
    const target = group.request.output.items(Element);

    for (0..rows) |row| {
        const channel = group.group_index * rows + row;
        const bias = try bias_value(variant, group.request.bias, channel);
        const offset = (group.batch_index * layout.channels_output + channel) * count;

        for (target[offset..][0..count]) |*value| {
            value.* += bias;
        }
    }
}

fn requantize(
    comptime output_type: DataType,
    quantization: *const Quantization,
    request: Requantize,
) Error!output_type.NativeType() {
    assert(quantization.scale_output != 0);
    assert(request.channel < Shape.count_max);

    const Native = output_type.NativeType();
    const scale_weight = try float_at(quantization.scale_weight, request.channel);
    const scale = quantization.scale_input * scale_weight / quantization.scale_output;
    const real = @as(f64, @floatFromInt(request.value)) * @as(f64, scale);
    const shifted = real + @as(f64, @floatFromInt(quantization.zero_output));
    const low: f64 = @floatFromInt(std.math.minInt(Native));
    const high: f64 = @floatFromInt(std.math.maxInt(Native));
    const clamped = std.math.clamp(shifted, low, high);

    if (std.math.isNan(clamped)) return error.ValueInvalid;

    return @intFromFloat(cast.round_even(clamped));
}

fn infer_transpose(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const weight = try context_module.input(inputs, 1);

    if (!float_supported(input.data_type)) return error.TypeUnsupported;
    if (weight.data_type != input.data_type) return error.TypeUnsupported;

    const shapes: Shapes = .{ .input = &input.shape, .weight = &weight.shape };
    const layout = try layout_transpose(context, shapes);

    if (context_module.input_optional(inputs, 2)) |bias| {
        try bias_check(bias, .{ .channels = layout.channels_output, .data_type = input.data_type });
    }

    outputs[0].set(input.data_type, try layout_shape(&layout, &layout.geometry.image));

    const native = input.data_type == .float or input.data_type == .double;
    const plan = plan_transpose(&layout, native);

    context.scratch_request(scratch_bytes(&plan, accumulator_size(input.data_type)));
}

fn execute_transpose(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const weight = try context_module.tensor_input(inputs, 1);
    const shapes: Shapes = .{ .input = &input.shape, .weight = &weight.shape };
    const layout = try layout_transpose(context, shapes);

    try transpose_float(context, &.{
        .bias = context_module.tensor_input_optional(inputs, 2),
        .input = input,
        .layout = &layout,
        .output = try context_module.tensor_output(outputs, 0),
        .weight = weight,
    });
}

fn transpose_float(context: *const Context, request: *const Transpose) Error!void {
    assert(request.layout.group > 0);
    assert(request.weight.data_type != .undefined);

    if (request.weight.data_type != request.input.data_type) return error.TypeUnsupported;

    switch (request.input.data_type) {
        inline .float, .double, .float16, .bfloat16 => |data_type| {
            try transpose(data_type, context, request);
        },
        else => return error.TypeUnsupported,
    }
}

fn transpose(
    comptime data_type: DataType,
    context: *const Context,
    request: *const Transpose,
) Error!void {
    assert(request.layout.group > 0);
    assert(request.output.data_type == data_type);

    const Element = AccumulatorType(data_type);
    const native = comptime data_type == accumulator_type(data_type);
    const plan = plan_transpose(request.layout, native);

    var arena: ArenaType(Element) = .{
        .buffer = try context.scratch_take(Element, plan.total()),
        .used = 0,
    };

    const weights_source = request.weight.items(data_type.NativeType());

    const weights: []const Element = if (comptime native) weights_source else convert(data_type, &.{
        .source = weights_source,
        .target = arena.take(plan.weights),
    });

    const input = arena.take(plan.input);
    const columns = arena.take(plan.columns);
    const staging = arena.take(plan.staging);

    for (0..request.layout.batch) |batch_index| {
        for (0..request.layout.group) |group_index| {
            try transpose_group(data_type, &.{
                .batch_index = batch_index,
                .columns = columns,
                .group_index = group_index,
                .input = input,
                .plan = &plan,
                .request = request,
                .staging = staging,
                .weights = weights,
            });
        }
    }
}

fn ConvertType(comptime data_type: DataType) type {
    return struct {
        source: []const data_type.NativeType(),
        target: []AccumulatorType(data_type),
    };
}

fn convert(
    comptime data_type: DataType,
    request: *const ConvertType(data_type),
) []AccumulatorType(data_type) {
    assert(request.source.len == request.target.len);
    assert(request.source.len < Shape.count_max);

    for (request.target, 0..) |*target, index| {
        target.* = element_load(data_type, request.source, index);
    }

    return request.target;
}

fn transpose_group(
    comptime data_type: DataType,
    group: *const TransposeGroupType(AccumulatorType(data_type)),
) Error!void {
    assert(group.group_index < group.request.layout.group);
    assert(group.batch_index < group.request.layout.batch);

    const Element = AccumulatorType(data_type);
    const native = comptime data_type == accumulator_type(data_type);
    const layout = group.request.layout;
    const channels_output = layout.group_output();
    const channels_input = layout.group_input();
    const rows = channels_output * layout.geometry.kernel_count();
    const base_count = layout.geometry.base_count();
    const image_count = layout.geometry.image_count();
    const channel_start = group.group_index * channels_output;
    const channel_output = group.batch_index * layout.channels_output + channel_start;
    const channel_input = group.batch_index * layout.channels_input +
        group.group_index * channels_input;
    const inputs = group.request.input.items(data_type.NativeType());
    const outputs = group.request.output.items(data_type.NativeType());
    const source = inputs[channel_input * base_count ..][0 .. channels_input * base_count];
    const output = outputs[channel_output * image_count ..][0 .. channels_output * image_count];
    const destination: []Element = if (comptime native) output else group.staging;

    const right: []const Element = if (comptime native)
        source
    else
        convert(data_type, &.{ .source = source, .target = group.input });

    try rows_fill(data_type, &.{
        .bias = group.request.bias,
        .channel_start = channel_start,
        .destination = destination,
        .width = image_count,
    });

    var start: u64 = 0;

    while (start < base_count) : (start += group.plan.chunk) {
        const width = @min(group.plan.chunk, base_count - start);

        product(Element, &.{
            .columns = width,
            .depth = channels_input,
            .destination = group.columns,
            .destination_stride = width,
            .left = group.weights[group.group_index * channels_input * rows ..],
            .left_stride_depth = rows,
            .left_stride_row = 1,
            .right = right[start..],
            .right_stride = base_count,
            .rows = rows,
        });

        scatter(accumulator_type(data_type), &.{
            .base_start = start,
            .channels = channels_output,
            .destination = destination,
            .geometry = &layout.geometry,
            .source = group.columns,
            .source_stride = width,
            .width = width,
        });
    }

    if (comptime !native) narrow(data_type, &.{ .source = destination, .target = output });
}

fn FillType(comptime data_type: DataType) type {
    return struct {
        bias: ?*const Tensor,
        channel_start: u64,
        destination: []AccumulatorType(data_type),
        width: u64,
    };
}

fn rows_fill(comptime data_type: DataType, request: *const FillType(data_type)) Error!void {
    assert(request.width > 0);
    assert(@mod(request.destination.len, request.width) == 0);

    const rows = @divExact(request.destination.len, request.width);
    const variant: Variant = .{ .input = data_type, .output = data_type, .weight = data_type };

    for (0..rows) |row| {
        const bias = try bias_value(variant, request.bias, request.channel_start + row);

        @memset(request.destination[row * request.width ..][0..request.width], bias);
    }
}

fn NarrowType(comptime data_type: DataType) type {
    return struct {
        source: []const AccumulatorType(data_type),
        target: []data_type.NativeType(),
    };
}

fn narrow(comptime data_type: DataType, request: *const NarrowType(data_type)) void {
    assert(request.source.len == request.target.len);
    assert(request.source.len < Shape.count_max);

    for (request.source, 0..) |value, index| {
        element_store(data_type, request.target, .{ .index = index, .value = value });
    }
}

fn infer_deformable(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const weight = try context_module.input(inputs, 1);
    const offset = try context_module.input(inputs, 2);

    if (!float_supported(input.data_type)) return error.TypeUnsupported;
    if (weight.data_type != input.data_type) return error.TypeUnsupported;
    if (offset.data_type != input.data_type) return error.TypeUnsupported;

    const layout = try layout_forward(context, .{ .input = &input.shape, .weight = &weight.shape });
    const offset_group = try offset_group_read(context, &layout);

    const kernel_count = layout.geometry.kernel_count();

    try deformable_check(&layout, .{
        .channels = offset_group * kernel_count * layout.geometry.window.rank,
        .shape = &offset.shape,
    });

    if (context_module.input_optional(inputs, 3)) |bias| {
        try bias_check(bias, .{ .channels = layout.channels_output, .data_type = input.data_type });
    }

    if (context_module.input_optional(inputs, 4)) |mask| {
        if (mask.data_type != input.data_type) return error.TypeUnsupported;

        try deformable_check(&layout, .{
            .channels = offset_group * kernel_count,
            .shape = &mask.shape,
        });
    }

    outputs[0].set(input.data_type, try layout_shape(&layout, &layout.geometry.base));

    const native = input.data_type == .float or input.data_type == .double;

    const flags: Flags = .{
        .input_direct = false,
        .output_direct = native,
        .weights_direct = native,
    };

    const plan = plan_forward(&layout, flags);

    context.scratch_request(scratch_bytes(&plan, accumulator_size(input.data_type)));
}

const DeformableCheck = struct {
    channels: u64,
    shape: *const Shape,
};

fn deformable_check(layout: *const Layout, check: DeformableCheck) Error!void {
    assert(layout.geometry.window.rank > 0);
    assert(check.shape.rank <= Shape.rank_max);

    const rank = layout.geometry.window.rank;

    if (check.shape.rank != rank + 2) return error.ShapeInvalid;
    if (check.shape.dimensions[0] != layout.batch) return error.ShapeInvalid;
    if (check.shape.dimensions[1] != check.channels) return error.ShapeInvalid;
    const spatial = check.shape.dimensions[2..][0..rank];

    if (!std.mem.eql(u64, spatial, layout.geometry.base[0..rank])) return error.ShapeInvalid;
}

fn offset_group_read(context: *const Context, layout: *const Layout) Error!u64 {
    assert(layout.channels_input < Shape.count_max);
    assert(context.opset >= 0);

    const value = try context.int("offset_group", 1);

    if (value <= 0) return error.AttributeInvalid;

    const result: u64 = @intCast(value);

    if (@mod(layout.channels_input, result) != 0) return error.ShapeInvalid;

    assert(result > 0);

    return result;
}

fn execute_deformable(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const weight = try context_module.tensor_input(inputs, 1);
    const layout = try layout_forward(context, .{ .input = &input.shape, .weight = &weight.shape });

    try forward_float(context, &.{
        .bias = context_module.tensor_input_optional(inputs, 3),
        .deformation = .{
            .mask = context_module.tensor_input_optional(inputs, 4),
            .offset = try context_module.tensor_input(inputs, 2),
            .offset_group = try offset_group_read(context, &layout),
        },
        .input = input,
        .layout = &layout,
        .output = try context_module.tensor_output(outputs, 0),
        .quantization = null,
        .weight = weight,
        .zero_input = 0,
        .zero_weight = null,
    });
}

fn infer_image(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const image = try (try context_module.input(inputs, 1)).known();
    const block = try (try context_module.input(inputs, 2)).known();

    if (!float_supported(input.data_type)) return error.TypeUnsupported;

    var image_buffer: [Shape.rank_max]i64 = undefined;
    var block_buffer: [Shape.rank_max]i64 = undefined;

    const layout = try layout_image(context, &.{
        .block = block.integers(&block_buffer) catch return error.InputInvalid,
        .image = image.integers(&image_buffer) catch return error.InputInvalid,
        .input = &input.shape,
    });

    outputs[0].set(input.data_type, try layout_shape(&layout, &layout.geometry.image));

    const native = input.data_type == .float or input.data_type == .double;
    const plan = plan_image(&layout, native);

    context.scratch_request(scratch_bytes(&plan, accumulator_size(input.data_type)));
}

fn execute_image(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const image = try context_module.tensor_input(inputs, 1);
    const block = try context_module.tensor_input(inputs, 2);

    var image_buffer: [Shape.rank_max]i64 = undefined;
    var block_buffer: [Shape.rank_max]i64 = undefined;

    const layout = try layout_image(context, &.{
        .block = block.integers(&block_buffer) catch return error.InputInvalid,
        .image = image.integers(&image_buffer) catch return error.InputInvalid,
        .input = &input.shape,
    });

    try image_float(context, &.{
        .input = input,
        .layout = &layout,
        .output = try context_module.tensor_output(outputs, 0),
    });
}

fn image_float(context: *const Context, request: *const Image) Error!void {
    assert(request.layout.group == 1);
    assert(request.output.data_type == request.input.data_type);

    switch (request.input.data_type) {
        inline .float, .double, .float16, .bfloat16 => |data_type| {
            try image_run(data_type, context, request);
        },
        else => return error.TypeUnsupported,
    }
}

fn image_run(
    comptime data_type: DataType,
    context: *const Context,
    request: *const Image,
) Error!void {
    assert(request.layout.group == 1);
    assert(request.output.data_type == data_type);

    const Element = AccumulatorType(data_type);
    const native = comptime data_type == accumulator_type(data_type);
    const plan = plan_image(request.layout, native);
    const staging = try context.scratch_take(Element, plan.total());
    const geometry = &request.layout.geometry;
    const channels = request.layout.channels_output;
    const image_count = channels * geometry.image_count();
    const base_count = geometry.base_count();
    const column_count = channels * geometry.kernel_count() * base_count;
    const inputs = request.input.items(data_type.NativeType());
    const outputs = request.output.items(data_type.NativeType());

    for (0..request.layout.batch) |batch_index| {
        const source = inputs[batch_index * column_count ..][0..column_count];
        const output = outputs[batch_index * image_count ..][0..image_count];
        const destination: []Element = if (comptime native) output else staging;

        @memset(destination, 0);

        scatter(data_type, &.{
            .base_start = 0,
            .channels = channels,
            .destination = destination,
            .geometry = geometry,
            .source = source,
            .source_stride = base_count,
            .width = base_count,
        });

        if (comptime !native) narrow(data_type, &.{ .source = destination, .target = output });
    }
}

test "round_even breaks ties toward the even neighbour" {
    try std.testing.expectEqual(@as(f64, 2), cast.round_even(2.5));
    try std.testing.expectEqual(@as(f64, 4), cast.round_even(3.5));
    try std.testing.expectEqual(@as(f64, -2), cast.round_even(-2.5));
    try std.testing.expectEqual(@as(f64, 3), cast.round_even(2.6));
}

test "counter seek and step agree with row major decoding" {
    var stepped = Counter.init(&.{ 2, 3, 4 });
    var sought = Counter.init(&.{ 2, 3, 4 });

    for (0..24) |flat| {
        sought.seek(flat);

        try std.testing.expectEqualSlices(u64, sought.coordinates[0..3], stepped.coordinates[0..3]);

        stepped.step();
    }

    try std.testing.expectEqualSlices(u64, &.{ 0, 0, 0 }, stepped.coordinates[0..3]);
}

test "product matches a naive triple loop for every tail width" {
    var left: [3 * 5]f32 = undefined;
    var right: [5 * 83]f32 = undefined;
    var destination: [3 * 83]f32 = undefined;

    for (&left, 0..) |*value, index| value.* = @floatFromInt(@mod(index * 7, 11));
    for (&right, 0..) |*value, index| value.* = @floatFromInt(@mod(index * 5, 13));

    product(f32, &.{
        .columns = 83,
        .depth = 5,
        .destination = &destination,
        .destination_stride = 83,
        .left = &left,
        .left_stride_depth = 1,
        .left_stride_row = 5,
        .right = &right,
        .right_stride = 83,
        .rows = 3,
    });

    for (0..3) |row| {
        for (0..83) |column| {
            var expected: f32 = 0;

            for (0..5) |level| expected += left[row * 5 + level] * right[level * 83 + column];

            try std.testing.expectEqual(expected, destination[row * 83 + column]);
        }
    }
}

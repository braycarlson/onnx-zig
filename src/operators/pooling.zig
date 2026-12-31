const std = @import("std");

const cast = @import("cast.zig");
const context_module = @import("context.zig");
const convolution = @import("convolution.zig");
const DataType = @import("../data_type.zig").DataType;
const Operator = @import("../operator.zig").Operator;
const Shape = @import("../shape.zig");
const Tensor = @import("../tensor.zig");
const Value = @import("../value.zig").Value;

const Context = context_module.Context;
const Counter = convolution.Counter;
const Error = context_module.Error;
const Geometry = convolution.Geometry;
const Operand = context_module.Operand;
const Output = context_module.Output;
const Place = convolution.Place;
const Window = convolution.Window;
const assert = std.debug.assert;
const spatial_max = convolution.spatial_max;

pub const operators = [_]Operator{
    .average_pool,
    .global_average_pool,
    .global_lp_pool,
    .global_max_pool,
    .local_response_normalization,
    .lp_pool,
    .max_pool,
    .roi_align,
    .roi_pool_max,
    .unpool_max,
};

const Kind = enum {
    average,
    max,
    norm,
};

const Pool = struct {
    padding_counted: bool,
    geometry: Geometry,
    kind: Kind,
    order_column: bool,
    planes: u64,
    power: f64,
};

const PoolTensors = struct {
    indices: ?*Tensor,
    input: *const Tensor,
    output: *Tensor,
};

const Selection = struct {
    index: u64,
    value: f64,
};

const Response = struct {
    alpha: f32,
    beta: f32,
    bias: f32,
    size: u64,
};

const Align = struct {
    half_pixel: bool,
    height: u64,
    maximum: bool,
    sampling: u64,
    scale: f32,
    width: u64,
};

const Region = struct {
    bin_height: f64,
    bin_width: f64,
    grid_height: u64,
    grid_width: u64,
    start_height: f64,
    start_width: f64,
};

const Bin = struct {
    column: u64,
    row: u64,
};

const Point = struct {
    column: f64,
    row: f64,
};

const RoiPool = struct {
    height: u64,
    scale: f32,
    width: u64,
};

const Interval = struct {
    end: u64,
    start: u64,
};

const Unpool = struct {
    geometry: Geometry,
    shape_inferred: Shape,
};

fn RealType(comptime data_type: DataType) type {
    comptime assert(data_type != .undefined);

    return if (data_type == .double) f64 else f32;
}

fn EntryType(comptime Element: type) type {
    return struct {
        index: u64,
        value: Element,
    };
}

fn PlaneRequestType(comptime data_type: DataType) type {
    return struct {
        base: *const [spatial_max]u64,
        plane: []const data_type.NativeType(),
        pool: *const Pool,
    };
}

fn ResponseRequestType(comptime data_type: DataType) type {
    return struct {
        channels: u64,
        response: *const Response,
        source: []const data_type.NativeType(),
        stride: u64,
        target: []data_type.NativeType(),
    };
}

fn AlignRequestType(comptime data_type: DataType) type {
    return struct {
        bin: Bin,
        height: u64,
        plane: []const data_type.NativeType(),
        region: *const Region,
        settings: *const Align,
        width: u64,
    };
}

fn BilinearRequestType(comptime data_type: DataType) type {
    return struct {
        height: u64,
        plane: []const data_type.NativeType(),
        point: Point,
        width: u64,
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
        .average_pool,
        .global_average_pool,
        .global_lp_pool,
        .global_max_pool,
        .lp_pool,
        .max_pool,
        => try infer_pool(operator, context, inputs, outputs),
        .local_response_normalization => try infer_response(context, inputs, outputs),
        .roi_align => try infer_align(context, inputs, outputs),
        .roi_pool_max => try infer_roi_pool(context, inputs, outputs),
        .unpool_max => try infer_unpool(context, inputs, outputs),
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
        .average_pool,
        .global_average_pool,
        .global_lp_pool,
        .global_max_pool,
        .lp_pool,
        .max_pool,
        => try execute_pool(operator, context, inputs, outputs),
        .local_response_normalization => try execute_response(context, inputs, outputs),
        .roi_align => try execute_align(context, inputs, outputs),
        .roi_pool_max => try execute_roi_pool(context, inputs, outputs),
        .unpool_max => try execute_unpool(context, inputs, outputs),
        else => unreachable,
    }
}

fn element_load(
    comptime data_type: DataType,
    values: []const data_type.NativeType(),
    index: u64,
) RealType(data_type) {
    assert(values.len > 0);
    assert(index < values.len);

    return switch (data_type) {
        .bfloat16 => cast.bfloat16_decode(values[index]),
        .float, .double, .float16 => @floatCast(values[index]),
        else => @floatFromInt(values[index]),
    };
}

fn element_store(
    comptime data_type: DataType,
    values: []data_type.NativeType(),
    entry: EntryType(f64),
) void {
    assert(values.len > 0);
    assert(entry.index < values.len);

    values[entry.index] = switch (data_type) {
        .bfloat16 => cast.bfloat16_encode(@floatCast(entry.value)),
        .float, .double, .float16 => @floatCast(entry.value),
        else => @intFromFloat(entry.value),
    };
}

fn float_supported(data_type: DataType) bool {
    assert(data_type != .undefined);

    return switch (data_type) {
        .float, .double, .float16, .bfloat16 => true,
        else => false,
    };
}

fn kind_of(operator: Operator) Kind {
    assert(operator != .unpool_max);

    return switch (operator) {
        .average_pool, .global_average_pool => .average,
        .lp_pool, .global_lp_pool => .norm,
        .max_pool, .global_max_pool => .max,
        else => unreachable,
    };
}

fn global_of(operator: Operator) bool {
    assert(operator != .unpool_max);

    return switch (operator) {
        .global_average_pool, .global_lp_pool, .global_max_pool => true,
        else => false,
    };
}

fn power_read(context: *const Context) Error!f64 {
    assert(context.opset >= 0);
    assert(context.node.operator.len > 0);

    const found = context.attribute("p") orelse return 2;

    const result: f64 = switch (found.kind) {
        .int => @floatFromInt(found.int),
        .float => found.float,
        else => return error.AttributeInvalid,
    };

    if (!(result > 0)) return error.AttributeInvalid;

    assert(result > 0);

    return result;
}

fn pool_read(operator: Operator, context: *const Context, shape: *const Shape) Error!Pool {
    assert(shape.rank <= Shape.rank_max);
    assert(context.opset >= 0);

    if (shape.rank < 3) return error.ShapeInvalid;

    const rank: u8 = shape.rank - 2;
    const image = shape.dimensions[2..shape.rank];

    var result: Pool = .{
        .padding_counted = try context.int("count_include_pad", 0) != 0,
        .geometry = .{ .base = @splat(1), .image = @splat(1), .window = undefined },
        .kind = kind_of(operator),
        .order_column = try context.int("storage_order", 0) != 0,
        .planes = shape.dimensions[0] * shape.dimensions[1],
        .power = if (kind_of(operator) == .norm) try power_read(context) else 1,
    };

    @memcpy(result.geometry.image[0..rank], image);

    if (global_of(operator)) {
        result.geometry.window = window_global(rank, image);
    } else {
        const request: convolution.WindowRequest = .{ .kernel = &.{}, .rank = rank };

        result.geometry.window = try convolution.window_read(context, &request);

        result.geometry.base = try convolution.resolve(&result.geometry.window, &.{
            .auto_pad = try convolution.auto_pad_read(context),
            .ceil_mode = try context.int("ceil_mode", 0) != 0,
            .image = image,
        });
    }

    assert(result.geometry.window.rank == rank);

    return result;
}

fn window_global(rank: u8, image: []const u64) Window {
    assert(rank > 0);
    assert(image.len == rank);

    var result: Window = .{
        .dilations = @splat(1),
        .kernel = @splat(1),
        .pads_begin = @splat(0),
        .pads_end = @splat(0),
        .rank = rank,
        .strides = @splat(1),
    };

    @memcpy(result.kernel[0..rank], image);

    assert(result.rank == image.len);

    return result;
}

fn pool_shape(shape: *const Shape, pool: *const Pool) Error!Shape {
    assert(shape.rank >= 3);
    assert(pool.geometry.window.rank == shape.rank - 2);

    var result = shape.*;

    @memcpy(result.dimensions[2..shape.rank], pool.geometry.base[0..pool.geometry.window.rank]);

    assert(result.rank == shape.rank);

    return result;
}

fn index_requested(context: *const Context) bool {
    assert(context.node.outputs.len > 0);
    assert(context.opset >= 0);

    if (context.node.outputs.len < 2) return false;

    return context.node.outputs[1].len > 0;
}

fn infer_pool(
    operator: Operator,
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);

    if (!pool_supported(kind_of(operator), input.data_type)) return error.TypeUnsupported;

    const pool = try pool_read(operator, context, &input.shape);
    const shape = try pool_shape(&input.shape, &pool);

    outputs[0].set(input.data_type, shape);

    if (operator != .max_pool) return;
    if (!index_requested(context)) return;
    if (outputs.len < 2) return error.InputInvalid;

    outputs[1].set(.int64, shape);
}

fn pool_supported(kind: Kind, data_type: DataType) bool {
    assert(data_type != .undefined);

    if (float_supported(data_type)) return true;
    if (kind != .max) return false;

    return switch (data_type) {
        .int8, .uint8 => true,
        else => false,
    };
}

fn execute_pool(
    operator: Operator,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const pool = try pool_read(operator, context, &input.shape);
    const indices = context_module.tensor_output_optional(outputs, 1);

    if (pool.geometry.image_count() == 0) return error.ShapeInvalid;

    try pool_dispatch(&pool, &.{
        .indices = if (operator == .max_pool) indices else null,
        .input = input,
        .output = try context_module.tensor_output(outputs, 0),
    });
}

fn pool_dispatch(pool: *const Pool, tensors: *const PoolTensors) Error!void {
    assert(pool.planes < Shape.count_max);
    assert(tensors.output.data_type == tensors.input.data_type);

    switch (tensors.input.data_type) {
        inline .float, .double, .float16, .bfloat16, .int8, .uint8 => |data_type| {
            pool_run(data_type, pool, tensors);
        },
        else => return error.TypeUnsupported,
    }
}

fn pool_run(comptime data_type: DataType, pool: *const Pool, tensors: *const PoolTensors) void {
    assert(tensors.input.data_type == data_type);
    assert(tensors.output.data_type == data_type);

    const geometry = &pool.geometry;
    const image_count = geometry.image_count();
    const base_count = geometry.base_count();
    const source = tensors.input.items(data_type.NativeType());
    const target = tensors.output.items(data_type.NativeType());

    for (0..pool.planes) |plane_index| {
        const plane = source[plane_index * image_count ..][0..image_count];

        var base = Counter.init(geometry.base[0..geometry.window.rank]);

        for (0..base_count) |base_index| {
            const selection = pool_window(data_type, &.{
                .base = &base.coordinates,
                .plane = plane,
                .pool = pool,
            });

            const index = plane_index * base_count + base_index;

            element_store(data_type, target, .{ .index = index, .value = selection.value });

            if (tensors.indices) |indices| {
                const position: i64 = @intCast(plane_index * image_count + selection.index);

                indices.items(i64)[index] = position;
            }

            base.step();
        }
    }
}

fn pool_window(
    comptime data_type: DataType,
    request: *const PlaneRequestType(data_type),
) Selection {
    assert(request.plane.len > 0);
    assert(request.pool.geometry.window.rank > 0);

    const pool = request.pool;
    const geometry = &pool.geometry;
    const rank = geometry.window.rank;

    var kernel = Counter.init(geometry.window.kernel[0..rank]);
    var coordinates: [spatial_max]u64 = undefined;
    var sum: f64 = 0;
    var best: f64 = -std.math.inf(f64);
    var best_index: u64 = 0;
    var valid: u64 = 0;

    for (0..geometry.kernel_count()) |_| {
        const place: Place = .{ .base = request.base, .kernel = &kernel.coordinates };

        if (convolution.image_coordinates(geometry, place, &coordinates)) {
            const index = flat_index(geometry, &coordinates, false);
            const value: f64 = element_load(data_type, request.plane, index);

            valid += 1;

            switch (pool.kind) {
                .average => sum += value,
                .norm => sum += std.math.pow(f64, @abs(value), pool.power),
                .max => if (value > best) {
                    best = value;
                    best_index = flat_index(geometry, &coordinates, pool.order_column);
                },
            }
        }

        kernel.step();
    }

    if (valid == 0) return .{ .index = 0, .value = 0 };

    const result: Selection = switch (pool.kind) {
        .average => .{ .index = 0, .value = sum / divisor(pool, request.base, valid) },
        .norm => .{ .index = 0, .value = std.math.pow(f64, sum, 1 / pool.power) },
        .max => .{ .index = best_index, .value = best },
    };

    assert(result.index < geometry.image_count());

    return result;
}

fn flat_index(geometry: *const Geometry, coordinates: *const [spatial_max]u64, column: bool) u64 {
    assert(geometry.window.rank > 0);
    assert(coordinates[0] < geometry.image[0]);

    const rank = geometry.window.rank;

    var result: u64 = 0;

    if (column) {
        var axis: u8 = rank;

        while (axis > 0) {
            axis -= 1;
            result = result * geometry.image[axis] + coordinates[axis];
        }
    } else {
        for (0..rank) |axis| {
            result = result * geometry.image[axis] + coordinates[axis];
        }
    }

    assert(result < geometry.image_count());

    return result;
}

fn divisor(pool: *const Pool, base: *const [spatial_max]u64, valid: u64) f64 {
    assert(valid > 0);
    assert(pool.geometry.window.rank > 0);

    if (!pool.padding_counted) {
        const result: f64 = @floatFromInt(valid);

        assert(result > 0);

        return result;
    }

    const window = &pool.geometry.window;

    var result: u64 = 1;

    for (0..window.rank) |axis| {
        const limit = pool.geometry.image[axis] + window.pads_begin[axis] + window.pads_end[axis];

        var inside: u64 = 0;

        for (0..window.kernel[axis]) |kernel| {
            const offset = base[axis] * window.strides[axis] + kernel * window.dilations[axis];

            if (offset < limit) inside += 1;
        }

        result *= inside;
    }

    assert(result >= valid);

    return @floatFromInt(result);
}

fn infer_response(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);

    if (!float_supported(input.data_type)) return error.TypeUnsupported;
    if (input.shape.rank < 2) return error.ShapeInvalid;

    _ = try response_read(context);

    outputs[0].set(input.data_type, input.shape);
}

fn response_read(context: *const Context) Error!Response {
    assert(context.opset >= 0);
    assert(context.node.operator.len > 0);

    const size = try context.int_required("size");

    if (size <= 0) return error.AttributeInvalid;

    const result: Response = .{
        .alpha = try context.float("alpha", 0.0001),
        .beta = try context.float("beta", 0.75),
        .bias = try context.float("bias", 1.0),
        .size = @intCast(size),
    };

    assert(result.size > 0);

    return result;
}

fn execute_response(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const response = try response_read(context);

    try response_dispatch(&.{ .input = input, .output = output, .response = &response });
}

const ResponseTensors = struct {
    input: *const Tensor,
    output: *Tensor,
    response: *const Response,
};

fn response_dispatch(tensors: *const ResponseTensors) Error!void {
    assert(tensors.input.shape.rank >= 2);
    assert(tensors.output.data_type == tensors.input.data_type);

    switch (tensors.input.data_type) {
        inline .float, .double, .float16, .bfloat16 => |data_type| {
            response_batches(data_type, tensors);
        },
        else => return error.TypeUnsupported,
    }
}

fn response_batches(comptime data_type: DataType, tensors: *const ResponseTensors) void {
    assert(tensors.input.data_type == data_type);
    assert(tensors.input.shape.rank >= 2);

    const shape = &tensors.input.shape;
    const channels = shape.dimensions[1];
    const stride = convolution.product_of(shape.dimensions[2..shape.rank]);
    const block = channels * stride;
    const source = tensors.input.items(data_type.NativeType());
    const target = tensors.output.items(data_type.NativeType());

    for (0..shape.dimensions[0]) |batch_index| {
        response_run(data_type, &.{
            .channels = channels,
            .response = tensors.response,
            .source = source[batch_index * block ..][0..block],
            .stride = stride,
            .target = target[batch_index * block ..][0..block],
        });
    }
}

fn response_run(comptime data_type: DataType, request: *const ResponseRequestType(data_type)) void {
    assert(request.source.len == request.channels * request.stride);
    assert(request.target.len == request.source.len);

    const response = request.response;
    const before = @divFloor(response.size - 1, 2);
    const after = response.size - 1 - before;
    const scale: f64 = @as(f64, response.alpha) / @as(f64, @floatFromInt(response.size));

    for (0..request.stride) |position| {
        for (0..request.channels) |channel| {
            const first = channel -| before;
            const last = @min(request.channels - 1, channel + after);

            var sum: f64 = 0;

            for (first..last + 1) |neighbour| {
                const neighbour_index = neighbour * request.stride + position;
                const value: f64 = element_load(data_type, request.source, neighbour_index);

                sum += value * value;
            }

            const index = channel * request.stride + position;
            const value: f64 = element_load(data_type, request.source, index);
            const base = @as(f64, response.bias) + scale * sum;
            const quotient = value / std.math.pow(f64, base, response.beta);

            element_store(data_type, request.target, .{ .index = index, .value = quotient });
        }
    }
}

fn unpool_read(context: *const Context, shape: *const Shape) Error!Unpool {
    assert(shape.rank <= Shape.rank_max);
    assert(context.opset >= 0);

    if (shape.rank < 3) return error.ShapeInvalid;

    const rank: u8 = shape.rank - 2;

    var result: Unpool = .{
        .geometry = .{
            .base = @splat(1),
            .image = @splat(1),
            .window = try convolution.window_read(context, &.{ .kernel = &.{}, .rank = rank }),
        },
        .shape_inferred = shape.*,
    };

    const window = &result.geometry.window;

    for (0..rank) |axis| {
        const pads = window.pads_begin[axis] + window.pads_end[axis];
        const grown = (shape.dimensions[axis + 2] - 1) * window.strides[axis] + window.kernel[axis];

        if (shape.dimensions[axis + 2] == 0) return error.ShapeInvalid;
        if (grown <= pads) return error.ShapeInvalid;

        result.shape_inferred.dimensions[axis + 2] = grown - pads;
    }

    assert(result.shape_inferred.rank == shape.rank);

    return result;
}

fn unpool_shape(unpool: *const Unpool, requested: ?*const Tensor) Error!Shape {
    assert(unpool.shape_inferred.rank >= 3);
    assert(unpool.geometry.window.rank == unpool.shape_inferred.rank - 2);

    if (requested) |present| assert(present.data_type != .undefined);

    const tensor = requested orelse return unpool.shape_inferred;

    var buffer: [Shape.rank_max]i64 = undefined;

    const values = tensor.integers(&buffer) catch return error.InputInvalid;

    if (values.len != unpool.shape_inferred.rank) return error.InputInvalid;

    const result = Shape.from_signed(values) catch return error.InputInvalid;

    if (result.dimensions[0] != unpool.shape_inferred.dimensions[0]) return error.InputInvalid;
    if (result.dimensions[1] != unpool.shape_inferred.dimensions[1]) return error.InputInvalid;

    return result;
}

fn infer_unpool(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const indices = try context_module.input(inputs, 1);

    if (indices.data_type != .int64) return error.TypeUnsupported;
    if (!indices.shape.equal(input.shape.slice())) return error.ShapeInvalid;
    if (input.data_type == .string) return error.TypeUnsupported;

    const unpool = try unpool_read(context, &input.shape);

    const requested: ?*const Tensor = if (context_module.input_optional(inputs, 2)) |operand|
        try operand.known()
    else
        null;

    outputs[0].set(input.data_type, try unpool_shape(&unpool, requested));
}

fn execute_unpool(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const indices = try context_module.tensor_input(inputs, 1);
    const output = try context_module.tensor_output(outputs, 0);
    const unpool = try unpool_read(context, &input.shape);
    const size = input.data_type.size();
    const inferred_count = unpool.shape_inferred.count();
    const strides_inferred = unpool.shape_inferred.strides();
    const strides_output = output.shape.strides();

    @memset(output.bytes, 0);

    for (indices.items(i64), 0..) |index, element| {
        if (index < 0) return error.ValueInvalid;
        if (index >= inferred_count) return error.ValueInvalid;

        var remaining: u64 = @intCast(index);
        var target: u64 = 0;

        for (0..output.shape.rank) |axis| {
            const coordinate = @divFloor(remaining, strides_inferred[axis]);

            if (coordinate >= output.shape.dimensions[axis]) return error.ValueInvalid;

            remaining -= coordinate * strides_inferred[axis];
            target += coordinate * strides_output[axis];
        }

        const source_bytes = input.bytes[element * size ..][0..size];

        @memcpy(output.bytes[target * size ..][0..size], source_bytes);
    }
}

fn align_read(context: *const Context) Error!Align {
    assert(context.opset >= 0);
    assert(context.node.operator.len > 0);

    const mode_default = if (context.opset >= 16) "half_pixel" else "output_half_pixel";

    const mode = try context.string(&.{
        .default = mode_default,
        .name = "coordinate_transformation_mode",
    });

    const pooling = try context.string(&.{ .default = "avg", .name = "mode" });
    const height = try context.int("output_height", 1);
    const width = try context.int("output_width", 1);
    const sampling = try context.int("sampling_ratio", 0);

    if (height <= 0) return error.AttributeInvalid;
    if (width <= 0) return error.AttributeInvalid;
    if (sampling < 0) return error.AttributeInvalid;

    const result: Align = .{
        .half_pixel = std.mem.eql(u8, mode, "half_pixel"),
        .height = @intCast(height),
        .maximum = std.mem.eql(u8, pooling, "max"),
        .sampling = @intCast(sampling),
        .scale = try context.float("spatial_scale", 1.0),
        .width = @intCast(width),
    };

    if (!result.maximum) {
        if (!std.mem.eql(u8, pooling, "avg")) return error.AttributeInvalid;
    }

    return result;
}

fn infer_align(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const rois = try context_module.input(inputs, 1);

    if (!float_supported(input.data_type)) return error.TypeUnsupported;
    if (rois.data_type != input.data_type) return error.TypeUnsupported;
    if (input.shape.rank != 4) return error.ShapeInvalid;
    if (rois.shape.rank != 2) return error.ShapeInvalid;
    if (rois.shape.dimensions[1] != 4) return error.ShapeInvalid;

    const batch = try context_module.input(inputs, 2);
    const settings = try align_read(context);

    if (batch.shape.rank != 1) return error.ShapeInvalid;
    if (batch.shape.dimensions[0] != rois.shape.dimensions[0]) return error.ShapeInvalid;

    const dimensions = [_]u64{
        rois.shape.dimensions[0],
        input.shape.dimensions[1],
        settings.height,
        settings.width,
    };

    outputs[0].set(input.data_type, try Shape.init(&dimensions));
}

fn execute_align(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const settings = try align_read(context);

    try align_dispatch(&.{
        .batch = try context_module.tensor_input(inputs, 2),
        .input = try context_module.tensor_input(inputs, 0),
        .output = try context_module.tensor_output(outputs, 0),
        .rois = try context_module.tensor_input(inputs, 1),
        .settings = &settings,
    });
}

const AlignTensors = struct {
    batch: *const Tensor,
    input: *const Tensor,
    output: *Tensor,
    rois: *const Tensor,
    settings: *const Align,
};

fn align_dispatch(tensors: *const AlignTensors) Error!void {
    assert(tensors.input.shape.rank == 4);
    assert(tensors.output.data_type == tensors.input.data_type);

    switch (tensors.input.data_type) {
        inline .float, .double, .float16, .bfloat16 => |data_type| {
            try align_run(data_type, tensors);
        },
        else => return error.TypeUnsupported,
    }
}

fn align_run(comptime data_type: DataType, tensors: *const AlignTensors) Error!void {
    assert(tensors.input.data_type == data_type);
    assert(tensors.rois.shape.rank == 2);

    const Native = data_type.NativeType();
    const shape = &tensors.input.shape;
    const channels = shape.dimensions[1];
    const area = shape.dimensions[2] * shape.dimensions[3];

    for (0..tensors.rois.shape.dimensions[0]) |roi| {
        const interval: Interval = .{ .end = shape.dimensions[0], .start = roi };
        const batch_index = try batch_at(tensors.batch, interval);

        const region = region_of(data_type, &.{
            .rois = tensors.rois.items(Native)[roi * 4 ..][0..4],
            .settings = tensors.settings,
        });

        for (0..channels) |channel| {
            const plane_index = batch_index * channels + channel;

            align_plane(data_type, &.{
                .area = area,
                .channel_index = roi * channels + channel,
                .height = shape.dimensions[2],
                .output = tensors.output.items(Native),
                .plane = tensors.input.items(Native)[plane_index * area ..][0..area],
                .region = &region,
                .settings = tensors.settings,
                .width = shape.dimensions[3],
            });
        }
    }
}

fn batch_at(batch: *const Tensor, request: Interval) Error!u64 {
    assert(request.end < Shape.count_max);
    assert(batch.data_type != .undefined);

    if (request.start >= batch.count()) return error.ShapeInvalid;

    const value: i64 = switch (batch.data_type) {
        .int64 => batch.items(i64)[request.start],
        .int32 => batch.items(i32)[request.start],
        else => return error.TypeUnsupported,
    };

    if (value < 0) return error.ValueInvalid;
    if (value >= request.end) return error.ValueInvalid;

    const result: u64 = @intCast(value);

    assert(result < request.end);

    return result;
}

fn RegionRequestType(comptime data_type: DataType) type {
    return struct {
        rois: []const data_type.NativeType(),
        settings: *const Align,
    };
}

fn region_of(comptime data_type: DataType, request: *const RegionRequestType(data_type)) Region {
    assert(request.rois.len == 4);
    assert(request.settings.height > 0);

    const settings = request.settings;
    const offset: f64 = if (settings.half_pixel) 0.5 else 0;
    const scale: f64 = settings.scale;
    const start_width = element_load(data_type, request.rois, 0) * scale - offset;
    const start_height = element_load(data_type, request.rois, 1) * scale - offset;
    const end_width = element_load(data_type, request.rois, 2) * scale - offset;
    const end_height = element_load(data_type, request.rois, 3) * scale - offset;
    const minimum: f64 = if (settings.half_pixel) -std.math.inf(f64) else 1;
    const roi_width = @max(end_width - start_width, minimum);
    const roi_height = @max(end_height - start_height, minimum);
    const bin_height = roi_height / @as(f64, @floatFromInt(settings.height));
    const bin_width = roi_width / @as(f64, @floatFromInt(settings.width));

    const result: Region = .{
        .bin_height = bin_height,
        .bin_width = bin_width,
        .grid_height = if (settings.sampling > 0) settings.sampling else grid_of(bin_height),
        .grid_width = if (settings.sampling > 0) settings.sampling else grid_of(bin_width),
        .start_height = start_height,
        .start_width = start_width,
    };

    assert(!std.math.isNan(result.bin_height) or std.math.isNan(roi_height));

    return result;
}

fn grid_of(bin: f64) u64 {
    assert(!std.math.isInf(bin));
    assert(bin < @as(f64, @floatFromInt(Shape.count_max)));

    if (!(bin > 0)) return 0;

    const result: u64 = @intFromFloat(@ceil(bin));

    assert(result > 0);

    return result;
}

fn PlaneAlignType(comptime data_type: DataType) type {
    return struct {
        area: u64,
        channel_index: u64,
        height: u64,
        output: []data_type.NativeType(),
        plane: []const data_type.NativeType(),
        region: *const Region,
        settings: *const Align,
        width: u64,
    };
}

fn align_plane(comptime data_type: DataType, request: *const PlaneAlignType(data_type)) void {
    assert(request.plane.len == request.area);
    assert(request.area == request.height * request.width);

    const settings = request.settings;
    const block = settings.height * settings.width;

    for (0..settings.height) |row| {
        for (0..settings.width) |column| {
            const value = align_bin(data_type, &.{
                .bin = .{ .column = column, .row = row },
                .height = request.height,
                .plane = request.plane,
                .region = request.region,
                .settings = settings,
                .width = request.width,
            });

            const index = request.channel_index * block + row * settings.width + column;

            element_store(data_type, request.output, .{ .index = index, .value = value });
        }
    }
}

fn align_bin(comptime data_type: DataType, request: *const AlignRequestType(data_type)) f64 {
    assert(request.bin.row < request.settings.height);
    assert(request.bin.column < request.settings.width);

    const region = request.region;
    const grid_height: f64 = @floatFromInt(@max(region.grid_height, 1));
    const grid_width: f64 = @floatFromInt(@max(region.grid_width, 1));
    const row: f64 = @floatFromInt(request.bin.row);
    const column: f64 = @floatFromInt(request.bin.column);
    const count: f64 = @floatFromInt(@max(region.grid_height * region.grid_width, 1));

    var sum: f64 = 0;
    var best: f64 = 0;
    var first = true;

    for (0..region.grid_height) |sample_row| {
        const step_row: f64 = @floatFromInt(sample_row);
        const point_row = region.start_height + row * region.bin_height +
            (step_row + 0.5) * region.bin_height / grid_height;

        for (0..region.grid_width) |sample_column| {
            const step_column: f64 = @floatFromInt(sample_column);
            const point_column = region.start_width + column * region.bin_width +
                (step_column + 0.5) * region.bin_width / grid_width;

            const corners = bilinear(data_type, &.{
                .height = request.height,
                .plane = request.plane,
                .point = .{ .column = point_column, .row = point_row },
                .width = request.width,
            });

            sum += corners[0] + corners[1] + corners[2] + corners[3];

            const largest = @max(@max(corners[0], corners[1]), @max(corners[2], corners[3]));

            if (first) {
                best = largest;
                first = false;
            } else {
                best = @max(best, largest);
            }
        }
    }

    const result = if (request.settings.maximum) best else sum / count;

    assert(std.math.isNan(result) or !std.math.isInf(result));

    return result;
}

fn bilinear(comptime data_type: DataType, request: *const BilinearRequestType(data_type)) [4]f64 {
    assert(request.height > 0);
    assert(request.plane.len == request.height * request.width);

    const height: f64 = @floatFromInt(request.height);
    const width: f64 = @floatFromInt(request.width);

    if (!(request.point.row >= -1)) return @splat(0);
    if (!(request.point.row <= height)) return @splat(0);
    if (!(request.point.column >= -1)) return @splat(0);
    if (!(request.point.column <= width)) return @splat(0);

    const rows = axis_bilinear(.{ .end = request.height, .start = 0 }, @max(request.point.row, 0));
    const column = @max(request.point.column, 0);
    const columns = axis_bilinear(.{ .end = request.width, .start = 0 }, column);
    const fraction_row = rows.fraction;
    const fraction_column = columns.fraction;

    const result: [4]f64 = .{
        (1 - fraction_row) * (1 - fraction_column) *
            element_load(data_type, request.plane, rows.low * request.width + columns.low),
        (1 - fraction_row) * fraction_column *
            element_load(data_type, request.plane, rows.low * request.width + columns.high),
        fraction_row * (1 - fraction_column) *
            element_load(data_type, request.plane, rows.high * request.width + columns.low),
        fraction_row * fraction_column *
            element_load(data_type, request.plane, rows.high * request.width + columns.high),
    };

    return result;
}

const AxisBilinear = struct {
    fraction: f64,
    high: u64,
    low: u64,
};

fn axis_bilinear(limit: Interval, point: f64) AxisBilinear {
    assert(limit.end > 0);
    assert(point >= 0);

    const low: u64 = @intFromFloat(@floor(point));

    const last = limit.end - 1;

    if (low >= last) return .{ .fraction = 0, .high = last, .low = last };

    const result: AxisBilinear = .{
        .fraction = point - @as(f64, @floatFromInt(low)),
        .high = low + 1,
        .low = low,
    };

    assert(result.high < limit.end);

    return result;
}

fn roi_pool_read(context: *const Context) Error!RoiPool {
    assert(context.opset >= 0);
    assert(context.node.operator.len > 0);

    const pooled = try context.ints("pooled_shape", &.{});

    if (pooled.len != 2) return error.AttributeInvalid;
    if (pooled[0] <= 0) return error.AttributeInvalid;
    if (pooled[1] <= 0) return error.AttributeInvalid;

    const result: RoiPool = .{
        .height = @intCast(pooled[0]),
        .scale = try context.float("spatial_scale", 1.0),
        .width = @intCast(pooled[1]),
    };

    assert(result.height > 0);

    return result;
}

fn infer_roi_pool(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const rois = try context_module.input(inputs, 1);
    const settings = try roi_pool_read(context);

    if (!float_supported(input.data_type)) return error.TypeUnsupported;
    if (rois.data_type != input.data_type) return error.TypeUnsupported;
    if (input.shape.rank != 4) return error.ShapeInvalid;
    if (rois.shape.rank != 2) return error.ShapeInvalid;
    if (rois.shape.dimensions[1] != 5) return error.ShapeInvalid;

    const dimensions = [_]u64{
        rois.shape.dimensions[0],
        input.shape.dimensions[1],
        settings.height,
        settings.width,
    };

    outputs[0].set(input.data_type, try Shape.init(&dimensions));
}

fn execute_roi_pool(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const settings = try roi_pool_read(context);
    const rois = try context_module.tensor_input(inputs, 1);

    for (0..rois.shape.dimensions[0]) |roi| {
        try roi_pool_dispatch(&.{
            .input = try context_module.tensor_input(inputs, 0),
            .output = try context_module.tensor_output(outputs, 0),
            .roi = roi,
            .rois = rois,
            .settings = &settings,
        });
    }
}

fn roi_pool_dispatch(request: *const RoiRequest) Error!void {
    assert(request.input.shape.rank == 4);
    assert(request.output.data_type == request.input.data_type);

    switch (request.input.data_type) {
        inline .float, .double, .float16, .bfloat16 => |data_type| {
            try roi_pool_run(data_type, request);
        },
        else => return error.TypeUnsupported,
    }
}

const RoiRequest = struct {
    input: *const Tensor,
    output: *Tensor,
    roi: u64,
    rois: *const Tensor,
    settings: *const RoiPool,
};

fn roi_pool_run(comptime data_type: DataType, request: *const RoiRequest) Error!void {
    assert(request.input.data_type == data_type);
    assert(request.roi < request.rois.shape.dimensions[0]);

    const Native = data_type.NativeType();
    const box = request.rois.items(Native)[request.roi * 5 ..][0..5];
    const batch = element_load(data_type, box, 0);
    const shape = &request.input.shape;

    if (!(batch >= 0)) return error.ValueInvalid;
    const batch_count: RealType(data_type) = @floatFromInt(shape.dimensions[0]);

    if (!(batch < batch_count)) return error.ValueInvalid;

    const scale: f64 = request.settings.scale;
    const start_width: i64 = @intFromFloat(@round(element_load(data_type, box, 1) * scale));
    const start_height: i64 = @intFromFloat(@round(element_load(data_type, box, 2) * scale));
    const end_width: i64 = @intFromFloat(@round(element_load(data_type, box, 3) * scale));
    const end_height: i64 = @intFromFloat(@round(element_load(data_type, box, 4) * scale));
    const channels = shape.dimensions[1];
    const area = shape.dimensions[2] * shape.dimensions[3];
    const batch_index: u64 = @intFromFloat(batch);

    for (0..channels) |channel| {
        const plane_index = batch_index * channels + channel;

        roi_pool_plane(data_type, &.{
            .box = .{ start_height, start_width, end_height, end_width },
            .channel_index = request.roi * channels + channel,
            .output = request.output.items(Native),
            .plane = request.input.items(Native)[plane_index * area ..][0..area],
            .settings = request.settings,
            .shape = shape,
        });
    }
}

fn RoiPlaneType(comptime data_type: DataType) type {
    return struct {
        box: [4]i64,
        channel_index: u64,
        output: []data_type.NativeType(),
        plane: []const data_type.NativeType(),
        settings: *const RoiPool,
        shape: *const Shape,
    };
}

fn roi_pool_plane(comptime data_type: DataType, request: *const RoiPlaneType(data_type)) void {
    assert(request.shape.rank == 4);
    assert(request.plane.len == request.shape.dimensions[2] * request.shape.dimensions[3]);

    const settings = request.settings;
    const height = request.shape.dimensions[2];
    const width = request.shape.dimensions[3];
    const roi_height: f64 = @floatFromInt(@max(request.box[2] - request.box[0] + 1, 1));
    const roi_width: f64 = @floatFromInt(@max(request.box[3] - request.box[1] + 1, 1));
    const bin_height = roi_height / @as(f64, @floatFromInt(settings.height));
    const bin_width = roi_width / @as(f64, @floatFromInt(settings.width));

    for (0..settings.height) |row| {
        const rows = bin_interval(&.{
            .bin = bin_height,
            .index = row,
            .limit = height,
            .origin = request.box[0],
        });

        for (0..settings.width) |column| {
            const columns = bin_interval(&.{
                .bin = bin_width,
                .index = column,
                .limit = width,
                .origin = request.box[1],
            });

            const best = bin_maximum(data_type, &.{
                .columns = columns,
                .plane = request.plane,
                .rows = rows,
                .width = width,
            });

            const index = (request.channel_index * settings.height + row) * settings.width + column;

            element_store(data_type, request.output, .{ .index = index, .value = best });
        }
    }
}

fn BinMaximumType(comptime data_type: DataType) type {
    return struct {
        columns: Interval,
        plane: []const data_type.NativeType(),
        rows: Interval,
        width: u64,
    };
}

fn bin_maximum(comptime data_type: DataType, request: *const BinMaximumType(data_type)) f64 {
    assert(request.rows.end <= @divExact(request.plane.len, request.width));
    assert(request.columns.end <= request.width);
    assert(request.width > 0);

    if (request.rows.start == request.rows.end) return 0;
    if (request.columns.start == request.columns.end) return 0;

    var result: f64 = -std.math.inf(f64);

    for (request.rows.start..request.rows.end) |row| {
        for (request.columns.start..request.columns.end) |column| {
            const value: f64 = element_load(data_type, request.plane, row * request.width + column);

            result = @max(result, value);
        }
    }

    return result;
}

const BinRequest = struct {
    bin: f64,
    index: u64,
    limit: u64,
    origin: i64,
};

fn bin_interval(request: *const BinRequest) Interval {
    assert(request.bin > 0);
    assert(request.limit > 0);

    const index: f64 = @floatFromInt(request.index);
    const low: i64 = @intFromFloat(@floor(index * request.bin));
    const high: i64 = @intFromFloat(@ceil((index + 1) * request.bin));
    const limit: i64 = @intCast(request.limit);
    const start = std.math.clamp(low + request.origin, 0, limit);
    const end = std.math.clamp(high + request.origin, 0, limit);

    if (end <= start) return .{ .end = 0, .start = 0 };

    const result: Interval = .{ .end = @intCast(end), .start = @intCast(start) };

    assert(result.end <= request.limit);

    return result;
}

test "divisor counts padding but not the ceil overhang" {
    var pool: Pool = .{
        .padding_counted = true,
        .geometry = .{ .base = @splat(1), .image = @splat(1), .window = undefined },
        .kind = .average,
        .order_column = false,
        .planes = 1,
        .power = 1,
    };

    pool.geometry.image[0] = 4;
    pool.geometry.window = window_global(1, &.{3});
    pool.geometry.window.strides[0] = 2;
    pool.geometry.window.pads_begin[0] = 1;

    const base: [spatial_max]u64 = @splat(2);

    try std.testing.expectEqual(@as(f64, 1), divisor(&pool, &base, 1));
}

test "bin interval clamps to the image" {
    const inside = bin_interval(&.{ .bin = 2.5, .index = 1, .limit = 10, .origin = 3 });

    try std.testing.expectEqual(@as(u64, 5), inside.start);
    try std.testing.expectEqual(@as(u64, 8), inside.end);

    const outside = bin_interval(&.{ .bin = 1, .index = 0, .limit = 4, .origin = 9 });

    try std.testing.expectEqual(@as(u64, 0), outside.end);
}

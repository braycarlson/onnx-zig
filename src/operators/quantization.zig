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
    .dequantize_linear,
    .dynamic_quantize_linear,
    .quantize_linear,
};

pub const Range = struct {
    high: i64,
    low: i64,
};

pub const Granularity = struct {
    axis_dimension: u64,
    axis_stride: u64,
    block: u64,
    inner: u64,
    inner_stride: u64,
    outer: u64,
    outer_stride: u64,
};

const Quantity = struct {
    axis: i64,
    block_size: i64,
    scale: *const Shape,
    zero: ?*const Shape,
};

const Conversion = struct {
    granularity: Granularity,
    input: *const Tensor,
    output: *Tensor,
    precision: DataType,
    saturate: bool,
    scale: *const Tensor,
    zero: ?*const Tensor,
};

const Place = struct {
    element: u64,
    parameter: u64,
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
        .dequantize_linear => try infer_dequantize(context, inputs, outputs),
        .dynamic_quantize_linear => try infer_dynamic(inputs, outputs),
        .quantize_linear => try infer_quantize(context, inputs, outputs),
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
        .dequantize_linear => try execute_dequantize(context, inputs, outputs),
        .dynamic_quantize_linear => try execute_dynamic(inputs, outputs),
        .quantize_linear => try execute_quantize(context, inputs, outputs),
        else => unreachable,
    }
}

pub fn integer_range(data_type: DataType) ?Range {
    assert(data_type != .undefined);

    const result: ?Range = switch (data_type) {
        .int8 => .{ .high = 127, .low = -128 },
        .uint8 => .{ .high = 255, .low = 0 },
        .int16 => .{ .high = 32767, .low = -32768 },
        .uint16 => .{ .high = 65535, .low = 0 },
        .int4 => .{ .high = 7, .low = -8 },
        .uint4 => .{ .high = 15, .low = 0 },
        .int2 => .{ .high = 1, .low = -2 },
        .uint2 => .{ .high = 3, .low = 0 },
        else => null,
    };

    if (result) |range| assert(range.low < range.high);

    return result;
}

pub const Saturation = struct {
    range: Range,
    value: f64,
};

pub fn saturate_integer(saturation: *const Saturation) i64 {
    assert(saturation.range.low < saturation.range.high);
    assert(saturation.range.high <= std.math.maxInt(u32));

    if (std.math.isNan(saturation.value)) return 0;

    const low: f64 = @floatFromInt(saturation.range.low);
    const high: f64 = @floatFromInt(saturation.range.high);
    const rounded = if (std.math.isInf(saturation.value))
        saturation.value
    else
        cast.round_even(saturation.value);
    const result: i64 = @intFromFloat(std.math.clamp(rounded, low, high));

    assert(result >= saturation.range.low);
    assert(result <= saturation.range.high);

    return result;
}

pub fn precision_round(data_type: DataType, value: f64) f64 {
    assert(data_type != .undefined);
    assert(@abs(value) >= 0 or std.math.isNan(value));

    return switch (data_type) {
        .float => @as(f32, @floatCast(value)),
        .float16 => @as(f16, @floatCast(value)),
        .bfloat16 => cast.bfloat16_decode(cast.bfloat16_encode(@floatCast(value))),
        else => value,
    };
}

pub fn granularity_of(shape: *const Shape, quantity: *const Quantity) Error!Granularity {
    assert(shape.rank <= Shape.rank_max);
    assert(quantity.scale.rank <= Shape.rank_max);

    if (quantity.zero) |zero| {
        if (zero.count() != quantity.scale.count()) return error.ShapeInvalid;

        if (zero.count() != 1) {
            if (!zero.equal(quantity.scale.slice())) return error.ShapeInvalid;
        }
    }

    if (quantity.scale.count() == 1) return granularity_tensor(shape);
    if (quantity.block_size < 0) return error.AttributeInvalid;

    const axis_normalized = Shape.axis_normalize(shape.rank, quantity.axis);
    const axis = axis_normalized orelse return error.AttributeInvalid;
    const dimension = shape.dimensions[axis];
    const strides = shape.strides();
    const outer = @divExact(shape.count(), dimension * strides[axis]);

    var result: Granularity = .{
        .axis_dimension = dimension,
        .axis_stride = 1,
        .block = 1,
        .inner = strides[axis],
        .inner_stride = 0,
        .outer = outer,
        .outer_stride = 0,
    };

    if (quantity.block_size == 0) {
        if (quantity.scale.rank != 1) return error.ShapeInvalid;
        if (quantity.scale.dimensions[0] != dimension) return error.ShapeInvalid;

        return result;
    }

    const block: u64 = @intCast(quantity.block_size);
    const blocks = @divCeil(dimension, block);

    if (quantity.scale.rank != shape.rank) return error.ShapeInvalid;

    for (shape.slice(), quantity.scale.slice(), 0..) |extent, scale_extent, index| {
        const expected = if (index == axis) blocks else extent;

        if (scale_extent != expected) return error.ShapeInvalid;
    }

    result.block = block;
    result.axis_stride = result.inner;
    result.inner_stride = 1;
    result.outer_stride = blocks * result.inner;

    assert(result.outer * result.axis_dimension * result.inner == shape.count());

    return result;
}

fn granularity_tensor(shape: *const Shape) Granularity {
    assert(shape.rank <= Shape.rank_max);
    assert(shape.count() <= Shape.count_max);

    const result: Granularity = .{
        .axis_dimension = 1,
        .axis_stride = 0,
        .block = 1,
        .inner = 1,
        .inner_stride = 0,
        .outer = shape.count(),
        .outer_stride = 0,
    };

    assert(result.outer == shape.count());

    return result;
}

fn quantized_target(data_type: DataType) bool {
    assert(data_type != .undefined);

    const result = switch (data_type) {
        .int8, .uint8, .int16, .uint16, .int4, .uint4, .int2, .uint2 => true,
        .float8e4m3fn, .float8e4m3fnuz, .float8e5m2, .float8e5m2fnuz, .float4e2m1 => true,
        else => false,
    };

    if (result) assert(data_type.size() <= 2);

    return result;
}

fn scale_type(data_type: DataType) bool {
    assert(data_type != .undefined);

    const result = switch (data_type) {
        .float, .float16, .bfloat16, .float8e8m0 => true,
        else => false,
    };

    if (result) assert(data_type.is_float());

    return result;
}

fn infer_quantize(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const scale = try context_module.input(inputs, 1);
    const zero = context_module.input_optional(inputs, 2);
    const output_type = try quantize_type(context, zero);

    switch (input.data_type) {
        .float, .float16, .bfloat16, .int32 => {},
        else => return error.TypeUnsupported,
    }

    if (!scale_type(scale.data_type)) {
        if (scale.data_type != .int32) return error.TypeUnsupported;
    }

    _ = try granularity_of(&input.shape, &.{
        .axis = try context.int("axis", 1),
        .block_size = try context.int("block_size", 0),
        .scale = &scale.shape,
        .zero = if (zero) |operand| &operand.shape else null,
    });

    outputs[0].set(output_type, input.shape);
}

fn quantize_type(context: *const Context, zero: ?*const Operand) Error!DataType {
    assert(context.opset >= 0);

    if (zero) |operand| assert(operand.kind == .tensor);

    const requested = try context.int("output_dtype", 0);
    const declared = if (requested == 0) null else DataType.from_proto(requested);

    if (requested != 0) {
        if (declared == null) return error.AttributeInvalid;
    }

    const result: DataType = if (zero) |operand| operand.data_type else declared orelse .uint8;

    if (declared) |data_type| {
        if (data_type != result) return error.AttributeInvalid;
    }

    if (!quantized_target(result)) return error.TypeUnsupported;

    return result;
}

fn infer_dequantize(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);
    const scale = try context_module.input(inputs, 1);
    const zero = context_module.input_optional(inputs, 2);
    const requested = try context.int("output_dtype", 0);

    if (!quantized_target(input.data_type)) {
        if (input.data_type != .int32) return error.TypeUnsupported;
    }

    if (!scale_type(scale.data_type)) return error.TypeUnsupported;

    if (zero) |operand| {
        if (operand.data_type != input.data_type) return error.TypeUnsupported;
    }

    const output_type = if (requested == 0)
        scale.data_type
    else
        DataType.from_proto(requested) orelse return error.AttributeInvalid;

    switch (output_type) {
        .float, .float16, .bfloat16 => {},
        else => return error.TypeUnsupported,
    }

    _ = try granularity_of(&input.shape, &.{
        .axis = try context.int("axis", 1),
        .block_size = try context.int("block_size", 0),
        .scale = &scale.shape,
        .zero = if (zero) |operand| &operand.shape else null,
    });

    outputs[0].set(output_type, input.shape);
}

fn infer_dynamic(inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.input(inputs, 0);

    if (input.data_type != .float) return error.TypeUnsupported;
    if (outputs.len < 3) return error.InputInvalid;

    outputs[0].set(.uint8, input.shape);
    outputs[1].set(.float, Shape.scalar);
    outputs[2].set(.uint8, Shape.scalar);
}

fn execute_quantize(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const scale = try context_module.tensor_input(inputs, 1);
    const zero = context_module.tensor_input_optional(inputs, 2);
    const output = try context_module.tensor_output(outputs, 0);
    const precision_requested = try context.int("precision", 0);
    const precision = if (precision_requested == 0)
        scale.data_type
    else
        DataType.from_proto(precision_requested) orelse return error.AttributeInvalid;

    const granularity = try granularity_of(&input.shape, &.{
        .axis = try context.int("axis", 1),
        .block_size = try context.int("block_size", 0),
        .scale = &scale.shape,
        .zero = if (zero) |tensor| &tensor.shape else null,
    });

    try convert(
        &.{
            .granularity = granularity,
            .input = input,
            .output = output,
            .precision = precision,
            .saturate = try context.int("saturate", 1) != 0,
            .scale = scale,
            .zero = zero,
        },
        quantize_element,
    );
}

fn execute_dequantize(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const scale = try context_module.tensor_input(inputs, 1);
    const zero = context_module.tensor_input_optional(inputs, 2);
    const output = try context_module.tensor_output(outputs, 0);

    const granularity = try granularity_of(&input.shape, &.{
        .axis = try context.int("axis", 1),
        .block_size = try context.int("block_size", 0),
        .scale = &scale.shape,
        .zero = if (zero) |tensor| &tensor.shape else null,
    });

    try convert(
        &.{
            .granularity = granularity,
            .input = input,
            .output = output,
            .precision = output.data_type,
            .saturate = true,
            .scale = scale,
            .zero = zero,
        },
        dequantize_element,
    );
}

fn convert(
    conversion: *const Conversion,
    comptime element: fn (*const Conversion, Place) Error!void,
) Error!void {
    assert(conversion.input.count() == conversion.output.count());
    assert(conversion.granularity.block > 0);

    const granularity = &conversion.granularity;

    var element_index: u64 = 0;

    for (0..granularity.outer) |outer_index| {
        for (0..granularity.axis_dimension) |axis_index| {
            const block_index = @divFloor(axis_index, granularity.block);
            const base = outer_index * granularity.outer_stride +
                block_index * granularity.axis_stride;

            for (0..granularity.inner) |inner_index| {
                const parameter = base + inner_index * granularity.inner_stride;

                try element(conversion, .{ .element = element_index, .parameter = parameter });

                element_index += 1;
            }
        }
    }

    assert(element_index == conversion.output.count());
}

fn quantize_element(conversion: *const Conversion, place: Place) Error!void {
    assert(place.element < conversion.input.count());
    assert(place.parameter < conversion.scale.count());

    const input: f64 = cast.as_float(try cast.load(conversion.input, place.element));
    const scale: f64 = cast.as_float(try cast.load(conversion.scale, place.parameter));
    const quotient = precision_round(conversion.precision, input / scale);
    const zero_scalar: cast.Scalar = if (conversion.zero) |tensor|
        try cast.load(tensor, place.parameter)
    else
        .{ .signed = 0 };

    if (integer_range(conversion.output.data_type)) |range| {
        const zero = cast.as_float(zero_scalar);
        const shifted = if (std.math.isNan(quotient))
            zero
        else if (std.math.isInf(quotient))
            quotient
        else
            cast.round_even(quotient) + zero;
        const quantized = saturate_integer(&.{ .range = range, .value = shifted });

        return cast.store(conversion.output, place.element, .{ .signed = quantized }, true);
    }

    const shifted = if (conversion.output.data_type == .float4e2m1)
        quotient + cast.as_float(zero_scalar)
    else
        quotient;

    try cast.store(conversion.output, place.element, .{ .float = shifted }, conversion.saturate);
}

fn dequantize_element(conversion: *const Conversion, place: Place) Error!void {
    assert(place.element < conversion.input.count());
    assert(place.parameter < conversion.scale.count());

    const input = cast.as_float(try cast.load(conversion.input, place.element));
    const scale = cast.as_float(try cast.load(conversion.scale, place.parameter));
    const integer = integer_range(conversion.input.data_type) != null;
    const zero: f64 = if (conversion.zero) |tensor|
        cast.as_float(try cast.load(tensor, place.parameter))
    else
        0;

    const difference = if (integer) input - zero else input;

    try cast.store(conversion.output, place.element, .{ .float = difference * scale }, true);
}

fn execute_dynamic(inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const scale_output = try context_module.tensor_output(outputs, 1);
    const zero_output = try context_module.tensor_output(outputs, 2);
    const values = input.items(f32);

    var maximum: f32 = 0;
    var minimum: f32 = 0;

    for (values) |value| {
        maximum = @max(maximum, value);
        minimum = @min(minimum, value);
    }

    const range: f32 = if (maximum == minimum) 1 else maximum - minimum;
    const scale: f32 = range / 255;
    const zero_initial: f32 = 0 - minimum / scale;
    const zero = cast.round_even(std.math.clamp(zero_initial, 0, 255));

    for (output.items(u8), values) |*target, value| {
        const quotient: f32 = value / scale;
        const finite = std.math.isFinite(quotient);
        const shifted = if (finite) cast.round_even(quotient) + zero else quotient;

        const saturation: Saturation = .{ .range = .{ .high = 255, .low = 0 }, .value = shifted };

        target.* = @intCast(saturate_integer(&saturation));
    }

    scale_output.items(f32)[0] = scale;
    zero_output.items(u8)[0] = @intFromFloat(zero);

    assert(scale > 0);
}

fn tensor_of(comptime data_type: DataType, shape: Shape, storage: []align(16) u8) Tensor {
    assert(shape.count() * data_type.size() == storage.len);
    assert(shape.rank <= Shape.rank_max);

    const result: Tensor = .{ .data_type = data_type, .shape = shape, .bytes = storage };

    assert(result.count() == shape.count());

    return result;
}

test "round_even rounds ties to the even neighbour" {
    try std.testing.expectEqual(@as(f64, 2), cast.round_even(2.5));
    try std.testing.expectEqual(@as(f64, 4), cast.round_even(3.5));
    try std.testing.expectEqual(@as(f64, -2), cast.round_even(-2.5));
    try std.testing.expectEqual(@as(f64, -3), cast.round_even(-2.6));
    try std.testing.expectEqual(@as(f64, 1), cast.round_even(0.7));
}

test "blocked granularity maps every element to the scale of its block" {
    const shape = try Shape.init(&.{ 3, 5 });
    const scale = try Shape.init(&.{ 3, 2 });

    const granularity = try granularity_of(&shape, &.{
        .axis = 1,
        .block_size = 3,
        .scale = &scale,
        .zero = null,
    });

    try std.testing.expectEqual(@as(u64, 3), granularity.outer);
    try std.testing.expectEqual(@as(u64, 5), granularity.axis_dimension);

    const row: u64 = 2;
    const column: u64 = 4;
    const index = row * granularity.outer_stride +
        @divFloor(column, granularity.block) * granularity.axis_stride;

    try std.testing.expectEqual(@as(u64, row * 2 + 1), index);

    const wrong = try Shape.init(&.{ 3, 3 });

    const rejected = granularity_of(&shape, &.{
        .axis = 1,
        .block_size = 3,
        .scale = &wrong,
        .zero = null,
    });

    try std.testing.expectError(error.ShapeInvalid, rejected);
}

test "quantize then dequantize returns each value within half a step" {
    const shape = try Shape.init(&.{ 2, 3 });
    const scale_shape = try Shape.init(&.{3});

    var input_storage: [24]u8 align(16) = undefined;
    var scale_storage: [12]u8 align(16) = undefined;
    var zero_storage: [3]u8 align(16) = undefined;
    var quantized_storage: [6]u8 align(16) = undefined;
    var restored_storage: [24]u8 align(16) = undefined;

    const input = tensor_of(.float, shape, &input_storage);
    const scale = tensor_of(.float, scale_shape, &scale_storage);
    const zero = tensor_of(.int8, scale_shape, &zero_storage);
    var quantized = tensor_of(.int8, shape, &quantized_storage);
    var restored = tensor_of(.float, shape, &restored_storage);

    @memcpy(input.items(f32), &[_]f32{ -1.3, 0.25, 7.9, 2.0, -0.6, 3.3 });
    @memcpy(scale.items(f32), &[_]f32{ 0.1, 0.05, 0.25 });
    @memcpy(zero.items(i8), &[_]i8{ 3, -2, 0 });

    const quantity: Quantity = .{
        .axis = 1,
        .block_size = 0,
        .scale = &scale.shape,
        .zero = &zero.shape,
    };

    const granularity = try granularity_of(&shape, &quantity);

    try convert(
        &.{
            .granularity = granularity,
            .input = &input,
            .output = &quantized,
            .precision = .float,
            .saturate = true,
            .scale = &scale,
            .zero = &zero,
        },
        quantize_element,
    );

    try convert(
        &.{
            .granularity = granularity,
            .input = &quantized,
            .output = &restored,
            .precision = .float,
            .saturate = true,
            .scale = &scale,
            .zero = &zero,
        },
        dequantize_element,
    );

    for (input.items(f32), restored.items(f32), 0..) |original, back, index| {
        const step: f32 = scale.items(f32)[index % 3];

        try std.testing.expect(@abs(original - back) <= step / 2 + 1e-6);
    }
}

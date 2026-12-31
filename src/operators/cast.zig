const std = @import("std");

const context_module = @import("context.zig");
const DataType = @import("../data_type.zig").DataType;
const Operator = @import("../operator.zig").Operator;
const Tensor = @import("../tensor.zig");
const Value = @import("../value.zig").Value;

const Context = context_module.Context;
const Error = context_module.Error;
const Operand = context_module.Operand;
const Output = context_module.Output;
const assert = std.debug.assert;

pub const Scalar = union(enum) {
    float: f64,
    signed: i64,
    unsigned: u64,
};

pub const Minifloat = struct {
    bias: i32,
    exponent_bits: u3,
    infinity: bool,
    mantissa_bits: u3,
    negative_zero: bool,
    special: Special,

    pub const Special = enum {
        ieee,
        top_mantissa,
        negative_zero_code,
        none,
    };
};

const Class = enum {
    finite,
    infinity,
    nan,
};

const Rounded = union(enum) {
    code: u8,
    nan,
};

pub fn minifloat_of(data_type: DataType) ?Minifloat {
    assert(data_type != .undefined);

    const result: ?Minifloat = switch (data_type) {
        .float8e4m3fn => .{
            .bias = 7,
            .exponent_bits = 4,
            .infinity = false,
            .mantissa_bits = 3,
            .negative_zero = true,
            .special = .top_mantissa,
        },
        .float8e4m3fnuz => .{
            .bias = 8,
            .exponent_bits = 4,
            .infinity = false,
            .mantissa_bits = 3,
            .negative_zero = false,
            .special = .negative_zero_code,
        },
        .float8e5m2 => .{
            .bias = 15,
            .exponent_bits = 5,
            .infinity = true,
            .mantissa_bits = 2,
            .negative_zero = true,
            .special = .ieee,
        },
        .float8e5m2fnuz => .{
            .bias = 16,
            .exponent_bits = 5,
            .infinity = false,
            .mantissa_bits = 2,
            .negative_zero = false,
            .special = .negative_zero_code,
        },
        .float4e2m1 => .{
            .bias = 1,
            .exponent_bits = 2,
            .infinity = false,
            .mantissa_bits = 1,
            .negative_zero = true,
            .special = .none,
        },
        else => null,
    };

    if (result != null) assert(data_type.size() == 1);
    if (result) |format| assert(format.bias > 0);

    return result;
}

pub fn minifloat_decode(format: Minifloat, code: u8) f32 {
    assert(format.bias > 0);
    assert(code < code_count(format));

    const sign_mask = sign_mask_of(format);
    const class = minifloat_class(format, code);
    const negative = code & sign_mask != 0;

    const magnitude: f32 = switch (class) {
        .finite => minifloat_magnitude(format, code & (sign_mask - 1)),
        .infinity => std.math.inf(f32),
        .nan => std.math.nan(f32),
    };

    const flip = negative and class != .nan;
    const result = if (flip) -magnitude else magnitude;

    assert(std.math.isNan(result) == (class == .nan));
    assert(std.math.isInf(result) == (class == .infinity));

    return result;
}

pub fn minifloat_encode(format: Minifloat, input: f32, saturate: bool) u8 {
    assert(format.bias > 0);
    assert(std.math.isNan(input) or @abs(input) >= 0);

    const rounded: Rounded = if (std.math.isNan(input))
        .nan
    else
        minifloat_round(format, @abs(input), saturate);

    const result: u8 = switch (rounded) {
        .nan => nan_code(format),
        .code => |magnitude| minifloat_signed(format, magnitude, std.math.signbit(input)),
    };

    assert(result < code_count(format));

    return result;
}

fn magnitude_bits_of(format: Minifloat) u8 {
    assert(format.exponent_bits > 0);
    assert(format.mantissa_bits > 0);

    const result = @as(u8, format.exponent_bits) + format.mantissa_bits;

    assert(result < 8);

    return result;
}

fn code_count(format: Minifloat) u16 {
    assert(format.bias > 0);

    const result = @as(u16, 2) << @intCast(magnitude_bits_of(format));

    assert(result <= 256);

    return result;
}

fn sign_mask_of(format: Minifloat) u8 {
    assert(format.bias > 0);

    const result: u8 = @intCast(code_count(format) >> 1);

    assert(result >= 8);

    return result;
}

fn minifloat_class(format: Minifloat, code: u8) Class {
    assert(format.bias > 0);
    assert(code < code_count(format));

    const sign_mask = sign_mask_of(format);
    const magnitude = code & (sign_mask - 1);
    const exponent = magnitude >> format.mantissa_bits;
    const exponent_max = (@as(u8, 1) << format.exponent_bits) - 1;
    const mantissa = magnitude & ((@as(u8, 1) << format.mantissa_bits) - 1);

    const result: Class = switch (format.special) {
        .ieee => if (exponent != exponent_max) .finite else if (mantissa == 0) .infinity else .nan,
        .top_mantissa => if (magnitude == sign_mask - 1) .nan else .finite,
        .negative_zero_code => if (code == sign_mask) .nan else .finite,
        .none => .finite,
    };

    if (result == .infinity) assert(format.infinity);

    return result;
}

fn minifloat_magnitude(format: Minifloat, magnitude: u8) f32 {
    assert(format.bias > 0);
    assert(magnitude < sign_mask_of(format));

    const exponent = magnitude >> format.mantissa_bits;
    const mantissa = magnitude & ((@as(u8, 1) << format.mantissa_bits) - 1);
    const scale: f32 = @floatFromInt(@as(u32, 1) << format.mantissa_bits);
    const fraction: f32 = @as(f32, @floatFromInt(mantissa)) / scale;
    const result: f32 = if (exponent == 0)
        std.math.ldexp(fraction, 1 - format.bias)
    else
        std.math.ldexp(1 + fraction, @as(i32, exponent) - format.bias);

    assert(result >= 0);
    assert(std.math.isFinite(result));

    return result;
}

fn minifloat_round(format: Minifloat, magnitude: f32, saturate: bool) Rounded {
    assert(format.bias > 0);
    assert(magnitude >= 0);

    const largest = largest_code(format);
    const overflow = magnitude > minifloat_magnitude(format, largest);
    const result: Rounded = if (overflow)
        minifloat_overflow(format, magnitude, saturate)
    else
        .{ .code = nearest_even(format, magnitude) };

    if (result == .code) assert(result.code < sign_mask_of(format));

    return result;
}

fn minifloat_overflow(format: Minifloat, magnitude: f32, saturate: bool) Rounded {
    assert(format.bias > 0);
    assert(magnitude > 0);

    const largest = largest_code(format);
    const largest_value = minifloat_magnitude(format, largest);
    const unit = largest_value - minifloat_magnitude(format, largest - 1);
    const clamp = saturate or format.special == .none or magnitude < largest_value + unit * 0.5;
    const result: Rounded = if (clamp)
        .{ .code = largest }
    else if (format.infinity)
        .{ .code = infinity_code(format) }
    else
        .nan;

    if (result == .code) assert(result.code < sign_mask_of(format));

    return result;
}

fn minifloat_signed(format: Minifloat, magnitude: u8, negative: bool) u8 {
    assert(format.bias > 0);
    assert(magnitude < sign_mask_of(format));

    const sign_mask = sign_mask_of(format);
    const sign: u8 = if (negative) sign_mask else 0;
    const zero_unsigned = magnitude == 0 and !format.negative_zero;
    const result: u8 = if (zero_unsigned) 0 else sign | magnitude;

    assert(result & (sign_mask - 1) == magnitude);

    return result;
}

fn largest_code(format: Minifloat) u8 {
    assert(format.bias > 0);

    const top = sign_mask_of(format) - 1;

    const result: u8 = switch (format.special) {
        .ieee => top - (@as(u8, 1) << format.mantissa_bits),
        .top_mantissa => top - 1,
        .negative_zero_code, .none => top,
    };

    assert(result > 0);
    assert(result <= top);

    return result;
}

fn infinity_code(format: Minifloat) u8 {
    assert(format.infinity);
    assert(format.special == .ieee);

    const result = sign_mask_of(format) - (@as(u8, 1) << format.mantissa_bits);

    assert(minifloat_class(format, result) == .infinity);

    return result;
}

fn nan_code(format: Minifloat) u8 {
    assert(format.bias > 0);

    const sign_mask = sign_mask_of(format);

    const result: u8 = switch (format.special) {
        .ieee, .top_mantissa => sign_mask - 1,
        .negative_zero_code => sign_mask,
        .none => 0,
    };

    if (format.special != .none) assert(minifloat_class(format, result) == .nan);

    return result;
}

fn nearest_even(format: Minifloat, magnitude: f32) u8 {
    assert(format.bias > 0);
    assert(magnitude >= 0);

    const largest = largest_code(format);

    var low: u8 = 0;

    while (low < largest) : (low += 1) {
        if (minifloat_magnitude(format, low + 1) > magnitude) break;
    }

    const result = if (low == largest) low else nearest_pick(format, low, magnitude);

    assert(result <= largest);

    return result;
}

fn nearest_pick(format: Minifloat, low: u8, magnitude: f32) u8 {
    assert(low < largest_code(format));
    assert(magnitude >= minifloat_magnitude(format, low));

    const below = magnitude - minifloat_magnitude(format, low);
    const above = minifloat_magnitude(format, low + 1) - magnitude;
    const result: u8 = if (below < above)
        low
    else if (above < below)
        low + 1
    else
        low + (low & 1);

    assert(result - low <= 1);

    return result;
}

pub fn bfloat16_encode(value: f32) u16 {
    assert(std.math.isNan(value) or @abs(value) >= 0);

    const bits: u32 = @bitCast(value);
    const rounding = 0x7fff + ((bits >> 16) & 1);
    const result: u16 = if (std.math.isNan(value))
        @truncate((bits >> 16) | 0x40)
    else
        @truncate((bits +% rounding) >> 16);

    assert(std.math.isNan(value) == std.math.isNan(bfloat16_decode(result)));

    return result;
}

pub fn bfloat16_decode(bits: u16) f32 {
    assert(@as(u32, bits) >> 16 == 0);

    const result: f32 = @bitCast(@as(u32, bits) << 16);

    assert(@as(u32, @bitCast(result)) & 0xffff == 0);

    return result;
}

pub fn load(tensor: *const Tensor, index: usize) Error!Scalar {
    assert(index < tensor.count());

    return switch (tensor.data_type) {
        inline .float, .double, .float16 => |data_type| .{
            .float = @floatCast(tensor.items(data_type.NativeType())[index]),
        },
        inline .int8, .int16, .int32, .int64, .int4, .int2 => |data_type| .{
            .signed = tensor.items(data_type.NativeType())[index],
        },
        inline .uint8, .uint16, .uint32, .uint64, .uint4, .uint2 => |data_type| .{
            .unsigned = tensor.items(data_type.NativeType())[index],
        },
        .bool => .{ .unsigned = @intFromBool(tensor.items(bool)[index]) },
        .bfloat16 => .{ .float = bfloat16_decode(tensor.items(u16)[index]) },
        .float8e8m0 => .{ .float = exponent_decode(tensor.items(u8)[index]) },
        .float8e4m3fn, .float8e4m3fnuz, .float8e5m2, .float8e5m2fnuz, .float4e2m1 => .{
            .float = minifloat_decode(minifloat_of(tensor.data_type).?, tensor.items(u8)[index]),
        },
        else => error.TypeUnsupported,
    };
}

pub fn store(tensor: *Tensor, index: usize, scalar: Scalar, saturate: bool) Error!void {
    assert(index < tensor.count());

    const wide = as_float(scalar);

    switch (tensor.data_type) {
        inline .float, .double, .float16 => |data_type| {
            tensor.items(data_type.NativeType())[index] = @floatCast(wide);
        },
        inline .int8, .int16, .int32, .int64, .uint8, .uint16, .uint32, .uint64 => |data_type| {
            const T = data_type.NativeType();

            tensor.items(T)[index] = as_integer(T, scalar);
        },
        .int4 => tensor.items(i8)[index] = as_narrow(i8, scalar, 4),
        .uint4 => tensor.items(u8)[index] = as_narrow(u8, scalar, 4),
        .int2 => tensor.items(i8)[index] = as_narrow(i8, scalar, 2),
        .uint2 => tensor.items(u8)[index] = as_narrow(u8, scalar, 2),
        .bool => tensor.items(bool)[index] = wide != 0,
        .bfloat16 => tensor.items(u16)[index] = bfloat16_encode(@floatCast(wide)),
        .float8e8m0 => tensor.items(u8)[index] = exponent_encode(@floatCast(wide), saturate),
        .float8e4m3fn, .float8e4m3fnuz, .float8e5m2, .float8e5m2fnuz, .float4e2m1 => {
            const format = minifloat_of(tensor.data_type).?;

            tensor.items(u8)[index] = minifloat_encode(format, @floatCast(wide), saturate);
        },
        else => return error.TypeUnsupported,
    }
}

pub fn load_float(tensor: *const Tensor, index: u64) Error!f64 {
    assert(index < tensor.count());
    assert(tensor.data_type != .undefined);

    return as_float(try load(tensor, @intCast(index)));
}

pub const Stored = struct {
    index: u64,
    value: f64,
};

pub fn store_float(tensor: *Tensor, stored: Stored) Error!void {
    assert(stored.index < tensor.count());
    assert(tensor.data_type != .undefined);

    try store(tensor, @intCast(stored.index), .{ .float = stored.value }, false);
}

pub fn round_even(value: f64) f64 {
    assert(std.math.isFinite(value));

    const floor = @floor(value);
    const fraction = value - floor;
    const tie_odd = fraction == 0.5 and @mod(floor, 2) != 0;
    const upward = fraction > 0.5 or tie_odd;
    const result = if (upward) floor + 1 else floor;

    assert(@abs(result - value) <= 0.5);

    return result;
}

pub fn as_float(scalar: Scalar) f64 {
    const result: f64 = switch (scalar) {
        .float => |value| value,
        .signed => |value| @floatFromInt(value),
        .unsigned => |value| @floatFromInt(value),
    };

    if (scalar != .float) assert(!std.math.isNan(result));

    return result;
}

fn as_integer(comptime T: type, scalar: Scalar) T {
    comptime assert(@typeInfo(T) == .int);

    const Bits = @Int(.unsigned, @bitSizeOf(T));

    const result: T = switch (scalar) {
        .float => |value| std.math.lossyCast(T, value),
        .signed => |value| @bitCast(@as(Bits, @truncate(@as(u64, @bitCast(value))))),
        .unsigned => |value| @bitCast(@as(Bits, @truncate(value))),
    };

    const fitted: ?T = switch (scalar) {
        .signed => |value| std.math.cast(T, value),
        .float, .unsigned => null,
    };

    if (fitted) |value| assert(result == value);

    return result;
}

fn as_narrow(comptime T: type, scalar: Scalar, comptime bits: u8) T {
    comptime assert(bits < @bitSizeOf(T));
    comptime assert(@bitSizeOf(T) == 8);

    const Narrow = @Int(@typeInfo(T).int.signedness, bits);
    const Bits = @Int(.unsigned, bits);

    const result: Narrow = switch (scalar) {
        .float => |value| std.math.cast(Narrow, std.math.lossyCast(i64, value)) orelse 0,
        .signed => |value| @bitCast(@as(Bits, @truncate(@as(u64, @bitCast(value))))),
        .unsigned => |value| @bitCast(@as(Bits, @truncate(value))),
    };

    assert(result >= std.math.minInt(Narrow));
    assert(result <= std.math.maxInt(Narrow));

    return result;
}

fn exponent_decode(code: u8) f64 {
    assert(@as(u16, code) < 256);

    const result: f64 = if (code == 0xff)
        std.math.nan(f64)
    else
        std.math.ldexp(@as(f64, 1), @as(i32, code) - 127);

    assert(std.math.isNan(result) == (code == 0xff));

    return result;
}

fn exponent_encode(value: f32, saturate: bool) u8 {
    assert(std.math.isNan(value) or @abs(value) >= 0);

    const overflow: u8 = if (saturate) 0xfe else 0xff;
    const result: u8 = if (std.math.isNan(value))
        0xff
    else if (value <= 0)
        0
    else if (std.math.isInf(value))
        overflow
    else
        exponent_round(value, overflow);

    if (std.math.isNan(value)) assert(result == 0xff);

    return result;
}

fn exponent_round(value: f32, overflow: u8) u8 {
    assert(value > 0);
    assert(std.math.isFinite(value));
    assert(overflow >= 0xfe);

    const bits: u32 = @bitCast(value);
    const exponent: u32 = (bits >> 23) & 0xff;
    const mantissa = bits & 0x7fffff;
    const exact = mantissa == 0;
    const ceiling = exponent >= 0xfe;
    const rounded = if (exact) exponent else if (ceiling) exponent else exponent + 1;
    const result: u8 = if (rounded >= 0xff) overflow else @intCast(rounded);

    assert(result >= exponent or result == overflow);

    return result;
}

pub fn infer(
    operator: Operator,
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    const source = try context_module.input(inputs, 0);

    const target: DataType = switch (operator) {
        .cast => DataType.from_proto(try context.int_required("to")) orelse
            return error.AttributeInvalid,
        .cast_like => (try context_module.input(inputs, 1)).data_type,
        else => unreachable,
    };

    if (target == .undefined) return error.AttributeInvalid;

    outputs[0].set(target, source.shape);
}

pub fn execute(context: *const Context, inputs: []const Value, output: *Tensor) Error!void {
    assert(inputs.len < std.math.maxInt(u32));
    assert(output.data_type != .undefined);

    const source = try context_module.tensor_input(inputs, 0);
    const saturate = try context.int("saturate", 1) != 0;

    assert(source.count() == output.count());

    if (output.data_type == .string) return text_store(context, source, output);
    if (source.data_type == .string) return text_load(source, output, saturate);

    for (0..@intCast(source.count())) |index| {
        try store(output, index, try load(source, index), saturate);
    }
}

pub const text_bytes_max: u32 = 64;

fn text_store(context: *const Context, source: *const Tensor, output: *Tensor) Error!void {
    assert(output.data_type == .string);
    assert(source.count() == output.count());

    const targets = output.items([]const u8);

    for (targets, 0..) |*target, index| {
        var buffer: [text_bytes_max]u8 = undefined;

        const text = try text_of(source, .{ .buffer = &buffer, .index = index });
        const copied = try context.region_text(text.len);

        @memcpy(copied, text);

        target.* = copied;
    }
}

const Formatting = struct {
    buffer: *[text_bytes_max]u8,
    index: u64,
};

fn text_of(source: *const Tensor, formatting: Formatting) Error![]const u8 {
    assert(formatting.index < source.count());
    assert(source.data_type != .string);

    const index: usize = @intCast(formatting.index);
    const buffer = formatting.buffer;

    return switch (source.data_type) {
        .bool => if (source.items(bool)[index]) "True" else "False",
        .float16 => float_text(buffer, source.items(f16)[index], 3),
        .float => float_text(buffer, source.items(f32)[index], 6),
        .double => float_text(buffer, source.items(f64)[index], 16),
        .bfloat16 => float_text(buffer, bfloat16_decode(source.items(u16)[index]), 6),
        inline .int8, .int16, .int32, .int64, .uint8, .uint16, .uint32, .uint64 => |data_type| {
            const value = source.items(data_type.NativeType())[index];

            return std.mem.print(buffer, "{d}", .{value}) catch error.CapacityExceeded;
        },
        else => error.TypeUnsupported,
    };
}

pub fn float_text(buffer: *[text_bytes_max]u8, value: anytype, cutoff: u32) Error![]const u8 {
    comptime assert(@typeInfo(@TypeOf(value)) == .float);

    assert(cutoff > 0);

    if (std.math.isNan(value)) return "nan";
    if (std.math.isInf(value)) return if (value > 0) "inf" else "-inf";

    var scientific: [text_bytes_max]u8 = undefined;

    const shortest = std.mem.print(&scientific, "{e}", .{value}) catch
        return error.CapacityExceeded;
    const marker = std.mem.findScalar(u8, shortest, 'e') orelse return error.ValueInvalid;
    const exponent = std.fmt.parseInt(i32, shortest[marker + 1 ..], 10) catch
        return error.ValueInvalid;
    const magnitude = @abs(@as(f64, @floatCast(value)));
    const positional = magnitude == 0 or (magnitude >= 1e-4 and exponent < cutoff);

    var writer = std.Io.Writer.fixed(buffer);

    const negative = std.math.signbit(value);
    const mantissa = if (negative) shortest[1..marker] else shortest[0..marker];
    const digits: Digits = .{ .exponent = exponent, .mantissa = mantissa };

    if (negative) writer.writeByte('-') catch return error.CapacityExceeded;

    if (positional) {
        positional_write(&writer, &digits) catch return error.CapacityExceeded;
    } else {
        scientific_write(&writer, &digits) catch return error.CapacityExceeded;
    }

    return writer.buffered();
}

const Digits = struct {
    exponent: i32,
    mantissa: []const u8,
};

fn significant_of(mantissa: []const u8, buffer: *[text_bytes_max]u8) []const u8 {
    assert(mantissa.len > 0);
    assert(mantissa.len < text_bytes_max);

    var length: u32 = 0;

    for (mantissa) |byte| {
        if (byte == '.') continue;

        buffer[length] = byte;
        length += 1;
    }

    while (length > 1) : (length -= 1) {
        if (buffer[length - 1] != '0') break;
    }

    return buffer[0..length];
}

fn scientific_write(writer: *std.Io.Writer, digits: *const Digits) std.Io.Writer.Error!void {
    assert(digits.mantissa.len > 0);
    assert(digits.exponent > std.math.minInt(i32));

    var storage: [text_bytes_max]u8 = undefined;

    const significant = significant_of(digits.mantissa, &storage);
    const sign: u8 = if (digits.exponent < 0) '-' else '+';

    try writer.writeByte(significant[0]);

    if (significant.len > 1) {
        try writer.writeByte('.');
        try writer.writeAll(significant[1..]);
    }

    try writer.print("e{c}{d:0>2}", .{ sign, @abs(digits.exponent) });
}

fn positional_write(writer: *std.Io.Writer, digits: *const Digits) std.Io.Writer.Error!void {
    assert(digits.mantissa.len > 0);
    assert(digits.exponent > std.math.minInt(i32));

    var storage: [text_bytes_max]u8 = undefined;

    const significant = significant_of(digits.mantissa, &storage);
    const length: i32 = @intCast(significant.len);

    if (digits.exponent < 0) {
        try writer.writeAll("0.");
        try writer.splatByteAll('0', @intCast(-digits.exponent - 1));
        try writer.writeAll(significant);

        return;
    }

    const whole: u32 = @intCast(digits.exponent + 1);

    if (whole >= length) {
        try writer.writeAll(significant);
        try writer.splatByteAll('0', whole - @as(u32, @intCast(length)));
        try writer.writeAll(".0");

        return;
    }

    try writer.writeAll(significant[0..whole]);
    try writer.writeByte('.');
    try writer.writeAll(significant[whole..]);
}

fn text_load(source: *const Tensor, output: *Tensor, saturate: bool) Error!void {
    assert(source.data_type == .string);
    assert(source.count() == output.count());

    for (source.items([]const u8), 0..) |text, index| {
        const trimmed = std.mem.trim(u8, text, " \t\n\r");
        const scalar = try scalar_of_text(trimmed, output.data_type);

        try store(output, index, scalar, saturate);
    }
}

fn scalar_of_text(text: []const u8, data_type: DataType) Error!Scalar {
    assert(text.len < std.math.maxInt(u32));
    assert(data_type != .string);

    if (data_type == .bool) {
        if (std.ascii.eqlIgnoreCase(text, "true")) return .{ .unsigned = 1 };
        if (std.ascii.eqlIgnoreCase(text, "false")) return .{ .unsigned = 0 };
    }

    if (data_type.is_integer()) {
        const integral = text.len > 0 and std.mem.findNone(u8, text[1..], "0123456789") == null;

        if (integral) {
            if (data_type.is_signed()) {
                const value = std.fmt.parseInt(i64, text, 10) catch return error.ValueInvalid;

                return .{ .signed = value };
            }

            const value = std.fmt.parseInt(u64, text, 10) catch return error.ValueInvalid;

            return .{ .unsigned = value };
        }
    }

    const value = std.fmt.parseFloat(f64, text) catch return error.ValueInvalid;

    return .{ .float = value };
}

test "float_text formats like numpy" {
    var buffer: [text_bytes_max]u8 = undefined;

    const cases_single = [_]struct { f32, []const u8 }{
        .{ 0.47892547, "0.47892547" },
        .{ 1, "1.0" },
        .{ 100, "100.0" },
        .{ 1e-4, "1e-04" },
        .{ 9.9e-5, "9.9e-05" },
        .{ 1.5e20, "1.5e+20" },
        .{ -0.0, "-0.0" },
        .{ 123456.79, "123456.79" },
        .{ 1e6, "1e+06" },
        .{ 1.2345e8, "1.2345e+08" },
        .{ 0.001, "0.001" },
        .{ 0.000101, "0.000101" },
    };

    for (cases_single) |case| {
        try std.testing.expectEqualStrings(case[1], try float_text(&buffer, case[0], 6));
    }

    try std.testing.expectEqualStrings("1e+16", try float_text(&buffer, @as(f64, 1e16), 16));
    try std.testing.expectEqualStrings("1000000.0", try float_text(&buffer, @as(f64, 1e6), 16));
    try std.testing.expectEqualStrings("6.55e+04", try float_text(&buffer, @as(f16, 65504), 3));
}

test "minifloat round trips every finite float8e4m3fn code" {
    const format = minifloat_of(.float8e4m3fn).?;

    for (0..256) |raw| {
        const code: u8 = @intCast(raw);
        const value = minifloat_decode(format, code);

        if (std.math.isNan(value)) continue;

        try std.testing.expectEqual(code, minifloat_encode(format, value, true));
    }

    try std.testing.expectEqual(@as(f32, 448), minifloat_decode(format, 0x7e));
}

test "bfloat16 rounds to nearest even" {
    try std.testing.expectEqual(@as(u16, 0x3f80), bfloat16_encode(1.0));
    try std.testing.expectEqual(@as(f32, 1.0), bfloat16_decode(bfloat16_encode(1.00390625)));
    try std.testing.expectEqual(@as(f32, 1.0078125), bfloat16_decode(bfloat16_encode(1.005859375)));
}

test "int4 truncates floats, zeroes out of range floats, and wraps integers" {
    const Shape = @import("../shape.zig");

    var storage: [16]u8 align(Tensor.alignment_bytes) = @splat(0);

    const shape = try Shape.init(&.{13});
    const floats = [13]f64{ -9, -8, 7, 8, 9, 15, 16, 2.5, 3.5, -2.5, 7.5, -8.5, 100 };
    const signed_expected = [13]i8{ 0, -8, 7, 0, 0, 0, 0, 2, 3, -2, 7, -8, 0 };
    const unsigned_expected = [13]u8{ 0, 0, 7, 8, 9, 15, 0, 2, 3, 0, 7, 0, 0 };

    var signed: Tensor = .{ .data_type = .int4, .shape = shape, .bytes = storage[0..13] };

    for (floats, 0..) |value, index| try store(&signed, index, .{ .float = value }, true);

    try std.testing.expectEqualSlices(i8, &signed_expected, signed.items(i8));

    var unsigned: Tensor = .{ .data_type = .uint4, .shape = shape, .bytes = storage[0..13] };

    for (floats, 0..) |value, index| try store(&unsigned, index, .{ .float = value }, true);

    try std.testing.expectEqualSlices(u8, &unsigned_expected, unsigned.items(u8));

    const integers = [4]i64{ -9, 8, 20, -3 };
    const wrapped_expected = [4]i8{ 7, -8, 4, -3 };

    for (integers, 0..) |value, index| try store(&signed, index, .{ .signed = value }, true);

    try std.testing.expectEqualSlices(i8, &wrapped_expected, signed.items(i8)[0..4]);
}

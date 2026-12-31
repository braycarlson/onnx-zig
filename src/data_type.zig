const std = @import("std");

const assert = std.debug.assert;

pub const DataType = enum(u8) {
    undefined = 0,
    float = 1,
    uint8 = 2,
    int8 = 3,
    uint16 = 4,
    int16 = 5,
    int32 = 6,
    int64 = 7,
    string = 8,
    bool = 9,
    float16 = 10,
    double = 11,
    uint32 = 12,
    uint64 = 13,
    complex64 = 14,
    complex128 = 15,
    bfloat16 = 16,
    float8e4m3fn = 17,
    float8e4m3fnuz = 18,
    float8e5m2 = 19,
    float8e5m2fnuz = 20,
    uint4 = 21,
    int4 = 22,
    float4e2m1 = 23,
    float8e8m0 = 24,
    uint2 = 25,
    int2 = 26,

    pub fn from_proto(raw: i64) ?DataType {
        if (raw < 0) return null;
        if (raw > @backingInt(DataType.int2)) return null;

        const result = std.enums.fromInt(DataType, @as(u8, @intCast(raw))) orelse return null;

        assert(@backingInt(result) == raw);

        return result;
    }

    pub fn size(data_type: DataType) u32 {
        assert(data_type != .undefined);

        const result: u32 = switch (data_type) {
            .undefined => unreachable,
            .bool, .int8, .uint8, .int4, .uint4, .int2, .uint2 => 1,
            .float8e4m3fn, .float8e4m3fnuz, .float8e5m2, .float8e5m2fnuz => 1,
            .float8e8m0, .float4e2m1 => 1,
            .int16, .uint16, .float16, .bfloat16 => 2,
            .int32, .uint32, .float => 4,
            .int64, .uint64, .double, .complex64 => 8,
            .complex128 => 16,
            .string => @sizeOf([]const u8),
        };

        assert(result > 0);

        return result;
    }

    pub fn packed_bits(data_type: DataType) u32 {
        assert(data_type != .undefined);
        assert(data_type != .string);

        const result: u32 = switch (data_type) {
            .int4, .uint4, .float4e2m1 => 4,
            .int2, .uint2 => 2,
            else => 8 * data_type.size(),
        };

        assert(result <= 128);

        return result;
    }

    pub fn is_float(data_type: DataType) bool {
        assert(data_type != .undefined);

        const result = switch (data_type) {
            .float, .double, .float16, .bfloat16 => true,
            .float8e4m3fn, .float8e4m3fnuz, .float8e5m2, .float8e5m2fnuz => true,
            .float8e8m0, .float4e2m1 => true,
            else => false,
        };

        if (result) assert(data_type.size() <= 8);

        return result;
    }

    pub fn is_signed(data_type: DataType) bool {
        assert(data_type != .undefined);

        const result = switch (data_type) {
            .int8, .int16, .int32, .int64, .int4, .int2 => true,
            else => data_type.is_float(),
        };

        if (result) assert(data_type != .bool);

        return result;
    }

    pub fn is_integer(data_type: DataType) bool {
        assert(data_type != .undefined);

        const result = switch (data_type) {
            .int8, .int16, .int32, .int64, .int4, .int2 => true,
            .uint8, .uint16, .uint32, .uint64, .uint4, .uint2 => true,
            else => false,
        };

        if (result) assert(!data_type.is_float());

        return result;
    }

    pub fn NativeType(comptime data_type: DataType) type {
        comptime assert(data_type != .undefined);

        return switch (data_type) {
            .float => f32,
            .double => f64,
            .float16 => f16,
            .int8, .int4, .int2 => i8,
            .int16 => i16,
            .int32 => i32,
            .int64 => i64,
            .uint8, .uint4, .uint2 => u8,
            .uint16 => u16,
            .uint32 => u32,
            .uint64 => u64,
            .bool => bool,
            .string => []const u8,
            .bfloat16 => u16,
            .float8e4m3fn, .float8e4m3fnuz, .float8e5m2, .float8e5m2fnuz => u8,
            .float8e8m0, .float4e2m1 => u8,
            .complex64 => [2]f32,
            .complex128 => [2]f64,
            .undefined => @compileError("runtime: the undefined data type has no element type"),
        };
    }
};

pub const numeric = [_]DataType{
    .float,
    .double,
    .float16,
    .int8,
    .int16,
    .int32,
    .int64,
    .uint8,
    .uint16,
    .uint32,
    .uint64,
};

pub const floats = [_]DataType{
    .float,
    .double,
    .float16,
};

pub const integers = [_]DataType{
    .int8,
    .int16,
    .int32,
    .int64,
    .uint8,
    .uint16,
    .uint32,
    .uint64,
};

pub fn contains(comptime set: []const DataType, data_type: DataType) bool {
    comptime assert(set.len > 0);
    comptime assert(set.len <= 64);

    for (set) |candidate| {
        if (candidate == data_type) return true;
    }

    return false;
}

test "from_proto round trips every tag and rejects the rest" {
    for (std.enums.values(DataType)) |data_type| {
        try std.testing.expectEqual(data_type, DataType.from_proto(@backingInt(data_type)).?);
    }

    try std.testing.expectEqual(null, DataType.from_proto(-1));
    try std.testing.expectEqual(null, DataType.from_proto(27));
}

test "element size matches the native type for every numeric type" {
    inline for (numeric) |data_type| {
        try std.testing.expectEqual(@sizeOf(data_type.NativeType()), data_type.size());
    }
}

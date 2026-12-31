const std = @import("std");

const DataType = @import("data_type.zig").DataType;
const Shape = @import("shape.zig");

const assert = std.debug.assert;

const Tensor = @This();

data_type: DataType,
shape: Shape,
bytes: []align(alignment_bytes) u8,

pub const alignment_bytes = 16;
pub const alignment: std.mem.Alignment = .fromByteUnits(alignment_bytes);
pub const bytes_max: u64 = 1 << 36;

pub fn count(tensor: *const Tensor) u64 {
    assert(tensor.data_type != .undefined);
    assert(tensor.bytes.len == tensor.shape.count() * tensor.data_type.size());

    return tensor.shape.count();
}

pub fn items(tensor: *const Tensor, comptime T: type) []T {
    assert(tensor.data_type != .undefined);
    assert(tensor.bytes.len % @sizeOf(T) == 0);
    assert(@sizeOf(T) == tensor.data_type.size());

    const aligned: []align(@alignOf(T)) u8 = @alignCast(tensor.bytes);

    return std.mem.bytesAsSlice(T, aligned);
}

pub fn reshaped(tensor: *const Tensor, shape: Shape) Tensor {
    assert(shape.count() == tensor.shape.count());
    assert(shape.rank <= Shape.rank_max);

    return .{ .data_type = tensor.data_type, .shape = shape, .bytes = tensor.bytes };
}

pub fn integers(tensor: *const Tensor, buffer: []i64) error{ TypeInvalid, RankExceeded }![]i64 {
    assert(buffer.len > 0);

    const total = tensor.count();

    if (total > buffer.len) return error.RankExceeded;

    const result = buffer[0..@intCast(total)];

    switch (tensor.data_type) {
        .int64 => @memcpy(result, tensor.items(i64)),
        .int32 => for (result, tensor.items(i32)) |*target, source| {
            target.* = source;
        },
        else => return error.TypeInvalid,
    }

    return result;
}

pub fn integer_scalar(tensor: *const Tensor) ?i64 {
    assert(tensor.data_type != .undefined);
    assert(tensor.bytes.len == tensor.count() * tensor.data_type.size());

    if (tensor.count() != 1) return null;

    return switch (tensor.data_type) {
        .int64 => tensor.items(i64)[0],
        .int32 => tensor.items(i32)[0],
        else => null,
    };
}

test "items views the bytes as the element type" {
    var storage: [12]u8 align(alignment_bytes) = @splat(0);

    const shape = try Shape.init(&.{ 2, 3 });
    const tensor: Tensor = .{ .data_type = .int16, .shape = shape, .bytes = &storage };

    tensor.items(i16)[5] = -2;

    try std.testing.expectEqual(@as(usize, 6), tensor.items(i16).len);
    try std.testing.expectEqual(@as(u64, 6), tensor.count());
    try std.testing.expectEqual(@as(u8, 0xfe), storage[10]);
}

test "integers widens int32 and refuses floats" {
    var storage: [12]u8 align(alignment_bytes) = @splat(0);

    const shape = try Shape.init(&.{3});
    const tensor: Tensor = .{ .data_type = .int32, .shape = shape, .bytes = &storage };

    @memcpy(tensor.items(i32), &[_]i32{ -1, 0, 7 });

    var buffer: [Shape.rank_max]i64 = undefined;

    try std.testing.expectEqualSlices(i64, &.{ -1, 0, 7 }, try tensor.integers(&buffer));

    const wrong: Tensor = .{ .data_type = .float, .shape = shape, .bytes = &storage };

    try std.testing.expectError(error.TypeInvalid, wrong.integers(&buffer));
}

const std = @import("std");

const assert = std.debug.assert;

const Shape = @This();

rank: u8,
dimensions: [rank_max]u64,

pub const Error = error{
    BroadcastInvalid,
    RankExceeded,
    ShapeOverflow,
};

pub const Alignment = struct {
    index: u32,
    rank: u8,
};

pub const rank_max: u8 = 8;
pub const count_max: u64 = 1 << 40;

pub const scalar: Shape = .{ .rank = 0, .dimensions = @splat(0) };

pub fn init(dimensions: []const u64) Error!Shape {
    assert(dimensions.len < std.math.maxInt(u32));

    if (dimensions.len > rank_max) return error.RankExceeded;

    var result: Shape = .{ .rank = @intCast(dimensions.len), .dimensions = @splat(0) };

    @memcpy(result.dimensions[0..dimensions.len], dimensions);

    _ = try result.count_checked();

    assert(result.rank == dimensions.len);

    return result;
}

pub fn from_signed(dimensions: []const i64) Error!Shape {
    assert(dimensions.len < std.math.maxInt(u32));

    if (dimensions.len > rank_max) return error.RankExceeded;

    var result: Shape = .{ .rank = @intCast(dimensions.len), .dimensions = @splat(0) };

    for (dimensions, 0..) |dimension, index| {
        if (dimension < 0) return error.ShapeOverflow;

        result.dimensions[index] = @intCast(dimension);
    }

    _ = try result.count_checked();

    assert(result.rank == dimensions.len);

    return result;
}

pub fn slice(shape: *const Shape) []const u64 {
    assert(shape.rank <= rank_max);

    const result = shape.dimensions[0..shape.rank];

    assert(result.len == shape.rank);

    return result;
}

pub fn count(shape: *const Shape) u64 {
    assert(shape.rank <= rank_max);

    var result: u64 = 1;

    for (shape.slice()) |dimension| {
        result *= dimension;
    }

    assert(result <= count_max);

    return result;
}

pub fn count_checked(shape: *const Shape) Error!u64 {
    assert(shape.rank <= rank_max);

    var result: u64 = 1;

    for (shape.slice()) |dimension| {
        result = std.math.mul(u64, result, dimension) catch return error.ShapeOverflow;

        if (result > count_max) return error.ShapeOverflow;
    }

    assert(result <= count_max);

    return result;
}

pub fn equal(shape: *const Shape, dimensions: []const u64) bool {
    assert(shape.rank <= rank_max);
    assert(dimensions.len < std.math.maxInt(u32));

    return std.mem.eql(u64, shape.slice(), dimensions);
}

pub fn strides(shape: *const Shape) [rank_max]u64 {
    assert(shape.rank <= rank_max);

    var result: [rank_max]u64 = @splat(0);
    var stride: u64 = 1;
    var index: u32 = shape.rank;

    while (index > 0) {
        index -= 1;
        result[index] = stride;
        stride *= shape.dimensions[index];
    }

    assert(stride == shape.count());

    return result;
}

pub fn broadcast(shape: *const Shape, dimensions: []const u64) Error!Shape {
    assert(shape.rank <= rank_max);
    assert(dimensions.len < std.math.maxInt(u32));

    if (dimensions.len > rank_max) return error.RankExceeded;

    const other: Shape = try init(dimensions);
    const rank = @max(shape.rank, other.rank);

    var result: Shape = .{ .rank = rank, .dimensions = @splat(0) };

    for (0..rank) |index| {
        const pair: [2]u64 = .{
            shape.dimension_aligned(.{ .index = @intCast(index), .rank = rank }),
            other.dimension_aligned(.{ .index = @intCast(index), .rank = rank }),
        };

        result.dimensions[index] = try broadcast_dimension(pair);
    }

    _ = try result.count_checked();

    assert(result.rank == rank);

    return result;
}

pub fn dimension_aligned(shape: *const Shape, alignment: Alignment) u64 {
    assert(alignment.rank >= shape.rank);
    assert(alignment.index < alignment.rank);

    const offset = alignment.rank - shape.rank;

    if (alignment.index < offset) return 1;

    const result = shape.dimensions[alignment.index - offset];

    assert(result <= count_max);

    return result;
}

pub fn broadcast_strides(shape: *const Shape, target: []const u64) [rank_max]u64 {
    assert(target.len >= shape.rank);
    assert(target.len <= rank_max);

    const own = shape.strides();
    const offset = target.len - shape.rank;

    var result: [rank_max]u64 = @splat(0);

    for (0..shape.rank) |index| {
        if (shape.dimensions[index] != 1) result[index + offset] = own[index];
    }

    assert(offset <= rank_max);

    return result;
}

pub fn axis_normalize(rank: u8, axis: i64) ?u8 {
    assert(rank <= rank_max);
    assert(axis > std.math.minInt(i64));

    const normalized = if (axis < 0) axis + @as(i64, rank) else axis;

    if (normalized < 0) return null;
    if (normalized >= rank) return null;

    const result: u8 = @intCast(normalized);

    assert(result < rank);

    return result;
}

fn broadcast_dimension(pair: [2]u64) Error!u64 {
    assert(pair[0] <= count_max);
    assert(pair[1] <= count_max);

    if (pair[0] == pair[1]) return pair[0];
    if (pair[0] == 1) return pair[1];
    if (pair[1] == 1) return pair[0];

    return error.BroadcastInvalid;
}

test "broadcast follows the numpy rules" {
    const left = try init(&.{ 2, 1, 4 });
    const result = try left.broadcast(&.{ 3, 1 });

    try std.testing.expectEqualSlices(u64, &.{ 2, 3, 4 }, result.slice());
    try std.testing.expectError(error.BroadcastInvalid, left.broadcast(&.{ 3, 5 }));
}

test "strides are row major and broadcast strides zero the repeated axes" {
    const shape = try init(&.{ 2, 3, 4 });
    const strides_own = shape.strides();

    try std.testing.expectEqualSlices(u64, &.{ 12, 4, 1 }, strides_own[0..3]);

    const small = try init(&.{ 3, 1 });
    const strides_broadcast = small.broadcast_strides(shape.slice());

    try std.testing.expectEqualSlices(u64, &.{ 0, 1, 0 }, strides_broadcast[0..3]);
}

test "axis_normalize accepts negative axes and rejects out of range" {
    try std.testing.expectEqual(@as(?u8, 2), axis_normalize(3, -1));
    try std.testing.expectEqual(@as(?u8, 0), axis_normalize(3, 0));
    try std.testing.expectEqual(@as(?u8, null), axis_normalize(3, 3));
    try std.testing.expectEqual(@as(?u8, null), axis_normalize(3, -4));
}

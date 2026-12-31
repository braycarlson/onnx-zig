const std = @import("std");

const Shape = @import("../shape.zig");

const assert = std.debug.assert;

pub const inputs_max = 4;

pub const Walker = struct {
    count: u64,
    dimensions: [Shape.rank_max]u64,
    index: [Shape.rank_max]u64,
    input_count: u8,
    offsets: [inputs_max]u64,
    rank: u8,
    strides: [inputs_max][Shape.rank_max]u64,

    pub fn init(output: *const Shape, inputs: []const *const Shape) Walker {
        assert(inputs.len > 0);
        assert(inputs.len <= inputs_max);

        var result: Walker = .{
            .count = output.count(),
            .dimensions = output.dimensions,
            .index = @splat(0),
            .input_count = @intCast(inputs.len),
            .offsets = @splat(0),
            .rank = output.rank,
            .strides = undefined,
        };

        for (inputs, 0..) |input, slot| {
            assert(input.rank <= output.rank);

            result.strides[slot] = input.broadcast_strides(output.slice());
        }

        return result;
    }

    pub fn strided(output: *const Shape, strides: []const [Shape.rank_max]u64) Walker {
        assert(strides.len > 0);
        assert(strides.len <= inputs_max);

        var result: Walker = .{
            .count = output.count(),
            .dimensions = output.dimensions,
            .index = @splat(0),
            .input_count = @intCast(strides.len),
            .offsets = @splat(0),
            .rank = output.rank,
            .strides = undefined,
        };

        for (strides, 0..) |stride, slot| {
            result.strides[slot] = stride;
        }

        return result;
    }

    pub fn step(walker: *Walker) void {
        assert(walker.rank <= Shape.rank_max);
        assert(walker.input_count > 0);

        var axis: u32 = walker.rank;

        while (axis > 0) {
            axis -= 1;
            walker.index[axis] += 1;

            for (0..walker.input_count) |slot| {
                walker.offsets[slot] += walker.strides[slot][axis];
            }

            if (walker.index[axis] < walker.dimensions[axis]) return;

            for (0..walker.input_count) |slot| {
                walker.offsets[slot] -= walker.strides[slot][axis] * walker.dimensions[axis];
            }

            walker.index[axis] = 0;
        }
    }
};

pub fn shape_of(shapes: []const *const Shape) Shape.Error!Shape {
    assert(shapes.len > 0);
    assert(shapes.len <= 1 << 16);

    var result = shapes[0].*;

    for (shapes[1..]) |shape| {
        result = try result.broadcast(shape.slice());
    }

    return result;
}

test "walker visits every broadcast offset in row major order" {
    const output = try Shape.init(&.{ 2, 3 });
    const column = try Shape.init(&.{ 2, 1 });
    const row = try Shape.init(&.{3});

    var walker: Walker = .init(&output, &.{ &column, &row });
    var seen: [6][2]u64 = undefined;

    for (0..6) |position| {
        seen[position] = .{ walker.offsets[0], walker.offsets[1] };
        walker.step();
    }

    const expected = [6][2]u64{ .{ 0, 0 }, .{ 0, 1 }, .{ 0, 2 }, .{ 1, 0 }, .{ 1, 1 }, .{ 1, 2 } };

    try std.testing.expectEqualSlices([2]u64, &expected, &seen);
}

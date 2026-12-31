const std = @import("std");

const assert = std.debug.assert;

pub const Edges = struct {
    corner: u8,
    left: [16]u8,
    top: [20]u8,
};

pub const Mode = enum(u8) {
    average = 0,
    true_motion = 1,
    vertical = 2,
    horizontal = 3,
    down_right = 4,
    vertical_right = 5,
    down_left = 6,
    vertical_left = 7,
    horizontal_down = 8,
    horizontal_up = 9,
};

pub const Availability = struct {
    left: bool,
    top: bool,
};

pub fn block_predict(mode: Mode, edges: *const Edges, size: u32, target: []u8) void {
    assert(size == 8 or size == 16);
    assert(target.len == size * size);

    switch (mode) {
        .vertical => for (0..size) |row| {
            @memcpy(target[row * size ..][0..size], edges.top[0..size]);
        },
        .horizontal => for (0..size) |row| {
            @memset(target[row * size ..][0..size], edges.left[row]);
        },
        .true_motion => true_motion(edges, size, target),
        else => unreachable,
    }
}

pub fn block_predict_average(edges: *const Edges, size: u32, availability: Availability) u8 {
    assert(size == 8 or size == 16);
    assert(edges.top.len >= size);

    const shift: u5 = if (size == 16) 4 else 3;

    var sum: u32 = 0;

    if (availability.top) {
        for (edges.top[0..size]) |sample| sum += sample;
    }

    if (availability.left) {
        for (edges.left[0..size]) |sample| sum += sample;
    }

    var result: u32 = 128;

    if (availability.top) {
        result = if (availability.left)
            (sum + size) >> (shift + 1)
        else
            (sum + (size >> 1)) >> shift;
    } else if (availability.left) {
        result = (sum + (size >> 1)) >> shift;
    } else {
        result = 128;
    }

    assert(result <= 255);

    return @intCast(result);
}

fn true_motion(edges: *const Edges, size: u32, target: []u8) void {
    assert(size <= 16);
    assert(target.len == size * size);

    for (0..size) |row| {
        for (0..size) |column| {
            const value = @as(i32, edges.top[column]) + edges.left[row] - edges.corner;

            target[row * size + column] = @intCast(std.math.clamp(value, 0, 255));
        }
    }
}

pub fn subblock_predict(mode: Mode, edges: *const Edges, target: *[16]u8) void {
    assert(edges.top.len >= 8);
    assert(target.len == 16);

    const top = edges.top;
    const left = edges.left;
    const corner = edges.corner;

    switch (mode) {
        .average => {
            var sum: u32 = 4;

            for (0..4) |index| sum += @as(u32, top[index]) + left[index];

            @memset(target, @intCast(sum >> 3));
        },
        .true_motion => true_motion(edges, 4, target),
        .vertical => for (0..4) |column| {
            const before = if (column == 0) corner else top[column - 1];
            const value = average3(&.{ before, top[column], top[column + 1] });

            for (0..4) |row| target[row * 4 + column] = value;
        },
        .horizontal => {
            const values = [4]u8{
                average3(&.{ corner, left[0], left[1] }),
                average3(&.{ left[0], left[1], left[2] }),
                average3(&.{ left[1], left[2], left[3] }),
                average3(&.{ left[2], left[3], left[3] }),
            };

            for (0..4) |row| @memset(target[row * 4 ..][0..4], values[row]);
        },
        .down_right => down_right(edges, target),
        .down_left => down_left(edges, target),
        .vertical_right => vertical_right(edges, target),
        .vertical_left => vertical_left(edges, target),
        .horizontal_down => horizontal_down(edges, target),
        .horizontal_up => horizontal_up(edges, target),
    }
}

fn average3(samples: []const u8) u8 {
    assert(samples.len == 3);
    assert(@sizeOf(u8) == 1);

    const sum = @as(u32, samples[0]) + 2 * @as(u32, samples[1]) + samples[2] + 2;
    const result: u8 = @intCast(sum >> 2);

    assert(result <= @max(samples[0], samples[1], samples[2]));

    return result;
}

fn average2(samples: []const u8) u8 {
    assert(samples.len == 2);
    assert(@sizeOf(u8) == 1);

    const result: u8 = @intCast((@as(u32, samples[0]) + samples[1] + 1) >> 1);

    assert(result <= @max(samples[0], samples[1]));

    return result;
}

const Cell = struct {
    column: u32,
    row: u32,
};

fn put(target: *[16]u8, cell: Cell, value: u8) void {
    assert(cell.column < 4);
    assert(cell.row < 4);

    target[cell.row * 4 + cell.column] = value;
}

fn down_right(edges: *const Edges, target: *[16]u8) void {
    assert(edges.left.len >= 4);
    assert(target.len == 16);

    const left = edges.left;
    const top = edges.top;

    const values = [7]u8{
        average3(&.{ left[1], left[2], left[3] }),
        average3(&.{ left[0], left[1], left[2] }),
        average3(&.{ edges.corner, left[0], left[1] }),
        average3(&.{ top[0], edges.corner, left[0] }),
        average3(&.{ top[1], top[0], edges.corner }),
        average3(&.{ top[2], top[1], top[0] }),
        average3(&.{ top[3], top[2], top[1] }),
    };

    for (0..4) |row| {
        for (0..4) |column| {
            const cell: Cell = .{ .column = @intCast(column), .row = @intCast(row) };

            put(target, cell, values[3 + column - row]);
        }
    }
}

fn down_left(edges: *const Edges, target: *[16]u8) void {
    assert(edges.top.len >= 8);
    assert(target.len == 16);

    const top = edges.top;

    for (0..4) |row| {
        for (0..4) |column| {
            const index = row + column;
            const last = @min(index + 2, 7);

            const cell: Cell = .{ .column = @intCast(column), .row = @intCast(row) };

            put(target, cell, average3(&.{ top[index], top[index + 1], top[last] }));
        }
    }
}

fn vertical_right(edges: *const Edges, target: *[16]u8) void {
    assert(edges.top.len >= 4);
    assert(target.len == 16);

    const top = edges.top;
    const corner = edges.corner;

    put(target, .{ .column = 0, .row = 0 }, average2(&.{ corner, top[0] }));
    put(target, .{ .column = 1, .row = 2 }, average2(&.{ corner, top[0] }));
    put(target, .{ .column = 1, .row = 0 }, average2(&.{ top[0], top[1] }));
    put(target, .{ .column = 2, .row = 2 }, average2(&.{ top[0], top[1] }));
    put(target, .{ .column = 2, .row = 0 }, average2(&.{ top[1], top[2] }));
    put(target, .{ .column = 3, .row = 2 }, average2(&.{ top[1], top[2] }));
    put(target, .{ .column = 3, .row = 0 }, average2(&.{ top[2], top[3] }));

    const left_reversed = average3(&.{ edges.left[2], edges.left[1], edges.left[0] });

    put(target, .{ .column = 0, .row = 3 }, left_reversed);
    put(target, .{ .column = 0, .row = 2 }, average3(&.{ edges.left[1], edges.left[0], corner }));
    put(target, .{ .column = 0, .row = 1 }, average3(&.{ edges.left[0], corner, top[0] }));
    put(target, .{ .column = 1, .row = 3 }, average3(&.{ edges.left[0], corner, top[0] }));
    put(target, .{ .column = 1, .row = 1 }, average3(&.{ corner, top[0], top[1] }));
    put(target, .{ .column = 2, .row = 3 }, average3(&.{ corner, top[0], top[1] }));
    put(target, .{ .column = 2, .row = 1 }, average3(&.{ top[0], top[1], top[2] }));
    put(target, .{ .column = 3, .row = 3 }, average3(&.{ top[0], top[1], top[2] }));
    put(target, .{ .column = 3, .row = 1 }, average3(&.{ top[1], top[2], top[3] }));
}

fn vertical_left(edges: *const Edges, target: *[16]u8) void {
    assert(edges.top.len >= 8);
    assert(target.len == 16);

    const top = edges.top;

    put(target, .{ .column = 0, .row = 0 }, average2(&.{ top[0], top[1] }));
    put(target, .{ .column = 1, .row = 0 }, average2(&.{ top[1], top[2] }));
    put(target, .{ .column = 0, .row = 2 }, average2(&.{ top[1], top[2] }));
    put(target, .{ .column = 2, .row = 0 }, average2(&.{ top[2], top[3] }));
    put(target, .{ .column = 1, .row = 2 }, average2(&.{ top[2], top[3] }));
    put(target, .{ .column = 3, .row = 0 }, average2(&.{ top[3], top[4] }));
    put(target, .{ .column = 2, .row = 2 }, average2(&.{ top[3], top[4] }));
    put(target, .{ .column = 0, .row = 1 }, average3(&.{ top[0], top[1], top[2] }));
    put(target, .{ .column = 1, .row = 1 }, average3(&.{ top[1], top[2], top[3] }));
    put(target, .{ .column = 0, .row = 3 }, average3(&.{ top[1], top[2], top[3] }));
    put(target, .{ .column = 2, .row = 1 }, average3(&.{ top[2], top[3], top[4] }));
    put(target, .{ .column = 1, .row = 3 }, average3(&.{ top[2], top[3], top[4] }));
    put(target, .{ .column = 3, .row = 1 }, average3(&.{ top[3], top[4], top[5] }));
    put(target, .{ .column = 2, .row = 3 }, average3(&.{ top[3], top[4], top[5] }));
    put(target, .{ .column = 3, .row = 2 }, average3(&.{ top[4], top[5], top[6] }));
    put(target, .{ .column = 3, .row = 3 }, average3(&.{ top[5], top[6], top[7] }));
}

fn horizontal_down(edges: *const Edges, target: *[16]u8) void {
    assert(edges.left.len >= 4);
    assert(target.len == 16);

    const left = edges.left;
    const corner = edges.corner;

    put(target, .{ .column = 0, .row = 0 }, average2(&.{ left[0], corner }));
    put(target, .{ .column = 2, .row = 1 }, average2(&.{ left[0], corner }));
    put(target, .{ .column = 0, .row = 1 }, average2(&.{ left[1], left[0] }));
    put(target, .{ .column = 2, .row = 2 }, average2(&.{ left[1], left[0] }));
    put(target, .{ .column = 0, .row = 2 }, average2(&.{ left[2], left[1] }));
    put(target, .{ .column = 2, .row = 3 }, average2(&.{ left[2], left[1] }));
    put(target, .{ .column = 0, .row = 3 }, average2(&.{ left[3], left[2] }));

    const top_first = average3(&.{ edges.top[0], edges.top[1], edges.top[2] });

    put(target, .{ .column = 3, .row = 0 }, top_first);
    put(target, .{ .column = 2, .row = 0 }, average3(&.{ corner, edges.top[0], edges.top[1] }));
    put(target, .{ .column = 1, .row = 0 }, average3(&.{ left[0], corner, edges.top[0] }));
    put(target, .{ .column = 3, .row = 1 }, average3(&.{ left[0], corner, edges.top[0] }));
    put(target, .{ .column = 1, .row = 1 }, average3(&.{ left[1], left[0], corner }));
    put(target, .{ .column = 3, .row = 2 }, average3(&.{ left[1], left[0], corner }));
    put(target, .{ .column = 1, .row = 2 }, average3(&.{ left[2], left[1], left[0] }));
    put(target, .{ .column = 3, .row = 3 }, average3(&.{ left[2], left[1], left[0] }));
    put(target, .{ .column = 1, .row = 3 }, average3(&.{ left[3], left[2], left[1] }));
}

fn horizontal_up(edges: *const Edges, target: *[16]u8) void {
    assert(edges.left.len >= 4);
    assert(target.len == 16);

    const left = edges.left;

    put(target, .{ .column = 0, .row = 0 }, average2(&.{ left[0], left[1] }));
    put(target, .{ .column = 2, .row = 0 }, average2(&.{ left[1], left[2] }));
    put(target, .{ .column = 0, .row = 1 }, average2(&.{ left[1], left[2] }));
    put(target, .{ .column = 2, .row = 1 }, average2(&.{ left[2], left[3] }));
    put(target, .{ .column = 0, .row = 2 }, average2(&.{ left[2], left[3] }));
    put(target, .{ .column = 1, .row = 0 }, average3(&.{ left[0], left[1], left[2] }));
    put(target, .{ .column = 3, .row = 0 }, average3(&.{ left[1], left[2], left[3] }));
    put(target, .{ .column = 1, .row = 1 }, average3(&.{ left[1], left[2], left[3] }));
    put(target, .{ .column = 3, .row = 1 }, average3(&.{ left[2], left[3], left[3] }));
    put(target, .{ .column = 1, .row = 2 }, average3(&.{ left[2], left[3], left[3] }));
    put(target, .{ .column = 3, .row = 2 }, left[3]);
    put(target, .{ .column = 2, .row = 2 }, left[3]);
    put(target, .{ .column = 0, .row = 3 }, left[3]);
    put(target, .{ .column = 1, .row = 3 }, left[3]);
    put(target, .{ .column = 2, .row = 3 }, left[3]);
    put(target, .{ .column = 3, .row = 3 }, left[3]);
}

pub fn inverse_transform(coefficients: *const [16]i16, target: []u8, stride: u32) void {
    assert(stride >= 4);
    assert(target.len >= 3 * @as(u64, stride) + 4);

    var temporary: [16]i32 = undefined;

    for (0..4) |column| {
        const first = @as(i32, coefficients[column]);
        const second = @as(i32, coefficients[4 + column]);
        const third = @as(i32, coefficients[8 + column]);
        const fourth = @as(i32, coefficients[12 + column]);
        const sum = first + third;
        const difference = first - third;
        const odd_low = multiply_second(second) - multiply_first(fourth);
        const odd_high = multiply_first(second) + multiply_second(fourth);

        temporary[column * 4 + 0] = sum + odd_high;
        temporary[column * 4 + 1] = difference + odd_low;
        temporary[column * 4 + 2] = difference - odd_low;
        temporary[column * 4 + 3] = sum - odd_high;
    }

    for (0..4) |row| {
        const rounded = temporary[row] + 4;
        const sum = rounded + temporary[8 + row];
        const difference = rounded - temporary[8 + row];
        const second = temporary[4 + row];
        const fourth = temporary[12 + row];
        const odd_low = multiply_second(second) - multiply_first(fourth);
        const odd_high = multiply_first(second) + multiply_second(fourth);

        const values = [4]i32{
            sum + odd_high,
            difference + odd_low,
            difference - odd_low,
            sum - odd_high,
        };

        const line = target[row * stride ..][0..4];

        for (line, values) |*sample, value| {
            sample.* = @intCast(std.math.clamp(@as(i32, sample.*) + (value >> 3), 0, 255));
        }
    }
}

fn multiply_first(value: i32) i32 {
    assert(value < 1 << 20);
    assert(value > -(1 << 20));

    const product = (@as(i64, value) * 20091) >> 16;
    const result: i32 = @intCast(product + value);

    assert(@abs(result) <= 2 * @abs(value) + 1);

    return result;
}

fn multiply_second(value: i32) i32 {
    assert(value < 1 << 20);
    assert(value > -(1 << 20));

    const product = (@as(i64, value) * 35468) >> 16;
    const result: i32 = @intCast(product);

    assert(@abs(result) <= @abs(value) + 1);

    return result;
}

pub fn walsh_hadamard(input: *const [16]i16, output: *[16][16]i16) void {
    assert(input.len == 16);
    assert(output.len == 16);

    var temporary: [16]i32 = undefined;

    for (0..4) |index| {
        const outer_sum = @as(i32, input[index]) + input[12 + index];
        const inner_sum = @as(i32, input[4 + index]) + input[8 + index];
        const inner_difference = @as(i32, input[4 + index]) - input[8 + index];
        const outer_difference = @as(i32, input[index]) - input[12 + index];

        temporary[index] = outer_sum + inner_sum;
        temporary[8 + index] = outer_sum - inner_sum;
        temporary[4 + index] = outer_difference + inner_difference;
        temporary[12 + index] = outer_difference - inner_difference;
    }

    for (0..4) |index| {
        const rounded = temporary[index * 4] + 3;
        const outer_sum = rounded + temporary[index * 4 + 3];
        const inner_sum = temporary[index * 4 + 1] + temporary[index * 4 + 2];
        const inner_difference = temporary[index * 4 + 1] - temporary[index * 4 + 2];
        const outer_difference = rounded - temporary[index * 4 + 3];

        output[index * 4 + 0][0] = @truncate((outer_sum + inner_sum) >> 3);
        output[index * 4 + 1][0] = @truncate((outer_difference + inner_difference) >> 3);
        output[index * 4 + 2][0] = @truncate((outer_sum - inner_sum) >> 3);
        output[index * 4 + 3][0] = @truncate((outer_difference - inner_difference) >> 3);
    }
}

test "inverse transform of a lone DC coefficient adds its rounded eighth" {
    var coefficients: [16]i16 = @splat(0);
    var target: [16]u8 = @splat(100);

    coefficients[0] = 85;

    inverse_transform(&coefficients, &target, 4);

    for (target) |sample| try std.testing.expectEqual(@as(u8, 111), sample);
}

test "walsh hadamard spreads a lone DC over every block" {
    var input: [16]i16 = @splat(0);
    var output: [16][16]i16 = @splat(@splat(0));

    input[0] = 85;

    walsh_hadamard(&input, &output);

    for (output) |block| try std.testing.expectEqual(@as(i16, 11), block[0]);
}

test "true motion clamps the gradient" {
    var edges: Edges = .{ .corner = 10, .left = @splat(250), .top = @splat(20) };
    var target: [16]u8 = undefined;

    subblock_predict(.true_motion, &edges, &target);

    for (target) |sample| try std.testing.expectEqual(@as(u8, 255), sample);

    edges.left = @splat(0);

    subblock_predict(.true_motion, &edges, &target);

    for (target) |sample| try std.testing.expectEqual(@as(u8, 10), sample);
}

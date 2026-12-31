const std = @import("std");

const assert = std.debug.assert;

pub const Point = struct {
    column: u32,
    row: u32,
};

pub const Plane = struct {
    height: u32,
    horizontal_ratio: u8,
    samples: []const u8,
    stride: u32,
    vertical_ratio: u8,
    width: u32,

    const Method = enum {
        both_fancy,
        box,
        full,
        horizontal_fancy,
        vertical_fancy,
    };

    const Rows = struct {
        neighbor: u32,
        row: u32,
    };

    pub fn sample(plane: *const Plane, point: Point) u32 {
        assert(point.column < plane.stride);
        assert(@as(u64, point.row) * plane.stride < plane.samples.len);

        return plane.samples[@as(u64, point.row) * plane.stride + point.column];
    }

    pub fn upsampled(plane: *const Plane, point: Point) u8 {
        assert(plane.width > 0);
        assert(point.column < @as(u64, plane.width) * plane.horizontal_ratio);

        const result = switch (plane.method()) {
            .full => plane.sample(point),
            .horizontal_fancy => plane.horizontal_fancy(point),
            .vertical_fancy => plane.vertical_fancy(point),
            .both_fancy => plane.both_fancy(point),
            .box => plane.sample(.{
                .column = @divFloor(point.column, plane.horizontal_ratio),
                .row = @divFloor(point.row, plane.vertical_ratio),
            }),
        };

        assert(result <= 255);

        return @intCast(result);
    }

    fn method(plane: *const Plane) Method {
        assert(plane.horizontal_ratio > 0);
        assert(plane.vertical_ratio > 0);

        const horizontal = plane.horizontal_ratio;
        const vertical = plane.vertical_ratio;

        if (horizontal == 1) {
            if (vertical == 1) return .full;
            if (vertical == 2) return .vertical_fancy;
        }

        if (horizontal == 2) {
            const wide = plane.width > 2;

            if (!wide) return .box;
            if (vertical == 1) return .horizontal_fancy;
            if (vertical == 2) return .both_fancy;
        }

        return .box;
    }

    fn horizontal_fancy(plane: *const Plane, point: Point) u32 {
        assert(plane.horizontal_ratio == 2);
        assert(point.column >> 1 < plane.width);

        const index = point.column >> 1;
        const nearest = plane.sample(.{ .column = index, .row = point.row });
        const even = point.column & 1 == 0;
        const neighbor_column = if (even) index -| 1 else @min(index + 1, plane.width - 1);
        const neighbor = plane.sample(.{ .column = neighbor_column, .row = point.row });
        const bias: u32 = if (even) 1 else 2;
        const edge = neighbor_column == index;
        const result = if (edge) nearest else (nearest * 3 + neighbor + bias) >> 2;

        assert(result >= @min(nearest, neighbor));
        assert(result <= @max(nearest, neighbor));

        return result;
    }

    fn vertical_fancy(plane: *const Plane, point: Point) u32 {
        assert(plane.vertical_ratio == 2);
        assert(point.column < plane.width);

        const index = point.row >> 1;
        const above = point.row & 1 == 0;
        const neighbor_row = plane.row_neighbor(index, above);
        const bias: u32 = if (above) 1 else 2;
        const nearest = plane.sample(.{ .column = point.column, .row = index });
        const neighbor = plane.sample(.{ .column = point.column, .row = neighbor_row });
        const result = (nearest * 3 + neighbor + bias) >> 2;

        assert(result >= @min(nearest, neighbor));
        assert(result <= @max(nearest, neighbor));

        return result;
    }

    fn both_fancy(plane: *const Plane, point: Point) u32 {
        assert(plane.vertical_ratio == 2);
        assert(point.column >> 1 < plane.width);

        const index_row = point.row >> 1;
        const above = point.row & 1 == 0;
        const neighbor = plane.row_neighbor(index_row, above);
        const rows: Rows = .{ .neighbor = neighbor, .row = index_row };
        const index = point.column >> 1;
        const current = plane.column_sum(index, rows);
        const even = point.column & 1 == 0;
        const other_column = if (even) index -| 1 else @min(index + 1, plane.width - 1);
        const edge = other_column == index;
        const other = plane.column_sum(other_column, rows);
        const bias: u32 = if (even) 8 else 7;
        const result = if (edge) (current * 4 + bias) >> 4 else (current * 3 + other + bias) >> 4;

        assert(result * 4 <= @max(current, other) + 3);
        assert(result * 4 + 4 >= @min(current, other));

        return result;
    }

    fn column_sum(plane: *const Plane, column: u32, rows: Rows) u32 {
        assert(column < plane.width);
        assert(rows.row < plane.height);

        const nearest = plane.sample(.{ .column = column, .row = rows.row });
        const neighbor = plane.sample(.{ .column = column, .row = rows.neighbor });

        const result = nearest * 3 + neighbor;

        assert(result <= 4 * 255);

        return result;
    }

    fn row_neighbor(plane: *const Plane, row: u32, above: bool) u32 {
        assert(plane.height > 0);
        assert(@as(u64, row) * plane.stride < plane.samples.len);

        const clamped = @min(row, plane.height - 1);
        const result = if (above) clamped -| 1 else @min(clamped + 1, plane.height - 1);

        assert(result < plane.height);

        return result;
    }
};

pub const Block = [64]i16;
pub const Quantization = [64]u16;

pub const Target = struct {
    samples: []u8,
    stride: u32,
};

pub const Ycc = struct {
    blue: u8,
    luma: u8,
    red: u8,
};

pub const Conversion = struct {
    pixel: []u8,
    sample: Ycc,
};

const bits_constant: u6 = 13;
const bits_pass: u6 = 2;
const coefficient_limit: u64 = 1 << 40;

pub fn transform(
    block: *const Block,
    quantization: *const Quantization,
    target: *const Target,
) void {
    assert(target.stride >= 8);
    assert(target.samples.len >= 7 * @as(u64, target.stride) + 8);

    var workspace: [64]i32 = undefined;

    for (0..8) |column| {
        var input: [8]i64 = undefined;

        for (&input, 0..) |*value, row| {
            const index = row * 8 + column;

            value.* = @as(i64, block[index]) * quantization[index];
        }

        const output = butterfly(&input);

        for (output, 0..) |value, row| {
            workspace[row * 8 + column] = @truncate(descale(value, bits_constant - bits_pass));
        }
    }

    for (0..8) |row| {
        var input: [8]i64 = undefined;

        for (&input, 0..) |*value, column| {
            value.* = workspace[row * 8 + column];
        }

        const output = butterfly(&input);
        const line = target.samples[row * target.stride ..][0..8];

        for (output, line) |value, *sample| {
            sample.* = range_limit(descale(value, bits_constant + bits_pass + 3));
        }
    }
}

fn butterfly(input: *const [8]i64) [8]i64 {
    assert(@abs(input[0]) < coefficient_limit);
    assert(@abs(input[7]) < coefficient_limit);

    const even_product = (input[2] + input[6]) * 4433;
    const even_second = even_product + input[6] * -15137;
    const even_third = even_product + input[2] * 6270;
    const even_zeroth = (input[0] + input[4]) << bits_constant;
    const even_first = (input[0] - input[4]) << bits_constant;
    const outer_sum = even_zeroth + even_third;
    const outer_difference = even_zeroth - even_third;
    const inner_sum = even_first + even_second;
    const inner_difference = even_first - even_second;
    const odd_first = input[7] + input[1];
    const odd_second = input[5] + input[3];
    const odd_third = input[7] + input[3];
    const odd_fourth = input[5] + input[1];
    const rotation = (odd_third + odd_fourth) * 9633;
    const scaled_first = odd_first * -7373;
    const scaled_second = odd_second * -20995;
    const scaled_third = odd_third * -16069 + rotation;
    const scaled_fourth = odd_fourth * -3196 + rotation;
    const term_zeroth = input[7] * 2446 + scaled_first + scaled_third;
    const term_first = input[5] * 16819 + scaled_second + scaled_fourth;
    const term_second = input[3] * 25172 + scaled_second + scaled_third;
    const term_third = input[1] * 12299 + scaled_first + scaled_fourth;

    return .{
        outer_sum + term_third,
        inner_sum + term_second,
        inner_difference + term_first,
        outer_difference + term_zeroth,
        outer_difference - term_zeroth,
        inner_difference - term_first,
        inner_sum - term_second,
        outer_sum - term_third,
    };
}

fn descale(value: i64, shift: u6) i64 {
    assert(shift > 0);
    assert(@abs(value) < 1 << 60);

    return (value + (@as(i64, 1) << (shift - 1))) >> shift;
}

fn range_limit(value: i64) u8 {
    assert(value < 1 << 48);
    assert(value > -(1 << 48));

    const index: u32 = @intCast(value & 1023);

    const result: u8 = if (index < 128)
        @intCast(index + 128)
    else if (index < 512)
        255
    else if (index < 896)
        0
    else
        @intCast(index - 896);

    if (value >= -128) {
        if (value < 128) assert(result == value + 128);
    }

    return result;
}

pub fn ycc_to_rgb(conversion: *const Conversion) void {
    assert(conversion.pixel.len == 3);

    const sample = conversion.sample;
    const blue: i32 = @as(i32, sample.blue) - 128;
    const red: i32 = @as(i32, sample.red) - 128;
    const pixel = conversion.pixel;

    pixel[0] = clamp(@as(i32, sample.luma) + ((91881 * red + 32768) >> 16));
    pixel[1] = clamp(@as(i32, sample.luma) + ((-46802 * red + -22554 * blue + 32768) >> 16));
    pixel[2] = clamp(@as(i32, sample.luma) + ((116130 * blue + 32768) >> 16));

    if (blue == 0) {
        if (red == 0) assert(pixel[1] == sample.luma);
    }
}

fn clamp(value: i32) u8 {
    assert(value > -1024);
    assert(value < 1024);

    return @intCast(std.math.clamp(value, 0, 255));
}

test "transform of a lone DC coefficient fills the block with its level" {
    var block: Block = @splat(0);
    var quantization: Quantization = @splat(1);
    var samples: [64]u8 = undefined;

    block[0] = 80;
    quantization[0] = 2;

    transform(&block, &quantization, &.{ .samples = &samples, .stride = 8 });

    for (samples) |sample| try std.testing.expectEqual(@as(u8, 148), sample);
}

test "transform matches a floating point inverse DCT within one level" {
    var block: Block = @splat(0);

    block[0] = -40;
    block[1] = 30;
    block[8] = -25;
    block[9] = 12;
    block[18] = 7;

    var quantization: Quantization = @splat(1);

    quantization[1] = 3;

    var samples: [64]u8 = undefined;

    transform(&block, &quantization, &.{ .samples = &samples, .stride = 8 });

    for (0..8) |row| {
        for (0..8) |column| {
            const expected = reference_sample(&block, &quantization, .{
                .column = @intCast(column),
                .row = @intCast(row),
            });

            const actual: f64 = @floatFromInt(samples[row * 8 + column]);

            try std.testing.expect(@abs(expected - actual) <= 1.0);
        }
    }
}

fn reference_sample(block: *const Block, quantization: *const Quantization, point: Point) f64 {
    assert(point.column < 8);
    assert(point.row < 8);

    var sum: f64 = 0;

    for (0..8) |vertical| {
        for (0..8) |horizontal| {
            const index = vertical * 8 + horizontal;
            const coefficient: f64 = @floatFromInt(@as(i64, block[index]) * quantization[index]);
            const weight_vertical = basis(.{ .frequency = vertical, .position = point.row });
            const weight_horizontal = basis(.{ .frequency = horizontal, .position = point.column });

            sum += weight_vertical * weight_horizontal * coefficient;
        }
    }

    const result = std.math.clamp(@round(sum / 4.0 + 128.0), 0, 255);

    assert(result >= 0);

    return result;
}

const Basis = struct {
    frequency: u64,
    position: u64,
};

fn basis(term: Basis) f64 {
    assert(term.frequency < 8);
    assert(term.position < 8);

    const scale: f64 = if (term.frequency == 0) std.math.sqrt1_2 else 1.0;
    const position: f64 = @floatFromInt(term.position);
    const frequency: f64 = @floatFromInt(term.frequency);
    const angle = (2.0 * position + 1.0) * frequency * std.math.pi / 16.0;
    const result = scale * @cos(angle);

    assert(@abs(result) <= 1.0);

    return result;
}

test "ycc to rgb maps neutral chroma to gray" {
    var pixel: [3]u8 = undefined;

    ycc_to_rgb(&.{ .pixel = &pixel, .sample = .{ .blue = 128, .luma = 90, .red = 128 } });

    try std.testing.expectEqualSlices(u8, &.{ 90, 90, 90 }, &pixel);

    ycc_to_rgb(&.{ .pixel = &pixel, .sample = .{ .blue = 85, .luma = 76, .red = 255 } });

    try std.testing.expectEqualSlices(u8, &.{ 254, 0, 0 }, &pixel);
}

test "upsampling interpolates between neighboring chroma samples" {
    const samples = [_]u8{ 0, 100, 200, 0, 100, 200 };

    const plane: Plane = .{
        .height = 2,
        .horizontal_ratio = 2,
        .samples = &samples,
        .stride = 3,
        .vertical_ratio = 1,
        .width = 3,
    };

    try std.testing.expectEqual(@as(u8, 0), plane.upsampled(.{ .column = 0, .row = 0 }));
    try std.testing.expectEqual(@as(u8, 25), plane.upsampled(.{ .column = 1, .row = 0 }));
    try std.testing.expectEqual(@as(u8, 75), plane.upsampled(.{ .column = 2, .row = 0 }));
    try std.testing.expectEqual(@as(u8, 200), plane.upsampled(.{ .column = 5, .row = 1 }));
}

const std = @import("std");

const image = @import("image.zig");

const Buffers = image.Buffers;
const Error = image.Error;
const Header = image.Header;
const assert = std.debug.assert;

const Layout = struct {
    data_offset: u64,
    encoding: Encoding,
    height: u32,
    maximum: u32,
    samples: u8,
    width: u32,

    const Encoding = enum {
        binary,
        plain,
    };
};

const Cursor = struct {
    bytes: []const u8,
    position: u64,

    fn token(cursor: *Cursor, storage: *[token_length_max + 1]u8) Error![]const u8 {
        assert(cursor.position <= cursor.bytes.len);
        assert(storage.len > token_length_max);

        var length: u32 = 0;

        for (0..cursor.bytes.len) |_| {
            if (cursor.position >= cursor.bytes.len) break;
            if (length > token_length_max) return error.ImageInvalid;

            const byte = cursor.bytes[@intCast(cursor.position)];

            cursor.position += 1;

            if (is_whitespace(byte)) {
                if (length == 0) continue;

                break;
            }

            if (byte == '#') {
                cursor.comment_skip();

                continue;
            }

            storage[length] = byte;
            length += 1;
        }

        if (length == 0) return error.ImageInvalid;
        if (length > token_length_max) return error.ImageInvalid;

        const result = storage[0..length];

        assert(result.len == length);

        return result;
    }

    fn comment_skip(cursor: *Cursor) void {
        assert(cursor.position <= cursor.bytes.len);
        assert(cursor.position > 0);

        for (0..cursor.bytes.len) |_| {
            if (cursor.position >= cursor.bytes.len) return;

            const byte = cursor.bytes[@intCast(cursor.position)];

            cursor.position += 1;

            if (byte == '\r') return;
            if (byte == '\n') return;
        }
    }

    fn number(cursor: *Cursor) Error!u32 {
        assert(cursor.position <= cursor.bytes.len);
        assert(token_length_max == 10);

        var storage: [token_length_max + 1]u8 = undefined;

        const text = try cursor.token(&storage);

        return std.fmt.parseInt(u32, text, 10) catch error.ImageInvalid;
    }
};

const token_length_max: u32 = 10;

pub fn matches(bytes: []const u8) bool {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(token_length_max > 2);

    if (bytes.len < 3) return false;
    if (bytes[0] != 'P') return false;

    return switch (bytes[1]) {
        '1'...'6' => is_whitespace(bytes[2]),
        else => false,
    };
}

pub fn header(bytes: []const u8) Error!Header {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(token_length_max > 0);

    const layout = try layout_of(bytes);

    return image.header_checked(.{ .height = layout.height, .width = layout.width }, 0);
}

pub fn decode(bytes: []const u8, buffers: Buffers) Error!void {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(buffers.pixels.len % 3 == 0);

    const layout = try layout_of(bytes);
    const pixel_count = @as(u64, layout.width) * layout.height;

    if (buffers.pixels.len != pixel_count * 3) return error.ImageInvalid;

    if (layout.maximum == 1) {
        if (layout.samples == 1) {
            switch (layout.encoding) {
                .binary => try bitmap_binary_decode(&layout, bytes, buffers.pixels),
                .plain => try bitmap_plain_decode(&layout, bytes, buffers.pixels),
            }

            return;
        }
    }

    switch (layout.encoding) {
        .binary => try samples_binary_decode(&layout, bytes, buffers.pixels),
        .plain => try samples_plain_decode(&layout, bytes, buffers.pixels),
    }
}

fn layout_of(bytes: []const u8) Error!Layout {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(token_length_max > 0);

    if (!matches(bytes)) return error.ImageInvalid;

    const kind = bytes[1];

    var cursor: Cursor = .{ .bytes = bytes, .position = 3 };
    var layout: Layout = undefined;

    const format = format_of(kind);

    layout.width = try cursor.number();
    layout.height = try cursor.number();
    layout.encoding = format.encoding;
    layout.samples = format.samples;
    layout.maximum = 1;

    if (!format.bitmap) {
        layout.maximum = try cursor.number();

        if (layout.maximum == 0) return error.ImageInvalid;
        if (layout.maximum > 65535) return error.ImageInvalid;
    }

    layout.data_offset = cursor.position;

    assert(layout.data_offset <= bytes.len);

    return layout;
}

const Format = struct {
    bitmap: bool,
    encoding: Layout.Encoding,
    samples: u8,
};

fn format_of(kind: u8) Format {
    assert(kind >= '1');
    assert(kind <= '6');

    return switch (kind) {
        '1' => .{ .bitmap = true, .encoding = .plain, .samples = 1 },
        '2' => .{ .bitmap = false, .encoding = .plain, .samples = 1 },
        '3' => .{ .bitmap = false, .encoding = .plain, .samples = 3 },
        '4' => .{ .bitmap = true, .encoding = .binary, .samples = 1 },
        '5' => .{ .bitmap = false, .encoding = .binary, .samples = 1 },
        else => .{ .bitmap = false, .encoding = .binary, .samples = 3 },
    };
}

fn is_whitespace(byte: u8) bool {
    return switch (byte) {
        ' ', '\t', '\n', 0x0b, 0x0c, '\r' => true,
        else => false,
    };
}

fn bitmap_binary_decode(layout: *const Layout, bytes: []const u8, pixels: []u8) Error!void {
    assert(bytes.len >= layout.data_offset);
    assert(layout.maximum == 1);
    assert(pixels.len == @as(u64, layout.width) * layout.height * 3);

    const stride = (@as(u64, layout.width) + 7) >> 3;

    const data = try image.slice_checked(
        bytes,
        .{ .length = stride * layout.height, .offset = layout.data_offset },
    );

    for (0..layout.height) |row| {
        for (0..layout.width) |column| {
            const byte = data[row * stride + (column >> 3)];
            const shift: u3 = @intCast(7 - (column & 7));
            const level: u8 = if ((byte >> shift) & 1 == 1) 0 else 255;

            @memset(pixels[(row * layout.width + column) * 3 ..][0..3], level);
        }
    }
}

fn bitmap_plain_decode(layout: *const Layout, bytes: []const u8, pixels: []u8) Error!void {
    assert(bytes.len >= layout.data_offset);
    assert(layout.maximum == 1);
    assert(pixels.len == @as(u64, layout.width) * layout.height * 3);

    const pixel_count = @as(u64, layout.width) * layout.height;

    var position = layout.data_offset;
    var filled: u64 = 0;

    for (0..bytes.len) |_| {
        if (filled == pixel_count) return;
        if (position >= bytes.len) return error.ImageInvalid;

        const byte = bytes[@intCast(position)];

        position += 1;

        if (is_whitespace(byte)) continue;

        if (byte == '#') {
            var cursor: Cursor = .{ .bytes = bytes, .position = position };

            cursor.comment_skip();
            position = cursor.position;

            continue;
        }

        const level: u8 = switch (byte) {
            '0' => 255,
            '1' => 0,
            else => return error.ImageInvalid,
        };

        @memset(pixels[@intCast(filled * 3)..][0..3], level);
        filled += 1;
    }

    if (filled != pixel_count) return error.ImageInvalid;
}

fn samples_binary_decode(layout: *const Layout, bytes: []const u8, pixels: []u8) Error!void {
    assert(bytes.len >= layout.data_offset);
    assert(layout.maximum >= 1);
    assert(pixels.len == @as(u64, layout.width) * layout.height * 3);

    const sample_bytes: u64 = if (layout.maximum < 256) 1 else 2;
    const sample_count = @as(u64, layout.width) * layout.height * layout.samples;

    const data = try image.slice_checked(
        bytes,
        .{ .length = sample_count * sample_bytes, .offset = layout.data_offset },
    );

    for (0..@intCast(sample_count)) |index| {
        const value: u32 = if (sample_bytes == 1) data[index] else std.mem.readInt(
            u16,
            data[index * 2 ..][0..2],
            .big,
        );

        sample_store(layout, pixels, .{ .index = index, .value = @min(value, layout.maximum) });
    }
}

fn samples_plain_decode(layout: *const Layout, bytes: []const u8, pixels: []u8) Error!void {
    assert(bytes.len >= layout.data_offset);
    assert(layout.maximum >= 1);
    assert(pixels.len == @as(u64, layout.width) * layout.height * 3);

    const sample_count = @as(u64, layout.width) * layout.height * layout.samples;

    var cursor: Cursor = .{ .bytes = bytes, .position = layout.data_offset };

    for (0..@intCast(sample_count)) |index| {
        const value = try cursor.number();

        if (value > layout.maximum) return error.ImageInvalid;

        sample_store(layout, pixels, .{ .index = index, .value = value });
    }
}

const Sample = struct {
    index: u64,
    value: u32,
};

fn sample_store(layout: *const Layout, pixels: []u8, sample: Sample) void {
    assert(sample.value <= layout.maximum);
    assert(pixels.len == @as(u64, layout.width) * layout.height * 3);
    assert(sample.index < @as(u64, layout.width) * layout.height * layout.samples);

    const level = level_scaled(.{ .maximum = layout.maximum, .value = sample.value });

    if (layout.samples == 3) {
        pixels[@intCast(sample.index)] = level;
    } else {
        @memset(pixels[@intCast(sample.index * 3)..][0..3], level);
    }
}

const Level = struct {
    maximum: u32,
    value: u32,
};

fn level_scaled(level: Level) u8 {
    assert(level.maximum >= 1);
    assert(level.value <= level.maximum);

    if (level.maximum == 255) {
        const exact: u8 = @intCast(level.value);

        assert(exact == level.value);

        return exact;
    }

    const value: f64 = @floatFromInt(level.value);
    const maximum: f64 = @floatFromInt(level.maximum);
    const scaled = value / maximum * 255.0;
    const floor = @floor(scaled);
    const fraction = scaled - floor;
    const floor_integer: u32 = @intFromFloat(floor);
    const rounded = if (fraction > 0.5)
        floor_integer + 1
    else if (fraction < 0.5)
        floor_integer
    else
        floor_integer + (floor_integer & 1);
    const result: u8 = @intCast(@min(rounded, 255));

    if (level.value == level.maximum) assert(result == 255);
    if (level.value == 0) assert(result == 0);

    return result;
}

const fixtures = [_]image.Fixture{
    image.fixture(.{ .extension = "pbm", .stem = "pnm_p1" }),
    image.fixture(.{ .extension = "pgm", .stem = "pnm_p2" }),
    image.fixture(.{ .extension = "ppm", .stem = "pnm_p3" }),
    image.fixture(.{ .extension = "pbm", .stem = "pnm_p4" }),
    image.fixture(.{ .extension = "pgm", .stem = "pnm_p5" }),
    image.fixture(.{ .extension = "ppm", .stem = "pnm_p6" }),
    image.fixture(.{ .extension = "ppm", .stem = "pnm_p6_100" }),
    image.fixture(.{ .extension = "ppm", .stem = "pnm_p6_1000" }),
};

test "pnm decodes every fixture to the pixels PIL decodes" {
    var pixels: [4096]u8 = undefined;

    for (fixtures) |case| {
        try image.fixture_check(@This(), &case, &.{ .pixels = &pixels, .scratch = &.{} });
    }
}

test "pnm rejects a plain sample above the maximum" {
    const encoded = "P2\n2 1\n10\n3 11\n";
    var pixels: [6]u8 = undefined;

    try std.testing.expectError(
        error.ImageInvalid,
        decode(encoded, .{ .pixels = &pixels, .scratch = &.{} }),
    );
}

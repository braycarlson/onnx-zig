const std = @import("std");

const image = @import("image.zig");

const Buffers = image.Buffers;
const Error = image.Error;
const Header = image.Header;
const assert = std.debug.assert;

const Layout = struct {
    bits: u16,
    compression: Compression,
    height: u32,
    masks: [3]u32,
    palette: []const u8,
    palette_count: u32,
    palette_entry_bytes: u8,
    pixel_offset: u32,
    top_down: bool,
    width: u32,

    const Compression = enum {
        rgb,
        rle4,
        rle8,
    };

    fn stride(layout: *const Layout) u64 {
        assert(layout.width > 0);
        assert(layout.bits > 0);

        const bits_row = @as(u64, layout.width) * layout.bits;
        const result = ((bits_row + 31) >> 5) * 4;

        assert(result * 8 >= bits_row);

        return result;
    }

    fn palette_color(layout: *const Layout, index: u32, target: []u8) void {
        assert(target.len == 3);
        assert(index <= 0xff);
        assert(layout.palette.len >= @as(u64, layout.palette_count) * layout.palette_entry_bytes);

        if (index >= layout.palette_count) {
            @memset(target, 0);

            return;
        }

        const entry = layout.palette[index * layout.palette_entry_bytes ..][0..3];

        target[0] = entry[2];
        target[1] = entry[1];
        target[2] = entry[0];
    }
};

const header_file_bytes: u32 = 14;
const palette_count_max: u32 = 256;
const signature = "BM";

pub fn matches(bytes: []const u8) bool {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(signature.len == 2);

    return std.mem.startsWith(u8, bytes, signature);
}

pub fn header(bytes: []const u8) Error!Header {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(header_file_bytes == 14);

    const layout = try layout_of(bytes);

    const indices_bytes = switch (layout.compression) {
        .rgb => 0,
        .rle4, .rle8 => @as(u64, layout.width) * layout.height,
    };

    if (indices_bytes > image.pixels_max) return error.ImageUnsupported;

    return image.header_checked(
        .{ .height = layout.height, .width = layout.width },
        image.size_aligned(indices_bytes),
    );
}

pub fn decode(bytes: []const u8, buffers: Buffers) Error!void {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(buffers.pixels.len % 3 == 0);

    const layout = try layout_of(bytes);

    if (buffers.pixels.len != @as(u64, layout.width) * layout.height * 3) {
        return error.ImageInvalid;
    }

    switch (layout.compression) {
        .rgb => try rows_decode(&layout, bytes, buffers.pixels),
        .rle4, .rle8 => try runs_decode(&layout, bytes, buffers),
    }
}

fn layout_of(bytes: []const u8) Error!Layout {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(header_file_bytes < 64);

    if (!matches(bytes)) return error.ImageInvalid;

    const offset = try image.read_little(u32, bytes, 10);
    const bitmap_header_bytes = try image.read_little(u32, bytes, header_file_bytes);

    var layout: Layout = undefined;

    layout.masks = .{ 0, 0, 0 };

    if (bitmap_header_bytes == 12) {
        layout.width = try image.read_little(u16, bytes, 18);
        layout.height = try image.read_little(u16, bytes, 20);
        layout.bits = try image.read_little(u16, bytes, 24);
        layout.compression = .rgb;
        layout.palette_entry_bytes = 3;
        layout.top_down = false;
        layout.palette_count = 0;
    } else {
        try bitmap_header_read(&layout, bytes, bitmap_header_bytes);
    }

    try palette_read(&layout, bytes, .{
        .bitmap_header_bytes = bitmap_header_bytes,
        .offset = offset,
    });

    assert(layout.width > 0);
    assert(layout.height > 0);

    return layout;
}

fn bitmap_header_read(layout: *Layout, bytes: []const u8, bitmap_header_bytes: u32) Error!void {
    assert(bytes.len >= header_file_bytes);
    assert(bitmap_header_bytes != 12);

    switch (bitmap_header_bytes) {
        40, 52, 56, 64, 108, 124 => {},
        else => return error.ImageUnsupported,
    }

    const width = try image.read_little(i32, bytes, 18);
    const height = try image.read_little(i32, bytes, 22);

    if (width <= 0) return error.ImageInvalid;
    if (height == 0) return error.ImageInvalid;
    if (height == std.math.minInt(i32)) return error.ImageInvalid;

    layout.width = @intCast(width);
    layout.height = @abs(height);
    layout.top_down = height < 0;
    layout.bits = try image.read_little(u16, bytes, 28);
    layout.palette_count = try image.read_little(u32, bytes, 46);
    layout.palette_entry_bytes = 4;

    const compression = try image.read_little(u32, bytes, 30);

    switch (compression) {
        0 => layout.compression = .rgb,
        1 => layout.compression = .rle8,
        2 => layout.compression = .rle4,
        3 => {
            layout.compression = .rgb;

            layout.masks = .{
                try image.read_little(u32, bytes, 54),
                try image.read_little(u32, bytes, 58),
                try image.read_little(u32, bytes, 62),
            };

            try masks_check(layout);
        },
        else => return error.ImageUnsupported,
    }
}

fn masks_check(layout: *const Layout) Error!void {
    assert(layout.compression == .rgb);
    assert(layout.masks.len == 3);

    switch (layout.bits) {
        16, 24, 32 => {},
        else => return error.ImageUnsupported,
    }

    for (layout.masks) |mask| {
        if (!mask_contiguous(mask)) return error.ImageUnsupported;
    }
}

fn mask_contiguous(mask: u32) bool {
    if (mask == 0) return true;

    const shifted = @as(u64, mask) >> @intCast(@ctz(mask));

    return shifted & (shifted + 1) == 0;
}

const Offsets = struct {
    bitmap_header_bytes: u32,
    offset: u32,
};

fn palette_read(layout: *Layout, bytes: []const u8, offsets: Offsets) Error!void {
    assert(layout.width > 0);
    assert(bytes.len >= header_file_bytes);
    assert(offsets.bitmap_header_bytes >= 12);

    switch (layout.bits) {
        1, 4, 8, 16, 24, 32 => {},
        else => return error.ImageUnsupported,
    }

    switch (layout.compression) {
        .rgb => {},
        .rle8 => if (layout.bits != 8) return error.ImageInvalid,
        .rle4 => if (layout.bits != 4) return error.ImageInvalid,
    }

    layout.pixel_offset = offsets.offset;
    layout.palette = &.{};

    if (layout.bits > 8) {
        layout.palette_count = 0;

        return;
    }

    if (layout.palette_count == 0) layout.palette_count = @as(u32, 1) << @intCast(layout.bits);
    if (layout.palette_count > palette_count_max) return error.ImageUnsupported;

    const palette_start = @as(u64, header_file_bytes) + offsets.bitmap_header_bytes;
    const palette_bytes = @as(u64, layout.palette_count) * layout.palette_entry_bytes;

    layout.palette = try image.slice_checked(
        bytes,
        .{ .length = palette_bytes, .offset = palette_start },
    );

    if (offsets.offset == palette_start) {
        layout.pixel_offset = @intCast(palette_start + palette_bytes);
    }
}

fn rows_decode(layout: *const Layout, bytes: []const u8, pixels: []u8) Error!void {
    assert(layout.compression == .rgb);
    assert(pixels.len == @as(u64, layout.width) * layout.height * 3);
    assert(bytes.len >= header_file_bytes);

    const stride = layout.stride();

    const data = try image.slice_checked(
        bytes,
        .{ .length = stride * layout.height, .offset = layout.pixel_offset },
    );

    const row_pixels_bytes = @as(u64, layout.width) * 3;

    for (0..layout.height) |row| {
        const source_row = if (layout.top_down) row else layout.height - 1 - row;
        const source = data[source_row * stride ..][0..@intCast(stride)];
        const target = pixels[row * row_pixels_bytes ..][0..@intCast(row_pixels_bytes)];

        row_decode(layout, source, target);
    }
}

fn row_decode(layout: *const Layout, source: []const u8, target: []u8) void {
    assert(target.len == @as(u64, layout.width) * 3);
    assert(source.len == layout.stride());

    for (0..layout.width) |column| {
        const pixel = target[column * 3 ..][0..3];

        switch (layout.bits) {
            1, 4, 8 => {
                const bits: u32 = layout.bits;
                const bit_offset = column * bits;
                const byte = source[bit_offset >> 3];
                const shift: u3 = @intCast(8 - bits - (bit_offset & 7));
                const mask = (@as(u32, 1) << @intCast(bits)) - 1;

                layout.palette_color((byte >> shift) & mask, pixel);
            },
            16 => {
                const value = std.mem.readInt(u16, source[column * 2 ..][0..2], .little);

                masked_color(layout, &.{ .pixel = pixel, .value = value });
            },
            24 => {
                const entry = source[column * 3 ..][0..3];

                pixel[0] = entry[2];
                pixel[1] = entry[1];
                pixel[2] = entry[0];
            },
            32 => {
                const value = std.mem.readInt(u32, source[column * 4 ..][0..4], .little);

                masked_color(layout, &.{ .pixel = pixel, .value = value });
            },
            else => unreachable,
        }
    }
}

const Masked = struct {
    pixel: []u8,
    value: u32,
};

fn masked_color(layout: *const Layout, masked: *const Masked) void {
    assert(masked.pixel.len == 3);
    assert(layout.bits == 16 or layout.bits == 32);

    const empty = layout.masks[0] | layout.masks[1] | layout.masks[2] == 0;

    const masks: [3]u32 = if (empty) switch (layout.bits) {
        16 => .{ 0x7c00, 0x03e0, 0x001f },
        else => .{ 0xff0000, 0x00ff00, 0x0000ff },
    } else layout.masks;

    for (masked.pixel, masks) |*channel, mask| {
        channel.* = channel_scaled(.{ .mask = mask, .value = masked.value });
    }
}

const Channel = struct {
    mask: u32,
    value: u32,
};

fn channel_scaled(channel: Channel) u8 {
    assert(mask_contiguous(channel.mask));

    if (channel.mask == 0) return 0;

    const shift: u5 = @intCast(@ctz(channel.mask));
    const maximum: u64 = channel.mask >> shift;
    const level: u64 = (channel.value & channel.mask) >> shift;
    const result: u8 = @intCast(@divFloor(level * 255, maximum));

    assert(level <= maximum);
    assert((result == 0xff) == (level == maximum));

    return result;
}

const Runs = struct {
    index_max: u8,
    indices: []u8,
    position: u64,
    width: u64,

    fn fill(runs: *Runs, value: Pair, count: u64) void {
        assert(runs.position <= runs.indices.len);
        assert(value.first <= runs.index_max);
        assert(value.second <= runs.index_max);
        assert(count <= runs.indices.len);

        const available = @min(count, runs.indices.len - runs.position);

        for (0..available) |index| {
            const nibble = if (index % 2 == 0) value.first else value.second;

            runs.indices[@intCast(runs.position + index)] = nibble;
        }

        runs.position += available;
    }

    fn remaining(runs: *const Runs) u64 {
        assert(runs.width > 0);
        assert(runs.position <= runs.indices.len);

        return runs.indices.len - runs.position;
    }
};

const Pair = struct {
    first: u8,
    second: u8,
};

fn runs_decode(layout: *const Layout, bytes: []const u8, buffers: Buffers) Error!void {
    assert(layout.compression != .rgb);
    assert(bytes.len >= header_file_bytes);
    assert(buffers.pixels.len == @as(u64, layout.width) * layout.height * 3);

    const total = @as(u64, layout.width) * layout.height;

    if (buffers.scratch.len < total) return error.ImageInvalid;

    var runs: Runs = .{
        .index_max = if (layout.compression == .rle4) 15 else 255,
        .indices = buffers.scratch[0..@intCast(total)],
        .position = 0,
        .width = layout.width,
    };

    @memset(runs.indices, 0);

    try runs_read(layout, bytes, &runs);

    for (0..layout.height) |row| {
        const source_row = if (layout.top_down) row else layout.height - 1 - row;

        for (0..layout.width) |column| {
            const index = runs.indices[source_row * layout.width + column];
            const pixel = buffers.pixels[(row * layout.width + column) * 3 ..][0..3];

            layout.palette_color(index, pixel);
        }
    }
}

fn runs_read(layout: *const Layout, bytes: []const u8, runs: *Runs) Error!void {
    assert(runs.position == 0);
    assert(layout.compression != .rgb);
    assert(bytes.len >= header_file_bytes);

    const nibbles = layout.compression == .rle4;
    var cursor: u64 = layout.pixel_offset;
    var column: u64 = 0;

    for (0..bytes.len) |_| {
        if (runs.remaining() == 0) return;
        if (cursor + 2 > bytes.len) return;

        const count: u64 = bytes[@intCast(cursor)];
        const value = bytes[@intCast(cursor + 1)];

        cursor += 2;

        if (count > 0) {
            const clamped = @min(count, layout.width - @min(column, layout.width));

            const pair: Pair = if (nibbles) .{ .first = value >> 4, .second = value & 15 } else .{
                .first = value,
                .second = value,
            };

            runs.fill(pair, clamped);
            column += clamped;

            continue;
        }

        switch (value) {
            0 => {
                const partial = runs.position % runs.width;

                if (partial != 0) runs.fill(.{ .first = 0, .second = 0 }, runs.width - partial);

                column = 0;
            },
            1 => return,
            2 => {
                if (cursor + 2 > bytes.len) return;

                const right: u64 = bytes[@intCast(cursor)];
                const up: u64 = bytes[@intCast(cursor + 1)];

                const skipped = @min(runs.remaining(), right + up * runs.width);

                cursor += 2;
                runs.fill(.{ .first = 0, .second = 0 }, skipped);
                column = runs.position % runs.width;
            },
            else => {
                const done = absolute_read(bytes, runs, .{
                    .count = value,
                    .cursor = &cursor,
                    .nibbles = nibbles,
                });

                if (done) return;

                column += value;
            },
        }
    }
}

const Absolute = struct {
    count: u8,
    cursor: *u64,
    nibbles: bool,
};

fn absolute_read(bytes: []const u8, runs: *Runs, absolute: Absolute) bool {
    assert(absolute.count >= 3);
    assert(absolute.cursor.* <= bytes.len);

    const data_count: u64 = @min(runs.remaining(), absolute.count);
    const byte_count = if (absolute.nibbles) (data_count + 1) >> 1 else data_count;
    const available = @min(byte_count, bytes.len - absolute.cursor.*);
    const source = bytes[@intCast(absolute.cursor.*)..][0..@intCast(available)];

    for (source, 0..) |byte, index| {
        if (absolute.nibbles) {
            runs.fill(.{ .first = byte >> 4, .second = byte >> 4 }, 1);

            if (index * 2 + 1 < data_count) runs.fill(.{ .first = byte & 15, .second = 0 }, 1);
        } else {
            runs.fill(.{ .first = byte, .second = byte }, 1);
        }
    }

    absolute.cursor.* += available;

    if (available < byte_count) return true;
    if (runs.remaining() == 0) return true;

    if (absolute.cursor.* % 2 != 0) absolute.cursor.* += 1;

    return false;
}

const fixtures = [_]image.Fixture{
    image.fixture(.{ .extension = "bmp", .stem = "bmp_24" }),
    image.fixture(.{ .extension = "bmp", .stem = "bmp_32" }),
    image.fixture(.{ .extension = "bmp", .stem = "bmp_8" }),
    image.fixture(.{ .extension = "bmp", .stem = "bmp_4" }),
    image.fixture(.{ .extension = "bmp", .stem = "bmp_1" }),
    image.fixture(.{ .extension = "bmp", .stem = "bmp_565" }),
    image.fixture(.{ .extension = "bmp", .stem = "bmp_555" }),
    image.fixture(.{ .extension = "bmp", .stem = "bmp_rle8" }),
    image.fixture(.{ .extension = "bmp", .stem = "bmp_rle4" }),
    image.fixture(.{ .extension = "bmp", .stem = "bmp_top" }),
};

test "bmp decodes every fixture to the pixels PIL decodes" {
    var pixels: [4096]u8 = undefined;
    var scratch: [4096]u8 align(image.alignment_bytes) = undefined;

    for (fixtures) |case| {
        try image.fixture_check(@This(), &case, &.{ .pixels = &pixels, .scratch = &scratch });
    }
}

test "bmp rejects truncated pixel data" {
    const case = fixtures[0];
    const truncated = case.encoded[0 .. case.encoded.len - 1];
    const result = try header(truncated);

    var pixels: [4096]u8 = undefined;

    const buffers: Buffers = .{
        .pixels = pixels[0 .. @as(u64, result.width) * result.height * 3],
        .scratch = &.{},
    };

    try std.testing.expectError(error.ImageInvalid, decode(truncated, buffers));
}

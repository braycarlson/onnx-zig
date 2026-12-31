const std = @import("std");

const image = @import("image.zig");

const Buffers = image.Buffers;
const Error = image.Error;
const Header = image.Header;
const assert = std.debug.assert;

const Layout = struct {
    bit_depth: u8,
    color_type: ColorType,
    compressed_bytes: u64,
    height: u32,
    interlaced: bool,
    palette: []const u8,
    width: u32,

    const ColorType = enum(u8) {
        gray = 0,
        rgb = 2,
        palette = 3,
        gray_alpha = 4,
        rgba = 6,
    };

    fn channels(layout: *const Layout) u32 {
        assert(layout.bit_depth > 0);
        assert(layout.width > 0);

        return switch (layout.color_type) {
            .gray, .palette => 1,
            .gray_alpha => 2,
            .rgb => 3,
            .rgba => 4,
        };
    }

    fn row_bytes(layout: *const Layout, width: u64) u64 {
        assert(width <= layout.width);
        assert(layout.bit_depth <= 16);

        const bits = width * layout.channels() * layout.bit_depth;
        const result = (bits + 7) >> 3;

        assert(result * 8 >= bits);

        return result;
    }

    fn pixel_bytes(layout: *const Layout) u32 {
        assert(layout.bit_depth <= 16);
        assert(layout.bit_depth > 0);

        return @max(1, (layout.channels() * layout.bit_depth) >> 3);
    }

    fn inflated_bytes(layout: *const Layout) u64 {
        assert(layout.width > 0);
        assert(layout.height > 0);

        var total: u64 = 0;

        for (layout.passes()) |pass| {
            const extent = pass.extent(layout);

            if (extent.width == 0) continue;

            total += extent.height * (layout.row_bytes(extent.width) + 1);
        }

        assert(total > 0);

        return total;
    }

    fn passes(layout: *const Layout) []const Pass {
        assert(layout.width > 0);
        assert(adam7.len == 7);

        if (layout.interlaced) return &adam7;

        return &progressive;
    }
};

const Pass = struct {
    column: u8,
    column_step: u8,
    row: u8,
    row_step: u8,

    fn extent(pass: Pass, layout: *const Layout) Extent {
        assert(pass.column_step > 0);
        assert(pass.row_step > 0);

        const width: u64 = if (layout.width > pass.column)
            @divFloor(layout.width - pass.column + pass.column_step - 1, pass.column_step)
        else
            0;
        const height: u64 = if (layout.height > pass.row)
            @divFloor(layout.height - pass.row + pass.row_step - 1, pass.row_step)
        else
            0;

        if (width == 0) return .{ .height = 0, .width = 0 };
        if (height == 0) return .{ .height = 0, .width = 0 };

        return .{ .height = height, .width = width };
    }
};

const Extent = struct {
    height: u64,
    width: u64,
};

const adam7 = [_]Pass{
    .{ .column = 0, .column_step = 8, .row = 0, .row_step = 8 },
    .{ .column = 4, .column_step = 8, .row = 0, .row_step = 8 },
    .{ .column = 0, .column_step = 4, .row = 4, .row_step = 8 },
    .{ .column = 2, .column_step = 4, .row = 0, .row_step = 4 },
    .{ .column = 0, .column_step = 2, .row = 2, .row_step = 4 },
    .{ .column = 1, .column_step = 2, .row = 0, .row_step = 2 },
    .{ .column = 0, .column_step = 1, .row = 1, .row_step = 2 },
};
const progressive = [_]Pass{
    .{ .column = 0, .column_step = 1, .row = 0, .row_step = 1 },
};
const chunk_count_max: u32 = 1 << 20;
const signature = "\x89PNG\r\n\x1a\n";

pub fn matches(bytes: []const u8) bool {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(signature.len == 8);

    return std.mem.startsWith(u8, bytes, signature);
}

pub fn header(bytes: []const u8) Error!Header {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(signature.len == 8);

    const layout = try layout_of(bytes);
    const scratch = image.size_aligned(layout.compressed_bytes) + layout.inflated_bytes();

    return image.header_checked(.{ .height = layout.height, .width = layout.width }, scratch);
}

pub fn decode(bytes: []const u8, buffers: Buffers) Error!void {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(buffers.pixels.len % 3 == 0);

    const layout = try layout_of(bytes);

    if (buffers.pixels.len != @as(u64, layout.width) * layout.height * 3) {
        return error.ImageInvalid;
    }

    var scratch: image.Scratch = .init(buffers.scratch);

    const compressed = try scratch.take(u8, layout.compressed_bytes);
    const inflated = try scratch.take(u8, layout.inflated_bytes());

    try data_gather(bytes, compressed);
    try image.inflate(compressed, inflated, .zlib);

    var offset: u64 = 0;

    for (layout.passes()) |pass| {
        const extent = pass.extent(&layout);

        if (extent.width == 0) continue;

        const size = extent.height * (layout.row_bytes(extent.width) + 1);
        const rows = inflated[@intCast(offset)..][0..@intCast(size)];

        try rows_unfilter(&layout, rows, extent);
        pass_store(&layout, rows, &.{ .extent = extent, .pass = pass, .pixels = buffers.pixels });
        offset += size;
    }

    assert(offset == inflated.len);
}

const Chunk = struct {
    data: []const u8,
    kind: [4]u8,
};

const Chunks = struct {
    bytes: []const u8,
    position: u64,

    fn next(chunks: *Chunks) Error!Chunk {
        assert(chunks.position <= chunks.bytes.len);
        assert(chunks.position >= signature.len);

        const length = try image.read_big(u32, chunks.bytes, chunks.position);

        const kind = try image.slice_checked(
            chunks.bytes,
            .{ .length = 4, .offset = chunks.position + 4 },
        );

        const data = try image.slice_checked(
            chunks.bytes,
            .{ .length = length, .offset = chunks.position + 8 },
        );

        const checksum = try image.read_big(u32, chunks.bytes, chunks.position + 8 + length);

        var crc: std.hash.Crc32 = .init();

        crc.update(kind);
        crc.update(data);

        if (crc.final() != checksum) return error.ImageInvalid;

        chunks.position += @as(u64, length) + 12;

        return .{ .data = data, .kind = kind[0..4].* };
    }
};

fn layout_of(bytes: []const u8) Error!Layout {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(chunk_count_max > 0);

    if (!matches(bytes)) return error.ImageInvalid;

    var chunks: Chunks = .{ .bytes = bytes, .position = signature.len };

    const first = try chunks.next();

    if (!std.mem.eql(u8, &first.kind, "IHDR")) return error.ImageInvalid;
    if (first.data.len != 13) return error.ImageInvalid;

    var layout = try header_parse(first.data);

    for (0..chunk_count_max) |_| {
        const chunk = try chunks.next();

        if (std.mem.eql(u8, &chunk.kind, "IEND")) break;

        if (std.mem.eql(u8, &chunk.kind, "IDAT")) {
            layout.compressed_bytes += chunk.data.len;
        } else if (std.mem.eql(u8, &chunk.kind, "PLTE")) {
            if (chunk.data.len % 3 != 0) return error.ImageInvalid;
            if (chunk.data.len > 768) return error.ImageInvalid;

            layout.palette = chunk.data;
        } else {
            continue;
        }
    }

    if (layout.compressed_bytes == 0) return error.ImageInvalid;

    if (layout.color_type == .palette) {
        if (layout.palette.len == 0) return error.ImageInvalid;
    }

    return layout;
}

fn header_parse(data: []const u8) Error!Layout {
    assert(data.len == 13);
    assert(chunk_count_max > 0);

    const bit_depth = data[8];

    const color_type = std.enums.fromInt(Layout.ColorType, data[9]) orelse {
        return error.ImageInvalid;
    };

    if (data[10] != 0) return error.ImageInvalid;
    if (data[11] != 0) return error.ImageInvalid;
    if (data[12] > 1) return error.ImageInvalid;

    const depth_valid = switch (color_type) {
        .gray => bit_depth == 1 or bit_depth == 2 or bit_depth == 4 or bit_depth == 8 or
            bit_depth == 16,
        .palette => bit_depth == 1 or bit_depth == 2 or bit_depth == 4 or bit_depth == 8,
        .rgb, .gray_alpha, .rgba => bit_depth == 8 or bit_depth == 16,
    };

    if (!depth_valid) return error.ImageInvalid;

    const width = std.mem.readInt(u32, data[0..4], .big);
    const height = std.mem.readInt(u32, data[4..8], .big);

    if (width == 0) return error.ImageInvalid;
    if (height == 0) return error.ImageInvalid;
    if (width > image.dimension_max) return error.ImageUnsupported;
    if (height > image.dimension_max) return error.ImageUnsupported;

    return .{
        .bit_depth = bit_depth,
        .color_type = color_type,
        .compressed_bytes = 0,
        .height = height,
        .interlaced = data[12] == 1,
        .palette = &.{},
        .width = width,
    };
}

fn data_gather(bytes: []const u8, compressed: []u8) Error!void {
    assert(bytes.len >= signature.len);
    assert(compressed.len > 0);

    var chunks: Chunks = .{ .bytes = bytes, .position = signature.len };
    var copied: u64 = 0;

    for (0..chunk_count_max) |_| {
        const chunk = try chunks.next();

        if (std.mem.eql(u8, &chunk.kind, "IEND")) break;
        if (!std.mem.eql(u8, &chunk.kind, "IDAT")) continue;
        if (copied + chunk.data.len > compressed.len) return error.ImageInvalid;

        @memcpy(compressed[@intCast(copied)..][0..chunk.data.len], chunk.data);
        copied += chunk.data.len;
    }

    if (copied != compressed.len) return error.ImageInvalid;
}

fn rows_unfilter(layout: *const Layout, rows: []u8, extent: Extent) Error!void {
    assert(extent.width > 0);
    assert(rows.len == extent.height * (layout.row_bytes(extent.width) + 1));

    const stride = layout.row_bytes(extent.width) + 1;
    const distance = layout.pixel_bytes();

    for (0..@intCast(extent.height)) |row| {
        const line = rows[row * stride ..][0..@intCast(stride)];
        const current = line[1..];
        const above_start = if (row == 0) 0 else (row - 1) * stride + 1;
        const above_length = if (row == 0) 0 else current.len;
        const above: []const u8 = rows[above_start..][0..above_length];

        for (current, 0..) |*byte, index| {
            const neighbors: Neighbors = .{
                .corner = if (index >= distance) sample_or_zero(above, index - distance) else 0,
                .left = if (index >= distance) current[index - distance] else 0,
                .up = sample_or_zero(above, index),
            };

            byte.* +%= try filter_value(line[0], neighbors);
        }
    }
}

fn sample_or_zero(above: []const u8, index: u64) u8 {
    assert(index < 1 << 40);
    assert(above.len < 1 << 40);

    const result: u8 = if (index < above.len) above[@intCast(index)] else 0;

    if (above.len == 0) assert(result == 0);

    return result;
}

const Neighbors = struct {
    corner: u8,
    left: u8,
    up: u8,
};

fn filter_value(kind: u8, neighbors: Neighbors) Error!u8 {
    assert(neighbors.left <= 255);

    return switch (kind) {
        0 => 0,
        1 => neighbors.left,
        2 => neighbors.up,
        3 => @intCast((@as(u16, neighbors.left) + neighbors.up) >> 1),
        4 => paeth(neighbors),
        else => error.ImageInvalid,
    };
}

fn paeth(neighbors: Neighbors) u8 {
    assert(@as(u16, neighbors.left) + neighbors.up <= 510);
    assert(neighbors.corner <= 255);

    const left: i16 = neighbors.left;
    const up: i16 = neighbors.up;
    const corner: i16 = neighbors.corner;
    const estimate = left + up - corner;
    const distance_left = @abs(estimate - left);
    const distance_up = @abs(estimate - up);
    const distance_corner = @abs(estimate - corner);

    if (distance_left <= distance_up) {
        if (distance_left <= distance_corner) return neighbors.left;
    }

    if (distance_up <= distance_corner) return neighbors.up;

    return neighbors.corner;
}

const Placement = struct {
    extent: Extent,
    pass: Pass,
    pixels: []u8,
};

fn pass_store(layout: *const Layout, rows: []const u8, placement: *const Placement) void {
    assert(placement.extent.width > 0);
    assert(placement.pixels.len == @as(u64, layout.width) * layout.height * 3);

    const stride = layout.row_bytes(placement.extent.width) + 1;

    assert(rows.len == placement.extent.height * stride);

    for (0..@intCast(placement.extent.height)) |row| {
        const line = rows[row * stride + 1 ..][0..@intCast(stride - 1)];
        const target_row = placement.pass.row + row * placement.pass.row_step;

        for (0..@intCast(placement.extent.width)) |column| {
            const target_column = placement.pass.column + column * placement.pass.column_step;
            const offset = (target_row * layout.width + target_column) * 3;
            const target = placement.pixels[offset..][0..3];

            pixel_store(layout, line, &.{ .column = column, .target = target });
        }
    }
}

const Pixel = struct {
    column: u64,
    target: []u8,
};

fn pixel_store(layout: *const Layout, line: []const u8, pixel: *const Pixel) void {
    assert(pixel.target.len == 3);
    assert(line.len >= layout.row_bytes(pixel.column + 1));

    const channels = layout.channels();

    switch (layout.color_type) {
        .gray, .gray_alpha => {
            @memset(pixel.target, sample_of(layout, line, pixel.column * channels));
        },
        .rgb, .rgba => for (pixel.target, 0..) |*channel, index| {
            channel.* = sample_of(layout, line, pixel.column * channels + index);
        },
        .palette => {
            const index = sample_raw(layout, line, pixel.column);

            if (index * 3 + 3 > layout.palette.len) {
                @memset(pixel.target, 0);
            } else {
                @memcpy(pixel.target, layout.palette[index * 3 ..][0..3]);
            }
        },
    }
}

fn sample_raw(layout: *const Layout, line: []const u8, index: u64) u32 {
    assert(index < @as(u64, layout.width) * layout.channels());
    assert(line.len * 8 >= (index + 1) * layout.bit_depth);

    return switch (layout.bit_depth) {
        8 => line[@intCast(index)],
        16 => line[@intCast(index * 2)],
        else => {
            const bits: u64 = layout.bit_depth;
            const bit_offset = index * bits;
            const byte = line[@intCast(bit_offset >> 3)];
            const shift: u3 = @intCast(8 - bits - (bit_offset & 7));
            const mask = (@as(u32, 1) << @intCast(bits)) - 1;

            assert(shift + bits <= 8);

            return (byte >> shift) & mask;
        },
    };
}

fn sample_of(layout: *const Layout, line: []const u8, index: u64) u8 {
    assert(layout.color_type != .palette);
    assert(line.len * 8 >= (index + 1) * layout.bit_depth);

    const raw = sample_raw(layout, line, index);

    const result: u8 = switch (layout.bit_depth) {
        1 => @intCast(raw * 255),
        2 => @intCast(raw * 85),
        4 => @intCast(raw * 17),
        else => @intCast(raw),
    };

    assert((result == 0) == (raw == 0));

    return result;
}

const fixtures = [_]image.Fixture{
    image.fixture(.{ .extension = "png", .stem = "png_rgb" }),
    image.fixture(.{ .extension = "png", .stem = "png_rgba" }),
    image.fixture(.{ .extension = "png", .stem = "png_gray" }),
    image.fixture(.{ .extension = "png", .stem = "png_gray2" }),
    image.fixture(.{ .extension = "png", .stem = "png_gray_alpha" }),
    image.fixture(.{ .extension = "png", .stem = "png_palette4" }),
    image.fixture(.{ .extension = "png", .stem = "png_palette1" }),
    image.fixture(.{ .extension = "png", .stem = "png_interlaced" }),
    image.fixture(.{ .extension = "png", .stem = "png_rgb16" }),
    image.fixture(.{ .extension = "png", .stem = "png_gray16" }),
};

test "png decodes every fixture to the pixels PIL decodes" {
    var pixels: [8192]u8 = undefined;
    var scratch: [16384]u8 align(image.alignment_bytes) = undefined;

    for (fixtures) |case| {
        try image.fixture_check(@This(), &case, &.{ .pixels = &pixels, .scratch = &scratch });
    }
}

test "png rejects a corrupted checksum" {
    var corrupted: [fixtures[0].encoded.len]u8 = fixtures[0].encoded[0..fixtures[0].encoded.len].*;

    corrupted[20] ^= 1;

    try std.testing.expectError(error.ImageInvalid, header(&corrupted));
}

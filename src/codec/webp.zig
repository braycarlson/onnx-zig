const std = @import("std");

const image = @import("image.zig");
const vp8 = @import("vp8.zig");
const vp8l = @import("vp8l.zig");

const Buffers = image.Buffers;
const Error = image.Error;
const Header = image.Header;
const assert = std.debug.assert;

const Bitstream = union(enum) {
    lossless: []const u8,
    lossy: []const u8,
};

const chunk_count_max: u32 = 1 << 16;

pub fn matches(bytes: []const u8) bool {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(chunk_count_max > 0);

    if (bytes.len < 12) return false;
    if (!std.mem.eql(u8, bytes[0..4], "RIFF")) return false;

    return std.mem.eql(u8, bytes[8..12], "WEBP");
}

pub fn header(bytes: []const u8) Error!Header {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(chunk_count_max > 0);

    const bitstream = try bitstream_of(bytes);

    switch (bitstream) {
        .lossless => |data| {
            const layout = try vp8l.layout_of(data);

            return image.header_checked(
                .{ .height = layout.height, .width = layout.width },
                layout.scratch_bytes(),
            );
        },
        .lossy => |data| {
            const frame = try vp8.frame_of(data);

            return image.header_checked(
                .{ .height = frame.height, .width = frame.width },
                frame.scratch_bytes(),
            );
        },
    }
}

pub fn decode(bytes: []const u8, buffers: Buffers) Error!void {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(buffers.pixels.len % 3 == 0);

    const bitstream = try bitstream_of(bytes);

    switch (bitstream) {
        .lossless => |data| {
            const layout = try vp8l.layout_of(data);
            const size = @as(u64, layout.width) * layout.height * 3;

            if (buffers.pixels.len != size) return error.ImageInvalid;
            if (buffers.scratch.len < layout.scratch_bytes()) return error.ImageInvalid;

            try vp8l.decode(data, &layout, buffers);
        },
        .lossy => |data| {
            const frame = try vp8.frame_of(data);

            if (buffers.pixels.len != @as(u64, frame.width) * frame.height * 3) {
                return error.ImageInvalid;
            }

            if (buffers.scratch.len < frame.scratch_bytes()) return error.ImageInvalid;

            const planes = try vp8.decode(&frame, buffers.scratch);

            pixels_store(&frame, &planes, buffers.pixels);
        },
    }
}

fn bitstream_of(bytes: []const u8) Error!Bitstream {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(chunk_count_max > 0);

    if (!matches(bytes)) return error.ImageInvalid;

    const declared = try image.read_little(u32, bytes, 4);
    const end = @min(@as(u64, declared) + 8, bytes.len);

    var position: u64 = 12;

    for (0..chunk_count_max) |_| {
        if (position + 8 > end) return error.ImageInvalid;

        const kind = bytes[@intCast(position)..][0..4];
        const length = try image.read_little(u32, bytes, position + 4);
        const data = try image.slice_checked(bytes, .{ .length = length, .offset = position + 8 });

        if (std.mem.eql(u8, kind, "VP8 ")) return .{ .lossy = data };
        if (std.mem.eql(u8, kind, "VP8L")) return .{ .lossless = data };
        if (std.mem.eql(u8, kind, "ANIM")) return error.ImageUnsupported;

        position += 8 + @as(u64, length) + (length & 1);
    }

    return error.ImageInvalid;
}

fn pixels_store(frame: *const vp8.Frame, planes: *const vp8.Planes, pixels: []u8) void {
    assert(pixels.len == @as(u64, frame.width) * frame.height * 3);
    assert(planes.luma.len == frame.macroblock_count() * 256);

    const chroma_width = (frame.width + 1) >> 1;
    const chroma_height = (frame.height + 1) >> 1;
    const luma_stride = frame.luma_stride();
    const chroma_stride = frame.chroma_stride();

    for (0..frame.height) |row| {
        const near_row = row >> 1;
        const far_row = if (row & 1 == 1)
            @min(near_row + 1, chroma_height - 1)
        else
            near_row -| 1;

        const rows: Rows = .{
            .far = far_row * chroma_stride,
            .near = near_row * chroma_stride,
            .width = chroma_width,
        };

        for (0..frame.width) |column| {
            const luma = planes.luma[row * luma_stride + column];
            const blue = chroma_of(planes.chroma_blue, &rows, @intCast(column));
            const red = chroma_of(planes.chroma_red, &rows, @intCast(column));

            const pixel = pixels[(row * frame.width + column) * 3 ..][0..3];

            yuv_to_rgb(.{ .blue = blue, .luma = luma, .red = red }, pixel);
        }
    }
}

const Rows = struct {
    far: u64,
    near: u64,
    width: u32,
};

fn chroma_of(plane: []const u8, rows: *const Rows, column: u32) u8 {
    assert(rows.width > 0);
    assert(column < rows.width * 2);
    assert(plane.len > rows.near);
    assert(plane.len > rows.far);

    const near = plane[@intCast(rows.near)..];
    const far = plane[@intCast(rows.far)..];
    const pair = (column + 1) >> 1;

    var value: u32 = 0;

    if (column == 0) {
        value = (3 * @as(u32, near[0]) + far[0] + 2) >> 2;
    } else if (pair >= rows.width) {
        const last = rows.width - 1;

        value = (3 * @as(u32, near[last]) + far[last] + 2) >> 2;
    } else {
        value = chroma_interpolated(&.{ .column = column, .far = far, .near = near, .pair = pair });
    }

    assert(value <= 255);

    return @intCast(value);
}

const Interpolation = struct {
    column: u32,
    far: []const u8,
    near: []const u8,
    pair: u32,
};

fn chroma_interpolated(interpolation: *const Interpolation) u32 {
    assert(interpolation.pair > 0);
    assert(interpolation.pair < interpolation.near.len);

    const near = interpolation.near;
    const far = interpolation.far;
    const pair = interpolation.pair;
    const top_left: u32 = near[pair - 1];
    const top: u32 = near[pair];
    const left: u32 = far[pair - 1];
    const current: u32 = far[pair];
    const average = top_left + top + left + current + 8;

    var result: u32 = 0;

    if (interpolation.column & 1 == 1) {
        const diagonal = (average + 2 * (top + left)) >> 3;

        result = (diagonal + top_left) >> 1;
    } else {
        const diagonal = (average + 2 * (top_left + current)) >> 3;

        result = (diagonal + top) >> 1;
    }

    assert(result <= 255);

    return result;
}

const Sample = struct {
    blue: u8,
    luma: u8,
    red: u8,
};

fn yuv_to_rgb(sample: Sample, pixel: []u8) void {
    assert(pixel.len == 3);
    assert(sample.luma <= 255);

    const luma = multiply_high(sample.luma, 19077);

    pixel[0] = clip(luma + multiply_high(sample.red, 26149) - 14234);
    const green_offset = multiply_high(sample.blue, 6419) + multiply_high(sample.red, 13320);

    pixel[1] = clip(luma - green_offset + 8708);
    pixel[2] = clip(luma + multiply_high(sample.blue, 33050) - 17685);
}

fn multiply_high(value: u8, coefficient: u16) i32 {
    assert(coefficient > 0);

    return @intCast((@as(u32, value) * coefficient) >> 8);
}

fn clip(value: i32) u8 {
    assert(value < 1 << 20);
    assert(value > -(1 << 20));

    var result: u8 = 255;

    if (value & ~@as(i32, (256 << 6) - 1) == 0) {
        result = @intCast(value >> 6);
    } else if (value < 0) {
        result = 0;
    } else {
        result = 255;
    }

    assert((result == 255) == (value >= 255 << 6));

    return result;
}

const fixtures = [_]image.Fixture{
    image.fixture(.{ .extension = "webp", .stem = "webp_lossy" }),
    image.fixture(.{ .extension = "webp", .stem = "webp_lossy_low" }),
    image.fixture(.{ .extension = "webp", .stem = "webp_lossy_smooth" }),
    image.fixture(.{ .extension = "webp", .stem = "webp_lossy_even" }),
    image.fixture(.{ .extension = "webp", .stem = "webp_lossless" }),
    image.fixture(.{ .extension = "webp", .stem = "webp_lossless_fast" }),
    image.fixture(.{ .extension = "webp", .stem = "webp_lossless_best" }),
    image.fixture(.{ .extension = "webp", .stem = "webp_lossless_palette" }),
    image.fixture(.{ .extension = "webp", .stem = "webp_lossless_two" }),
    image.fixture(.{ .extension = "webp", .stem = "webp_lossless_alpha" }),
    image.fixture(.{ .extension = "webp", .stem = "webp_lossy_alpha" }),
    image.fixture(.{ .extension = "webp", .stem = "webp_lossless_large" }),
};

test "webp decodes every fixture to the pixels libwebp decodes" {
    const allocator = std.testing.allocator;

    for (fixtures) |fixture| {
        const result = try header(fixture.encoded);
        const size = @as(u64, result.width) * result.height * 3;

        try std.testing.expectEqual(fixture.expected.len, size);

        const pixels = try allocator.alloc(u8, @intCast(size));
        defer allocator.free(pixels);

        const scratch = try allocator.alignedAlloc(
            u8,
            .fromByteUnits(image.alignment_bytes),
            @intCast(result.scratch_bytes),
        );

        defer allocator.free(scratch);

        try decode(fixture.encoded, .{ .pixels = pixels, .scratch = scratch });

        try std.testing.expectEqualSlices(u8, fixture.expected, pixels);
    }
}

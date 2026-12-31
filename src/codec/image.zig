const std = @import("std");

const assert = std.debug.assert;

pub const Error = error{
    ImageInvalid,
    ImageUnsupported,
};

pub const Header = struct {
    height: u32,
    scratch_bytes: u64,
    width: u32,
};

pub const Dimensions = struct {
    height: u64,
    width: u64,
};

pub const Buffers = struct {
    pixels: []u8,
    scratch: []u8,
};

pub const Scratch = struct {
    bytes: []u8,
    used: u64,

    pub fn init(bytes: []u8) Scratch {
        assert(bytes.len <= scratch_bytes_max);
        assert(@intFromPtr(bytes.ptr) % alignment_bytes == 0);

        return .{ .bytes = bytes, .used = 0 };
    }

    pub fn take(scratch: *Scratch, comptime T: type, count: u64) Error![]T {
        comptime assert(@alignOf(T) <= alignment_bytes);

        assert(scratch.used <= scratch.bytes.len);
        assert(count <= scratch_bytes_max);

        const size = count * @sizeOf(T);
        const end = scratch.used + size;

        if (end > scratch.bytes.len) return error.ImageInvalid;

        const region = scratch.bytes[@intCast(scratch.used)..@intCast(end)];
        const aligned: []align(@alignOf(T)) u8 = @alignCast(region);
        const result = std.mem.bytesAsSlice(T, aligned);

        scratch.used = @min(size_aligned(end), scratch.bytes.len);

        assert(result.len == count);

        return result;
    }
};

pub const alignment_bytes: u32 = 16;
pub const dimension_max: u32 = 1 << 15;
pub const encoded_bytes_max: u64 = 1 << 36;
pub const pixels_max: u64 = 1 << 28;
pub const scratch_bytes_max: u64 = 1 << 34;

comptime {
    assert(@as(u64, dimension_max) * dimension_max >= pixels_max);
    assert(pixels_max * 8 <= scratch_bytes_max);
}

pub fn header_checked(dimensions: Dimensions, scratch_bytes: u64) Error!Header {
    assert(scratch_bytes <= scratch_bytes_max);
    assert(dimensions.width <= std.math.maxInt(u32));

    if (dimensions.width == 0) return error.ImageInvalid;
    if (dimensions.height == 0) return error.ImageInvalid;
    if (dimensions.width > dimension_max) return error.ImageUnsupported;
    if (dimensions.height > dimension_max) return error.ImageUnsupported;
    if (dimensions.width * dimensions.height > pixels_max) return error.ImageUnsupported;

    const result: Header = .{
        .height = @intCast(dimensions.height),
        .scratch_bytes = scratch_bytes,
        .width = @intCast(dimensions.width),
    };

    assert(result.width > 0);
    assert(result.height > 0);

    return result;
}

pub fn size_aligned(bytes: u64) u64 {
    assert(bytes <= scratch_bytes_max);
    assert(alignment_bytes > 0);

    const result = std.mem.alignForward(u64, bytes, alignment_bytes);

    assert(result >= bytes);

    return result;
}

pub fn read_big(comptime T: type, bytes: []const u8, offset: u64) Error!T {
    comptime assert(@typeInfo(T) == .int);

    assert(bytes.len <= encoded_bytes_max);
    assert(offset <= std.math.maxInt(u64) - @sizeOf(T));

    if (offset + @sizeOf(T) > bytes.len) return error.ImageInvalid;

    const start: usize = @intCast(offset);

    return std.mem.readInt(T, bytes[start..][0..@sizeOf(T)], .big);
}

pub fn read_little(comptime T: type, bytes: []const u8, offset: u64) Error!T {
    comptime assert(@typeInfo(T) == .int);

    assert(bytes.len <= encoded_bytes_max);
    assert(offset <= std.math.maxInt(u64) - @sizeOf(T));

    if (offset + @sizeOf(T) > bytes.len) return error.ImageInvalid;

    const start: usize = @intCast(offset);

    return std.mem.readInt(T, bytes[start..][0..@sizeOf(T)], .little);
}

pub fn slice_checked(bytes: []const u8, range: Range) Error![]const u8 {
    assert(bytes.len <= encoded_bytes_max);
    assert(range.offset <= std.math.maxInt(u64) - range.length);

    if (range.offset + range.length > bytes.len) return error.ImageInvalid;

    const start: usize = @intCast(range.offset);
    const result = bytes[start..][0..@intCast(range.length)];

    assert(result.len == range.length);

    return result;
}

pub const Fixture = struct {
    encoded: []const u8,
    expected: []const u8,
};

pub const FixtureName = struct {
    extension: []const u8,
    stem: []const u8,
};

pub fn fixture(comptime name: FixtureName) Fixture {
    comptime assert(name.stem.len > 0);
    comptime assert(name.extension.len > 0);

    const result: Fixture = .{
        .encoded = @embedFile("fixtures/" ++ name.stem ++ "." ++ name.extension),
        .expected = @embedFile("fixtures/" ++ name.stem ++ ".rgb"),
    };

    assert(result.expected.len % 3 == 0);

    return result;
}

pub fn fixture_check(comptime Codec: type, case: *const Fixture, storage: *const Buffers) !void {
    comptime assert(@hasDecl(Codec, "decode"));

    assert(case.encoded.len > 0);
    assert(storage.pixels.len > 0);

    const result = try Codec.header(case.encoded);
    const size = @as(u64, result.width) * result.height * 3;

    try std.testing.expectEqual(case.expected.len, size);
    try std.testing.expect(size <= storage.pixels.len);
    try std.testing.expect(result.scratch_bytes <= storage.scratch.len);

    const pixels = storage.pixels[0..@intCast(size)];

    try Codec.decode(case.encoded, .{
        .pixels = pixels,
        .scratch = storage.scratch[0..@intCast(result.scratch_bytes)],
    });

    try std.testing.expectEqualSlices(u8, case.expected, pixels);
}

pub const Range = struct {
    length: u64,
    offset: u64,
};

pub fn inflate(compressed: []const u8, inflated: []u8, container: Container) Error!void {
    assert(compressed.len <= encoded_bytes_max);
    assert(inflated.len <= scratch_bytes_max);

    var input: std.Io.Reader = .fixed(compressed);
    var decompress: std.compress.flate.Decompress = .init(&input, container.flate(), &.{});
    var writer: std.Io.Writer = .fixed(inflated);

    for (0..compressed.len + 2) |_| {
        _ = decompress.reader.stream(&writer, .unlimited) catch |err| switch (err) {
            error.EndOfStream => {
                const produced = writer.buffered();

                if (produced.len < inflated.len) return error.ImageInvalid;

                return;
            },
            error.ReadFailed => return error.ImageInvalid,
            error.WriteFailed => return,
        };
    }

    return error.ImageInvalid;
}

pub const Container = enum {
    raw,
    zlib,

    fn flate(container: Container) std.compress.flate.Container {
        return switch (container) {
            .raw => .raw,
            .zlib => .zlib,
        };
    }
};

pub fn luma_of(pixel: []const u8) u8 {
    assert(pixel.len == 3);

    const red: u32 = pixel[0];
    const green: u32 = pixel[1];
    const blue: u32 = pixel[2];
    const weighted = red * 19595 + green * 38470 + blue * 7471;
    const result: u8 = @intCast((weighted + 0x8000) >> 16);

    assert(result <= @max(pixel[0], pixel[1], pixel[2]));
    assert(result >= @min(pixel[0], pixel[1], pixel[2]));

    return result;
}

test "scratch take keeps every region aligned" {
    var storage: [64]u8 align(alignment_bytes) = @splat(0);
    var scratch: Scratch = .init(&storage);

    const first = try scratch.take(u8, 3);
    const second = try scratch.take(u32, 2);

    try std.testing.expectEqual(@as(usize, 3), first.len);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(second.ptr) % alignment_bytes);
    try std.testing.expectEqual(@as(u64, 32), scratch.used);

    const oversized = scratch.take(u8, 33);

    try std.testing.expectError(error.ImageInvalid, oversized);
}

test "header checked rejects empty and oversized images" {
    try std.testing.expectError(
        error.ImageInvalid,
        header_checked(.{ .height = 0, .width = 4 }, 0),
    );

    try std.testing.expectError(
        error.ImageUnsupported,
        header_checked(.{ .height = 1, .width = dimension_max + 1 }, 0),
    );

    const result = try header_checked(.{ .height = 3, .width = 5 }, 7);

    try std.testing.expectEqual(@as(u32, 5), result.width);
    try std.testing.expectEqual(@as(u64, 7), result.scratch_bytes);
}

test "luma matches the ITU-R 601 weights PIL uses" {
    try std.testing.expectEqual(@as(u8, 255), luma_of(&.{ 255, 255, 255 }));
    try std.testing.expectEqual(@as(u8, 76), luma_of(&.{ 255, 0, 0 }));
    try std.testing.expectEqual(@as(u8, 150), luma_of(&.{ 0, 255, 0 }));
    try std.testing.expectEqual(@as(u8, 29), luma_of(&.{ 0, 0, 255 }));
    try std.testing.expectEqual(@as(u8, 77), luma_of(&.{ 77, 77, 77 }));
}

test "read checks bounds" {
    const bytes = [_]u8{ 1, 2, 3 };

    try std.testing.expectEqual(@as(u16, 0x0102), try read_big(u16, &bytes, 0));
    try std.testing.expectEqual(@as(u16, 0x0302), try read_little(u16, &bytes, 1));
    try std.testing.expectError(error.ImageInvalid, read_big(u16, &bytes, 2));
}

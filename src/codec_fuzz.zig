const std = @import("std");

const codec = @import("codec.zig");
const fuzz = @import("testing/fuzz.zig");

const assert = std.debug.assert;

const Codec = enum {
    bmp,
    jpeg,
    jpeg2000,
    png,
    pnm,
    tiff,
    webp,
};

const Seed = struct {
    codec: Codec,
    encoded: []const u8,
};

pub const State = struct {
    pixels: [pixels_bytes_max]u8,
    scratch: [scratch_bytes_max]u8 align(codec.image.alignment_bytes),
    storage: [encoded_bytes_max]u8,
};

const seeds = [_]Seed{
    .{ .codec = .bmp, .encoded = @embedFile("codec/fixtures/bmp_1.bmp") },
    .{ .codec = .bmp, .encoded = @embedFile("codec/fixtures/bmp_24.bmp") },
    .{ .codec = .bmp, .encoded = @embedFile("codec/fixtures/bmp_32.bmp") },
    .{ .codec = .bmp, .encoded = @embedFile("codec/fixtures/bmp_4.bmp") },
    .{ .codec = .bmp, .encoded = @embedFile("codec/fixtures/bmp_555.bmp") },
    .{ .codec = .bmp, .encoded = @embedFile("codec/fixtures/bmp_565.bmp") },
    .{ .codec = .bmp, .encoded = @embedFile("codec/fixtures/bmp_8.bmp") },
    .{ .codec = .bmp, .encoded = @embedFile("codec/fixtures/bmp_rle4.bmp") },
    .{ .codec = .bmp, .encoded = @embedFile("codec/fixtures/bmp_rle8.bmp") },
    .{ .codec = .bmp, .encoded = @embedFile("codec/fixtures/bmp_top.bmp") },
    .{ .codec = .jpeg2000, .encoded = @embedFile("codec/fixtures/jpeg2000_codestream.j2k") },
    .{ .codec = .jpeg2000, .encoded = @embedFile("codec/fixtures/jpeg2000_gray.jp2") },
    .{ .codec = .jpeg2000, .encoded = @embedFile("codec/fixtures/jpeg2000_layers.jp2") },
    .{ .codec = .jpeg2000, .encoded = @embedFile("codec/fixtures/jpeg2000_lossless.jp2") },
    .{ .codec = .jpeg2000, .encoded = @embedFile("codec/fixtures/jpeg2000_lossy.jp2") },
    .{ .codec = .jpeg2000, .encoded = @embedFile("codec/fixtures/jpeg2000_lossy_gray.jp2") },
    .{ .codec = .jpeg2000, .encoded = @embedFile("codec/fixtures/jpeg2000_lossy_large.jp2") },
    .{ .codec = .jpeg2000, .encoded = @embedFile("codec/fixtures/jpeg2000_lossy_layers.jp2") },
    .{ .codec = .jpeg2000, .encoded = @embedFile("codec/fixtures/jpeg2000_offset.jp2") },
    .{ .codec = .jpeg2000, .encoded = @embedFile("codec/fixtures/jpeg2000_precincts.jp2") },
    .{ .codec = .jpeg2000, .encoded = @embedFile("codec/fixtures/jpeg2000_tiled.jp2") },
    .{ .codec = .jpeg, .encoded = @embedFile("codec/fixtures/jpeg_411.jpg") },
    .{ .codec = .jpeg, .encoded = @embedFile("codec/fixtures/jpeg_420.jpg") },
    .{ .codec = .jpeg, .encoded = @embedFile("codec/fixtures/jpeg_422.jpg") },
    .{ .codec = .jpeg, .encoded = @embedFile("codec/fixtures/jpeg_440.jpg") },
    .{ .codec = .jpeg, .encoded = @embedFile("codec/fixtures/jpeg_444.jpg") },
    .{ .codec = .jpeg, .encoded = @embedFile("codec/fixtures/jpeg_gray.jpg") },
    .{ .codec = .jpeg, .encoded = @embedFile("codec/fixtures/jpeg_progressive.jpg") },
    .{ .codec = .jpeg, .encoded = @embedFile("codec/fixtures/jpeg_progressive_gray.jpg") },
    .{ .codec = .jpeg, .encoded = @embedFile("codec/fixtures/jpeg_restart.jpg") },
    .{ .codec = .jpeg, .encoded = @embedFile("codec/fixtures/jpeg_rgb.jpg") },
    .{ .codec = .jpeg, .encoded = @embedFile("codec/fixtures/jpeg_tiny.jpg") },
    .{ .codec = .png, .encoded = @embedFile("codec/fixtures/png_gray.png") },
    .{ .codec = .png, .encoded = @embedFile("codec/fixtures/png_gray16.png") },
    .{ .codec = .png, .encoded = @embedFile("codec/fixtures/png_gray2.png") },
    .{ .codec = .png, .encoded = @embedFile("codec/fixtures/png_gray_alpha.png") },
    .{ .codec = .png, .encoded = @embedFile("codec/fixtures/png_interlaced.png") },
    .{ .codec = .png, .encoded = @embedFile("codec/fixtures/png_palette1.png") },
    .{ .codec = .png, .encoded = @embedFile("codec/fixtures/png_palette4.png") },
    .{ .codec = .png, .encoded = @embedFile("codec/fixtures/png_rgb.png") },
    .{ .codec = .png, .encoded = @embedFile("codec/fixtures/png_rgb16.png") },
    .{ .codec = .png, .encoded = @embedFile("codec/fixtures/png_rgba.png") },
    .{ .codec = .pnm, .encoded = @embedFile("codec/fixtures/pnm_p1.pbm") },
    .{ .codec = .pnm, .encoded = @embedFile("codec/fixtures/pnm_p2.pgm") },
    .{ .codec = .pnm, .encoded = @embedFile("codec/fixtures/pnm_p3.ppm") },
    .{ .codec = .pnm, .encoded = @embedFile("codec/fixtures/pnm_p4.pbm") },
    .{ .codec = .pnm, .encoded = @embedFile("codec/fixtures/pnm_p5.pgm") },
    .{ .codec = .pnm, .encoded = @embedFile("codec/fixtures/pnm_p6.ppm") },
    .{ .codec = .pnm, .encoded = @embedFile("codec/fixtures/pnm_p6_100.ppm") },
    .{ .codec = .pnm, .encoded = @embedFile("codec/fixtures/pnm_p6_1000.ppm") },
    .{ .codec = .tiff, .encoded = @embedFile("codec/fixtures/tiff_big.tif") },
    .{ .codec = .tiff, .encoded = @embedFile("codec/fixtures/tiff_bilevel.tif") },
    .{ .codec = .tiff, .encoded = @embedFile("codec/fixtures/tiff_deflate.tif") },
    .{ .codec = .tiff, .encoded = @embedFile("codec/fixtures/tiff_gray.tif") },
    .{ .codec = .tiff, .encoded = @embedFile("codec/fixtures/tiff_lzw.tif") },
    .{ .codec = .tiff, .encoded = @embedFile("codec/fixtures/tiff_packbits.tif") },
    .{ .codec = .tiff, .encoded = @embedFile("codec/fixtures/tiff_palette.tif") },
    .{ .codec = .tiff, .encoded = @embedFile("codec/fixtures/tiff_planar.tif") },
    .{ .codec = .tiff, .encoded = @embedFile("codec/fixtures/tiff_predictor.tif") },
    .{ .codec = .tiff, .encoded = @embedFile("codec/fixtures/tiff_raw.tif") },
    .{ .codec = .tiff, .encoded = @embedFile("codec/fixtures/tiff_rgba.tif") },
    .{ .codec = .tiff, .encoded = @embedFile("codec/fixtures/tiff_tiled.tif") },
    .{ .codec = .webp, .encoded = @embedFile("codec/fixtures/webp_lossless.webp") },
    .{ .codec = .webp, .encoded = @embedFile("codec/fixtures/webp_lossless_alpha.webp") },
    .{ .codec = .webp, .encoded = @embedFile("codec/fixtures/webp_lossless_best.webp") },
    .{ .codec = .webp, .encoded = @embedFile("codec/fixtures/webp_lossless_fast.webp") },
    .{ .codec = .webp, .encoded = @embedFile("codec/fixtures/webp_lossless_large.webp") },
    .{ .codec = .webp, .encoded = @embedFile("codec/fixtures/webp_lossless_palette.webp") },
    .{ .codec = .webp, .encoded = @embedFile("codec/fixtures/webp_lossless_two.webp") },
    .{ .codec = .webp, .encoded = @embedFile("codec/fixtures/webp_lossy.webp") },
    .{ .codec = .webp, .encoded = @embedFile("codec/fixtures/webp_lossy_alpha.webp") },
    .{ .codec = .webp, .encoded = @embedFile("codec/fixtures/webp_lossy_even.webp") },
    .{ .codec = .webp, .encoded = @embedFile("codec/fixtures/webp_lossy_low.webp") },
    .{ .codec = .webp, .encoded = @embedFile("codec/fixtures/webp_lossy_smooth.webp") },
};

pub const encoded_bytes_max: u32 = 1 << 16;
pub const pixels_bytes_max: u32 = 16 << 20;
pub const scratch_bytes_max: u32 = 64 << 20;

comptime {
    assert(seeds.len > 0);
    assert(pixels_bytes_max < scratch_bytes_max);
}

pub fn main(state: *State, arguments: fuzz.Arguments) void {
    assert(arguments.events_max >= 1);
    assert(encoded_bytes_max > 0);

    var prng = std.Random.DefaultPrng.init(arguments.seed);
    var event: u32 = 0;
    var decoded: u32 = 0;

    const random = prng.random();

    while (event < arguments.events_max) : (event += 1) {
        const seed = seeds[random.uintLessThan(u32, seeds.len)];
        const input = if (random.uintLessThan(u32, 8) == 0)
            fuzz.random_bytes(random, &state.storage)
        else
            fuzz.mutate(random, seed.encoded, &state.storage);
        const buffers: Buffers = .{ .pixels = &state.pixels, .scratch = &state.scratch };

        if (decode_checked(seed.codec, input, &buffers)) decoded += 1;
    }

    assert(event == arguments.events_max);

    std.log.info("events={d} decoded={d}", .{ event, decoded });
}

const Buffers = struct {
    pixels: []u8,
    scratch: []u8,
};

fn decode_checked(kind: Codec, input: []const u8, buffers: *const Buffers) bool {
    assert(input.len <= encoded_bytes_max);
    assert(buffers.pixels.len == pixels_bytes_max);

    return switch (kind) {
        inline else => |chosen| decode_with(@field(codec, @tagName(chosen)), input, buffers),
    };
}

fn decode_with(comptime Decoder: type, input: []const u8, buffers: *const Buffers) bool {
    comptime assert(@hasDecl(Decoder, "decode"));

    assert(input.len <= encoded_bytes_max);
    assert(buffers.scratch.len == scratch_bytes_max);

    const header = Decoder.header(input) catch |err| switch (err) {
        error.ImageInvalid, error.ImageUnsupported => return false,
    };

    const size = @as(u64, header.width) * header.height * 3;

    if (size == 0) return false;
    if (size > buffers.pixels.len) return false;
    if (header.scratch_bytes > buffers.scratch.len) return false;

    const pixels = buffers.pixels[0..@intCast(size)];

    Decoder.decode(input, .{
        .pixels = pixels,
        .scratch = buffers.scratch[0..@intCast(header.scratch_bytes)],
    }) catch |err| switch (err) {
        error.ImageInvalid, error.ImageUnsupported => return false,
    };

    return true;
}

test "the image decoder fuzzer survives a smoke run" {
    const state = try std.testing.allocator.create(State);
    defer std.testing.allocator.destroy(state);

    main(state, .{ .events_max = fuzz.events_max_smoke, .seed = 123 });
}

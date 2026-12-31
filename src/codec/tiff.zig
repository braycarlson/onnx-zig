const std = @import("std");

const image = @import("image.zig");

const Buffers = image.Buffers;
const Error = image.Error;
const Header = image.Header;
const assert = std.debug.assert;

const Layout = struct {
    bits: u32,
    chunk_bytes: Field,
    chunk_offsets: Field,
    colormap: ?Field,
    compression: Compression,
    endian: std.lang.Endian,
    height: u32,
    photometric: Photometric,
    planar: bool,
    predictor: bool,
    rows_per_chunk: u32,
    samples: u32,
    tile_width: u32,
    tiled: bool,
    width: u32,

    const Compression = enum {
        deflate,
        lzw,
        none,
        packbits,
    };

    const Photometric = enum {
        black_is_zero,
        palette,
        rgb,
        white_is_zero,
    };

    fn plane_samples(layout: *const Layout) u32 {
        assert(layout.samples > 0);
        assert(layout.samples <= samples_max);

        return if (layout.planar) 1 else layout.samples;
    }

    fn plane_count(layout: *const Layout) u32 {
        assert(layout.samples > 0);
        assert(layout.samples <= samples_max);

        return if (layout.planar) layout.samples else 1;
    }

    fn chunk_width(layout: *const Layout) u32 {
        assert(layout.width > 0);
        assert(layout.tile_width > 0);

        return if (layout.tiled) layout.tile_width else layout.width;
    }

    fn chunk_stride(layout: *const Layout) u64 {
        assert(layout.bits > 0);
        assert(layout.bits <= 16);

        const bits = @as(u64, layout.chunk_width()) * layout.plane_samples() * layout.bits;
        const result = (bits + 7) >> 3;

        assert(result * 8 >= bits);

        return result;
    }

    fn chunks_across(layout: *const Layout) u64 {
        assert(layout.width > 0);
        assert(layout.chunk_width() > 0);

        return @divFloor(@as(u64, layout.width) + layout.chunk_width() - 1, layout.chunk_width());
    }

    fn chunks_down(layout: *const Layout) u64 {
        assert(layout.height > 0);
        assert(layout.rows_per_chunk > 0);

        const rows = layout.rows_per_chunk;
        const result = @divFloor(@as(u64, layout.height) + rows - 1, rows);

        assert(result * rows >= layout.height);

        return result;
    }

    fn raw_stride(layout: *const Layout) u64 {
        assert(layout.width > 0);
        assert(layout.bits > 0);

        return layout.chunks_across() * layout.chunk_stride();
    }

    fn raw_rows(layout: *const Layout) u64 {
        assert(layout.height > 0);
        assert(layout.rows_per_chunk > 0);

        return layout.chunks_down() * layout.rows_per_chunk;
    }

    fn raw_bytes(layout: *const Layout) u64 {
        assert(layout.width > 0);
        assert(layout.height > 0);

        return layout.raw_stride() * layout.raw_rows() * layout.plane_count();
    }

    fn chunk_buffer_bytes(layout: *const Layout) u64 {
        assert(layout.rows_per_chunk > 0);
        assert(layout.width > 0);

        return layout.chunk_stride() * layout.rows_per_chunk;
    }
};

const Field = struct {
    count: u32,
    kind: u16,
    position: u64,
};

const Tiff = struct {
    bytes: []const u8,
    endian: std.lang.Endian,
    entries: u64,
    entry_count: u16,

    fn read(tiff: *const Tiff, comptime T: type, offset: u64) Error!T {
        assert(tiff.bytes.len >= 8);
        assert(offset <= std.math.maxInt(u64) - 8);

        return switch (tiff.endian) {
            .big => image.read_big(T, tiff.bytes, offset),
            .little => image.read_little(T, tiff.bytes, offset),
        };
    }

    fn lookup(tiff: *const Tiff, tag: u16) Error!Lookup {
        assert(tag > 0);
        assert(tiff.entries >= 8);

        for (0..tiff.entry_count) |index| {
            const entry = tiff.entries + index * 12;

            if (try tiff.read(u16, entry) != tag) continue;

            const kind = try tiff.read(u16, entry + 2);
            const count = try tiff.read(u32, entry + 4);

            const size: u64 = switch (kind) {
                1 => 1,
                3 => 2,
                4 => 4,
                else => return error.ImageUnsupported,
            };

            const position = if (size * count <= 4) entry + 8 else try tiff.read(u32, entry + 8);

            if (position + size * count > tiff.bytes.len) return error.ImageInvalid;

            return .{ .found = .{ .count = count, .kind = kind, .position = position } };
        }

        return .absent;
    }

    fn field(tiff: *const Tiff, tag: u16) Error!Field {
        assert(tag > 0);
        assert(tiff.entry_count > 0);

        return switch (try tiff.lookup(tag)) {
            .absent => error.ImageInvalid,
            .found => |found| found,
        };
    }

    fn value(tiff: *const Tiff, found: Field, index: u64) Error!u32 {
        assert(found.count > 0);
        assert(index < found.count);

        return switch (found.kind) {
            1 => try tiff.read(u8, found.position + index),
            3 => try tiff.read(u16, found.position + index * 2),
            4 => try tiff.read(u32, found.position + index * 4),
            else => unreachable,
        };
    }

    fn scalar(tiff: *const Tiff, tag: u16) Error!u32 {
        assert(tag > 0);
        assert(tiff.entry_count > 0);

        const found = try tiff.field(tag);

        if (found.count == 0) return error.ImageInvalid;

        return tiff.value(found, 0);
    }

    fn scalar_or(tiff: *const Tiff, tag: u16, default: u32) Error!u32 {
        assert(tag > 0);
        assert(default <= image.dimension_max);

        return switch (try tiff.lookup(tag)) {
            .absent => default,
            .found => |found| if (found.count == 0) error.ImageInvalid else tiff.value(found, 0),
        };
    }
};

const Lookup = union(enum) {
    absent,
    found: Field,

    fn optional(lookup: *const Lookup) ?Field {
        return switch (lookup.*) {
            .absent => null,
            .found => |found| found,
        };
    }
};

const samples_max: u32 = 8;

pub fn matches(bytes: []const u8) bool {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(samples_max > 0);

    if (std.mem.startsWith(u8, bytes, "II*\x00")) return true;

    return std.mem.startsWith(u8, bytes, "MM\x00*");
}

pub fn header(bytes: []const u8) Error!Header {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(samples_max > 0);

    const layout = try layout_of(bytes);
    const scratch = image.size_aligned(layout.raw_bytes()) + layout.chunk_buffer_bytes();

    return image.header_checked(.{ .height = layout.height, .width = layout.width }, scratch);
}

pub fn decode(bytes: []const u8, buffers: Buffers) Error!void {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(buffers.pixels.len % 3 == 0);

    const layout = try layout_of(bytes);
    const tiff = try tiff_of(bytes);

    if (buffers.pixels.len != @as(u64, layout.width) * layout.height * 3) {
        return error.ImageInvalid;
    }

    var scratch: image.Scratch = .init(buffers.scratch);

    const raw = try scratch.take(u8, layout.raw_bytes());
    const chunk = try scratch.take(u8, layout.chunk_buffer_bytes());
    const chunk_count = layout.chunks_across() * layout.chunks_down() * layout.plane_count();

    @memset(raw, 0);

    for (0..@intCast(chunk_count)) |index| {
        const offset = try tiff.value(layout.chunk_offsets, index);
        const length = try tiff.value(layout.chunk_bytes, index);
        const source = try image.slice_checked(bytes, .{ .length = length, .offset = offset });

        const filled = chunk[0..@intCast(chunk_filled_bytes(&layout, index))];

        @memset(chunk, 0);

        try decompress(layout.compression, source, filled);

        if (layout.predictor) predictor_undo(&layout, chunk);

        chunk_place(&layout, chunk, &.{ .index = index, .raw = raw });
    }

    try pixels_store(&layout, &tiff, &.{ .pixels = buffers.pixels, .raw = raw });
}

fn chunk_filled_bytes(layout: *const Layout, index: u64) u64 {
    assert(index < layout.chunks_across() * layout.chunks_down() * layout.plane_count());
    assert(layout.rows_per_chunk > 0);

    if (layout.tiled) return layout.chunk_buffer_bytes();

    const row_first = (index % layout.chunks_down()) * layout.rows_per_chunk;
    const rows = @min(layout.rows_per_chunk, layout.height - row_first);
    const result = rows * layout.chunk_stride();

    assert(result <= layout.chunk_buffer_bytes());

    return result;
}

fn tiff_of(bytes: []const u8) Error!Tiff {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(samples_max > 0);

    if (!matches(bytes)) return error.ImageInvalid;
    if (bytes.len < 8) return error.ImageInvalid;

    const endian: std.lang.Endian = if (bytes[0] == 'I') .little else .big;

    var tiff: Tiff = .{ .bytes = bytes, .endian = endian, .entries = 0, .entry_count = 0 };

    const directory = try tiff.read(u32, 4);

    if (directory < 8) return error.ImageInvalid;

    tiff.entry_count = try tiff.read(u16, directory);
    tiff.entries = @as(u64, directory) + 2;

    if (tiff.entry_count == 0) return error.ImageInvalid;
    if (tiff.entries + @as(u64, tiff.entry_count) * 12 > bytes.len) return error.ImageInvalid;

    return tiff;
}

fn layout_of(bytes: []const u8) Error!Layout {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(samples_max > 0);

    const tiff = try tiff_of(bytes);

    var layout: Layout = undefined;

    layout.endian = tiff.endian;
    layout.width = try tiff.scalar(256);
    layout.height = try tiff.scalar(257);
    layout.samples = try tiff.scalar_or(277, 1);
    layout.planar = try tiff.scalar_or(284, 1) == 2;
    layout.predictor = try tiff.scalar_or(317, 1) == 2;
    layout.colormap = (try tiff.lookup(320)).optional();

    if (layout.width == 0) return error.ImageInvalid;
    if (layout.height == 0) return error.ImageInvalid;
    if (layout.width > image.dimension_max) return error.ImageUnsupported;
    if (layout.height > image.dimension_max) return error.ImageUnsupported;
    if (layout.samples == 0) return error.ImageInvalid;
    if (layout.samples > samples_max) return error.ImageUnsupported;
    if (try tiff.scalar_or(266, 1) != 1) return error.ImageUnsupported;

    try bits_read(&layout, &tiff);
    try kinds_read(&layout, &tiff);
    try chunks_read(&layout, &tiff);

    return layout;
}

fn bits_read(layout: *Layout, tiff: *const Tiff) Error!void {
    assert(layout.samples > 0);
    assert(layout.samples <= samples_max);

    const found = (try tiff.lookup(258)).optional();

    layout.bits = 1;

    if (found) |bits| {
        if (bits.count == 0) return error.ImageInvalid;

        layout.bits = try tiff.value(bits, 0);

        for (1..bits.count) |index| {
            if (try tiff.value(bits, index) != layout.bits) return error.ImageUnsupported;
        }
    }

    switch (layout.bits) {
        1, 2, 4, 8, 16 => {},
        else => return error.ImageUnsupported,
    }
}

fn kinds_read(layout: *Layout, tiff: *const Tiff) Error!void {
    assert(layout.bits > 0);
    assert(layout.samples > 0);

    layout.compression = switch (try tiff.scalar_or(259, 1)) {
        1 => .none,
        5 => .lzw,
        8, 32946 => .deflate,
        32773 => .packbits,
        else => return error.ImageUnsupported,
    };

    layout.photometric = switch (try tiff.scalar(262)) {
        0 => .white_is_zero,
        1 => .black_is_zero,
        2 => .rgb,
        3 => .palette,
        else => return error.ImageUnsupported,
    };

    switch (layout.photometric) {
        .rgb => {
            if (layout.samples < 3) return error.ImageInvalid;
            if (layout.bits < 8) return error.ImageUnsupported;
        },
        .palette => {
            const colormap = layout.colormap orelse return error.ImageInvalid;
            const entries = @as(u64, 1) << @intCast(layout.bits);

            if (layout.bits > 8) return error.ImageUnsupported;
            if (colormap.count < entries * 3) return error.ImageInvalid;
        },
        .black_is_zero, .white_is_zero => {},
    }
}

fn chunks_read(layout: *Layout, tiff: *const Tiff) Error!void {
    assert(layout.width > 0);
    assert(layout.height > 0);

    const tile_offsets = (try tiff.lookup(324)).optional();

    layout.tiled = tile_offsets != null;

    if (tile_offsets) |offsets| {
        layout.chunk_offsets = offsets;
        layout.chunk_bytes = try tiff.field(325);
        layout.tile_width = try tiff.scalar(322);
        layout.rows_per_chunk = try tiff.scalar(323);

        if (layout.tile_width == 0) return error.ImageInvalid;
        if (layout.tile_width % 16 != 0) return error.ImageInvalid;
    } else {
        layout.chunk_offsets = try tiff.field(273);
        layout.chunk_bytes = try tiff.field(279);
        layout.tile_width = layout.width;
        layout.rows_per_chunk = @min(try tiff.scalar_or(278, layout.height), layout.height);
    }

    if (layout.rows_per_chunk == 0) return error.ImageInvalid;
    if (layout.rows_per_chunk > image.dimension_max) return error.ImageUnsupported;
    if (layout.tile_width > image.dimension_max) return error.ImageUnsupported;

    const chunk_count = layout.chunks_across() * layout.chunks_down() * layout.plane_count();

    if (layout.chunk_offsets.count < chunk_count) return error.ImageInvalid;
    if (layout.chunk_bytes.count < chunk_count) return error.ImageInvalid;
}

fn decompress(compression: Layout.Compression, source: []const u8, target: []u8) Error!void {
    assert(target.len > 0);
    assert(source.len <= image.encoded_bytes_max);

    switch (compression) {
        .none => {
            const length = @min(source.len, target.len);

            @memcpy(target[0..length], source[0..length]);
        },
        .packbits => packbits_decode(source, target),
        .lzw => try lzw_decode(source, target),
        .deflate => image.inflate(source, target, .zlib) catch |err| switch (err) {
            error.ImageInvalid => return error.ImageInvalid,
            error.ImageUnsupported => return error.ImageUnsupported,
        },
    }
}

fn packbits_decode(source: []const u8, target: []u8) void {
    assert(target.len > 0);
    assert(source.len <= image.encoded_bytes_max);

    var read: u64 = 0;
    var written: u64 = 0;

    for (0..source.len) |_| {
        if (read >= source.len) return;
        if (written >= target.len) return;

        const control: i8 = @bitCast(source[@intCast(read)]);

        read += 1;

        if (control >= 0) {
            const available = @min(@as(u64, @intCast(control)) + 1, source.len - read);
            const length = @min(available, target.len - written);

            @memcpy(
                target[@intCast(written)..][0..@intCast(length)],
                source[@intCast(read)..][0..@intCast(length)],
            );

            read += available;
            written += length;
        } else if (control == -128) {
            continue;
        } else {
            if (read >= source.len) return;

            const repeated = @as(u64, @intCast(-@as(i16, control))) + 1;
            const length = @min(repeated, target.len - written);

            @memset(target[@intCast(written)..][0..@intCast(length)], source[@intCast(read)]);
            read += 1;
            written += length;
        }
    }
}

const lzw_clear: u16 = 256;
const lzw_end: u16 = 257;
const lzw_code_count_max: u32 = 4096;

const Dictionary = struct {
    first: [lzw_code_count_max]u8,
    length: [lzw_code_count_max]u16,
    prefix: [lzw_code_count_max]u16,
    suffix: [lzw_code_count_max]u8,
    next: u16,

    fn reset(dictionary: *Dictionary) void {
        assert(lzw_clear == 256);
        assert(dictionary.prefix.len == lzw_code_count_max);

        for (0..256) |index| {
            dictionary.first[index] = @intCast(index);
            dictionary.length[index] = 1;
            dictionary.prefix[index] = 0;
            dictionary.suffix[index] = @intCast(index);
        }

        dictionary.next = lzw_end + 1;
    }

    fn emit(dictionary: *const Dictionary, code: u16, target: []u8, written: u64) u64 {
        assert(code < dictionary.next);
        assert(written <= target.len);

        const length: u64 = dictionary.length[code];
        const available = target.len - written;

        var current = code;

        for (0..length) |step| {
            const position = length - 1 - step;

            if (position < available) {
                target[@intCast(written + position)] = dictionary.suffix[current];
            }

            current = dictionary.prefix[current];
        }

        return @min(length, available);
    }
};

fn lzw_decode(source: []const u8, target: []u8) Error!void {
    assert(target.len > 0);
    assert(source.len <= image.encoded_bytes_max);

    var dictionary: Dictionary = undefined;
    var bit_position: u64 = 0;
    var written: u64 = 0;
    var previous: ?u16 = null;

    dictionary.reset();

    const bits_total = @as(u64, source.len) * 8;

    for (0..source.len * 8 + 1) |_| {
        if (written >= target.len) return;

        const width: u6 = lzw_width(dictionary.next);

        if (bit_position + width > bits_total) return;

        const code = lzw_code(source, bit_position, width);

        bit_position += width;

        if (code == lzw_end) return;

        if (code == lzw_clear) {
            dictionary.reset();
            previous = null;

            continue;
        }

        if (code > dictionary.next) return error.ImageInvalid;

        if (previous) |prior| {
            if (dictionary.next < lzw_code_count_max) {
                const known = code < dictionary.next;
                const tail = if (known) dictionary.first[code] else dictionary.first[prior];
                const slot = dictionary.next;

                dictionary.prefix[slot] = prior;
                dictionary.suffix[slot] = tail;
                dictionary.first[slot] = dictionary.first[prior];
                dictionary.length[slot] = dictionary.length[prior] + 1;
                dictionary.next += 1;
            }
        } else if (code >= dictionary.next) {
            return error.ImageInvalid;
        } else {
            assert(code < 256);
        }

        written += dictionary.emit(code, target, written);
        previous = code;
    }
}

fn lzw_width(next: u16) u6 {
    assert(next <= lzw_code_count_max);
    assert(next > lzw_end);

    if (next + 1 >= 2048) return 12;
    if (next + 1 >= 1024) return 11;
    if (next + 1 >= 512) return 10;

    return 9;
}

fn lzw_code(source: []const u8, bit_position: u64, width: u6) u16 {
    assert(width >= 9);
    assert(bit_position + width <= @as(u64, source.len) * 8);

    var code: u32 = 0;

    for (0..width) |index| {
        const position = bit_position + index;
        const byte = source[@intCast(position >> 3)];
        const shift: u3 = @intCast(7 - (position & 7));

        code = (code << 1) | ((byte >> shift) & 1);
    }

    assert(code < @as(u32, 1) << @intCast(width));

    return @intCast(code);
}

fn predictor_undo(layout: *const Layout, chunk: []u8) void {
    assert(chunk.len == layout.chunk_buffer_bytes());
    assert(layout.rows_per_chunk > 0);

    const stride = layout.chunk_stride();
    const channels = layout.plane_samples();
    const width = layout.chunk_width();

    for (0..layout.rows_per_chunk) |row| {
        const line = chunk[row * stride ..][0..@intCast(stride)];

        switch (layout.bits) {
            8 => for (channels..@as(u64, width) * channels) |index| {
                line[index] +%= line[index - channels];
            },
            16 => for (channels..@as(u64, width) * channels) |index| {
                const before = line[(index - channels) * 2 ..][0..2];
                const target = line[index * 2 ..][0..2];
                const left = std.mem.readInt(u16, before, layout.endian);
                const current = std.mem.readInt(u16, target, layout.endian);

                std.mem.writeInt(u16, target, current +% left, layout.endian);
            },
            else => {},
        }
    }
}

const Placement = struct {
    index: u64,
    raw: []u8,
};

fn chunk_place(layout: *const Layout, chunk: []const u8, placement: *const Placement) void {
    assert(chunk.len == layout.chunk_buffer_bytes());
    assert(placement.raw.len == layout.raw_bytes());

    const per_plane = layout.chunks_across() * layout.chunks_down();
    const plane = @divFloor(placement.index, per_plane);
    const within = placement.index % per_plane;
    const chunk_row = @divFloor(within, layout.chunks_across());
    const chunk_column = within % layout.chunks_across();
    const stride = layout.chunk_stride();
    const raw_stride = layout.raw_stride();
    const plane_bytes = raw_stride * layout.raw_rows();

    for (0..layout.rows_per_chunk) |row| {
        const target_row = chunk_row * layout.rows_per_chunk + row;
        const target = plane * plane_bytes + target_row * raw_stride + chunk_column * stride;

        @memcpy(
            placement.raw[@intCast(target)..][0..@intCast(stride)],
            chunk[row * stride ..][0..@intCast(stride)],
        );
    }
}

const Conversion = struct {
    pixels: []u8,
    raw: []const u8,
};

fn pixels_store(
    layout: *const Layout,
    tiff: *const Tiff,
    conversion: *const Conversion,
) Error!void {
    assert(conversion.pixels.len == @as(u64, layout.width) * layout.height * 3);
    assert(conversion.raw.len == layout.raw_bytes());

    for (0..layout.height) |row| {
        for (0..layout.width) |column| {
            const pixel = conversion.pixels[(row * layout.width + column) * 3 ..][0..3];
            const location: Location = .{ .column = column, .row = row, .sample = 0 };

            switch (layout.photometric) {
                .rgb => for (pixel, 0..) |*channel, sample| {
                    var at = location;

                    at.sample = @intCast(sample);
                    channel.* = level_of(layout, sample_of(layout, conversion.raw, &at));
                },
                .black_is_zero => {
                    const level = level_of(layout, sample_of(layout, conversion.raw, &location));

                    @memset(pixel, level);
                },
                .white_is_zero => {
                    const level = level_of(layout, sample_of(layout, conversion.raw, &location));

                    @memset(pixel, 255 - level);
                },
                .palette => {
                    const index = sample_of(layout, conversion.raw, &location);
                    const colormap = layout.colormap orelse unreachable;
                    const entries = @as(u64, 1) << @intCast(layout.bits);

                    for (pixel, 0..) |*channel, component| {
                        const entry = try tiff.value(colormap, component * entries + index);

                        channel.* = @intCast(entry >> 8);
                    }
                },
            }
        }
    }
}

const Location = struct {
    column: u64,
    row: u64,
    sample: u32,
};

fn sample_of(layout: *const Layout, raw: []const u8, location: *const Location) u32 {
    assert(location.sample < layout.samples);
    assert(raw.len == layout.raw_bytes());

    const plane: u64 = if (layout.planar) location.sample else 0;
    const index = if (layout.planar)
        location.column
    else
        location.column * layout.samples + location.sample;
    const plane_bytes = layout.raw_stride() * layout.raw_rows();
    const line = raw[@intCast(plane * plane_bytes + location.row * layout.raw_stride())..];

    const result: u32 = switch (layout.bits) {
        8 => line[@intCast(index)],
        16 => std.mem.readInt(u16, line[@intCast(index * 2)..][0..2], layout.endian),
        else => packed_sample(line, .{ .bits = layout.bits, .index = index }),
    };

    assert(result < @as(u32, 1) << @intCast(layout.bits));

    return result;
}

const Packed = struct {
    bits: u32,
    index: u64,
};

fn packed_sample(line: []const u8, sample: Packed) u32 {
    assert(sample.bits < 8);
    assert(line.len * 8 >= (sample.index + 1) * sample.bits);

    const bit_offset = sample.index * sample.bits;
    const byte = line[@intCast(bit_offset >> 3)];
    const shift: u3 = @intCast(8 - sample.bits - (bit_offset & 7));
    const mask = (@as(u32, 1) << @intCast(sample.bits)) - 1;
    const result = (byte >> shift) & mask;

    assert(result <= mask);

    return result;
}

fn level_of(layout: *const Layout, sample: u32) u8 {
    assert(layout.bits <= 16);
    assert(sample < @as(u32, 1) << @intCast(layout.bits));

    const result: u8 = switch (layout.bits) {
        1 => @intCast(sample * 255),
        2 => @intCast(sample * 85),
        4 => @intCast(sample * 17),
        8 => @intCast(sample),
        else => @intCast(sample >> 8),
    };

    if (sample == 0) assert(result == 0);

    return result;
}

const fixtures = [_]image.Fixture{
    image.fixture(.{ .extension = "tif", .stem = "tiff_raw" }),
    image.fixture(.{ .extension = "tif", .stem = "tiff_lzw" }),
    image.fixture(.{ .extension = "tif", .stem = "tiff_deflate" }),
    image.fixture(.{ .extension = "tif", .stem = "tiff_packbits" }),
    image.fixture(.{ .extension = "tif", .stem = "tiff_predictor" }),
    image.fixture(.{ .extension = "tif", .stem = "tiff_planar" }),
    image.fixture(.{ .extension = "tif", .stem = "tiff_tiled" }),
    image.fixture(.{ .extension = "tif", .stem = "tiff_gray" }),
    image.fixture(.{ .extension = "tif", .stem = "tiff_bilevel" }),
    image.fixture(.{ .extension = "tif", .stem = "tiff_palette" }),
    image.fixture(.{ .extension = "tif", .stem = "tiff_big" }),
    image.fixture(.{ .extension = "tif", .stem = "tiff_rgba" }),
};

test "tiff decodes every fixture to the pixels PIL decodes" {
    var pixels: [65536]u8 = undefined;
    var scratch: [131072]u8 align(image.alignment_bytes) = undefined;

    for (fixtures) |case| {
        try image.fixture_check(@This(), &case, &.{ .pixels = &pixels, .scratch = &scratch });
    }
}

test "tiff rejects a truncated directory" {
    try std.testing.expectError(error.ImageInvalid, header("II*\x00\x08\x00\x00\x00\x05\x00"));
}

const std = @import("std");

const image = @import("image.zig");

const Buffers = image.Buffers;
const Error = image.Error;
const assert = std.debug.assert;

pub const Layout = struct {
    group_count: u32,
    height: u32,
    width: u32,

    pub fn scratch_bytes(layout: *const Layout) u64 {
        assert(layout.width > 0);
        assert(layout.height > 0);

        const pixels = @as(u64, layout.width) * layout.height;
        const tiles = @as(u64, subsample(layout.width, 2)) * subsample(layout.height, 2);
        const groups = @as(u64, layout.group_count);
        const pool = groups * alphabet_total(cache_bits_limit) * 2;
        const result = image.size_aligned(pixels * 4) + 3 * image.size_aligned(tiles * 4) +
            image.size_aligned(palette_count_max * 4) +
            image.size_aligned(groups * @sizeOf(Group)) + image.size_aligned(pool);

        assert(result >= pixels * 4);

        return result;
    }
};

const Code = struct {
    counts: [16]u16,
    single: ?u16,
    symbols: []u16,

    fn decode(code: *const Code, reader: *BitReader) u16 {
        assert(code.symbols.len > 0);
        assert(reader.position <= reader.bytes.len * 8 + 64);

        if (code.single) |symbol| return symbol;

        var value: u32 = 0;
        var first: u32 = 0;
        var index: u32 = 0;

        for (1..16) |length| {
            value |= reader.bits(1);

            const count = code.counts[length];

            if (value < first + count) {
                const result = code.symbols[index + value - first];

                assert(result < code.symbols.len);

                return result;
            }

            index += count;
            first = (first + count) << 1;
            value <<= 1;
        }

        reader.invalid = true;

        return 0;
    }
};

const Group = struct {
    codes: [5]Code,
};

const BitReader = struct {
    bytes: []const u8,
    invalid: bool,
    position: u64,

    fn bits(reader: *BitReader, width: u6) u32 {
        assert(width <= 32);
        assert(reader.position <= std.math.maxInt(u64) - 64);

        if (width == 0) return 0;
        if (reader.invalid) return 0;

        const byte = reader.position >> 3;
        const shift: u6 = @intCast(reader.position & 7);

        var window: u64 = 0;

        for (0..5) |index| {
            const at = byte + index;
            const value: u64 = if (at < reader.bytes.len) reader.bytes[@intCast(at)] else 0;

            window |= value << @intCast(index * 8);
        }

        reader.position += width;

        if (reader.position > reader.bytes.len * 8) {
            reader.invalid = true;
            reader.position = reader.bytes.len * 8;
        }

        const mask = (@as(u64, 1) << width) - 1;
        const result: u32 = @intCast((window >> shift) & mask);

        assert(result <= mask);

        return result;
    }
};

const Transform = struct {
    bits: u5,
    data: []u32,
    kind: Kind,
    width: u32,

    const Kind = enum(u2) {
        predictor = 0,
        cross_color = 1,
        subtract_green = 2,
        color_indexing = 3,
    };
};

const Storage = struct {
    groups: []Group,
    pool: []u16,
};

const Size = struct {
    height: u32,
    width: u32,
};

const Local = struct {
    group: Group,
    pool: [3136]u16,
};

const alphabet_sizes = [5]u32{ 256 + 24, 256, 256, 256, 40 };
const code_length_order = [19]u8{
    17,
    18,
    0,
    1,
    2,
    3,
    4,
    5,
    16,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
};
const palette_count_max: u32 = 256;
const code_to_plane = [120]u8{
    0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1a, 0x26, 0x2a, 0x38, 0x05, 0x37,
    0x39, 0x15, 0x1b, 0x36, 0x3a, 0x25, 0x2b, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1c, 0x35, 0x3b,
    0x46, 0x4a, 0x24, 0x2c, 0x58, 0x45, 0x4b, 0x34, 0x3c, 0x03, 0x57, 0x59, 0x13, 0x1d, 0x56,
    0x5a, 0x23, 0x2d, 0x44, 0x4c, 0x55, 0x5b, 0x33, 0x3d, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1e,
    0x66, 0x6a, 0x22, 0x2e, 0x54, 0x5c, 0x43, 0x4d, 0x65, 0x6b, 0x32, 0x3e, 0x78, 0x01, 0x77,
    0x79, 0x53, 0x5d, 0x11, 0x1f, 0x64, 0x6c, 0x42, 0x4e, 0x76, 0x7a, 0x21, 0x2f, 0x75, 0x7b,
    0x31, 0x3f, 0x63, 0x6d, 0x52, 0x5e, 0x00, 0x74, 0x7c, 0x41, 0x4f, 0x10, 0x20, 0x62, 0x6e,
    0x30, 0x73, 0x7d, 0x51, 0x5f, 0x40, 0x72, 0x7e, 0x61, 0x6f, 0x50, 0x71, 0x7f, 0x60, 0x70,
};
const cache_bits_limit: u32 = 11;
const channel_shifts = [4]u5{ 24, 16, 8, 0 };

comptime {
    assert(alphabet_total(cache_bits_limit) == 3136);
    assert(code_to_plane.len == 120);
}

fn alphabet_total(cache_bits: u32) u32 {
    assert(cache_bits <= cache_bits_limit);
    assert(alphabet_sizes.len == 5);

    const cache: u32 = if (cache_bits == 0) 0 else @as(u32, 1) << @intCast(cache_bits);
    const result = 280 + 256 * 3 + 40 + cache;

    assert(result >= 1088);

    return result;
}

fn subsample(size: u32, bits: u5) u32 {
    assert(bits <= 9);
    assert(size <= 1 << 16);

    return (size + (@as(u32, 1) << bits) - 1) >> bits;
}

pub fn layout_of(bytes: []const u8) Error!Layout {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(code_to_plane.len == 120);

    var reader: BitReader = .{ .bytes = bytes, .invalid = false, .position = 0 };
    var layout: Layout = undefined;

    try header_read(&reader, &layout);

    var width = layout.width;

    for (0..4) |_| {
        if (reader.bits(1) == 0) break;

        width = try transform_skip(&reader, .{ .height = layout.height, .width = width });
    }

    _ = try cache_bits_read(&reader);

    layout.group_count = 1;

    if (reader.bits(1) == 1) {
        const bits: u5 = @intCast(reader.bits(3) + 2);

        const size: Size = .{
            .height = subsample(layout.height, bits),
            .width = subsample(width, bits),
        };

        layout.group_count = try groups_count(&reader, size);
    }

    if (reader.invalid) return error.ImageInvalid;

    assert(layout.group_count > 0);

    return layout;
}

fn transform_skip(reader: *BitReader, size: Size) Error!u32 {
    assert(size.width > 0);
    assert(size.height > 0);

    const kind: Transform.Kind = @fromBackingInt(@as(u2, @intCast(reader.bits(2))));

    var width = size.width;

    switch (kind) {
        .predictor, .cross_color => {
            const bits: u5 = @intCast(reader.bits(3) + 2);

            const tiles: Size = .{
                .height = subsample(size.height, bits),
                .width = subsample(size.width, bits),
            };

            try subimage_skip(reader, tiles);
        },
        .color_indexing => {
            const count = reader.bits(8) + 1;

            try subimage_skip(reader, .{ .height = 1, .width = count });

            width = subsample(size.width, indexing_bits(count));
        },
        .subtract_green => {},
    }

    assert(width <= size.width);

    return width;
}

fn header_read(reader: *BitReader, layout: *Layout) Error!void {
    assert(reader.position == 0);
    assert(reader.bytes.len <= image.encoded_bytes_max);

    if (reader.bytes.len < 5) return error.ImageInvalid;
    if (reader.bits(8) != 0x2f) return error.ImageInvalid;

    layout.width = reader.bits(14) + 1;
    layout.height = reader.bits(14) + 1;

    _ = reader.bits(1);

    if (reader.bits(3) != 0) return error.ImageInvalid;
}

fn indexing_bits(count: u32) u5 {
    assert(count >= 1);
    assert(count <= palette_count_max);

    if (count > 16) return 0;
    if (count > 4) return 1;
    if (count > 2) return 2;

    return 3;
}

fn cache_bits_read(reader: *BitReader) Error!u32 {
    assert(reader.position > 0);
    assert(cache_bits_limit == 11);

    if (reader.bits(1) == 0) return 0;

    const bits = reader.bits(4);

    if (bits < 1) return error.ImageInvalid;
    if (bits > cache_bits_limit) return error.ImageInvalid;

    return bits;
}

fn subimage_skip(reader: *BitReader, size: Size) Error!void {
    assert(size.width > 0);
    assert(size.height > 0);

    _ = try subimage_walk(reader, &.{ .pixels = null, .size = size });
}

fn groups_count(reader: *BitReader, size: Size) Error!u32 {
    assert(size.width > 0);
    assert(size.height > 0);

    const largest = try subimage_walk(reader, &.{ .pixels = null, .size = size });
    const result = largest + 1;

    assert(result > largest);

    return result;
}

fn subimage_read(reader: *BitReader, size: Size, pixels: []u32) Error!void {
    assert(pixels.len == @as(u64, size.width) * size.height);
    assert(size.width > 0);

    _ = try subimage_walk(reader, &.{ .pixels = pixels, .size = size });
}

const Subimage = struct {
    pixels: ?[]u32,
    size: Size,
};

fn subimage_walk(reader: *BitReader, subimage: *const Subimage) Error!u32 {
    assert(subimage.size.width > 0);
    assert(subimage.size.height > 0);

    var local: Local = undefined;

    const cache_bits = try cache_bits_read(reader);

    try group_read(reader, &local.group, &.{ .cache_bits = cache_bits, .pool = &local.pool });

    return pixels_walk(reader, &.{
        .cache_bits = cache_bits,
        .groups = (&local.group)[0..1],
        .meta = null,
        .pixels = subimage.pixels,
        .size = subimage.size,
    });
}

const GroupRead = struct {
    cache_bits: u32,
    pool: []u16,
};

fn group_read(reader: *BitReader, group: *Group, options: *const GroupRead) Error!void {
    assert(options.pool.len >= alphabet_total(options.cache_bits));
    assert(options.cache_bits <= cache_bits_limit);

    const cache: u32 = if (options.cache_bits == 0)
        0
    else
        @as(u32, 1) << @intCast(options.cache_bits);

    var offset: u32 = 0;

    for (&group.codes, alphabet_sizes, 0..) |*code, base, index| {
        const size = if (index == 0) base + cache else base;

        try code_read(reader, code, options.pool[offset..][0..size]);
        offset += size;
    }
}

fn code_read(reader: *BitReader, code: *Code, symbols: []u16) Error!void {
    assert(symbols.len > 0);
    assert(symbols.len <= 280 + 2048);

    var lengths_storage: [280 + 2048]u8 = undefined;

    const lengths = lengths_storage[0..symbols.len];

    @memset(lengths, 0);

    if (reader.bits(1) == 1) {
        const count = reader.bits(1) + 1;
        const width_first: u6 = if (reader.bits(1) == 0) 1 else 8;
        const symbol_first = reader.bits(width_first);

        if (symbol_first < lengths.len) lengths[symbol_first] = 1;

        if (count == 2) {
            const symbol_second = reader.bits(8);

            if (symbol_second < lengths.len) lengths[symbol_second] = 1;
        }
    } else {
        var repeat_lengths: [19]u8 = @splat(0);

        const count = reader.bits(4) + 4;

        for (code_length_order[0..count]) |symbol| {
            repeat_lengths[symbol] = @intCast(reader.bits(3));
        }

        try lengths_read(reader, &repeat_lengths, lengths);
    }

    if (reader.invalid) return error.ImageInvalid;

    try code_build(code, lengths, symbols);
}

fn lengths_read(reader: *BitReader, repeat_lengths: *const [19]u8, lengths: []u8) Error!void {
    assert(lengths.len > 0);
    assert(repeat_lengths.len == 19);

    var symbols: [19]u16 = undefined;
    var repeat_code: Code = undefined;

    try code_build(&repeat_code, repeat_lengths, &symbols);

    var remaining: u32 = @intCast(lengths.len);

    if (reader.bits(1) == 1) {
        const width: u6 = @intCast(2 + 2 * reader.bits(3));

        remaining = 2 + reader.bits(width);

        if (remaining > lengths.len) return error.ImageInvalid;
    }

    var symbol: u32 = 0;
    var previous: u8 = 8;

    for (0..lengths.len) |_| {
        if (symbol >= lengths.len) break;
        if (remaining == 0) break;

        remaining -= 1;

        const value = repeat_code.decode(reader);

        if (value < 16) {
            lengths[symbol] = @intCast(value);
            symbol += 1;

            if (value != 0) previous = @intCast(value);

            continue;
        }

        const slot = value - 16;

        const extra: u6 = switch (slot) {
            0 => 2,
            1 => 3,
            else => 7,
        };

        const offset: u32 = if (slot == 2) 11 else 3;
        const repeat = reader.bits(extra) + offset;

        if (symbol + repeat > lengths.len) return error.ImageInvalid;

        @memset(lengths[symbol..][0..repeat], if (value == 16) previous else 0);
        symbol += repeat;
    }
}

fn code_build(code: *Code, lengths: []const u8, symbols: []u16) Error!void {
    assert(lengths.len == symbols.len);
    assert(lengths.len > 0);

    code.counts = @splat(0);
    code.single = null;
    code.symbols = symbols;

    var nonzero: u32 = 0;
    var last: u16 = 0;

    for (lengths, 0..) |length, symbol| {
        if (length == 0) continue;
        if (length > 15) return error.ImageInvalid;

        code.counts[length] += 1;
        nonzero += 1;
        last = @intCast(symbol);
    }

    if (nonzero == 0) return error.ImageInvalid;

    if (nonzero == 1) {
        code.single = last;

        return;
    }

    var left: i32 = 1;

    for (code.counts[1..]) |count| {
        left = (left << 1) - count;

        if (left < 0) return error.ImageInvalid;
    }

    if (left != 0) return error.ImageInvalid;

    symbols_sort(code, lengths);
}

fn symbols_sort(code: *Code, lengths: []const u8) void {
    assert(lengths.len == code.symbols.len);
    assert(code.single == null);

    var offsets: [16]u32 = undefined;
    var total: u32 = 0;

    for (code.counts, 0..) |count, length| {
        offsets[length] = total;

        if (length > 0) total += count;
    }

    for (lengths, 0..) |length, symbol| {
        if (length == 0) continue;

        code.symbols[offsets[length]] = @intCast(symbol);
        offsets[length] += 1;
    }
}

const Walk = struct {
    cache_bits: u32,
    groups: []const Group,
    meta: ?Meta,
    pixels: ?[]u32,
    size: Size,
};

const Meta = struct {
    bits: u5,
    data: []const u32,
    width: u32,
};

const Cursor = struct {
    cache: [1 << cache_bits_limit]u32,
    largest: u32,
    position: u64,
    total: u64,
};

fn pixels_walk(reader: *BitReader, walk: *const Walk) Error!u32 {
    assert(walk.groups.len > 0);
    assert(walk.size.width > 0);

    var cursor: Cursor = .{
        .cache = @splat(0),
        .largest = 0,
        .position = 0,
        .total = @as(u64, walk.size.width) * walk.size.height,
    };

    for (0..@intCast(cursor.total)) |_| {
        if (cursor.position >= cursor.total) break;
        if (reader.invalid) return error.ImageInvalid;

        const produced = try symbol_walk(reader, walk, &cursor);

        if (walk.cache_bits > 0) cache_insert(walk, &cursor, produced);

        cursor.position += produced;
    }

    if (reader.invalid) return error.ImageInvalid;

    return cursor.largest;
}

fn symbol_walk(reader: *BitReader, walk: *const Walk, cursor: *Cursor) Error!u64 {
    assert(cursor.position < cursor.total);
    assert(walk.size.width > 0);

    const position: Position = .{
        .column = @intCast(cursor.position % walk.size.width),
        .row = @intCast(@divFloor(cursor.position, walk.size.width)),
    };

    const group = &walk.groups[group_index(walk, position)];
    const green = group.codes[0].decode(reader);

    if (green < 256) {
        const red: u32 = group.codes[1].decode(reader);
        const blue: u32 = group.codes[2].decode(reader);
        const alpha: u32 = group.codes[3].decode(reader);
        const value = (alpha << 24) | (red << 16) | (@as(u32, green) << 8) | blue;

        cursor.largest = @max(cursor.largest, (red << 8) | green);

        if (walk.pixels) |pixels| pixels[@intCast(cursor.position)] = value;

        return 1;
    }

    if (green < 280) {
        return copy_walk(reader, walk, &.{ .cursor = cursor, .group = group, .symbol = green });
    }

    if (walk.cache_bits == 0) return error.ImageInvalid;

    const key = green - 280;

    if (walk.pixels) |pixels| pixels[@intCast(cursor.position)] = cursor.cache[key];

    return 1;
}

const Copy = struct {
    cursor: *Cursor,
    group: *const Group,
    symbol: u16,
};

fn copy_walk(reader: *BitReader, walk: *const Walk, copy: *const Copy) Error!u64 {
    assert(copy.symbol >= 256);
    assert(copy.symbol < 280);
    assert(walk.size.width > 0);

    const cursor = copy.cursor;
    const length = prefix_value(reader, copy.symbol - 256);
    const distance_code = prefix_value(reader, copy.group.codes[4].decode(reader));
    const distance = plane_distance(.{ .code = distance_code, .width = walk.size.width });

    if (cursor.position < distance) return error.ImageInvalid;
    if (cursor.total - cursor.position < length) return error.ImageInvalid;

    if (walk.pixels) |pixels| {
        for (0..length) |offset| {
            const target = cursor.position + offset;

            pixels[@intCast(target)] = pixels[@intCast(target - distance)];
        }
    }

    assert(length > 0);

    return length;
}

fn cache_insert(walk: *const Walk, cursor: *Cursor, produced: u64) void {
    assert(walk.cache_bits > 0);
    assert(cursor.position + produced <= cursor.total);

    const pixels = walk.pixels orelse return;
    const shift: u5 = @intCast(32 - walk.cache_bits);

    for (0..produced) |offset| {
        const pixel = pixels[@intCast(cursor.position + offset)];

        cursor.cache[(0x1e35a7bd *% pixel) >> shift] = pixel;
    }
}

const Position = struct {
    column: u32,
    row: u32,
};

fn group_index(walk: *const Walk, position: Position) u32 {
    assert(position.column < 1 << 14);
    assert(position.row < 1 << 14);

    if (walk.meta) |present| assert(present.width > 0);

    const found = walk.meta orelse return 0;
    const index = (position.row >> found.bits) * found.width + (position.column >> found.bits);
    const result = (found.data[index] >> 8) & 0xffff;

    assert(result < walk.groups.len);

    return result;
}

fn prefix_value(reader: *BitReader, symbol: u32) u32 {
    assert(symbol < 40);
    assert(reader.position <= std.math.maxInt(u64) - 64);

    if (symbol < 4) {
        const small = symbol + 1;

        assert(small <= 4);

        return small;
    }

    const extra: u6 = @intCast((symbol - 2) >> 1);
    const offset = (2 + (symbol & 1)) << @intCast(extra);
    const result = offset + reader.bits(extra) + 1;

    assert(result > offset);

    return result;
}

const Distance = struct {
    code: u32,
    width: u32,
};

fn plane_distance(distance: Distance) u64 {
    assert(distance.width > 0);
    assert(distance.code > 0);

    if (distance.code > 120) {
        const linear: u64 = distance.code - 120;

        assert(linear >= 1);

        return linear;
    }

    const plane = code_to_plane[distance.code - 1];
    const offset_y: i64 = plane >> 4;
    const offset_x: i64 = 8 - @as(i64, plane & 15);
    const signed = offset_y * distance.width + offset_x;
    const result: u64 = if (signed >= 1) @intCast(signed) else 1;

    assert(result >= 1);

    return result;
}

pub fn decode(bytes: []const u8, layout: *const Layout, buffers: Buffers) Error!void {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(buffers.pixels.len == @as(u64, layout.width) * layout.height * 3);
    assert(buffers.scratch.len >= layout.scratch_bytes());

    var scratch: image.Scratch = .init(buffers.scratch);
    var reader: BitReader = .{ .bytes = bytes, .invalid = false, .position = 0 };
    var header_layout: Layout = undefined;

    try header_read(&reader, &header_layout);

    const pixels = try scratch.take(u32, @as(u64, layout.width) * layout.height);
    const tiles = @as(u64, subsample(layout.width, 2)) * subsample(layout.height, 2);

    const transform_storage = [3][]u32{
        try scratch.take(u32, tiles),
        try scratch.take(u32, tiles),
        try scratch.take(u32, palette_count_max),
    };

    const meta_storage = try scratch.take(u32, tiles);
    const pool_count = @as(u64, layout.group_count) * alphabet_total(cache_bits_limit);

    const storage: Storage = .{
        .groups = try scratch.take(Group, layout.group_count),
        .pool = try scratch.take(u16, pool_count),
    };

    var transforms: [4]Transform = undefined;

    const transform_read_options: TransformRead = .{
        .height = layout.height,
        .storage = transform_storage,
        .width = layout.width,
    };

    const transform_count = try transforms_read(&reader, &transform_read_options, &transforms);
    const width = width_coded(layout.width, transforms[0..transform_count]);

    try image_read(&reader, &.{
        .meta_storage = meta_storage,
        .pixels = pixels[0 .. @as(u64, width) * layout.height],
        .size = .{ .height = layout.height, .width = width },
        .storage = storage,
    });

    var index = transform_count;

    for (0..transform_count) |_| {
        index -= 1;
        transform_apply(&transforms[index], pixels, layout.height);
    }

    for (pixels, 0..) |pixel, position| {
        buffers.pixels[position * 3 + 0] = @truncate(pixel >> 16);
        buffers.pixels[position * 3 + 1] = @truncate(pixel >> 8);
        buffers.pixels[position * 3 + 2] = @truncate(pixel);
    }
}

fn transforms_read(
    reader: *BitReader,
    options: *const TransformRead,
    transforms: *[4]Transform,
) Error!u32 {
    assert(options.width > 0);
    assert(transforms.len == 4);

    var count: u32 = 0;
    var width = options.width;

    for (0..4) |_| {
        if (reader.bits(1) == 0) break;

        const transform = &transforms[count];

        try transform_read(reader, transform, &.{
            .height = options.height,
            .storage = options.storage,
            .width = width,
        });

        for (transforms[0..count]) |previous| {
            if (previous.kind == transform.kind) return error.ImageInvalid;
        }

        count += 1;

        if (transform.kind == .color_indexing) width = subsample(width, transform.bits);
    }

    assert(count <= 4);

    return count;
}

fn width_coded(width: u32, transforms: []const Transform) u32 {
    assert(width > 0);
    assert(transforms.len <= 4);

    var result = width;

    for (transforms) |transform| {
        if (transform.kind == .color_indexing) result = subsample(result, transform.bits);
    }

    assert(result <= width);

    return result;
}

const TransformRead = struct {
    height: u32,
    storage: [3][]u32,
    width: u32,
};

fn transform_read(
    reader: *BitReader,
    transform: *Transform,
    options: *const TransformRead,
) Error!void {
    assert(options.width > 0);
    assert(options.height > 0);

    transform.kind = @fromBackingInt(@as(u2, @intCast(reader.bits(2))));
    transform.width = options.width;
    transform.bits = 0;
    transform.data = &.{};

    switch (transform.kind) {
        .predictor, .cross_color => {
            transform.bits = @intCast(reader.bits(3) + 2);

            const size: Size = .{
                .height = subsample(options.height, transform.bits),
                .width = subsample(options.width, transform.bits),
            };

            const slot: u32 = if (transform.kind == .predictor) 0 else 1;

            transform.data = options.storage[slot][0 .. @as(u64, size.width) * size.height];

            try subimage_read(reader, size, transform.data);
        },
        .color_indexing => {
            const count = reader.bits(8) + 1;

            transform.bits = indexing_bits(count);
            transform.data = options.storage[2][0..palette_count_max];

            try subimage_read(reader, .{ .height = 1, .width = count }, transform.data[0..count]);

            for (1..count) |index| {
                const pair = [2]u32{ transform.data[index], transform.data[index - 1] };

                transform.data[index] = pixels_add(&pair);
            }

            @memset(transform.data[count..], 0);
        },
        .subtract_green => {},
    }
}

const ImageRead = struct {
    meta_storage: []u32,
    pixels: []u32,
    size: Size,
    storage: Storage,
};

fn image_read(reader: *BitReader, options: *const ImageRead) Error!void {
    assert(options.pixels.len == @as(u64, options.size.width) * options.size.height);
    assert(options.storage.groups.len > 0);

    const cache_bits = try cache_bits_read(reader);

    var meta: ?Meta = null;
    var group_count: u32 = 1;

    if (reader.bits(1) == 1) {
        const bits: u5 = @intCast(reader.bits(3) + 2);

        const size: Size = .{
            .height = subsample(options.size.height, bits),
            .width = subsample(options.size.width, bits),
        };

        const data = options.meta_storage[0 .. @as(u64, size.width) * size.height];

        try subimage_read(reader, size, data);

        for (data) |pixel| group_count = @max(group_count, ((pixel >> 8) & 0xffff) + 1);

        meta = .{ .bits = bits, .data = data, .width = size.width };
    }

    if (group_count > options.storage.groups.len) return error.ImageInvalid;

    const stride = alphabet_total(cache_bits_limit);

    for (options.storage.groups[0..group_count], 0..) |*group, index| {
        const pool = options.storage.pool[index * stride ..][0..stride];

        try group_read(reader, group, &.{ .cache_bits = cache_bits, .pool = pool });
    }

    _ = try pixels_walk(reader, &.{
        .cache_bits = cache_bits,
        .groups = options.storage.groups[0..group_count],
        .meta = meta,
        .pixels = options.pixels,
        .size = options.size,
    });
}

fn pixels_add(operands: []const u32) u32 {
    assert(operands.len == 2);
    assert(@sizeOf(u32) == 4);

    const alpha_green = (operands[0] & 0xff00ff00) +% (operands[1] & 0xff00ff00);
    const red_blue = (operands[0] & 0x00ff00ff) +% (operands[1] & 0x00ff00ff);
    const result = (alpha_green & 0xff00ff00) | (red_blue & 0x00ff00ff);

    assert(result & 0xff == (operands[0] +% operands[1]) & 0xff);

    return result;
}

fn transform_apply(transform: *const Transform, pixels: []u32, height: u32) void {
    assert(transform.width > 0);
    assert(height > 0);
    assert(pixels.len >= @as(u64, transform.width) * height);

    switch (transform.kind) {
        .subtract_green => for (pixels[0 .. @as(u64, transform.width) * height]) |*pixel| {
            const green = (pixel.* >> 8) & 0xff;
            const red_blue = ((pixel.* & 0x00ff00ff) + ((green << 16) | green)) & 0x00ff00ff;

            pixel.* = (pixel.* & 0xff00ff00) | red_blue;
        },
        .predictor => predictor_apply(transform, pixels, height),
        .cross_color => cross_color_apply(transform, pixels, height),
        .color_indexing => indexing_apply(transform, pixels, height),
    }
}

fn predictor_apply(transform: *const Transform, pixels: []u32, height: u32) void {
    assert(transform.kind == .predictor);
    assert(pixels.len >= @as(u64, transform.width) * height);

    const width = transform.width;
    const tiles_across = subsample(width, transform.bits);

    pixels[0] = pixels_add(&.{ pixels[0], 0xff000000 });

    for (1..width) |column| pixels[column] = pixels_add(&.{ pixels[column], pixels[column - 1] });

    for (1..height) |row| {
        const line = row * width;
        const tiles = transform.data[(row >> transform.bits) * tiles_across ..];

        pixels[line] = pixels_add(&.{ pixels[line], pixels[line - width] });

        for (1..width) |column| {
            const mode = (tiles[column >> transform.bits] >> 8) & 15;
            const index = line + column;

            const neighbors = [4]u32{
                pixels[index - 1],
                pixels[index - width],
                pixels[index - width - 1],
                pixels[index - width + 1],
            };

            pixels[index] = pixels_add(&.{ pixels[index], predict(mode, &neighbors) });
        }
    }
}

fn predict(mode: u32, neighbors: []const u32) u32 {
    assert(mode < 16);
    assert(neighbors.len == 4);

    const left = neighbors[0];
    const top = neighbors[1];
    const top_left = neighbors[2];
    const top_right = neighbors[3];

    return switch (mode) {
        1 => left,
        2 => top,
        3 => top_right,
        4 => top_left,
        5 => average2(&.{ average2(&.{ left, top_right }), top }),
        6 => average2(&.{ left, top_left }),
        7 => average2(&.{ left, top }),
        8 => average2(&.{ top_left, top }),
        9 => average2(&.{ top, top_right }),
        10 => average2(&.{ average2(&.{ left, top_left }), average2(&.{ top, top_right }) }),
        11 => select(&.{ top, left, top_left }),
        12 => clamped_full(&.{ left, top, top_left }),
        13 => clamped_half(&.{ average2(&.{ left, top }), top_left }),
        else => 0xff000000,
    };
}

fn average2(operands: []const u32) u32 {
    assert(operands.len == 2);
    assert(@sizeOf(u32) == 4);

    const first = operands[0];
    const second = operands[1];
    const result = (((first ^ second) & 0xfefefefe) >> 1) + (first & second);

    assert(result & 0xff <= @max(first & 0xff, second & 0xff));

    return result;
}

fn channels_of(operands: []const u32, index: u32) [4]i32 {
    assert(index < operands.len);
    assert(channel_shifts.len == 4);

    var result: [4]i32 = undefined;

    for (&result, channel_shifts) |*target, shift| {
        target.* = @intCast((operands[index] >> shift) & 0xff);
    }

    return result;
}

fn select(operands: []const u32) u32 {
    assert(operands.len == 3);
    assert(channel_shifts.len == 4);

    const top = channels_of(operands, 0);
    const left = channels_of(operands, 1);
    const top_left = channels_of(operands, 2);

    var difference: i32 = 0;

    for (top, left, top_left) |value_top, value_left, value_corner| {
        const distance_left: i32 = @intCast(@abs(value_left - value_corner));
        const distance_top: i32 = @intCast(@abs(value_top - value_corner));

        difference += distance_left - distance_top;
    }

    return if (difference <= 0) operands[0] else operands[1];
}

fn clip(value: i32) u32 {
    assert(value > -1024);
    assert(value < 1024);

    return @intCast(std.math.clamp(value, 0, 255));
}

fn clamped_full(operands: []const u32) u32 {
    assert(operands.len == 3);
    assert(channel_shifts.len == 4);

    const first = channels_of(operands, 0);
    const second = channels_of(operands, 1);
    const third = channels_of(operands, 2);

    var result: u32 = 0;

    for (first, second, third, channel_shifts) |value_first, value_second, value_third, shift| {
        result |= clip(value_first + value_second - value_third) << shift;
    }

    if (operands[1] == operands[2]) assert(result == operands[0]);

    return result;
}

fn clamped_half(operands: []const u32) u32 {
    assert(operands.len == 2);
    assert(channel_shifts.len == 4);

    const average = channels_of(operands, 0);
    const third = channels_of(operands, 1);

    var result: u32 = 0;

    for (average, third, channel_shifts) |base, value_third, shift| {
        result |= clip(base + @divTrunc(base - value_third, 2)) << shift;
    }

    if (operands[0] == operands[1]) assert(result == operands[0]);

    return result;
}

fn cross_color_apply(transform: *const Transform, pixels: []u32, height: u32) void {
    assert(transform.kind == .cross_color);
    assert(pixels.len >= @as(u64, transform.width) * height);

    const width = transform.width;
    const tiles_across = subsample(width, transform.bits);

    for (0..height) |row| {
        const tiles = transform.data[(row >> transform.bits) * tiles_across ..];

        for (0..width) |column| {
            const index = row * width + column;

            pixels[index] = color_inverse(.{
                .argb = pixels[index],
                .tile = tiles[column >> transform.bits],
            });
        }
    }
}

fn signed_byte(value: u32) i32 {
    assert(@sizeOf(u32) == 4);
    assert(value >> 31 <= 1);

    const result: i32 = @as(i8, @bitCast(@as(u8, @truncate(value))));

    assert(result >= -128);

    return result;
}

const ColorPixel = struct {
    argb: u32,
    tile: u32,
};

fn color_inverse(color: ColorPixel) u32 {
    assert(color.argb >> 24 <= 255);
    assert(color.tile >> 24 <= 255);

    const argb = color.argb;
    const tile = color.tile;

    const green = signed_byte(argb >> 8);
    const green_to_red = signed_byte(tile);
    const green_to_blue = signed_byte(tile >> 8);
    const red_to_blue = signed_byte(tile >> 16);
    const red_base: i32 = @intCast((argb >> 16) & 0xff);
    const red: i32 = (red_base + ((green_to_red * green) >> 5)) & 0xff;
    const red_signed = signed_byte(@intCast(red));
    const blue_base: i32 = @intCast(argb & 0xff);
    const blue_delta = ((green_to_blue * green) >> 5) + ((red_to_blue * red_signed) >> 5);
    const blue = (blue_base + blue_delta) & 0xff;
    const channels = (@as(u32, @intCast(red)) << 16) | @as(u32, @intCast(blue));
    const result = (argb & 0xff00ff00) | channels;

    assert(result & 0xff00ff00 == argb & 0xff00ff00);

    return result;
}

fn indexing_apply(transform: *const Transform, pixels: []u32, height: u32) void {
    assert(transform.kind == .color_indexing);
    assert(transform.data.len == palette_count_max);
    assert(pixels.len >= @as(u64, transform.width) * height);

    const width = transform.width;
    const packed_width = subsample(width, transform.bits);
    const bits_per_pixel: u5 = @intCast(@as(u32, 8) >> transform.bits);
    const per_byte = @as(u32, 1) << transform.bits;
    const mask = (@as(u32, 1) << bits_per_pixel) - 1;

    var row = height;

    for (0..height) |_| {
        row -= 1;

        var column = width;

        for (0..width) |_| {
            column -= 1;

            const source = pixels[row * packed_width + @divFloor(column, per_byte)];
            const green = (source >> 8) & 0xff;
            const shift: u5 = @intCast((column % per_byte) * bits_per_pixel);
            const index = (green >> shift) & mask;

            pixels[row * width + column] = transform.data[index];
        }
    }
}

test "plane distance maps the nearest neighbours" {
    try std.testing.expectEqual(@as(u64, 16), plane_distance(.{ .code = 1, .width = 16 }));
    try std.testing.expectEqual(@as(u64, 1), plane_distance(.{ .code = 2, .width = 16 }));
    try std.testing.expectEqual(@as(u64, 5), plane_distance(.{ .code = 125, .width = 16 }));
}

test "average rounds each channel down" {
    try std.testing.expectEqual(@as(u32, 0x7f01_0080), average2(&.{ 0xff02_0001, 0x0001_00ff }));
}

const std = @import("std");

const image = @import("image.zig");
const predict = @import("vp8_predict.zig");
const tables = @import("webp_tables.zig");

const Edges = predict.Edges;
const Error = image.Error;
const Mode = predict.Mode;
const assert = std.debug.assert;

pub const Frame = struct {
    height: u32,
    macroblocks_across: u32,
    macroblocks_down: u32,
    partition_first: []const u8,
    partitions_rest: []const u8,
    width: u32,

    pub fn luma_stride(frame: *const Frame) u32 {
        assert(frame.macroblocks_across > 0);
        assert(frame.macroblocks_down > 0);

        const result = frame.macroblocks_across * 16;

        assert(result >= frame.width);

        return result;
    }

    pub fn chroma_stride(frame: *const Frame) u32 {
        assert(frame.macroblocks_across > 0);
        assert(frame.macroblocks_down > 0);

        const result = frame.macroblocks_across * 8;

        assert(result * 2 >= frame.width);

        return result;
    }

    pub fn macroblock_count(frame: *const Frame) u64 {
        assert(frame.macroblocks_across > 0);
        assert(frame.macroblocks_down > 0);

        return @as(u64, frame.macroblocks_across) * frame.macroblocks_down;
    }

    pub fn scratch_bytes(frame: *const Frame) u64 {
        assert(frame.width > 0);
        assert(frame.height > 0);

        const luma = frame.macroblock_count() * 256;
        const chroma = frame.macroblock_count() * 64;
        const across = @as(u64, frame.macroblocks_across);
        const result = image.size_aligned(luma) + 2 * image.size_aligned(chroma) +
            image.size_aligned(frame.macroblock_count() * @sizeOf(Filter)) +
            image.size_aligned(across * 4) + image.size_aligned(across * @sizeOf(Context));

        assert(result >= luma + 2 * chroma);

        return result;
    }
};

pub const Planes = struct {
    chroma_blue: []u8,
    chroma_red: []u8,
    luma: []u8,
};

const BoolDecoder = struct {
    bit_count: u32,
    bytes: []const u8,
    position: u64,
    range: u32,
    value: u32,

    fn init(bytes: []const u8) BoolDecoder {
        assert(bytes.len <= image.encoded_bytes_max);
        assert(bytes.len < 1 << 32);

        const first: u32 = if (bytes.len > 0) bytes[0] else 0;
        const second: u32 = if (bytes.len > 1) bytes[1] else 0;

        return .{
            .bit_count = 0,
            .bytes = bytes,
            .position = 2,
            .range = 255,
            .value = (first << 8) | second,
        };
    }

    fn bit(decoder: *BoolDecoder, probability: u8) u1 {
        assert(decoder.range >= 128);
        assert(decoder.range <= 255);
        assert(@as(u32, probability) * decoder.range < 1 << 16);

        const split = 1 + (((decoder.range - 1) * probability) >> 8);
        const threshold = split << 8;

        var result: u1 = 0;

        if (decoder.value >= threshold) {
            result = 1;
            decoder.range -= split;
            decoder.value -= threshold;
        } else {
            decoder.range = split;
        }

        for (0..8) |_| {
            if (decoder.range >= 128) break;

            decoder.value <<= 1;
            decoder.range <<= 1;
            decoder.bit_count += 1;

            if (decoder.bit_count == 8) {
                decoder.bit_count = 0;

                if (decoder.position < decoder.bytes.len) {
                    decoder.value |= decoder.bytes[@intCast(decoder.position)];
                }

                decoder.position += 1;
            }
        }

        return result;
    }

    fn literal(decoder: *BoolDecoder, width: u5) u32 {
        assert(width <= 16);
        assert(decoder.range >= 128);

        var result: u32 = 0;

        for (0..width) |_| result = (result << 1) | decoder.bit(128);

        assert(result < @as(u32, 1) << width);

        return result;
    }

    fn signed(decoder: *BoolDecoder, width: u5) i32 {
        assert(width <= 16);
        assert(width > 0);

        const magnitude: i32 = @intCast(decoder.literal(width));
        const result = if (decoder.bit(128) == 1) -magnitude else magnitude;

        assert(@abs(result) < @as(u32, 1) << width);

        return result;
    }

    fn optional_signed(decoder: *BoolDecoder, width: u5) i32 {
        assert(width <= 16);
        assert(width > 0);

        if (decoder.bit(128) == 0) return 0;

        return decoder.signed(width);
    }
};

const Segmentation = struct {
    absolute: bool,
    enabled: bool,
    filter_levels: [4]i32,
    map_update: bool,
    probabilities: [3]u8,
    quantizers: [4]i32,
};

const FilterHeader = struct {
    deltas_mode: [4]i32,
    deltas_reference: [4]i32,
    deltas_enabled: bool,
    level: u32,
    sharpness: u32,
    simple: bool,
};

const Quantizer = struct {
    chroma: [2]i32,
    luma: [2]i32,
    luma_second: [2]i32,
};

const Header = struct {
    filter: FilterHeader,
    probabilities: [4][8][3][11]u8,
    quantizers: [4]Quantizer,
    segmentation: Segmentation,
    skip_probability: ?u8,
};

const Filter = struct {
    hev_threshold: u8,
    inner: bool,
    interior_limit: u8,
    limit: u8,
};

const Context = struct {
    chroma_blue: [2]u1,
    chroma_red: [2]u1,
    second_order: u1,
    luma: [4]u1,
};

const Macroblock = struct {
    coefficients: [24][16]i16,
    luma_mode: Mode,
    nonzero: bool,
    chroma_mode: Mode,
    segment: u2,
    skip: bool,
    split: bool,
    subblock_modes: [16]Mode,
};

const Position = struct {
    column: u32,
    row: u32,
};

const zigzag = [16]u8{ 0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15 };
const bands = [17]u8{ 0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0 };
const category_probabilities = [4][]const u8{
    &.{ 173, 148, 140 },
    &.{ 176, 155, 140, 135 },
    &.{ 180, 157, 141, 134, 130 },
    &.{ 254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129 },
};
const direct_table = [128]u8{
    4,   5,   6,   7,   8,   9,   10,  10,  11,  12,  13,  14,  15,  16,  17,  17,
    18,  19,  20,  20,  21,  21,  22,  22,  23,  23,  24,  25,  25,  26,  27,  28,
    29,  30,  31,  32,  33,  34,  35,  36,  37,  37,  38,  39,  40,  41,  42,  43,
    44,  45,  46,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,
    59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,
    75,  76,  76,  77,  78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,
    91,  93,  95,  96,  98,  100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118,
    122, 124, 126, 128, 130, 132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157,
};
const alternating_table = [128]u16{
    4,   5,   6,   7,   8,   9,   10,  11,  12,  13,  14,  15,  16,  17,  18,  19,
    20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,  32,  33,  34,  35,
    36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,
    52,  53,  54,  55,  56,  57,  58,  60,  62,  64,  66,  68,  70,  72,  74,  76,
    78,  80,  82,  84,  86,  88,  90,  92,  94,  96,  98,  100, 102, 104, 106, 108,
    110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140, 143, 146, 149, 152,
    155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205, 209,
    213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
};

pub fn frame_of(bytes: []const u8) Error!Frame {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(zigzag.len == 16);

    if (bytes.len < 10) return error.ImageInvalid;

    const tag = @as(u32, bytes[0]) | (@as(u32, bytes[1]) << 8) | (@as(u32, bytes[2]) << 16);

    if (tag & 1 != 0) return error.ImageUnsupported;
    if ((tag >> 1) & 7 > 3) return error.ImageInvalid;
    if ((tag >> 4) & 1 == 0) return error.ImageUnsupported;
    if (!std.mem.eql(u8, bytes[3..6], "\x9d\x01\x2a")) return error.ImageInvalid;

    const width = std.mem.readInt(u16, bytes[6..8], .little) & 0x3fff;
    const height = std.mem.readInt(u16, bytes[8..10], .little) & 0x3fff;
    const size_first = tag >> 5;

    if (width == 0) return error.ImageInvalid;
    if (height == 0) return error.ImageInvalid;
    if (10 + @as(u64, size_first) > bytes.len) return error.ImageInvalid;

    return .{
        .height = height,
        .macroblocks_across = (@as(u32, width) + 15) >> 4,
        .macroblocks_down = (@as(u32, height) + 15) >> 4,
        .partition_first = bytes[10..][0..size_first],
        .partitions_rest = bytes[10 + size_first ..],
        .width = width,
    };
}

pub fn decode(frame: *const Frame, scratch_bytes: []u8) Error!Planes {
    assert(scratch_bytes.len >= frame.scratch_bytes());
    assert(frame.width > 0);

    var scratch: image.Scratch = .init(scratch_bytes);

    const planes: Planes = .{
        .luma = try scratch.take(u8, frame.macroblock_count() * 256),
        .chroma_blue = try scratch.take(u8, frame.macroblock_count() * 64),
        .chroma_red = try scratch.take(u8, frame.macroblock_count() * 64),
    };

    const filters = try scratch.take(Filter, frame.macroblock_count());

    const state: RowState = .{
        .contexts_top = try scratch.take(Context, frame.macroblocks_across),
        .filters = filters,
        .modes_top = try scratch.take(Mode, @as(u64, frame.macroblocks_across) * 4),
        .planes = &planes,
    };

    var decoder: BoolDecoder = .init(frame.partition_first);
    var header: Header = undefined;
    var partitions_storage: [8]BoolDecoder = undefined;

    header_read(&decoder, &header);

    const partitions = try partitions_split(&decoder, frame.partitions_rest, &partitions_storage);

    quantizers_read(&decoder, &header);
    probabilities_read(&decoder, &header);

    @memset(state.modes_top, .average);
    @memset(state.contexts_top, std.mem.zeroes(Context));

    const strengths = filter_strengths_of(&header);

    for (0..frame.macroblocks_down) |row| {
        const tokens = &partitions[row & (partitions.len - 1)];

        row_decode(frame, &state, &.{
            .decoder = &decoder,
            .header = &header,
            .row = @intCast(row),
            .strengths = &strengths,
            .tokens = tokens,
        });
    }

    if (header.filter.level > 0) {
        frame_filter(frame, &planes, &.{ .filters = filters, .simple = header.filter.simple });
    }

    return planes;
}

const RowState = struct {
    contexts_top: []Context,
    filters: []Filter,
    modes_top: []Mode,
    planes: *const Planes,
};

const RowDecode = struct {
    decoder: *BoolDecoder,
    header: *const Header,
    row: u32,
    strengths: *const FilterStrengths,
    tokens: *BoolDecoder,
};

fn row_decode(frame: *const Frame, state: *const RowState, options: *const RowDecode) void {
    assert(options.row < frame.macroblocks_down);
    assert(state.contexts_top.len == frame.macroblocks_across);

    var modes_left: [4]Mode = @splat(.average);
    var context_left = std.mem.zeroes(Context);

    for (0..frame.macroblocks_across) |column| {
        var macroblock: Macroblock = undefined;

        const position: Position = .{ .column = @intCast(column), .row = options.row };
        const index = @as(u64, options.row) * frame.macroblocks_across + column;

        modes_read(options.decoder, options.header, &macroblock, .{
            .left = &modes_left,
            .top = state.modes_top[column * 4 ..][0..4],
        });

        residuals_read(options.tokens, options.header, &macroblock, .{
            .left = &context_left,
            .top = &state.contexts_top[column],
        });

        state.filters[@intCast(index)] = filter_of(options.strengths, &macroblock);

        reconstruct(frame, state.planes, &macroblock, position);
    }
}

fn header_read(decoder: *BoolDecoder, header: *Header) void {
    assert(decoder.position == 2);
    assert(decoder.range == 255);

    _ = decoder.bit(128);
    _ = decoder.bit(128);

    const segmentation = &header.segmentation;

    segmentation.* = .{
        .absolute = true,
        .enabled = decoder.bit(128) == 1,
        .filter_levels = @splat(0),
        .map_update = false,
        .probabilities = @splat(255),
        .quantizers = @splat(0),
    };

    if (segmentation.enabled) {
        segmentation.map_update = decoder.bit(128) == 1;

        if (decoder.bit(128) == 1) {
            segmentation.absolute = decoder.bit(128) == 1;

            for (&segmentation.quantizers) |*quantizer| quantizer.* = decoder.optional_signed(7);
            for (&segmentation.filter_levels) |*level| level.* = decoder.optional_signed(6);
        }

        if (segmentation.map_update) {
            for (&segmentation.probabilities) |*probability| {
                probability.* = if (decoder.bit(128) == 1) @intCast(decoder.literal(8)) else 255;
            }
        }
    }

    const filter = &header.filter;

    filter.simple = decoder.bit(128) == 1;
    filter.level = decoder.literal(6);
    filter.sharpness = decoder.literal(3);
    filter.deltas_enabled = decoder.bit(128) == 1;
    filter.deltas_mode = @splat(0);
    filter.deltas_reference = @splat(0);

    if (filter.deltas_enabled) {
        if (decoder.bit(128) == 1) {
            for (&filter.deltas_reference) |*delta| {
                if (decoder.bit(128) == 1) delta.* = decoder.signed(6);
            }

            for (&filter.deltas_mode) |*delta| {
                if (decoder.bit(128) == 1) delta.* = decoder.signed(6);
            }
        }
    }
}

fn partitions_split(
    decoder: *BoolDecoder,
    bytes: []const u8,
    storage: *[8]BoolDecoder,
) Error![]BoolDecoder {
    assert(storage.len == 8);
    assert(bytes.len <= image.encoded_bytes_max);

    const count = @as(u32, 1) << @intCast(decoder.literal(2));
    const sizes_bytes = 3 * @as(u64, count - 1);

    if (bytes.len < sizes_bytes) return error.ImageInvalid;

    var start = sizes_bytes;

    for (0..count) |index| {
        var size = bytes.len - start;

        if (index + 1 < count) {
            const declared: u64 = std.mem.readInt(u24, bytes[index * 3 ..][0..3], .little);

            size = @min(declared, size);
        }

        storage[index] = .init(bytes[@intCast(start)..][0..@intCast(size)]);
        start += size;
    }

    if (storage[count - 1].bytes.len == 0) return error.ImageInvalid;

    return storage[0..count];
}

fn quantizers_read(decoder: *BoolDecoder, header: *Header) void {
    assert(decoder.range >= 128);
    assert(header.quantizers.len == 4);

    const base: i32 = @intCast(decoder.literal(7));
    const luma_direct = decoder.optional_signed(4);
    const second_direct = decoder.optional_signed(4);
    const second_alternating = decoder.optional_signed(4);
    const chroma_direct = decoder.optional_signed(4);
    const chroma_alternating = decoder.optional_signed(4);

    for (&header.quantizers, 0..) |*quantizer, segment| {
        var level = base;

        if (header.segmentation.enabled) {
            level = header.segmentation.quantizers[segment];

            if (!header.segmentation.absolute) level += base;
        }

        const second_alternating_base = alternating_of(.{
            .maximum = 127,
            .value = level + second_alternating,
        });

        const second_alternating_value = (second_alternating_base * 101581) >> 16;

        quantizer.* = .{
            .chroma = .{
                direct_of(.{ .maximum = 117, .value = level + chroma_direct }),
                alternating_of(.{ .maximum = 127, .value = level + chroma_alternating }),
            },
            .luma = .{
                direct_of(.{ .maximum = 127, .value = level + luma_direct }),
                alternating_of(.{ .maximum = 127, .value = level }),
            },
            .luma_second = .{
                direct_of(.{ .maximum = 127, .value = level + second_direct }) * 2,
                @max(second_alternating_value, 8),
            },
        };
    }
}

const Clamp = struct {
    maximum: i32,
    value: i32,
};

fn direct_of(clamp: Clamp) i32 {
    assert(clamp.maximum <= 127);
    assert(clamp.value < 1 << 16);

    const result: i32 = direct_table[index_clamped(clamp)];

    assert(result >= 4);

    return result;
}

fn alternating_of(clamp: Clamp) i32 {
    assert(clamp.maximum <= 127);
    assert(clamp.value < 1 << 16);

    const result: i32 = alternating_table[index_clamped(clamp)];

    assert(result >= 4);

    return result;
}

fn index_clamped(clamp: Clamp) u32 {
    assert(clamp.maximum <= 127);
    assert(clamp.maximum > 0);
    assert(clamp.value < 1 << 16);

    const result: u32 = @intCast(std.math.clamp(clamp.value, 0, clamp.maximum));

    assert(result <= 127);

    return result;
}

fn probabilities_read(decoder: *BoolDecoder, header: *Header) void {
    assert(decoder.range >= 128);
    assert(header.probabilities.len == 4);

    _ = decoder.bit(128);

    for (0..4) |kind| {
        for (0..8) |band| {
            for (0..3) |context| {
                const updates = &tables.coefficient_probabilities_update[kind][band][context];
                const defaults = &tables.coefficient_probabilities_default[kind][band][context];
                const target = &header.probabilities[kind][band][context];

                for (target, updates, defaults) |*probability, update, default| {
                    probability.* = if (decoder.bit(update) == 1)
                        @intCast(decoder.literal(8))
                    else
                        default;
                }
            }
        }
    }

    header.skip_probability = null;

    if (decoder.bit(128) == 1) header.skip_probability = @intCast(decoder.literal(8));
}

const ModeContext = struct {
    left: *[4]Mode,
    top: *[4]Mode,
};

fn modes_read(
    decoder: *BoolDecoder,
    header: *const Header,
    macroblock: *Macroblock,
    context: ModeContext,
) void {
    assert(decoder.range >= 128);
    assert(context.top.len == 4);

    macroblock.segment = 0;

    if (header.segmentation.map_update) {
        const probabilities = header.segmentation.probabilities;

        macroblock.segment = if (decoder.bit(probabilities[0]) == 0)
            decoder.bit(probabilities[1])
        else
            @as(u2, decoder.bit(probabilities[2])) + 2;
    }

    macroblock.skip = false;

    if (header.skip_probability) |probability| macroblock.skip = decoder.bit(probability) == 1;

    macroblock.split = decoder.bit(145) == 0;

    if (macroblock.split) {
        for (0..4) |row| {
            for (0..4) |column| {
                const above = @backingInt(context.top[column]);
                const before = @backingInt(context.left[row]);
                const probabilities = &tables.subblock_mode_probabilities[above][before];
                const mode = subblock_mode_read(decoder, probabilities);

                context.top[column] = mode;
                context.left[row] = mode;
                macroblock.subblock_modes[row * 4 + column] = mode;
            }
        }
    } else {
        const mode: Mode = if (decoder.bit(156) == 1)
            (if (decoder.bit(128) == 1) .true_motion else .horizontal)
        else
            (if (decoder.bit(163) == 1) .vertical else .average);

        macroblock.luma_mode = mode;
        @memset(context.top, mode);
        @memset(context.left, mode);
    }

    macroblock.chroma_mode = if (decoder.bit(142) == 0)
        .average
    else if (decoder.bit(114) == 0)
        .vertical
    else if (decoder.bit(183) == 1)
        .true_motion
    else
        .horizontal;
}

fn subblock_mode_read(decoder: *BoolDecoder, probabilities: *const [9]u8) Mode {
    assert(decoder.range >= 128);
    assert(probabilities.len == 9);

    if (decoder.bit(probabilities[0]) == 0) return .average;
    if (decoder.bit(probabilities[1]) == 0) return .true_motion;
    if (decoder.bit(probabilities[2]) == 0) return .vertical;

    if (decoder.bit(probabilities[3]) == 0) {
        if (decoder.bit(probabilities[4]) == 0) return .horizontal;
        if (decoder.bit(probabilities[5]) == 0) return .down_right;

        return .vertical_right;
    }

    if (decoder.bit(probabilities[6]) == 0) return .down_left;
    if (decoder.bit(probabilities[7]) == 0) return .vertical_left;
    if (decoder.bit(probabilities[8]) == 0) return .horizontal_down;

    return .horizontal_up;
}

const ResidualContext = struct {
    left: *Context,
    top: *Context,
};

fn residuals_read(
    decoder: *BoolDecoder,
    header: *const Header,
    macroblock: *Macroblock,
    context: ResidualContext,
) void {
    assert(macroblock.segment < 4);
    assert(decoder.range >= 128);

    macroblock.coefficients = @splat(@splat(0));
    macroblock.nonzero = false;

    if (macroblock.skip) {
        const top_second_order = context.top.second_order;
        const left_second_order = context.left.second_order;

        context.top.* = std.mem.zeroes(Context);
        context.left.* = std.mem.zeroes(Context);

        if (macroblock.split) {
            context.top.second_order = top_second_order;
            context.left.second_order = left_second_order;
        }

        return;
    }

    if (!macroblock.split) {
        const quantizer = &header.quantizers[macroblock.segment];

        var second: [16]i16 = @splat(0);

        const count = coefficients_read(decoder, header, &.{
            .context = @as(u32, context.top.second_order) + context.left.second_order,
            .first = 0,
            .kind = 1,
            .output = &second,
            .quantizer = quantizer.luma_second,
        });

        const flag: u1 = @intFromBool(count > 0);

        context.top.second_order = flag;
        context.left.second_order = flag;

        predict.walsh_hadamard(&second, macroblock.coefficients[0..16]);
    }

    luma_read(decoder, header, macroblock, context);

    chroma_read(decoder, header, macroblock, &.{
        .left = &context.left.chroma_blue,
        .offset = 16,
        .top = &context.top.chroma_blue,
    });

    chroma_read(decoder, header, macroblock, &.{
        .left = &context.left.chroma_red,
        .offset = 20,
        .top = &context.top.chroma_red,
    });
}

fn luma_read(
    decoder: *BoolDecoder,
    header: *const Header,
    macroblock: *Macroblock,
    context: ResidualContext,
) void {
    assert(macroblock.segment < 4);
    assert(decoder.range >= 128);

    const quantizer = &header.quantizers[macroblock.segment];
    const first: u32 = if (macroblock.split) 0 else 1;
    const kind: u32 = if (macroblock.split) 3 else 0;

    for (0..4) |row| {
        for (0..4) |column| {
            const block = &macroblock.coefficients[row * 4 + column];

            const count = coefficients_read(decoder, header, &.{
                .context = @as(u32, context.left.luma[row]) + context.top.luma[column],
                .first = first,
                .kind = kind,
                .output = block,
                .quantizer = quantizer.luma,
            });

            const flag: u1 = @intFromBool(count > first);

            context.left.luma[row] = flag;
            context.top.luma[column] = flag;

            if (count > first) macroblock.nonzero = true;
            if (block[0] != 0) macroblock.nonzero = true;
        }
    }
}

const ChromaContext = struct {
    left: *[2]u1,
    offset: u32,
    top: *[2]u1,
};

fn chroma_read(
    decoder: *BoolDecoder,
    header: *const Header,
    macroblock: *Macroblock,
    context: *const ChromaContext,
) void {
    assert(context.offset == 16 or context.offset == 20);
    assert(macroblock.segment < 4);

    const quantizer = &header.quantizers[macroblock.segment];

    for (0..2) |row| {
        for (0..2) |column| {
            const count = coefficients_read(decoder, header, &.{
                .context = @as(u32, context.left[row]) + context.top[column],
                .first = 0,
                .kind = 2,
                .output = &macroblock.coefficients[context.offset + row * 2 + column],
                .quantizer = quantizer.chroma,
            });

            const flag: u1 = @intFromBool(count > 0);

            context.left[row] = flag;
            context.top[column] = flag;

            if (count > 0) macroblock.nonzero = true;
        }
    }
}

const Coefficients = struct {
    context: u32,
    first: u32,
    kind: u32,
    output: *[16]i16,
    quantizer: [2]i32,
};

fn coefficients_read(
    decoder: *BoolDecoder,
    header: *const Header,
    options: *const Coefficients,
) u32 {
    assert(options.context <= 2);
    assert(options.kind < 4);

    const probabilities = &header.probabilities[options.kind];

    var index = options.first;
    var current = &probabilities[bands[index]][options.context];

    for (0..17) |_| {
        if (index >= 16) return 16;
        if (decoder.bit(current[0]) == 0) return index;

        for (0..16) |_| {
            if (decoder.bit(current[1]) == 1) break;

            index += 1;

            if (index == 16) return 16;

            current = &probabilities[bands[index]][0];
        }

        var magnitude: i32 = 1;
        var context_next: u32 = 1;

        if (decoder.bit(current[2]) == 1) {
            magnitude = large_value_read(decoder, current);
            context_next = 2;
        }

        const value = if (decoder.bit(128) == 1) -magnitude else magnitude;
        const factor = options.quantizer[@intFromBool(index > 0)];

        options.output[zigzag[index]] = @truncate(value * factor);
        index += 1;
        current = &probabilities[bands[index]][context_next];
    }

    return 16;
}

fn large_value_read(decoder: *BoolDecoder, probabilities: *const [11]u8) i32 {
    assert(probabilities.len == 11);
    assert(decoder.range >= 128);

    var result: i32 = 0;

    if (decoder.bit(probabilities[3]) == 0) {
        result = if (decoder.bit(probabilities[4]) == 0)
            2
        else
            3 + @as(i32, decoder.bit(probabilities[5]));
    } else if (decoder.bit(probabilities[6]) == 0) {
        if (decoder.bit(probabilities[7]) == 0) {
            result = 5 + @as(i32, decoder.bit(159));
        } else {
            const high: i32 = decoder.bit(165);

            result = 7 + 2 * high + decoder.bit(145);
        }
    } else {
        result = category_read(decoder, probabilities);
    }

    assert(result >= 2);

    return result;
}

fn category_read(decoder: *BoolDecoder, probabilities: *const [11]u8) i32 {
    assert(probabilities.len == 11);
    assert(decoder.range >= 128);

    const high: u32 = decoder.bit(probabilities[8]);
    const low: u32 = decoder.bit(probabilities[9 + high]);
    const category = 2 * high + low;

    var value: i32 = 0;

    for (category_probabilities[category]) |probability| {
        value = 2 * value + decoder.bit(probability);
    }

    const result = value + 3 + (@as(i32, 8) << @intCast(category));

    assert(result >= 11);

    return result;
}

const FilterStrengths = [4][2]Filter;

fn filter_strengths_of(header: *const Header) FilterStrengths {
    assert(header.filter.level < 64);
    assert(header.filter.sharpness < 8);

    var strengths: FilterStrengths = undefined;

    for (&strengths, 0..) |*pair, segment| {
        var base: i32 = @intCast(header.filter.level);

        if (header.segmentation.enabled) {
            base = header.segmentation.filter_levels[segment];

            if (!header.segmentation.absolute) base += @intCast(header.filter.level);
        }

        for (pair, 0..) |*strength, split| {
            var level = base;

            if (header.filter.deltas_enabled) {
                level += header.filter.deltas_reference[0];

                if (split == 1) level += header.filter.deltas_mode[0];
            }

            strength.* = strength_of(std.math.clamp(level, 0, 63), header.filter.sharpness);
            strength.inner = split == 1;
        }
    }

    return strengths;
}

fn strength_of(level: i32, sharpness: u32) Filter {
    assert(level >= 0);
    assert(level <= 63);
    assert(sharpness < 8);

    if (level == 0) return .{ .hev_threshold = 0, .inner = false, .interior_limit = 0, .limit = 0 };

    var interior = level;

    if (sharpness > 0) {
        interior >>= if (sharpness > 4) 2 else 1;
        interior = @min(interior, 9 - @as(i32, @intCast(sharpness)));
    }

    interior = @max(interior, 1);

    const hev: u8 = if (level >= 40) 2 else if (level >= 15) 1 else 0;

    return .{
        .hev_threshold = hev,
        .inner = false,
        .interior_limit = @intCast(interior),
        .limit = @intCast(2 * level + interior),
    };
}

fn filter_of(strengths: *const FilterStrengths, macroblock: *const Macroblock) Filter {
    assert(macroblock.segment < 4);
    assert(strengths.len == 4);

    var result = strengths[macroblock.segment][@intFromBool(macroblock.split)];

    if (macroblock.nonzero) result.inner = true;

    return result;
}

const PlaneView = struct {
    samples: []u8,
    size: u32,
    stride: u32,
};

fn reconstruct(
    frame: *const Frame,
    planes: *const Planes,
    macroblock: *const Macroblock,
    position: Position,
) void {
    assert(position.column < frame.macroblocks_across);
    assert(position.row < frame.macroblocks_down);

    const luma: PlaneView = .{ .samples = planes.luma, .size = 16, .stride = frame.luma_stride() };

    if (macroblock.split) {
        for (0..16) |index| {
            subblock_reconstruct(frame, &luma, &.{
                .block = @intCast(index),
                .coefficients = &macroblock.coefficients[index],
                .mode = macroblock.subblock_modes[index],
                .position = position,
            });
        }
    } else {
        block_reconstruct(frame, &luma, &.{
            .coefficients = macroblock.coefficients[0..16],
            .mode = macroblock.luma_mode,
            .position = position,
        });
    }

    const stride = frame.chroma_stride();
    const blue: PlaneView = .{ .samples = planes.chroma_blue, .size = 8, .stride = stride };
    const red: PlaneView = .{ .samples = planes.chroma_red, .size = 8, .stride = stride };

    block_reconstruct(frame, &blue, &.{
        .coefficients = macroblock.coefficients[16..20],
        .mode = macroblock.chroma_mode,
        .position = position,
    });

    block_reconstruct(frame, &red, &.{
        .coefficients = macroblock.coefficients[20..24],
        .mode = macroblock.chroma_mode,
        .position = position,
    });
}

const Reconstruction = struct {
    coefficients: []const [16]i16,
    mode: Mode,
    position: Position,
};

fn block_reconstruct(
    frame: *const Frame,
    view: *const PlaneView,
    reconstruction: *const Reconstruction,
) void {
    assert(view.size == 8 or view.size == 16);
    assert(reconstruction.coefficients.len * 16 == view.size * view.size);

    const size = view.size;
    const position = reconstruction.position;
    const origin = @as(u64, position.row) * size * view.stride + position.column * size;

    const sampler: Sampler = .{ .frame = frame, .origin = position, .view = view.* };

    var edges: Edges = undefined;

    for (0..size) |index| {
        const offset: i32 = @intCast(index);

        edges.top[index] = sampler.at(.{ .column = offset, .row = -1 });
        edges.left[index] = sampler.at(.{ .column = -1, .row = offset });
    }

    edges.corner = sampler.at(.{ .column = -1, .row = -1 });

    var predicted: [256]u8 = undefined;

    const block = predicted[0 .. size * size];

    if (reconstruction.mode == .average) {
        const level = predict.block_predict_average(&edges, size, .{
            .left = position.column > 0,
            .top = position.row > 0,
        });

        @memset(block, level);
    } else {
        predict.block_predict(reconstruction.mode, &edges, size, block);
    }

    for (0..size) |row| {
        const target = view.samples[@intCast(origin + row * view.stride)..][0..size];

        @memcpy(target, block[row * size ..][0..size]);
    }

    const blocks_across = @divExact(size, 4);

    for (reconstruction.coefficients, 0..) |*coefficients, index| {
        const row = @divFloor(index, blocks_across);
        const column = index % blocks_across;
        const start = origin + row * 4 * view.stride + column * 4;

        predict.inverse_transform(coefficients, view.samples[@intCast(start)..], view.stride);
    }
}

const Subblock = struct {
    block: u32,
    coefficients: *const [16]i16,
    mode: Mode,
    position: Position,
};

fn subblock_reconstruct(
    frame: *const Frame,
    view: *const PlaneView,
    subblock: *const Subblock,
) void {
    assert(subblock.block < 16);
    assert(view.size == 16);

    const block_row: i32 = @intCast(@divFloor(subblock.block, 4));
    const block_column: i32 = @intCast(subblock.block % 4);
    const position = subblock.position;
    const left_column = block_column * 4 - 1;
    const top_row = block_row * 4 - 1;

    const sampler: Sampler = .{ .frame = frame, .origin = position, .view = view.* };

    var edges: Edges = undefined;

    for (0..8) |index| {
        const column = block_column * 4 + @as(i32, @intCast(index));
        const row = if (column >= 16) -1 else top_row;

        edges.top[index] = sampler.at(.{ .column = column, .row = row });
    }

    for (0..4) |index| {
        const row = block_row * 4 + @as(i32, @intCast(index));

        edges.left[index] = sampler.at(.{ .column = left_column, .row = row });
    }

    edges.corner = sampler.at(.{ .column = left_column, .row = top_row });

    var predicted: [16]u8 = undefined;

    predict.subblock_predict(subblock.mode, &edges, &predicted);

    const macroblock_origin = @as(u64, position.row) * 16 * view.stride + position.column * 16;
    const block_offset = @as(u64, @intCast(block_row)) * 4 * view.stride +
        @as(u64, @intCast(block_column)) * 4;
    const origin = macroblock_origin + block_offset;

    for (0..4) |row| {
        const target = view.samples[@intCast(origin + row * view.stride)..][0..4];

        @memcpy(target, predicted[row * 4 ..][0..4]);
    }

    predict.inverse_transform(subblock.coefficients, view.samples[@intCast(origin)..], view.stride);
}

const Point = struct {
    column: i32,
    row: i32,
};

const Sampler = struct {
    frame: *const Frame,
    origin: Position,
    view: PlaneView,

    fn at(sampler: *const Sampler, point: Point) u8 {
        assert(point.column >= -1);
        assert(point.row >= -1);

        const view = sampler.view;
        const origin = sampler.origin;
        const size: i32 = @intCast(view.size);
        const base_column = @as(i64, origin.column) * size;
        const base_row = @as(i64, origin.row) * size;

        if (point.row == -1) return sampler.above(point.column);

        if (point.column == -1) {
            if (origin.column == 0) return 129;
        }

        assert(point.column < size);

        const index = (base_row + point.row) * view.stride + base_column + point.column;
        const result: u8 = view.samples[@intCast(index)];

        assert(index >= 0);

        return result;
    }

    fn above(sampler: *const Sampler, column: i32) u8 {
        assert(column >= -1);
        assert(column < 20);

        const view = sampler.view;
        const origin = sampler.origin;
        const size: i32 = @intCast(view.size);
        const base_column = @as(i64, origin.column) * size;
        const base_row = @as(i64, origin.row) * size;

        if (origin.row == 0) return 127;

        if (column == -1) {
            if (origin.column == 0) return 129;
        }

        var target = base_column + column;

        if (column >= size) {
            const last = origin.column + 1 >= sampler.frame.macroblocks_across;

            if (last) target = base_column + size - 1;
        }

        const result: u8 = view.samples[@intCast((base_row - 1) * view.stride + target)];

        assert(target >= 0);

        return result;
    }
};

const FrameFilter = struct {
    filters: []const Filter,
    simple: bool,
};

fn frame_filter(frame: *const Frame, planes: *const Planes, options: *const FrameFilter) void {
    assert(options.filters.len == frame.macroblock_count());
    assert(planes.luma.len == frame.macroblock_count() * 256);

    const luma: PlaneView = .{ .samples = planes.luma, .size = 16, .stride = frame.luma_stride() };
    const stride = frame.chroma_stride();
    const blue: PlaneView = .{ .samples = planes.chroma_blue, .size = 8, .stride = stride };
    const red: PlaneView = .{ .samples = planes.chroma_red, .size = 8, .stride = stride };

    for (0..frame.macroblocks_down) |row| {
        for (0..frame.macroblocks_across) |column| {
            const filter = options.filters[row * frame.macroblocks_across + column];

            if (filter.limit == 0) continue;

            const placement: Placement = .{
                .filter = filter,
                .position = .{ .column = @intCast(column), .row = @intCast(row) },
                .simple = options.simple,
            };

            edges_filter(&luma, placement);

            if (options.simple) continue;

            edges_filter(&blue, placement);
            edges_filter(&red, placement);
        }
    }
}

const Placement = struct {
    filter: Filter,
    position: Position,
    simple: bool,
};

fn edges_filter(view: *const PlaneView, placement: Placement) void {
    assert(placement.filter.limit >= 3);
    assert(view.size == 8 or view.size == 16);

    const filter = placement.filter;
    const position = placement.position;
    const row_start = @as(u64, position.row) * view.size * view.stride;
    const origin = row_start + @as(u64, position.column) * view.size;

    const edge: EdgeFilter = .{
        .filter = filter,
        .length = view.size,
        .macroblock = true,
        .simple = placement.simple,
        .threshold = @as(i32, filter.limit) + 4,
    };

    const inner: EdgeFilter = .{
        .filter = filter,
        .length = view.size,
        .macroblock = false,
        .simple = placement.simple,
        .threshold = filter.limit,
    };

    const vertical: Steps = .{ .across = 1, .along = view.stride };
    const horizontal: Steps = .{ .across = view.stride, .along = 1 };
    const inner_count = @divExact(view.size, 4) - 1;

    if (position.column > 0) {
        edge_filter(view.samples, &.{ .edge = edge, .origin = origin, .steps = vertical });
    }

    if (filter.inner) {
        for (1..inner_count + 1) |index| {
            const start = origin + index * 4;

            edge_filter(view.samples, &.{ .edge = inner, .origin = start, .steps = vertical });
        }
    }

    if (position.row > 0) {
        edge_filter(view.samples, &.{ .edge = edge, .origin = origin, .steps = horizontal });
    }

    if (filter.inner) {
        for (1..inner_count + 1) |index| {
            const start = origin + index * 4 * @as(u64, view.stride);

            edge_filter(view.samples, &.{ .edge = inner, .origin = start, .steps = horizontal });
        }
    }
}

const Steps = struct {
    across: u32,
    along: u32,
};

const EdgeFilter = struct {
    filter: Filter,
    length: u32,
    macroblock: bool,
    simple: bool,
    threshold: i32,
};

const Edge = struct {
    edge: EdgeFilter,
    origin: u64,
    steps: Steps,
};

fn edge_filter(samples: []u8, edge: *const Edge) void {
    assert(edge.steps.across > 0);
    assert(edge.edge.length <= 16);
    assert(edge.origin < samples.len);

    const options = edge.edge;
    const origin = edge.origin;
    const steps = edge.steps;
    const threshold_outer = 2 * options.threshold + 1;

    const thresholds: Thresholds = .{
        .interior = options.filter.interior_limit,
        .outer = threshold_outer,
    };

    for (0..options.length) |index| {
        const tap: Tap = .{
            .center = origin + index * steps.along,
            .samples = samples,
            .step = steps.across,
        };

        if (options.simple) {
            if (tap.needs_filter(threshold_outer)) tap.filter_two();

            continue;
        }

        if (!tap.needs_filter_complex(thresholds)) continue;

        if (tap.high_edge_variance(options.filter.hev_threshold)) {
            tap.filter_two();
        } else if (options.macroblock) {
            tap.filter_six();
        } else {
            tap.filter_four();
        }
    }
}

const Thresholds = struct {
    interior: i32,
    outer: i32,
};

const Write = struct {
    offset: i32,
    value: i32,
};

const Tap = struct {
    center: u64,
    samples: []u8,
    step: u32,

    fn at(tap: *const Tap, offset: i32) i32 {
        assert(tap.center < tap.samples.len);
        assert(offset >= -4);
        assert(offset <= 3);

        const position = @as(i64, @intCast(tap.center)) + @as(i64, offset) * tap.step;

        assert(position >= 0);

        return tap.samples[@intCast(position)];
    }

    fn store(tap: *const Tap, write: Write) void {
        assert(tap.center < tap.samples.len);
        assert(write.offset >= -3);
        assert(write.offset <= 2);

        const position = @as(i64, @intCast(tap.center)) + @as(i64, write.offset) * tap.step;

        assert(position >= 0);

        tap.samples[@intCast(position)] = @intCast(std.math.clamp(write.value, 0, 255));
    }

    fn needs_filter(tap: *const Tap, threshold: i32) bool {
        assert(tap.step > 0);
        assert(threshold > 0);

        const before_second = tap.at(-2);
        const before_first = tap.at(-1);
        const after_first = tap.at(0);
        const after_second = tap.at(1);
        const inner: i32 = @intCast(@abs(before_first - after_first));
        const outer: i32 = @intCast(@abs(before_second - after_second));

        return 4 * inner + outer <= threshold;
    }

    fn needs_filter_complex(tap: *const Tap, thresholds: Thresholds) bool {
        assert(tap.step > 0);
        assert(thresholds.outer > 0);

        if (!tap.needs_filter(thresholds.outer)) return false;

        var previous = tap.at(-4);

        for ([_]i32{ -3, -2, -1 }) |offset| {
            const current = tap.at(offset);

            if (@abs(current - previous) > thresholds.interior) return false;

            previous = current;
        }

        previous = tap.at(3);

        for ([_]i32{ 2, 1, 0 }) |offset| {
            const current = tap.at(offset);

            if (@abs(current - previous) > thresholds.interior) return false;

            previous = current;
        }

        return true;
    }

    fn high_edge_variance(tap: *const Tap, threshold: u8) bool {
        assert(tap.step > 0);
        assert(threshold <= 2);

        const before_second = tap.at(-2);
        const before_first = tap.at(-1);
        const after_first = tap.at(0);
        const after_second = tap.at(1);

        if (@abs(before_second - before_first) > threshold) return true;

        return @abs(after_second - after_first) > threshold;
    }

    fn filter_two(tap: *const Tap) void {
        assert(tap.step > 0);
        assert(tap.center < tap.samples.len);

        const before_second = tap.at(-2);
        const before_first = tap.at(-1);
        const after_first = tap.at(0);
        const after_second = tap.at(1);
        const base = 3 * (after_first - before_first) + clamp_signed(before_second - after_second);
        const first = std.math.clamp((base + 4) >> 3, -16, 15);
        const second = std.math.clamp((base + 3) >> 3, -16, 15);

        tap.store(.{ .offset = -1, .value = before_first + second });
        tap.store(.{ .offset = 0, .value = after_first - first });
    }

    fn filter_four(tap: *const Tap) void {
        assert(tap.step > 0);
        assert(tap.center < tap.samples.len);

        const before_second = tap.at(-2);
        const before_first = tap.at(-1);
        const after_first = tap.at(0);
        const after_second = tap.at(1);
        const base = 3 * (after_first - before_first);
        const first = std.math.clamp((base + 4) >> 3, -16, 15);
        const second = std.math.clamp((base + 3) >> 3, -16, 15);
        const third = (first + 1) >> 1;

        tap.store(.{ .offset = -2, .value = before_second + third });
        tap.store(.{ .offset = -1, .value = before_first + second });
        tap.store(.{ .offset = 0, .value = after_first - first });
        tap.store(.{ .offset = 1, .value = after_second - third });
    }

    fn filter_six(tap: *const Tap) void {
        assert(tap.step > 0);
        assert(tap.center < tap.samples.len);

        const before_second = tap.at(-2);
        const before_first = tap.at(-1);
        const after_first = tap.at(0);
        const after_second = tap.at(1);
        const outer = clamp_signed(before_second - after_second);
        const base = clamp_signed(3 * (after_first - before_first) + outer);
        const first = (27 * base + 63) >> 7;
        const second = (18 * base + 63) >> 7;
        const third = (9 * base + 63) >> 7;
        const before_third = tap.at(-3);
        const after_third = tap.at(2);

        tap.store(.{ .offset = -3, .value = before_third + third });
        tap.store(.{ .offset = 2, .value = after_third - third });
        tap.store(.{ .offset = -2, .value = before_second + second });
        tap.store(.{ .offset = 1, .value = after_second - second });
        tap.store(.{ .offset = -1, .value = before_first + first });
        tap.store(.{ .offset = 0, .value = after_first - first });
    }
};

fn clamp_signed(value: i32) i32 {
    assert(value < 1 << 16);
    assert(value > -(1 << 16));

    const result = std.math.clamp(value, -128, 127);

    assert(result >= -128);

    return result;
}

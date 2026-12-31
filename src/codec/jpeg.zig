const std = @import("std");

const image = @import("image.zig");
const pixels_module = @import("jpeg_pixels.zig");

const Block = pixels_module.Block;
const Buffers = image.Buffers;
const Error = image.Error;
const Header = image.Header;
const Plane = pixels_module.Plane;
const Quantization = pixels_module.Quantization;
const assert = std.debug.assert;

const Component = struct {
    blocks_height: u32,
    blocks_offset: u64,
    blocks_width: u32,
    height: u32,
    horizontal: u8,
    identifier: u8,
    predictor: i32,
    quantization: u8,
    table_ac: u8,
    table_dc: u8,
    vertical: u8,
    width: u32,
};

const Huffman = struct {
    code_max: [18]i32,
    defined: bool,
    symbol_max: u8,
    offsets: [17]i32,
    values: [256]u8,

    fn build(table: *Huffman, counts: *const [16]u8, values: []const u8) Error!void {
        assert(values.len <= 256);
        assert(counts.len == 16);

        var code: i32 = 0;
        var position: i32 = 0;

        for (counts, 1..) |count, length| {
            table.offsets[length] = position - code;
            code += count;
            position += count;
            table.code_max[length] = if (count == 0) -1 else code - 1;

            if (code > (@as(i32, 1) << @intCast(length))) return error.ImageInvalid;

            code <<= 1;
        }

        table.code_max[17] = std.math.maxInt(i32);
        table.values = @splat(0);
        @memcpy(table.values[0..values.len], values);
        table.symbol_max = std.mem.max(u8, &table.values);
        table.defined = true;
    }

    fn decode(table: *const Huffman, reader: *BitReader) u8 {
        assert(table.defined);
        assert(reader.count <= 64);

        var code: i32 = 0;

        for (1..17) |length| {
            code = (code << 1) | @as(i32, @intCast(reader.bits(1)));

            if (code <= table.code_max[length]) {
                const index = code + table.offsets[length];

                if (index < 0) return 0;
                if (index > 255) return 0;

                const symbol = table.values[@intCast(index)];

                assert(symbol <= table.symbol_max);

                return symbol;
            }
        }

        return 0;
    }
};

const BitReader = struct {
    accumulator: u64,
    bytes: []const u8,
    count: u7,
    marker_reached: bool,
    position: u64,

    fn fill(reader: *BitReader) void {
        assert(reader.count <= 64);
        assert(reader.position <= reader.bytes.len);

        for (0..8) |_| {
            if (reader.count > 56) return;

            reader.accumulator |= @as(u64, reader.byte_next()) << @intCast(56 - reader.count);
            reader.count += 8;
        }
    }

    fn byte_next(reader: *BitReader) u8 {
        assert(reader.position <= reader.bytes.len);
        assert(reader.count <= 56);

        if (reader.marker_reached) return 0;
        if (reader.position >= reader.bytes.len) return 0;

        const byte = reader.bytes[@intCast(reader.position)];

        if (byte != 0xff) {
            reader.position += 1;

            assert(byte < 0xff);

            return byte;
        }

        if (reader.position + 1 < reader.bytes.len) {
            if (reader.bytes[@intCast(reader.position + 1)] == 0) {
                reader.position += 2;

                return 0xff;
            }
        }

        reader.marker_reached = true;

        return 0;
    }

    fn bits(reader: *BitReader, width: u5) u32 {
        assert(width <= 16);
        assert(reader.count <= 64);

        if (width == 0) return 0;
        if (reader.count < width) reader.fill();

        const result: u32 = @intCast(reader.accumulator >> @intCast(64 - @as(u7, width)));

        reader.accumulator <<= width;
        reader.count -= width;

        assert(result < @as(u32, 1) << width);

        return result;
    }

    fn signed(reader: *BitReader, width: u5) i32 {
        assert(width <= 16);
        assert(reader.count <= 64);

        if (width == 0) return 0;

        const value: i32 = @intCast(reader.bits(width));
        const half = @as(i32, 1) << (width - 1);
        const result = if (value < half) value - (@as(i32, 1) << width) + 1 else value;

        assert(@abs(result) < @as(u32, 1) << width);
        assert(@abs(result) >= @as(u32, @intCast(half)));

        return result;
    }

    fn restart(reader: *BitReader) void {
        assert(reader.position <= reader.bytes.len);
        assert(reader.count <= 64);

        reader.accumulator = 0;
        reader.count = 0;
        reader.marker_reached = false;

        const marker = marker_find(reader.bytes, reader.position);

        reader.position = marker;

        if (marker + 1 < reader.bytes.len) {
            const kind = reader.bytes[@intCast(marker + 1)];

            if (kind >= 0xd0) {
                if (kind <= 0xd7) reader.position = marker + 2;
            }
        }
    }
};

const Frame = struct {
    adobe_transform: ?u8,
    component_count: u8,
    components: [3]Component,
    eob_run: u32,
    height: u32,
    horizontal_max: u8,
    jfif: bool,
    progressive: bool,
    quantization: [4]Quantization,
    restart_interval: u16,
    tables_ac: [4]Huffman,
    tables_dc: [4]Huffman,
    vertical_max: u8,
    width: u32,

    fn mcus_across(frame: *const Frame) u32 {
        assert(frame.width > 0);
        assert(frame.horizontal_max > 0);

        return std.math.divCeil(u32, frame.width, @as(u32, frame.horizontal_max) * 8) catch
            unreachable;
    }

    fn mcus_down(frame: *const Frame) u32 {
        assert(frame.height > 0);
        assert(frame.vertical_max > 0);

        return std.math.divCeil(u32, frame.height, @as(u32, frame.vertical_max) * 8) catch
            unreachable;
    }

    fn blocks_total(frame: *const Frame) u64 {
        assert(frame.component_count > 0);
        assert(frame.component_count <= 3);

        var total: u64 = 0;

        for (frame.components[0..frame.component_count]) |component| {
            total += @as(u64, component.blocks_width) * component.blocks_height;
        }

        assert(total >= frame.component_count);

        return total;
    }
};

const Scan = struct {
    approximation_high: u8,
    approximation_low: u8,
    component_count: u8,
    components: [3]u8,
    spectral_end: u8,
    spectral_start: u8,
};

const Stage = enum {
    decode,
    header,
};

const natural_order = order_build();
const segment_count_max: u32 = 1 << 16;

pub fn matches(bytes: []const u8) bool {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(natural_order.len == 80);

    return std.mem.startsWith(u8, bytes, "\xff\xd8\xff");
}

pub fn header(bytes: []const u8) Error!Header {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(natural_order[63] == 63);

    var frame: Frame = undefined;

    try segments_walk(&frame, bytes, &.{ .coefficients = &.{}, .stage = .header });

    const blocks = frame.blocks_total();
    const scratch = image.size_aligned(blocks * @sizeOf(Block)) + blocks * 64;

    return image.header_checked(.{ .height = frame.height, .width = frame.width }, scratch);
}

pub fn decode(bytes: []const u8, buffers: Buffers) Error!void {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(buffers.pixels.len % 3 == 0);

    var frame: Frame = undefined;

    try segments_walk(&frame, bytes, &.{ .coefficients = &.{}, .stage = .header });

    if (buffers.pixels.len != @as(u64, frame.width) * frame.height * 3) return error.ImageInvalid;

    var scratch: image.Scratch = .init(buffers.scratch);

    const blocks = frame.blocks_total();
    const coefficients = try scratch.take(Block, blocks);
    const samples = try scratch.take(u8, blocks * 64);

    @memset(coefficients, @splat(0));

    try segments_walk(&frame, bytes, &.{ .coefficients = coefficients, .stage = .decode });

    blocks_transform(&frame, coefficients, samples);
    pixels_store(&frame, samples, buffers.pixels);
}

const Walk = struct {
    coefficients: []Block,
    stage: Stage,
};

fn segments_walk(frame: *Frame, bytes: []const u8, walk: *const Walk) Error!void {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(walk.coefficients.len == 0 or walk.stage == .decode);

    if (!matches(bytes)) return error.ImageInvalid;

    frame.adobe_transform = null;
    frame.component_count = 0;
    frame.jfif = false;
    frame.restart_interval = 0;
    frame.progressive = false;

    for (&frame.tables_ac, &frame.tables_dc) |*ac, *dc| {
        ac.defined = false;
        dc.defined = false;
    }

    var position: u64 = 2;

    for (0..segment_count_max) |_| {
        position = marker_find(bytes, position);

        if (position + 1 >= bytes.len) return error.ImageInvalid;

        const marker = bytes[@intCast(position + 1)];

        position += 2;

        if (marker == 0xd9) break;
        if (marker == 0xd8) return error.ImageInvalid;
        if (marker >= 0xd0) {
            if (marker <= 0xd7) continue;
        }

        const length = try image.read_big(u16, bytes, position);

        if (length < 2) return error.ImageInvalid;

        const range: image.Range = .{ .length = length - 2, .offset = position + 2 };
        const data = try image.slice_checked(bytes, range);

        position += length;

        const segment: Segment = .{ .data = data, .marker = marker, .stage = walk.stage };
        const done = try segment_apply(frame, &segment);

        if (done) return;

        if (marker == 0xda) {
            if (frame.component_count == 0) return error.ImageInvalid;

            position = try scan_run(frame, bytes, &.{
                .coefficients = walk.coefficients,
                .data = data,
                .position = position,
            });
        }
    }

    if (frame.component_count == 0) return error.ImageInvalid;
}

const Segment = struct {
    data: []const u8,
    marker: u8,
    stage: Stage,
};

fn segment_apply(frame: *Frame, segment: *const Segment) Error!bool {
    assert(segment.data.len < 1 << 16);
    assert(segment.marker != 0xd8);

    switch (segment.marker) {
        0xc0, 0xc1, 0xc2 => {
            if (frame.component_count != 0) return error.ImageInvalid;

            frame.progressive = segment.marker == 0xc2;

            try frame_read(frame, segment.data);

            return segment.stage == .header;
        },
        0xc3, 0xc5...0xc7, 0xc9...0xcb, 0xcd...0xcf => return error.ImageUnsupported,
        0xc4 => try huffman_read(frame, segment.data),
        0xdb => try quantization_read(frame, segment.data),
        0xdd => {
            if (segment.data.len < 2) return error.ImageInvalid;

            frame.restart_interval = std.mem.readInt(u16, segment.data[0..2], .big);
        },
        0xe0 => {
            if (std.mem.startsWith(u8, segment.data, "JFIF\x00")) frame.jfif = true;
        },
        0xee => {
            if (std.mem.startsWith(u8, segment.data, "Adobe")) {
                if (segment.data.len >= 12) frame.adobe_transform = segment.data[11];
            }
        },
        else => {},
    }

    return false;
}

fn frame_read(frame: *Frame, data: []const u8) Error!void {
    assert(data.len < 1 << 16);
    assert(frame.component_count == 0);

    if (data.len < 6) return error.ImageInvalid;
    if (data[0] != 8) return error.ImageUnsupported;

    frame.height = std.mem.readInt(u16, data[1..3], .big);
    frame.width = std.mem.readInt(u16, data[3..5], .big);

    const count = data[5];

    if (frame.height == 0) return error.ImageUnsupported;
    if (frame.width == 0) return error.ImageInvalid;
    switch (count) {
        1, 3 => {},
        else => return error.ImageUnsupported,
    }

    if (data.len < 6 + @as(u64, count) * 3) return error.ImageInvalid;

    frame.horizontal_max = 1;
    frame.vertical_max = 1;

    for (0..count) |index| {
        const fields = data[6 + index * 3 ..][0..3];
        const component = &frame.components[index];

        component.identifier = fields[0];
        component.horizontal = fields[1] >> 4;
        component.vertical = fields[1] & 15;
        component.quantization = fields[2];

        if (component.horizontal == 0) return error.ImageInvalid;
        if (component.horizontal > 4) return error.ImageInvalid;
        if (component.vertical == 0) return error.ImageInvalid;
        if (component.vertical > 4) return error.ImageInvalid;
        if (component.quantization > 3) return error.ImageInvalid;

        frame.horizontal_max = @max(frame.horizontal_max, component.horizontal);
        frame.vertical_max = @max(frame.vertical_max, component.vertical);
    }

    frame.component_count = count;

    try geometry_derive(frame);
}

fn geometry_derive(frame: *Frame) Error!void {
    assert(frame.component_count > 0);
    assert(frame.horizontal_max > 0);

    var offset: u64 = 0;

    for (frame.components[0..frame.component_count]) |*component| {
        if (frame.horizontal_max % component.horizontal != 0) return error.ImageUnsupported;
        if (frame.vertical_max % component.vertical != 0) return error.ImageUnsupported;

        const width = @as(u64, frame.width) * component.horizontal;
        const height = @as(u64, frame.height) * component.vertical;

        component.width = @intCast(std.math.divCeil(u64, width, frame.horizontal_max) catch
            unreachable);
        component.height = @intCast(std.math.divCeil(u64, height, frame.vertical_max) catch
            unreachable);
        component.blocks_width = frame.mcus_across() * component.horizontal;
        component.blocks_height = frame.mcus_down() * component.vertical;
        component.blocks_offset = offset;
        offset += @as(u64, component.blocks_width) * component.blocks_height;
    }

    assert(offset == frame.blocks_total());
}

fn quantization_read(frame: *Frame, data: []const u8) Error!void {
    assert(data.len < 1 << 16);
    assert(frame.quantization.len == 4);

    var position: u64 = 0;

    for (0..4) |_| {
        if (position >= data.len) return;

        const precision = data[@intCast(position)] >> 4;
        const identifier = data[@intCast(position)] & 15;
        const size: u64 = if (precision == 0) 64 else 128;

        if (identifier > 3) return error.ImageInvalid;
        if (precision > 1) return error.ImageInvalid;
        if (position + 1 + size > data.len) return error.ImageInvalid;

        const values = data[@intCast(position + 1)..][0..@intCast(size)];
        const table = &frame.quantization[identifier];

        for (0..64) |index| {
            const value: u16 = if (precision == 0)
                values[index]
            else
                std.mem.readInt(u16, values[index * 2 ..][0..2], .big);

            table[natural_order[index]] = value;
        }

        position += 1 + size;
    }
}

fn huffman_read(frame: *Frame, data: []const u8) Error!void {
    assert(data.len < 1 << 16);
    assert(frame.tables_dc.len == 4);

    var position: u64 = 0;

    for (0..8) |_| {
        if (position >= data.len) return;
        if (position + 17 > data.len) return error.ImageInvalid;

        const class = data[@intCast(position)] >> 4;
        const identifier = data[@intCast(position)] & 15;
        const counts = data[@intCast(position + 1)..][0..16];

        var total: u64 = 0;

        for (counts) |count| total += count;

        if (class > 1) return error.ImageInvalid;
        if (identifier > 3) return error.ImageInvalid;
        if (total > 256) return error.ImageInvalid;
        if (position + 17 + total > data.len) return error.ImageInvalid;

        const values = data[@intCast(position + 17)..][0..@intCast(total)];
        const tables = if (class == 0) &frame.tables_dc else &frame.tables_ac;
        const table = &tables[identifier];

        try table.build(counts, values);
        position += 17 + total;
    }
}

fn scan_read(frame: *Frame, data: []const u8) Error!Scan {
    assert(data.len < 1 << 16);
    assert(frame.component_count > 0);

    if (data.len < 1) return error.ImageInvalid;

    const count = data[0];

    if (count == 0) return error.ImageInvalid;
    if (count > frame.component_count) return error.ImageInvalid;
    if (data.len != 4 + @as(u64, count) * 2) return error.ImageInvalid;

    var scan: Scan = undefined;

    scan.component_count = count;

    for (0..count) |index| {
        const identifier = data[1 + index * 2];
        const tables = data[2 + index * 2];
        const found = component_find(frame, identifier) orelse return error.ImageInvalid;
        const component = &frame.components[found];

        component.table_dc = tables >> 4;
        component.table_ac = tables & 15;

        if (component.table_dc > 3) return error.ImageInvalid;
        if (component.table_ac > 3) return error.ImageInvalid;

        scan.components[index] = found;
    }

    const tail = data[1 + @as(u64, count) * 2 ..][0..3];

    scan.spectral_start = tail[0];
    scan.spectral_end = tail[1];
    scan.approximation_high = tail[2] >> 4;
    scan.approximation_low = tail[2] & 15;

    try scan_check(frame, &scan);

    return scan;
}

fn scan_check(frame: *const Frame, scan: *const Scan) Error!void {
    assert(scan.component_count > 0);
    assert(scan.component_count <= frame.component_count);

    if (scan.spectral_end > 63) return error.ImageInvalid;
    if (scan.spectral_start > scan.spectral_end) return error.ImageInvalid;
    if (scan.approximation_low > 13) return error.ImageInvalid;

    if (!frame.progressive) {
        if (scan.spectral_start != 0) return error.ImageInvalid;
        if (scan.spectral_end != 63) return error.ImageInvalid;

        return;
    }

    if (scan.spectral_start == 0) {
        if (scan.spectral_end != 0) return error.ImageInvalid;
    } else {
        if (scan.component_count != 1) return error.ImageInvalid;
    }
}

fn component_find(frame: *const Frame, identifier: u8) ?u8 {
    assert(frame.component_count > 0);
    assert(frame.component_count <= 3);

    for (frame.components[0..frame.component_count], 0..) |component, index| {
        if (component.identifier == identifier) {
            const found: u8 = @intCast(index);

            assert(found < frame.component_count);

            return found;
        }
    }

    return null;
}

fn marker_find(bytes: []const u8, start: u64) u64 {
    assert(start <= bytes.len);
    assert(bytes.len <= image.encoded_bytes_max);

    var position = start;

    for (0..bytes.len) |_| {
        if (position + 1 >= bytes.len) return bytes.len;

        if (bytes[@intCast(position)] != 0xff) {
            position += 1;

            continue;
        }

        const next = bytes[@intCast(position + 1)];

        if (next == 0) {
            position += 2;
        } else if (next == 0xff) {
            position += 1;
        } else {
            assert(position >= start);

            return position;
        }
    }

    return bytes.len;
}

const ScanRun = struct {
    coefficients: []Block,
    data: []const u8,
    position: u64,
};

fn scan_run(frame: *Frame, bytes: []const u8, run: *const ScanRun) Error!u64 {
    assert(run.position <= bytes.len);
    assert(frame.component_count > 0);

    const scan = try scan_read(frame, run.data);
    const end = entropy_end(bytes, run.position);

    var reader: BitReader = .{
        .accumulator = 0,
        .bytes = bytes[0..@intCast(end)],
        .count = 0,
        .marker_reached = false,
        .position = run.position,
    };

    try scan_decode(frame, &scan, &reader, run.coefficients);

    return end;
}

fn entropy_end(bytes: []const u8, start: u64) u64 {
    assert(start <= bytes.len);
    assert(bytes.len <= image.encoded_bytes_max);

    var position = start;

    for (0..bytes.len) |_| {
        position = marker_find(bytes, position);

        if (position + 1 >= bytes.len) return bytes.len;

        const kind = bytes[@intCast(position + 1)];

        if (kind < 0xd0) return position;
        if (kind > 0xd7) return position;

        position += 2;
    }

    return bytes.len;
}

fn scan_decode(
    frame: *Frame,
    scan: *const Scan,
    reader: *BitReader,
    coefficients: []Block,
) Error!void {
    assert(scan.component_count > 0);
    assert(coefficients.len == frame.blocks_total());

    for (frame.components[0..frame.component_count]) |*component| component.predictor = 0;

    frame.eob_run = 0;

    const context: ScanContext = .{ .coefficients = coefficients, .reader = reader, .scan = scan };

    if (scan.component_count == 1) return scan_single(frame, &context);

    for (0..frame.mcus_down()) |mcu_row| {
        for (0..frame.mcus_across()) |mcu_column| {
            unit_restart(frame, reader, mcu_row * frame.mcus_across() + mcu_column);

            const origin: Origin = .{ .column = @intCast(mcu_column), .row = @intCast(mcu_row) };

            for (scan.components[0..scan.component_count]) |found| {
                try macroblock_component_decode(frame, &context, .{
                    .component = &frame.components[found],
                    .origin = origin,
                });
            }
        }
    }
}

const ScanContext = struct {
    coefficients: []Block,
    reader: *BitReader,
    scan: *const Scan,
};

const Origin = struct {
    column: u32,
    row: u32,
};

fn scan_single(frame: *Frame, context: *const ScanContext) Error!void {
    assert(context.scan.component_count == 1);
    assert(context.coefficients.len == frame.blocks_total());

    const component = &frame.components[context.scan.components[0]];
    const across = (component.width + 7) >> 3;
    const down = (component.height + 7) >> 3;

    for (0..down) |row| {
        for (0..across) |column| {
            unit_restart(frame, context.reader, row * across + column);

            const index = component.blocks_offset + row * component.blocks_width + column;

            try block_decode(frame, context.scan, &.{
                .block = &context.coefficients[@intCast(index)],
                .component = component,
                .reader = context.reader,
            });
        }
    }
}

const MacroblockPart = struct {
    component: *Component,
    origin: Origin,
};

fn macroblock_component_decode(
    frame: *Frame,
    context: *const ScanContext,
    part: MacroblockPart,
) Error!void {
    assert(part.origin.column < frame.mcus_across());
    assert(context.coefficients.len == frame.blocks_total());

    const component = part.component;

    for (0..component.vertical) |vertical| {
        for (0..component.horizontal) |horizontal| {
            const row = part.origin.row * component.vertical + vertical;
            const column = part.origin.column * component.horizontal + horizontal;
            const index = component.blocks_offset + row * component.blocks_width + column;

            try block_decode(frame, context.scan, &.{
                .block = &context.coefficients[@intCast(index)],
                .component = component,
                .reader = context.reader,
            });
        }
    }
}

fn unit_restart(frame: *Frame, reader: *BitReader, unit: u64) void {
    assert(reader.position <= reader.bytes.len);
    assert(frame.component_count > 0);

    if (frame.restart_interval == 0) return;
    if (unit == 0) return;
    if (unit % frame.restart_interval != 0) return;

    reader.restart();

    for (frame.components[0..frame.component_count]) |*component| component.predictor = 0;

    frame.eob_run = 0;
}

const Unit = struct {
    block: *Block,
    component: *Component,
    reader: *BitReader,
};

fn block_decode(frame: *Frame, scan: *const Scan, unit: *const Unit) Error!void {
    assert(scan.spectral_end <= 63);
    assert(unit.component.table_dc <= 3);

    if (!frame.progressive) return block_baseline(frame, unit);

    if (scan.spectral_start == 0) {
        if (scan.approximation_high == 0) return dc_first(frame, scan, unit);

        const bit: i16 = @intCast(unit.reader.bits(1));

        unit.block[0] |= bit << @intCast(scan.approximation_low);

        return;
    }

    if (scan.approximation_high == 0) return ac_first(frame, scan, unit);

    return ac_refine(frame, scan, unit);
}

fn block_baseline(frame: *Frame, unit: *const Unit) Error!void {
    assert(!frame.progressive);
    assert(unit.component.table_ac <= 3);

    const table_dc = &frame.tables_dc[unit.component.table_dc];
    const table_ac = &frame.tables_ac[unit.component.table_ac];

    if (!table_dc.defined) return error.ImageInvalid;
    if (!table_ac.defined) return error.ImageInvalid;

    const size = table_dc.decode(unit.reader);

    if (size > 16) return error.ImageInvalid;

    unit.component.predictor +%= unit.reader.signed(@intCast(size));
    unit.block[0] = @truncate(unit.component.predictor);

    var index: u32 = 1;

    for (0..64) |_| {
        if (index >= 64) break;

        const symbol = table_ac.decode(unit.reader);
        const run = symbol >> 4;
        const magnitude = symbol & 15;

        if (magnitude == 0) {
            if (run != 15) break;

            index += 16;

            continue;
        }

        index += run;
        unit.block[natural_order[index]] = @truncate(unit.reader.signed(@intCast(magnitude)));
        index += 1;
    }
}

fn dc_first(frame: *Frame, scan: *const Scan, unit: *const Unit) Error!void {
    assert(scan.spectral_start == 0);
    assert(scan.approximation_high == 0);

    const table_dc = &frame.tables_dc[unit.component.table_dc];

    if (!table_dc.defined) return error.ImageInvalid;

    const size = table_dc.decode(unit.reader);

    if (size > 16) return error.ImageInvalid;

    unit.component.predictor +%= unit.reader.signed(@intCast(size));
    unit.block[0] = @truncate(unit.component.predictor << @intCast(scan.approximation_low));
}

fn ac_first(frame: *Frame, scan: *const Scan, unit: *const Unit) Error!void {
    assert(scan.spectral_start > 0);
    assert(scan.approximation_high == 0);

    if (frame.eob_run > 0) {
        frame.eob_run -= 1;

        return;
    }

    const table_ac = &frame.tables_ac[unit.component.table_ac];

    if (!table_ac.defined) return error.ImageInvalid;

    var index: u32 = scan.spectral_start;

    for (0..64) |_| {
        if (index > scan.spectral_end) return;

        const symbol = table_ac.decode(unit.reader);
        const run: u5 = @intCast(symbol >> 4);
        const magnitude = symbol & 15;

        if (magnitude != 0) {
            index += run;

            const value = unit.reader.signed(@intCast(magnitude));

            unit.block[natural_order[index]] = @truncate(value << @intCast(scan.approximation_low));
        } else if (run == 15) {
            index += 15;
        } else {
            frame.eob_run = (@as(u32, 1) << run) + unit.reader.bits(run) - 1;

            return;
        }

        index += 1;
    }
}

fn ac_refine(frame: *Frame, scan: *const Scan, unit: *const Unit) Error!void {
    assert(scan.spectral_start > 0);
    assert(scan.approximation_high > 0);

    const table_ac = &frame.tables_ac[unit.component.table_ac];

    if (!table_ac.defined) return error.ImageInvalid;

    const positive = @as(i16, 1) << @intCast(scan.approximation_low);

    var index: u32 = scan.spectral_start;

    if (frame.eob_run == 0) {
        index = refine_symbols(frame, unit, &.{
            .end = scan.spectral_end,
            .positive = positive,
            .start = scan.spectral_start,
            .table = table_ac,
        });
    }

    if (frame.eob_run == 0) return;

    for (index..@as(u32, scan.spectral_end) + 1) |position| {
        const coefficient = &unit.block[natural_order[position]];

        if (coefficient.* != 0) refine_bit(coefficient, unit.reader, positive);
    }

    frame.eob_run -= 1;
}

const Refinement = struct {
    end: u32,
    positive: i16,
    start: u32,
    table: *const Huffman,
};

fn refine_symbols(frame: *Frame, unit: *const Unit, refinement: *const Refinement) u32 {
    assert(refinement.start > 0);
    assert(refinement.end <= 63);

    var index = refinement.start;

    for (0..64) |_| {
        if (index > refinement.end) break;

        const symbol = refinement.table.decode(unit.reader);
        const magnitude = symbol & 15;
        const run: u5 = @intCast(symbol >> 4);

        if (magnitude == 0) {
            if (run != 15) {
                frame.eob_run = (@as(u32, 1) << run) + unit.reader.bits(run);

                break;
            }
        }

        const negative = unit.reader.bits(@intFromBool(magnitude != 0)) == 0;
        const value: i16 = if (magnitude == 0)
            0
        else if (negative)
            -refinement.positive
        else
            refinement.positive;

        index = refine_skip(unit, .{
            .end = refinement.end,
            .index = index,
            .positive = refinement.positive,
            .run = run,
        });

        if (value != 0) unit.block[natural_order[index]] = value;

        index += 1;
    }

    assert(index >= refinement.start);

    return index;
}

const Skip = struct {
    end: u32,
    index: u32,
    positive: i16,
    run: u32,
};

fn refine_skip(unit: *const Unit, skip: Skip) u32 {
    assert(skip.run <= 15);
    assert(skip.end <= 63);

    var index = skip.index;
    var run: i32 = @intCast(skip.run);

    for (0..64) |_| {
        if (index > skip.end) break;

        const coefficient = &unit.block[natural_order[index]];

        if (coefficient.* == 0) {
            run -= 1;

            if (run < 0) break;
        } else {
            refine_bit(coefficient, unit.reader, skip.positive);
        }

        index += 1;
    }

    assert(index >= skip.index);

    return index;
}

fn refine_bit(coefficient: *i16, reader: *BitReader, positive: i16) void {
    assert(coefficient.* != 0);
    assert(positive > 0);

    if (reader.bits(1) == 0) return;
    if (coefficient.* & positive != 0) return;

    if (coefficient.* >= 0) {
        coefficient.* +%= positive;
    } else {
        coefficient.* -%= positive;
    }
}

fn blocks_transform(frame: *const Frame, coefficients: []const Block, samples: []u8) void {
    assert(coefficients.len == frame.blocks_total());
    assert(samples.len == coefficients.len * 64);

    for (frame.components[0..frame.component_count]) |component| {
        const stride = component.blocks_width * 8;
        const plane = samples[@intCast(component.blocks_offset * 64)..];
        const quantization = &frame.quantization[component.quantization];

        for (0..component.blocks_height) |row| {
            for (0..component.blocks_width) |column| {
                const index = component.blocks_offset + row * component.blocks_width + column;
                const block = &coefficients[@intCast(index)];
                const start = row * 8 * stride + column * 8;

                const target: pixels_module.Target = .{
                    .samples = plane[start..],
                    .stride = stride,
                };

                pixels_module.transform(block, quantization, &target);
            }
        }
    }
}

fn pixels_store(frame: *const Frame, samples: []const u8, pixels: []u8) void {
    assert(samples.len == frame.blocks_total() * 64);
    assert(pixels.len == @as(u64, frame.width) * frame.height * 3);

    var planes: [3]Plane = undefined;

    for (frame.components[0..frame.component_count], 0..) |component, index| {
        const size = @as(u64, component.blocks_width) * component.blocks_height * 64;

        planes[index] = .{
            .height = component.height,
            .horizontal_ratio = @divExact(frame.horizontal_max, component.horizontal),
            .samples = samples[@intCast(component.blocks_offset * 64)..][0..@intCast(size)],
            .stride = component.blocks_width * 8,
            .vertical_ratio = @divExact(frame.vertical_max, component.vertical),
            .width = component.width,
        };
    }

    const transform_rgb = color_is_rgb(frame);

    for (0..frame.height) |row| {
        for (0..frame.width) |column| {
            const pixel = pixels[(row * frame.width + column) * 3 ..][0..3];

            const point: pixels_module.Point = .{
                .column = @intCast(column),
                .row = @intCast(row),
            };

            const first = planes[0].upsampled(point);

            if (frame.component_count == 1) {
                @memset(pixel, first);

                continue;
            }

            const second = planes[1].upsampled(point);
            const third = planes[2].upsampled(point);

            if (transform_rgb) {
                pixel.* = .{ first, second, third };
            } else {
                pixels_module.ycc_to_rgb(&.{
                    .pixel = pixel,
                    .sample = .{ .blue = second, .luma = first, .red = third },
                });
            }
        }
    }
}

fn color_is_rgb(frame: *const Frame) bool {
    assert(frame.component_count > 0);
    assert(frame.component_count <= 3);

    if (frame.component_count != 3) return false;
    if (frame.jfif) return false;
    if (frame.adobe_transform) |transform| return transform == 0;

    const identifiers = [3]u8{
        frame.components[0].identifier,
        frame.components[1].identifier,
        frame.components[2].identifier,
    };

    return std.mem.eql(u8, &identifiers, "RGB");
}

fn order_build() [80]u8 {
    var order: [80]u8 = @splat(63);
    var row: i32 = 0;
    var column: i32 = 0;

    for (0..64) |index| {
        order[index] = @intCast(row * 8 + column);

        if ((row + column) & 1 == 0) {
            if (column == 7) {
                row += 1;
            } else if (row == 0) {
                column += 1;
            } else {
                row -= 1;
                column += 1;
            }
        } else {
            if (row == 7) {
                column += 1;
            } else if (column == 0) {
                row += 1;
            } else {
                row += 1;
                column -= 1;
            }
        }
    }

    return order;
}

const fixtures = [_]image.Fixture{
    image.fixture(.{ .extension = "jpg", .stem = "jpeg_420" }),
    image.fixture(.{ .extension = "jpg", .stem = "jpeg_422" }),
    image.fixture(.{ .extension = "jpg", .stem = "jpeg_444" }),
    image.fixture(.{ .extension = "jpg", .stem = "jpeg_440" }),
    image.fixture(.{ .extension = "jpg", .stem = "jpeg_411" }),
    image.fixture(.{ .extension = "jpg", .stem = "jpeg_gray" }),
    image.fixture(.{ .extension = "jpg", .stem = "jpeg_progressive" }),
    image.fixture(.{ .extension = "jpg", .stem = "jpeg_restart" }),
    image.fixture(.{ .extension = "jpg", .stem = "jpeg_progressive_gray" }),
    image.fixture(.{ .extension = "jpg", .stem = "jpeg_rgb" }),
    image.fixture(.{ .extension = "jpg", .stem = "jpeg_tiny" }),
};

test "jpeg decodes every fixture to the pixels libjpeg decodes" {
    var pixels: [8192]u8 = undefined;
    var scratch: [16384]u8 align(image.alignment_bytes) = undefined;

    for (fixtures) |case| {
        try image.fixture_check(@This(), &case, &.{ .pixels = &pixels, .scratch = &scratch });
    }
}

test "jpeg rejects arithmetic coding" {
    const encoded = "\xff\xd8\xff\xc9\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xd9";

    try std.testing.expectError(error.ImageUnsupported, header(encoded));
}

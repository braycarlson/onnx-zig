const std = @import("std");

const image = @import("image.zig");
const tier1 = @import("jpeg2000_tier1.zig");
const wavelet = @import("jpeg2000_wavelet.zig");

const Buffers = image.Buffers;
const Error = image.Error;
const Header = image.Header;
const assert = std.debug.assert;

const Progression = enum(u8) {
    layer_resolution_component_position = 0,
    resolution_layer_component_position = 1,
    resolution_position_component_layer = 2,
    position_component_resolution_layer = 3,
    component_position_resolution_layer = 4,
};

const Coding = struct {
    codeblock_height_exponent: u5,
    codeblock_style: u8,
    codeblock_width_exponent: u5,
    levels: u8,
    precinct_exponents: [levels_max + 1]u8,
    reversible: bool,
};

const Quantization = struct {
    exponents: [bands_max]u8,
    guard: u8,
    mantissas: [bands_max]u16,
};

const Component = struct {
    coding: Coding,
    precision: u8,
    quantization: Quantization,
    signed: bool,
    subsample_horizontal: u8,
    subsample_vertical: u8,
};

const Main = struct {
    codestream: []const u8,
    component_count: u8,
    components: [components_max]Component,
    eph: bool,
    height: u32,
    layers: u16,
    multiple_component_transform: bool,
    origin_left: u32,
    origin_top: u32,
    progression: Progression,
    sop: bool,
    tile_height: u32,
    tile_origin_left: u32,
    tile_origin_top: u32,
    tile_width: u32,
    tiles_offset: u64,
    width: u32,

    fn tiles_across(main: *const Main) u32 {
        assert(main.tile_width > 0);
        assert(main.width > main.tile_origin_left);

        return divide_ceiling(.{
            .dividend = main.width - main.tile_origin_left,
            .divisor = main.tile_width,
        });
    }

    fn tiles_down(main: *const Main) u32 {
        assert(main.tile_height > 0);
        assert(main.height > main.tile_origin_top);

        return divide_ceiling(.{
            .dividend = main.height - main.tile_origin_top,
            .divisor = main.tile_height,
        });
    }

    fn tile_count(main: *const Main) u64 {
        assert(main.tile_width > 0);
        assert(main.tile_height > 0);

        const result = @as(u64, main.tiles_across()) * main.tiles_down();

        assert(result > 0);

        return result;
    }

    fn image_width(main: *const Main) u32 {
        assert(main.width > main.origin_left);
        assert(main.width > 0);

        const result = main.width - main.origin_left;

        assert(result > 0);

        return result;
    }

    fn image_height(main: *const Main) u32 {
        assert(main.height > main.origin_top);
        assert(main.height > 0);

        const result = main.height - main.origin_top;

        assert(result > 0);

        return result;
    }
};

const Rectangle = struct {
    bottom: u32,
    left: u32,
    right: u32,
    top: u32,

    fn width(rectangle: Rectangle) u32 {
        assert(rectangle.bottom >= rectangle.top);
        assert(rectangle.right >= rectangle.left);

        return rectangle.right - rectangle.left;
    }

    fn height(rectangle: Rectangle) u32 {
        assert(rectangle.right >= rectangle.left);
        assert(rectangle.bottom >= rectangle.top);

        return rectangle.bottom - rectangle.top;
    }

    fn area(rectangle: Rectangle) u64 {
        assert(rectangle.right >= rectangle.left);
        assert(rectangle.bottom >= rectangle.top);

        const result = @as(u64, rectangle.width()) * rectangle.height();

        assert(result <= @as(u64, rectangle.right) * rectangle.bottom);

        return result;
    }
};

const Resolution = struct {
    band_count: u8,
    bands_first: u32,
    precinct_exponent_horizontal: u5,
    precinct_exponent_vertical: u5,
    precincts_across: u32,
    precincts_down: u32,
    rectangle: Rectangle,

    fn precinct_count(resolution: *const Resolution) u32 {
        assert(resolution.band_count <= 3);
        assert(resolution.precincts_across <= 1 << 24);

        return resolution.precincts_across * resolution.precincts_down;
    }
};

const Band = struct {
    bitplanes: u32,
    blocks_exponent_horizontal: u5,
    blocks_exponent_vertical: u5,
    offset_horizontal: u32,
    offset_vertical: u32,
    orientation: tier1.Orientation,
    precincts_first: u32,
    rectangle: Rectangle,
    step: f32,
};

const PrecinctBand = struct {
    blocks_across: u32,
    blocks_down: u32,
    blocks_first: u32,
    tree_inclusion: u32,
    tree_zero: u32,

    fn block_count(precinct_band: *const PrecinctBand) u32 {
        assert(precinct_band.blocks_across <= 1 << 20);
        assert(precinct_band.blocks_down <= 1 << 20);

        return precinct_band.blocks_across * precinct_band.blocks_down;
    }
};

const Codeblock = struct {
    bitplanes: u32,
    bits_segment: u32,
    contribution_head: u32,
    contribution_tail: u32,
    included: bool,
    passes: u32,
    pending_length: u32,
    pending_passes: u32,
    rectangle: Rectangle,
};

const Contribution = struct {
    length: u32,
    next: u32,
    offset: u32,
};

const Node = struct {
    low: u32,
    parent: u32,
    value: u32,
};

const TileComponent = struct {
    coefficients: []i32,
    rectangle: Rectangle,
    resolutions_first: u32,
};

const Counts = struct {
    bands: u64,
    codeblocks: u64,
    coefficients: u64,
    contributions: u64,
    nodes: u64,
    precinct_bands: u64,
    resolutions: u64,
    side_max: u64,
};

const Geometry = struct {
    bands: []Band,
    codeblocks: []Codeblock,
    components: [components_max]TileComponent,
    nodes: []Node,
    precinct_bands: []PrecinctBand,
    resolutions: []Resolution,
};

const Storage = struct {
    block_data: []u8,
    block_output: []i32,
    coefficients: []i32,
    contributions: []Contribution,
    data: []u8,
    lifting: []i32,
    workspace: *tier1.Workspace,
};

const bands_max: u32 = 3 * levels_max + 1;
const components_max: u32 = 4;
const contribution_none: u32 = std.math.maxInt(u32);
const levels_max: u32 = 32;
const marker_count_max: u32 = 1 << 16;
const node_none: u32 = std.math.maxInt(u32);
const signature_box = "\x00\x00\x00\x0cjP  \r\n\x87\n";
const signature_codestream = "\xff\x4f\xff\x51";
const value_unknown: u32 = std.math.maxInt(u32);

pub fn matches(bytes: []const u8) bool {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(signature_box.len == 12);

    if (std.mem.startsWith(u8, bytes, signature_box)) return true;

    return std.mem.startsWith(u8, bytes, signature_codestream);
}

pub fn header(bytes: []const u8) Error!Header {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(components_max == 4);

    var main: Main = undefined;

    try main_read(&main, bytes);

    const scratch = try scratch_bytes_of(&main);

    return image.header_checked(
        .{ .height = main.image_height(), .width = main.image_width() },
        scratch,
    );
}

pub fn decode(bytes: []const u8, buffers: Buffers) Error!void {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(buffers.pixels.len % 3 == 0);

    var main: Main = undefined;

    try main_read(&main, bytes);

    if (buffers.pixels.len != @as(u64, main.image_width()) * main.image_height() * 3) {
        return error.ImageInvalid;
    }

    for (0..@intCast(main.tile_count())) |tile| {
        var scratch: image.Scratch = .init(buffers.scratch);

        try tile_decode(&main, &.{
            .pixels = buffers.pixels,
            .scratch = &scratch,
            .tile = @intCast(tile),
        });
    }
}

fn codestream_of(bytes: []const u8) Error![]const u8 {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(signature_codestream.len == 4);

    if (std.mem.startsWith(u8, bytes, signature_codestream)) return bytes;

    var position: u64 = 0;

    for (0..marker_count_max) |_| {
        if (position + 8 > bytes.len) return error.ImageInvalid;

        var length: u64 = try image.read_big(u32, bytes, position);
        var header_bytes: u64 = 8;

        if (length == 1) {
            length = try image.read_big(u64, bytes, position + 8);
            header_bytes = 16;
        }

        if (length == 0) length = bytes.len - position;
        if (length < header_bytes) return error.ImageInvalid;
        if (position + length > bytes.len) return error.ImageInvalid;

        const kind = bytes[@intCast(position + 4)..][0..4];

        if (std.mem.eql(u8, kind, "jp2c")) {
            return bytes[@intCast(position + header_bytes)..@intCast(position + length)];
        }

        position += length;
    }

    return error.ImageInvalid;
}

fn main_read(main: *Main, bytes: []const u8) Error!void {
    assert(bytes.len <= image.encoded_bytes_max);
    assert(components_max > 0);

    const codestream = try codestream_of(bytes);

    if (!std.mem.startsWith(u8, codestream, signature_codestream)) return error.ImageInvalid;

    main.codestream = codestream;
    main.component_count = 0;
    main.layers = 0;

    var position: u64 = 2;

    for (0..marker_count_max) |_| {
        const marker = try image.read_big(u16, codestream, position);

        if (marker == 0xff90) {
            main.tiles_offset = position;

            try main_check(main);

            return;
        }

        const length = try image.read_big(u16, codestream, position + 2);

        if (length < 2) return error.ImageInvalid;
        if (marker < 0xff00) return error.ImageInvalid;

        const data = try image.slice_checked(
            codestream,
            .{ .length = length - 2, .offset = position + 4 },
        );

        try main_marker_apply(main, marker, data);
        position += 2 + @as(u64, length);
    }

    return error.ImageInvalid;
}

fn main_check(main: *const Main) Error!void {
    assert(main.codestream.len > 0);
    assert(main.tiles_offset > 0);

    if (main.component_count == 0) return error.ImageInvalid;
    if (main.layers == 0) return error.ImageInvalid;

    for (main.components[1..main.component_count]) |component| {
        if (component.coding.reversible != main.components[0].coding.reversible) {
            return error.ImageUnsupported;
        }
    }
}

fn main_marker_apply(main: *Main, marker: u16, data: []const u8) Error!void {
    assert(data.len < 1 << 16);
    assert(marker >= 0xff00);

    switch (marker) {
        0xff51 => try size_read(main, data),
        0xff52 => {
            if (main.component_count == 0) return error.ImageInvalid;

            try coding_default_read(main, data);
        },
        0xff53 => try coding_component_read(main, data),
        0xff5c => {
            if (main.component_count == 0) return error.ImageInvalid;

            for (main.components[0..main.component_count]) |*component| {
                try quantization_read(&component.quantization, data);
            }
        },
        0xff5d => {
            const index = try component_index_read(main, data);

            try quantization_read(&main.components[index].quantization, data[1..]);
        },
        0xff5e, 0xff5f, 0xff60 => return error.ImageUnsupported,
        else => {},
    }
}

fn component_index_read(main: *const Main, data: []const u8) Error!u8 {
    assert(data.len < 1 << 16);
    assert(main.component_count <= components_max);

    if (main.component_count == 0) return error.ImageInvalid;
    if (data.len < 1) return error.ImageInvalid;
    if (data[0] >= main.component_count) return error.ImageInvalid;

    return data[0];
}

fn size_read(main: *Main, data: []const u8) Error!void {
    assert(data.len < 1 << 16);
    assert(components_max > 0);

    if (data.len < 36) return error.ImageInvalid;

    main.width = std.mem.readInt(u32, data[2..6], .big);
    main.height = std.mem.readInt(u32, data[6..10], .big);
    main.origin_left = std.mem.readInt(u32, data[10..14], .big);
    main.origin_top = std.mem.readInt(u32, data[14..18], .big);
    main.tile_width = std.mem.readInt(u32, data[18..22], .big);
    main.tile_height = std.mem.readInt(u32, data[22..26], .big);
    main.tile_origin_left = std.mem.readInt(u32, data[26..30], .big);
    main.tile_origin_top = std.mem.readInt(u32, data[30..34], .big);

    const count = std.mem.readInt(u16, data[34..36], .big);

    if (count == 0) return error.ImageInvalid;
    if (count > components_max) return error.ImageUnsupported;
    if (data.len < 36 + @as(u64, count) * 3) return error.ImageInvalid;

    try size_check(main);

    for (0..count) |index| {
        const fields = data[36 + index * 3 ..][0..3];
        const component = &main.components[index];

        component.precision = (fields[0] & 0x7f) + 1;
        component.signed = fields[0] & 0x80 != 0;
        component.subsample_horizontal = fields[1];
        component.subsample_vertical = fields[2];

        if (component.precision != 8) return error.ImageUnsupported;
        if (component.signed) return error.ImageUnsupported;
        if (component.subsample_horizontal != 1) return error.ImageUnsupported;
        if (component.subsample_vertical != 1) return error.ImageUnsupported;
    }

    main.component_count = @intCast(count);
}

fn size_check(main: *const Main) Error!void {
    assert(main.component_count <= components_max);
    assert(components_max > 0);

    if (main.width <= main.origin_left) return error.ImageInvalid;
    if (main.height <= main.origin_top) return error.ImageInvalid;
    if (main.tile_width == 0) return error.ImageInvalid;
    if (main.tile_height == 0) return error.ImageInvalid;
    if (main.tile_origin_left > main.origin_left) return error.ImageInvalid;
    if (main.tile_origin_top > main.origin_top) return error.ImageInvalid;
    const tile_right = main.tile_origin_left + @as(u64, main.tile_width);
    const tile_bottom = main.tile_origin_top + @as(u64, main.tile_height);

    if (tile_right <= main.origin_left) return error.ImageInvalid;
    if (tile_bottom <= main.origin_top) return error.ImageInvalid;
}

fn coding_default_read(main: *Main, data: []const u8) Error!void {
    assert(main.component_count > 0);
    assert(data.len < 1 << 16);

    if (data.len < 10) return error.ImageInvalid;

    const style = data[0];

    main.sop = style & 2 != 0;
    main.eph = style & 4 != 0;

    main.progression = std.enums.fromInt(Progression, data[1]) orelse {
        return error.ImageInvalid;
    };

    main.layers = std.mem.readInt(u16, data[2..4], .big);
    main.multiple_component_transform = data[4] == 1;

    if (main.layers == 0) return error.ImageInvalid;
    if (data[4] > 1) return error.ImageInvalid;

    for (main.components[0..main.component_count]) |*component| {
        try coding_parameters_read(&component.coding, data[5..], style & 1 != 0);
    }
}

fn coding_component_read(main: *Main, data: []const u8) Error!void {
    assert(data.len < 1 << 16);
    assert(main.component_count <= components_max);

    const index = try component_index_read(main, data);

    if (data.len < 2) return error.ImageInvalid;

    const coding = &main.components[index].coding;

    try coding_parameters_read(coding, data[2..], data[1] & 1 != 0);
}

fn coding_parameters_read(coding: *Coding, data: []const u8, precincts: bool) Error!void {
    assert(data.len < 1 << 16);
    assert(coding.precinct_exponents.len == levels_max + 1);

    if (data.len < 5) return error.ImageInvalid;

    coding.levels = data[0];

    if (coding.levels > levels_max) return error.ImageInvalid;

    const width_exponent = @as(u32, data[1] & 15) + 2;
    const height_exponent = @as(u32, data[2] & 15) + 2;

    if (width_exponent > 10) return error.ImageInvalid;
    if (height_exponent > 10) return error.ImageInvalid;
    if (width_exponent + height_exponent > 12) return error.ImageInvalid;

    coding.codeblock_width_exponent = @intCast(width_exponent);
    coding.codeblock_height_exponent = @intCast(height_exponent);
    coding.codeblock_style = data[3];
    coding.reversible = data[4] == 1;

    const styles_accepted = tier1.styles_supported | 16;

    if (coding.codeblock_style & ~styles_accepted != 0) return error.ImageUnsupported;

    @memset(&coding.precinct_exponents, 0xff);

    if (!precincts) return;
    if (data.len < 5 + @as(u64, coding.levels) + 1) return error.ImageInvalid;

    for (0..@as(u32, coding.levels) + 1) |index| {
        coding.precinct_exponents[index] = data[5 + index];
    }
}

fn quantization_read(quantization: *Quantization, data: []const u8) Error!void {
    assert(data.len < 1 << 16);
    assert(quantization.exponents.len == bands_max);

    if (data.len < 2) return error.ImageInvalid;

    const style = data[0] & 31;

    quantization.guard = data[0] >> 5;

    @memset(&quantization.mantissas, 0);

    switch (style) {
        0 => {
            const count = @min(data.len - 1, bands_max);

            for (0..count) |index| quantization.exponents[index] = data[1 + index] >> 3;
        },
        1 => {
            if (data.len < 3) return error.ImageInvalid;

            quantization_derive(quantization, std.mem.readInt(u16, data[1..3], .big));
        },
        2 => {
            const count = @min(@divFloor(data.len - 1, 2), bands_max);

            for (0..count) |index| {
                const value = std.mem.readInt(u16, data[1 + index * 2 ..][0..2], .big);

                quantization.exponents[index] = @intCast(value >> 11);
                quantization.mantissas[index] = value & 0x7ff;
            }
        },
        else => return error.ImageInvalid,
    }
}

fn quantization_derive(quantization: *Quantization, value: u16) void {
    assert(quantization.exponents.len == bands_max);

    const exponent: u32 = value >> 11;

    for (&quantization.exponents, &quantization.mantissas, 0..) |*target, *mantissa, band| {
        const decrement: u32 = if (band == 0) 0 else @intCast(@divFloor(band - 1, 3));

        target.* = @intCast(exponent -| decrement);
        mantissa.* = value & 0x7ff;
    }
}

const Quotient = struct {
    dividend: u64,
    divisor: u64,
};

fn divide_ceiling(quotient: Quotient) u32 {
    assert(quotient.divisor > 0);
    assert(quotient.dividend <= std.math.maxInt(u32));

    const result: u32 = @intCast(std.math.divCeil(u64, quotient.dividend, quotient.divisor) catch {
        unreachable;
    });

    assert(@as(u64, result) * quotient.divisor >= quotient.dividend);

    return result;
}

fn divide_ceiling_power(value: u32, exponent: u6) u32 {
    assert(exponent <= levels_max);

    const divisor = @as(u64, 1) << exponent;
    const result: u32 = @truncate((@as(u64, value) +| (divisor - 1)) >> exponent);

    assert(result <= value);

    return result;
}

fn tile_rectangle(main: *const Main, tile: u32) Rectangle {
    assert(tile < main.tile_count());
    assert(main.tile_width > 0);

    const column = tile % main.tiles_across();
    const row = @divFloor(tile, main.tiles_across());
    const left = @as(u64, main.tile_origin_left) + @as(u64, column) * main.tile_width;
    const top = @as(u64, main.tile_origin_top) + @as(u64, row) * main.tile_height;

    const result: Rectangle = .{
        .bottom = @intCast(@min(top + main.tile_height, main.height)),
        .left = @intCast(@max(left, main.origin_left)),
        .right = @intCast(@min(left + main.tile_width, main.width)),
        .top = @intCast(@max(top, main.origin_top)),
    };

    assert(result.right > result.left);

    return result;
}

const Exponents = struct {
    horizontal: u5,
    vertical: u5,
};

fn precinct_exponents_of(coding: *const Coding, resolution: u32) Exponents {
    assert(resolution <= coding.levels);
    assert(coding.levels <= levels_max);

    const value = coding.precinct_exponents[resolution];

    if (value == 0xff) return .{ .horizontal = 15, .vertical = 15 };

    return .{ .horizontal = @intCast(value & 15), .vertical = @intCast(value >> 4) };
}

fn precincts_spanned(start: u32, span: Span) u32 {
    assert(span.exponent <= 31);
    assert(span.end >= start);

    if (span.end == start) return 0;

    const result = divide_ceiling_power(span.end, span.exponent) - (start >> span.exponent);

    assert(result > 0);

    return result;
}

const Span = struct {
    end: u32,
    exponent: u5,
};

const Builder = struct {
    counts: Counts,
    geometry: ?*Geometry,

    fn resolution_add(builder: *Builder, resolution: *const Resolution) u32 {
        assert(resolution.rectangle.right >= resolution.rectangle.left);
        assert(resolution.band_count <= 3);

        const result: u32 = @intCast(builder.counts.resolutions);

        if (builder.geometry) |geometry| geometry.resolutions[result] = resolution.*;

        builder.counts.resolutions += 1;

        assert(builder.counts.resolutions == @as(u64, result) + 1);

        return result;
    }

    fn band_add(builder: *Builder, band: *const Band) void {
        assert(band.rectangle.right >= band.rectangle.left);
        assert(band.blocks_exponent_horizontal <= 15);

        const index: u32 = @intCast(builder.counts.bands);

        if (builder.geometry) |geometry| geometry.bands[index] = band.*;

        builder.counts.bands += 1;
    }
};

fn geometry_build(main: *const Main, tile: u32, builder: *Builder) Error!void {
    assert(tile < main.tile_count());
    assert(main.component_count > 0);

    const rectangle = tile_rectangle(main, tile);

    builder.counts = std.mem.zeroes(Counts);

    for (main.components[0..main.component_count], 0..) |*component, index| {
        if (builder.geometry) |geometry| {
            geometry.components[index].rectangle = rectangle;
            geometry.components[index].resolutions_first = @intCast(builder.counts.resolutions);
        }

        const side = @max(rectangle.width(), rectangle.height());

        builder.counts.coefficients += rectangle.area();
        builder.counts.side_max = @max(builder.counts.side_max, side);

        for (0..@as(u32, component.coding.levels) + 1) |resolution_index| {
            const place: ResolutionPlace = .{
                .index = @intCast(resolution_index),
                .tile = rectangle,
            };

            try resolution_build(main, component, &place, builder);
        }
    }
}

const ResolutionPlace = struct {
    index: u32,
    tile: Rectangle,
};

fn resolution_build(
    main: *const Main,
    component: *const Component,
    place: *const ResolutionPlace,
    builder: *Builder,
) Error!void {
    assert(place.index <= component.coding.levels);
    assert(main.layers > 0);

    const shift: u6 = @intCast(component.coding.levels - place.index);

    const rectangle: Rectangle = .{
        .bottom = divide_ceiling_power(place.tile.bottom, shift),
        .left = divide_ceiling_power(place.tile.left, shift),
        .right = divide_ceiling_power(place.tile.right, shift),
        .top = divide_ceiling_power(place.tile.top, shift),
    };

    const exponents = precinct_exponents_of(&component.coding, place.index);

    if (place.index > 0) {
        if (exponents.horizontal == 0) return error.ImageInvalid;
        if (exponents.vertical == 0) return error.ImageInvalid;
    }

    const span_horizontal: Span = .{ .end = rectangle.right, .exponent = exponents.horizontal };
    const span_vertical: Span = .{ .end = rectangle.bottom, .exponent = exponents.vertical };

    _ = builder.resolution_add(&.{
        .band_count = if (place.index == 0) 1 else 3,
        .bands_first = @intCast(builder.counts.bands),
        .precinct_exponent_horizontal = exponents.horizontal,
        .precinct_exponent_vertical = exponents.vertical,
        .precincts_across = precincts_spanned(rectangle.left, span_horizontal),
        .precincts_down = precincts_spanned(rectangle.top, span_vertical),
        .rectangle = rectangle,
    });

    const orientations: []const tier1.Orientation = if (place.index == 0)
        &.{.low_low}
    else
        &.{ .high_low, .low_high, .high_high };

    for (orientations, 0..) |orientation, band_index| {
        const band_place: BandPlace = .{
            .band_index = @intCast(band_index),
            .orientation = orientation,
            .resolution = place.index,
            .resolution_rectangle = rectangle,
            .tile = place.tile,
        };

        try band_build(main, component, &band_place, builder);
    }
}

const BandPlace = struct {
    band_index: u32,
    orientation: tier1.Orientation,
    resolution: u32,
    resolution_rectangle: Rectangle,
    tile: Rectangle,
};

fn band_build(
    main: *const Main,
    component: *const Component,
    place: *const BandPlace,
    builder: *Builder,
) Error!void {
    assert(place.band_index < 3);
    assert(main.layers > 0);

    const coding = &component.coding;
    const rectangle = band_rectangle(coding, place);
    const quantization_index = if (place.resolution == 0)
        0
    else
        3 * (place.resolution - 1) + 1 + place.band_index;
    const exponent = component.quantization.exponents[quantization_index];
    const bitplanes = @as(u32, exponent) + component.quantization.guard -| 1;
    const exponents = precinct_exponents_of(coding, place.resolution);
    const scale: u5 = if (place.resolution == 0) 0 else 1;

    const group: Exponents = .{
        .horizontal = exponents.horizontal - scale,
        .vertical = exponents.vertical - scale,
    };

    const blocks: Exponents = .{
        .horizontal = @min(coding.codeblock_width_exponent, group.horizontal),
        .vertical = @min(coding.codeblock_height_exponent, group.vertical),
    };

    const resolution = place.resolution_rectangle;
    const high_horizontal = place.orientation == .high_low or place.orientation == .high_high;
    const high_vertical = place.orientation == .low_high or place.orientation == .high_high;

    if (resolution.left > std.math.maxInt(u32) - resolution.width()) return error.ImageInvalid;
    if (resolution.top > std.math.maxInt(u32) - resolution.height()) return error.ImageInvalid;
    if (resolution.width() > 1 << 24) return error.ImageInvalid;
    if (resolution.height() > 1 << 24) return error.ImageInvalid;

    const low_width = low_size(.{ .length = resolution.width(), .start = resolution.left });
    const low_height = low_size(.{ .length = resolution.height(), .start = resolution.top });

    builder.band_add(&.{
        .bitplanes = bitplanes,
        .blocks_exponent_horizontal = blocks.horizontal,
        .blocks_exponent_vertical = blocks.vertical,
        .offset_horizontal = if (high_horizontal) low_width else 0,
        .offset_vertical = if (high_vertical) low_height else 0,
        .orientation = place.orientation,
        .precincts_first = @intCast(builder.counts.precinct_bands),
        .rectangle = rectangle,
        .step = if (component.precision > 0)
            try step_of(component, quantization_index)
        else
            return error.ImageInvalid,
    });

    const precinct_place: PrecinctPlace = .{
        .band = rectangle,
        .blocks = blocks,
        .group = group,
        .resolution = resolution,
        .resolution_exponents = exponents,
    };

    try precincts_build(main, &precinct_place, builder);
}

fn band_rectangle(coding: *const Coding, place: *const BandPlace) Rectangle {
    assert(place.resolution <= coding.levels);
    assert(place.band_index < 3);

    const level: u6 = @intCast(if (place.resolution == 0)
        coding.levels
    else
        coding.levels - place.resolution + 1);
    const high_horizontal = place.orientation == .high_low or place.orientation == .high_high;
    const high_vertical = place.orientation == .low_high or place.orientation == .high_high;
    const half: u64 = if (level == 0) 0 else @as(u64, 1) << (level - 1);
    const shift_horizontal = if (high_horizontal) half else 0;
    const shift_vertical = if (high_vertical) half else 0;

    const result: Rectangle = .{
        .bottom = band_coordinate(place.tile.bottom, .{ .level = level, .shift = shift_vertical }),
        .left = band_coordinate(place.tile.left, .{ .level = level, .shift = shift_horizontal }),
        .right = band_coordinate(place.tile.right, .{ .level = level, .shift = shift_horizontal }),
        .top = band_coordinate(place.tile.top, .{ .level = level, .shift = shift_vertical }),
    };

    assert(result.right >= result.left);

    return result;
}

fn step_of(component: *const Component, index: u32) Error!f32 {
    assert(index < bands_max);
    assert(component.precision > 0);

    const exponent: i32 = component.quantization.exponents[index];
    const mantissa: f64 = @floatFromInt(component.quantization.mantissas[index]);
    const scale = std.math.ldexp(@as(f64, 1.0), @as(i32, component.precision) - exponent);
    const step: f32 = @floatCast((1.0 + mantissa / 2048.0) * scale);
    const result = 0.5 * step;

    if (!std.math.isFinite(result)) return error.ImageInvalid;
    if (result <= 0) return error.ImageInvalid;

    assert(result > 0);

    return result;
}

fn low_size(span: wavelet.Span) u32 {
    assert(span.length <= 1 << 24);
    assert(span.start <= std.math.maxInt(u32) - span.length);

    if (span.length == 0) return 0;

    return wavelet.low_count_of(span);
}

const BandShift = struct {
    level: u6,
    shift: u64,
};

fn band_coordinate(coordinate: u32, band_shift: BandShift) u32 {
    assert(band_shift.level <= levels_max);

    const value = @as(u64, coordinate) -| band_shift.shift;
    const result = divide_ceiling_power(@truncate(value), band_shift.level);

    assert(result <= coordinate);

    return result;
}

const PrecinctPlace = struct {
    band: Rectangle,
    blocks: Exponents,
    group: Exponents,
    resolution: Rectangle,
    resolution_exponents: Exponents,
};

fn precincts_build(main: *const Main, place: *const PrecinctPlace, builder: *Builder) Error!void {
    assert(place.blocks.horizontal <= place.group.horizontal);
    assert(main.layers > 0);

    const exponent_horizontal = place.resolution_exponents.horizontal;
    const exponent_vertical = place.resolution_exponents.vertical;
    const resolution = place.resolution;

    const across = precincts_spanned(resolution.left, .{
        .end = resolution.right,
        .exponent = exponent_horizontal,
    });

    const down = precincts_spanned(resolution.top, .{
        .end = resolution.bottom,
        .exponent = exponent_vertical,
    });

    const scale_horizontal: u6 = exponent_horizontal - place.group.horizontal;
    const scale_vertical: u6 = exponent_vertical - place.group.vertical;
    const aligned_left = (resolution.left >> exponent_horizontal) << exponent_horizontal;
    const aligned_top = (resolution.top >> exponent_vertical) << exponent_vertical;
    const start_left = divide_ceiling_power(aligned_left, scale_horizontal);
    const start_top = divide_ceiling_power(aligned_top, scale_vertical);
    const size_horizontal = @as(u64, 1) << place.group.horizontal;
    const size_vertical = @as(u64, 1) << place.group.vertical;

    for (0..down) |row| {
        for (0..across) |column| {
            const group_left = start_left + @as(u64, column) * size_horizontal;
            const group_top = start_top + @as(u64, row) * size_vertical;
            const left: u32 = @intCast(@max(group_left, place.band.left));
            const top: u32 = @intCast(@max(group_top, place.band.top));
            const right: u32 = @intCast(@min(group_left + size_horizontal, place.band.right));
            const bottom: u32 = @intCast(@min(group_top + size_vertical, place.band.bottom));

            const precinct: Rectangle = .{
                .bottom = @max(top, bottom),
                .left = left,
                .right = @max(left, right),
                .top = top,
            };

            try precinct_build(main, precinct, place.blocks, builder);
        }
    }
}

fn precinct_build(
    main: *const Main,
    precinct: Rectangle,
    exponents: Exponents,
    builder: *Builder,
) Error!void {
    assert(exponents.horizontal <= 15);
    assert(precinct.right >= precinct.left);

    var extent: Extent = .{ .across = 0, .down = 0 };

    if (precinct.right > precinct.left) {
        if (precinct.bottom > precinct.top) {
            extent = .{
                .across = precincts_spanned(precinct.left, .{
                    .end = precinct.right,
                    .exponent = exponents.horizontal,
                }),
                .down = precincts_spanned(precinct.top, .{
                    .end = precinct.bottom,
                    .exponent = exponents.vertical,
                }),
            };
        }
    }

    const index: u32 = @intCast(builder.counts.precinct_bands);
    const blocks_first: u32 = @intCast(builder.counts.codeblocks);
    const tree_inclusion: u32 = @intCast(builder.counts.nodes);
    const tree_size = tree_node_count(extent);
    const block_count = @as(u64, extent.across) * extent.down;

    builder.counts.precinct_bands += 1;
    builder.counts.codeblocks += block_count;
    builder.counts.nodes += 2 * tree_size;
    builder.counts.contributions += block_count * main.layers;

    const geometry = builder.geometry orelse return;

    geometry.precinct_bands[index] = .{
        .blocks_across = extent.across,
        .blocks_down = extent.down,
        .blocks_first = blocks_first,
        .tree_inclusion = tree_inclusion,
        .tree_zero = tree_inclusion + tree_size,
    };

    tree_build(geometry.nodes[tree_inclusion..][0..tree_size], extent);
    tree_build(geometry.nodes[tree_inclusion + tree_size ..][0..tree_size], extent);

    const blocks = geometry.codeblocks[blocks_first..][0..@intCast(block_count)];

    blocks_build(blocks, &.{ .exponents = exponents, .extent = extent, .precinct = precinct });
}

const BlocksPlace = struct {
    exponents: Exponents,
    extent: Extent,
    precinct: Rectangle,
};

fn blocks_build(blocks: []Codeblock, place: *const BlocksPlace) void {
    assert(blocks.len == @as(u64, place.extent.across) * place.extent.down);
    assert(place.exponents.vertical <= 15);

    const precinct = place.precinct;
    const grid_left = (precinct.left >> place.exponents.horizontal) << place.exponents.horizontal;
    const grid_top = (precinct.top >> place.exponents.vertical) << place.exponents.vertical;
    const size_horizontal = @as(u64, 1) << place.exponents.horizontal;
    const size_vertical = @as(u64, 1) << place.exponents.vertical;

    for (0..place.extent.down) |row| {
        for (0..place.extent.across) |column| {
            const left = grid_left + column * size_horizontal;
            const top = grid_top + row * size_vertical;

            blocks[row * place.extent.across + column] = .{
                .bitplanes = 0,
                .bits_segment = 3,
                .contribution_head = contribution_none,
                .contribution_tail = contribution_none,
                .included = false,
                .passes = 0,
                .pending_length = 0,
                .pending_passes = 0,
                .rectangle = .{
                    .bottom = @intCast(@min(top + size_vertical, precinct.bottom)),
                    .left = @intCast(@max(left, precinct.left)),
                    .right = @intCast(@min(left + size_horizontal, precinct.right)),
                    .top = @intCast(@max(top, precinct.top)),
                },
            };
        }
    }
}

const Extent = struct {
    across: u32,
    down: u32,
};

fn tree_node_count(extent: Extent) u32 {
    assert(extent.across <= 1 << 20);
    assert(extent.down <= 1 << 20);

    if (extent.across == 0) return 0;
    if (extent.down == 0) return 0;

    var width = extent.across;
    var height = extent.down;
    var total: u32 = 0;

    for (0..64) |_| {
        total += width * height;

        if (width == 1) {
            if (height == 1) break;
        }

        width = (width + 1) >> 1;
        height = (height + 1) >> 1;
    }

    assert(total >= @as(u64, extent.across) * extent.down);

    return total;
}

fn tree_build(nodes: []Node, extent: Extent) void {
    assert(nodes.len == tree_node_count(extent));
    assert(extent.across <= 1 << 20);

    if (nodes.len == 0) return;

    var width = extent.across;
    var height = extent.down;
    var level_start: u32 = 0;

    for (0..64) |_| {
        const parent_start = level_start + width * height;
        const parent_width = (width + 1) >> 1;
        const last = width == 1 and height == 1;

        for (0..height) |row| {
            for (0..width) |column| {
                const index = level_start + row * width + column;
                const parent_index = parent_start + (row >> 1) * parent_width + (column >> 1);
                const parent: u32 = if (last) node_none else @intCast(parent_index);

                nodes[index] = .{ .low = 0, .parent = parent, .value = value_unknown };
            }
        }

        if (last) return;

        level_start = parent_start;
        width = parent_width;
        height = (height + 1) >> 1;
    }
}

fn scratch_bytes_of(main: *const Main) Error!u64 {
    assert(main.component_count > 0);
    assert(main.layers > 0);

    const tile_count = main.tile_count();

    if (tile_count > 1 << 16) return error.ImageUnsupported;

    var largest: u64 = 0;

    for (0..@intCast(tile_count)) |tile| {
        var builder: Builder = .{ .counts = undefined, .geometry = null };

        try geometry_build(main, @intCast(tile), &builder);

        largest = @max(largest, tile_bytes_of(main, &builder.counts));
    }

    assert(largest > 0);

    return largest;
}

fn tile_bytes_of(main: *const Main, counts: *const Counts) u64 {
    assert(counts.resolutions > 0);
    assert(main.codestream.len > 0);

    var total: u64 = 0;

    total += 2 * image.size_aligned(main.codestream.len);
    total += image.size_aligned(counts.coefficients * @sizeOf(i32));
    total += image.size_aligned(counts.resolutions * @sizeOf(Resolution));
    total += image.size_aligned(counts.bands * @sizeOf(Band));
    total += image.size_aligned(counts.precinct_bands * @sizeOf(PrecinctBand));
    total += image.size_aligned(counts.codeblocks * @sizeOf(Codeblock));
    total += image.size_aligned(counts.nodes * @sizeOf(Node));
    total += image.size_aligned(counts.contributions * @sizeOf(Contribution));
    total += image.size_aligned(counts.side_max * @sizeOf(i32));
    total += image.size_aligned(tier1.block_area_max * @sizeOf(i32));
    total += image.size_aligned(@sizeOf(tier1.Workspace));

    assert(total >= main.codestream.len);

    return total;
}

const TileTarget = struct {
    pixels: []u8,
    scratch: *image.Scratch,
    tile: u32,
};

fn tile_decode(main: *const Main, target: *const TileTarget) Error!void {
    assert(target.tile < main.tile_count());
    assert(target.pixels.len == @as(u64, main.image_width()) * main.image_height() * 3);

    var builder: Builder = .{ .counts = undefined, .geometry = null };

    try geometry_build(main, target.tile, &builder);

    var geometry: Geometry = .{
        .bands = try target.scratch.take(Band, builder.counts.bands),
        .codeblocks = try target.scratch.take(Codeblock, builder.counts.codeblocks),
        .components = undefined,
        .nodes = try target.scratch.take(Node, builder.counts.nodes),
        .precinct_bands = try target.scratch.take(PrecinctBand, builder.counts.precinct_bands),
        .resolutions = try target.scratch.take(Resolution, builder.counts.resolutions),
    };

    const storage = try storage_take(main, target.scratch, &builder.counts);

    builder.geometry = &geometry;

    try geometry_build(main, target.tile, &builder);

    coefficients_assign(main, &geometry, storage.coefficients);

    const data = try tile_data_gather(main, target.tile, storage.data);

    var packets: Packets = .{
        .contributions = storage.contributions,
        .contributions_used = 0,
        .data = data,
        .geometry = &geometry,
        .main = main,
        .position = 0,
    };

    try packets_read(&packets, target.tile);

    try blocks_decode(main, &geometry, &.{
        .block_data = storage.block_data,
        .block_output = storage.block_output,
        .contributions = storage.contributions[0..packets.contributions_used],
        .data = data,
        .workspace = storage.workspace,
    });

    for (main.components[0..main.component_count], 0..) |*component, index| {
        component_reconstruct(&geometry, component, &.{
            .index = @intCast(index),
            .lifting = storage.lifting,
        });
    }

    tile_store(main, &geometry, target.pixels);
}

fn storage_take(main: *const Main, scratch: *image.Scratch, counts: *const Counts) Error!Storage {
    assert(counts.resolutions > 0);
    assert(main.codestream.len > 0);

    const workspaces = try scratch.take(tier1.Workspace, 1);

    const result: Storage = .{
        .block_data = try scratch.take(u8, main.codestream.len),
        .block_output = try scratch.take(i32, tier1.block_area_max),
        .coefficients = try scratch.take(i32, counts.coefficients),
        .contributions = try scratch.take(Contribution, counts.contributions),
        .data = try scratch.take(u8, main.codestream.len),
        .lifting = try scratch.take(i32, counts.side_max),
        .workspace = &workspaces[0],
    };

    assert(result.coefficients.len == counts.coefficients);

    return result;
}

fn coefficients_assign(main: *const Main, geometry: *Geometry, coefficients: []i32) void {
    assert(main.component_count > 0);
    assert(coefficients.len > 0);

    var offset: u64 = 0;

    for (geometry.components[0..main.component_count]) |*component| {
        const area = component.rectangle.area();

        component.coefficients = coefficients[@intCast(offset)..][0..@intCast(area)];
        offset += area;
    }

    assert(offset == coefficients.len);

    @memset(coefficients, 0);
}

fn tile_data_gather(main: *const Main, tile: u32, storage: []u8) Error![]const u8 {
    assert(storage.len == main.codestream.len);
    assert(tile < main.tile_count());

    var position = main.tiles_offset;
    var used: u64 = 0;

    for (0..marker_count_max) |_| {
        if (position + 2 > main.codestream.len) break;

        const marker = try image.read_big(u16, main.codestream, position);

        if (marker == 0xffd9) break;
        if (marker != 0xff90) return error.ImageInvalid;

        const index = try image.read_big(u16, main.codestream, position + 4);
        const declared = try image.read_big(u32, main.codestream, position + 6);
        const end = if (declared == 0) main.codestream.len else position + declared;

        if (end > main.codestream.len) return error.ImageInvalid;

        if (declared != 0) {
            if (declared < 14) return error.ImageInvalid;
        }

        const bounds: Bounds = .{ .end = end, .start = position + 12 };
        const body = try tile_part_body(main.codestream, bounds);

        const copied: usize = if (index == tile) body.len else 0;

        @memcpy(storage[@intCast(used)..][0..copied], body[0..copied]);
        used += copied;
        position = end;
    }

    return storage[0..@intCast(used)];
}

const Bounds = struct {
    end: u64,
    start: u64,
};

fn tile_part_body(codestream: []const u8, bounds: Bounds) Error![]const u8 {
    assert(bounds.end <= codestream.len);
    assert(codestream.len <= image.encoded_bytes_max);

    var position = bounds.start;

    for (0..marker_count_max) |_| {
        if (position + 2 > bounds.end) return error.ImageInvalid;

        const marker = try image.read_big(u16, codestream, position);

        if (marker == 0xff93) return codestream[@intCast(position + 2)..@intCast(bounds.end)];

        switch (marker) {
            0xff52, 0xff53, 0xff5c, 0xff5d, 0xff5e, 0xff5f => return error.ImageUnsupported,
            else => {},
        }

        const length = try image.read_big(u16, codestream, position + 2);

        position += 2 + @as(u64, length);
    }

    return error.ImageInvalid;
}

const Packets = struct {
    contributions: []Contribution,
    contributions_used: u32,
    data: []const u8,
    geometry: *Geometry,
    main: *const Main,
    position: u64,
};

const BitReader = struct {
    buffer: u32,
    bytes: []const u8,
    count: u32,
    position: u64,

    fn byte_in(reader: *BitReader) void {
        assert(reader.position <= reader.bytes.len);
        assert(reader.count == 0);

        reader.buffer = (reader.buffer << 8) & 0xffff;
        reader.count = if (reader.buffer == 0xff00) 7 else 8;

        if (reader.position < reader.bytes.len) {
            reader.buffer |= reader.bytes[@intCast(reader.position)];
            reader.position += 1;
        }
    }

    fn bit(reader: *BitReader) u1 {
        assert(reader.count <= 8);
        assert(reader.position <= reader.bytes.len);

        if (reader.count == 0) reader.byte_in();

        reader.count -= 1;

        assert(reader.count < 8);

        return @intCast((reader.buffer >> @intCast(reader.count)) & 1);
    }

    fn bits(reader: *BitReader, width: u32) u32 {
        assert(width <= 32);
        assert(reader.count <= 8);

        var result: u32 = 0;

        for (0..width) |_| result = (result << 1) | reader.bit();

        if (width < 32) assert(result < @as(u64, 1) << @intCast(width));

        return result;
    }

    fn align_byte(reader: *BitReader) void {
        assert(reader.count <= 8);
        assert(reader.position <= reader.bytes.len);

        if (reader.buffer & 0xff == 0xff) {
            reader.count = 0;
            reader.byte_in();
        }

        reader.count = 0;
    }
};

fn packets_read(packets: *Packets, tile: u32) Error!void {
    assert(packets.position == 0);
    assert(tile < packets.main.tile_count());

    const levels_largest = levels_largest_of(packets.main);

    switch (packets.main.progression) {
        .layer_resolution_component_position => for (0..packets.main.layers) |layer| {
            for (0..levels_largest + 1) |resolution| {
                try components_read(packets, .{
                    .component = 0,
                    .layer = @intCast(layer),
                    .resolution = @intCast(resolution),
                });
            }
        },
        .resolution_layer_component_position => for (0..levels_largest + 1) |resolution| {
            for (0..packets.main.layers) |layer| {
                try components_read(packets, .{
                    .component = 0,
                    .layer = @intCast(layer),
                    .resolution = @intCast(resolution),
                });
            }
        },
        else => try positions_read(packets, tile),
    }
}

fn components_read(packets: *Packets, place: PacketPlace) Error!void {
    assert(place.component == 0);
    assert(place.layer < packets.main.layers);

    for (0..packets.main.component_count) |component| {
        var at = place;

        at.component = @intCast(component);

        try precincts_read(packets, at);
    }
}

fn levels_largest_of(main: *const Main) u32 {
    assert(main.component_count > 0);
    assert(main.component_count <= components_max);

    var largest: u32 = 0;

    for (main.components[0..main.component_count]) |component| {
        largest = @max(largest, component.coding.levels);
    }

    assert(largest <= levels_max);

    return largest;
}

const PacketPlace = struct {
    component: u32,
    layer: u32,
    resolution: u32,
};

fn precincts_read(packets: *Packets, place: PacketPlace) Error!void {
    assert(place.component < packets.main.component_count);
    assert(place.layer < packets.main.layers);

    const component = &packets.main.components[place.component];

    if (place.resolution > component.coding.levels) return;

    const resolution = resolution_of(packets.geometry, place);

    for (0..resolution.precinct_count()) |precinct| {
        try packet_read(packets, place, @intCast(precinct));
    }
}

fn resolution_of(geometry: *const Geometry, place: PacketPlace) *const Resolution {
    assert(place.component < components_max);
    assert(place.resolution <= levels_max);

    const first = geometry.components[place.component].resolutions_first;

    return &geometry.resolutions[first + place.resolution];
}

const Steps = struct {
    horizontal: u64,
    vertical: u64,
};

fn positions_read(packets: *Packets, tile: u32) Error!void {
    assert(packets.main.component_count > 0);
    assert(tile < packets.main.tile_count());

    const rectangle = tile_rectangle(packets.main, tile);
    const steps = steps_of(packets.main);

    const grid: Grid = .{
        .component = null,
        .rectangle = rectangle,
        .resolution = null,
        .steps = steps,
    };

    switch (packets.main.progression) {
        .resolution_position_component_layer => {
            for (0..levels_largest_of(packets.main) + 1) |resolution| {
                var at = grid;

                at.resolution = @intCast(resolution);

                try grid_read(packets, &at);
            }
        },
        .position_component_resolution_layer => try grid_read(packets, &grid),
        .component_position_resolution_layer => {
            for (0..packets.main.component_count) |component| {
                var at = grid;

                at.component = @intCast(component);

                try grid_read(packets, &at);
            }
        },
        else => unreachable,
    }
}

fn steps_of(main: *const Main) Steps {
    assert(main.component_count > 0);
    assert(main.component_count <= components_max);

    var steps: Steps = .{ .horizontal = std.math.maxInt(u32), .vertical = std.math.maxInt(u32) };

    for (main.components[0..main.component_count]) |component| {
        for (0..@as(u32, component.coding.levels) + 1) |resolution| {
            const exponents = precinct_exponents_of(&component.coding, @intCast(resolution));
            const level = component.coding.levels - resolution;
            const horizontal = @as(u64, 1) << @intCast(exponents.horizontal + level);
            const vertical = @as(u64, 1) << @intCast(exponents.vertical + level);

            steps.horizontal = @min(steps.horizontal, horizontal);
            steps.vertical = @min(steps.vertical, vertical);
        }
    }

    assert(steps.horizontal > 0);
    assert(steps.vertical > 0);

    return steps;
}

const Grid = struct {
    component: ?u32,
    rectangle: Rectangle,
    resolution: ?u32,
    steps: Steps,
};

fn grid_read(packets: *Packets, grid: *const Grid) Error!void {
    assert(grid.steps.horizontal > 0);
    assert(grid.steps.vertical > 0);

    var row: u64 = grid.rectangle.top;

    for (0..grid.rectangle.height() + 1) |_| {
        if (row >= grid.rectangle.bottom) break;

        var column: u64 = grid.rectangle.left;

        for (0..grid.rectangle.width() + 1) |_| {
            if (column >= grid.rectangle.right) break;

            const point: Point = .{ .column = column, .row = row, .tile = grid.rectangle };

            try point_read(packets, grid, &point);

            column += grid.steps.horizontal - (column % grid.steps.horizontal);
        }

        row += grid.steps.vertical - (row % grid.steps.vertical);
    }
}

fn point_read(packets: *Packets, grid: *const Grid, point: *const Point) Error!void {
    assert(point.column < grid.rectangle.right);
    assert(point.row < grid.rectangle.bottom);

    const levels_largest = levels_largest_of(packets.main);

    for (0..packets.main.component_count) |component| {
        if (grid.component) |only| {
            if (component != only) continue;
        }

        for (0..levels_largest + 1) |resolution| {
            if (grid.resolution) |only| {
                if (resolution != only) continue;
            }

            const place: PacketPlace = .{
                .component = @intCast(component),
                .layer = 0,
                .resolution = @intCast(resolution),
            };

            try position_read(packets, place, point);
        }
    }
}

const Point = struct {
    column: u64,
    row: u64,
    tile: Rectangle,
};

fn position_read(packets: *Packets, place: PacketPlace, point: *const Point) Error!void {
    assert(place.component < packets.main.component_count);
    assert(point.column < point.tile.right);

    const component = &packets.main.components[place.component];

    if (place.resolution > component.coding.levels) return;

    const resolution = resolution_of(packets.geometry, place);

    if (resolution.precincts_across == 0) return;
    if (resolution.precincts_down == 0) return;

    const level: u6 = @intCast(component.coding.levels - place.resolution);
    const exponent_horizontal = resolution.precinct_exponent_horizontal;
    const exponent_vertical = resolution.precinct_exponent_vertical;

    if (!point_starts(point.row, &.{
        .coordinate_first = point.tile.top,
        .level = level,
        .origin = resolution.rectangle.top,
        .span = @as(u64, 1) << (@as(u6, exponent_vertical) + level),
    })) return;

    if (!point_starts(point.column, &.{
        .coordinate_first = point.tile.left,
        .level = level,
        .origin = resolution.rectangle.left,
        .span = @as(u64, 1) << (@as(u6, exponent_horizontal) + level),
    })) return;

    const scale = @as(u64, 1) << level;
    const column_scaled = divide_ceiling(.{ .dividend = point.column, .divisor = scale });
    const row_scaled = divide_ceiling(.{ .dividend = point.row, .divisor = scale });
    const column = (column_scaled >> exponent_horizontal) -
        (resolution.rectangle.left >> exponent_horizontal);
    const row = (row_scaled >> exponent_vertical) - (resolution.rectangle.top >> exponent_vertical);

    if (column >= resolution.precincts_across) return;
    if (row >= resolution.precincts_down) return;

    for (0..packets.main.layers) |layer| {
        var at = place;

        at.layer = @intCast(layer);

        try packet_read(packets, at, row * resolution.precincts_across + column);
    }
}

const Start = struct {
    coordinate_first: u32,
    level: u6,
    origin: u32,
    span: u64,
};

fn point_starts(coordinate: u64, start: *const Start) bool {
    assert(start.span > 0);
    assert(coordinate >= start.coordinate_first);

    if (coordinate % start.span == 0) return true;
    if (coordinate != start.coordinate_first) return false;

    return ((@as(u64, start.origin) << start.level) % start.span) != 0;
}

fn packet_read(packets: *Packets, place: PacketPlace, precinct: u32) Error!void {
    assert(place.layer < packets.main.layers);
    assert(packets.position <= packets.data.len);

    const resolution = resolution_of(packets.geometry, place);

    assert(precinct < resolution.precinct_count());

    if (packets.main.sop) marker_skip(packets, .{ .length = 6, .marker = "\xff\x91" });

    var reader: BitReader = .{
        .buffer = 0,
        .bytes = packets.data,
        .count = 0,
        .position = packets.position,
    };

    const present = reader.bit() == 1;

    if (present) {
        for (0..resolution.band_count) |band_offset| {
            const band = &packets.geometry.bands[resolution.bands_first + band_offset];
            const precinct_band = &packets.geometry.precinct_bands[band.precincts_first + precinct];

            try precinct_header_read(packets, &reader, &.{
                .band = band,
                .layer = place.layer,
                .precinct_band = precinct_band,
            });
        }
    }

    reader.align_byte();
    packets.position = reader.position;

    if (packets.main.eph) marker_skip(packets, .{ .length = 2, .marker = "\xff\x92" });

    if (!present) return;

    for (0..resolution.band_count) |band_offset| {
        const band = &packets.geometry.bands[resolution.bands_first + band_offset];
        const precinct_band = &packets.geometry.precinct_bands[band.precincts_first + precinct];

        try precinct_body_read(packets, precinct_band);
    }
}

const Marker = struct {
    length: u32,
    marker: *const [2]u8,
};

fn marker_skip(packets: *Packets, marker: Marker) void {
    assert(marker.length >= 2);
    assert(packets.position <= packets.data.len);

    if (packets.position + marker.length > packets.data.len) return;

    const found = packets.data[@intCast(packets.position)..][0..2];

    if (std.mem.eql(u8, found, marker.marker)) packets.position += marker.length;
}

const HeaderPlace = struct {
    band: *const Band,
    layer: u32,
    precinct_band: *const PrecinctBand,
};

fn precinct_header_read(
    packets: *Packets,
    reader: *BitReader,
    place: *const HeaderPlace,
) Error!void {
    assert(place.layer < packets.main.layers);
    assert(place.band.bitplanes <= 64);

    for (0..place.precinct_band.block_count()) |leaf| {
        const block = &packets.geometry.codeblocks[place.precinct_band.blocks_first + leaf];

        block.pending_length = 0;
        block.pending_passes = 0;

        const inclusion: TreeQuery = .{
            .leaf = @intCast(leaf),
            .root_offset = place.precinct_band.tree_inclusion,
            .threshold = place.layer + 1,
        };

        const included = if (block.included)
            reader.bit() == 1
        else
            tree_decode(packets.geometry.nodes, inclusion, reader);

        if (!included) continue;

        if (!block.included) {
            const zero = zero_bitplanes_read(packets.geometry.nodes, reader, .{
                .leaf = @intCast(leaf),
                .root_offset = place.precinct_band.tree_zero,
                .threshold = 0,
            });

            if (place.band.bitplanes + 1 < zero) return error.ImageInvalid;

            block.bitplanes = place.band.bitplanes + 1 - zero;
            block.included = true;
        }

        try block_header_read(block, reader);
    }
}

fn zero_bitplanes_read(nodes: []Node, reader: *BitReader, query: TreeQuery) u32 {
    assert(query.threshold == 0);
    assert(query.root_offset < nodes.len);

    var threshold: u32 = 0;

    for (0..64) |_| {
        var at = query;

        at.threshold = threshold;

        if (tree_decode(nodes, at, reader)) break;

        threshold += 1;
    }

    assert(threshold <= 64);

    return threshold;
}

fn block_header_read(block: *Codeblock, reader: *BitReader) Error!void {
    assert(block.included);
    assert(block.bits_segment >= 3);

    const passes = passes_read(reader);

    for (0..32) |_| {
        if (reader.bit() == 0) break;

        block.bits_segment += 1;
    }

    const width_length = block.bits_segment + std.math.log2_int(u32, passes);

    if (width_length > 32) return error.ImageInvalid;

    block.pending_passes = passes;
    block.pending_length = reader.bits(width_length);
}

fn passes_read(reader: *BitReader) u32 {
    assert(reader.count <= 8);
    assert(reader.position <= reader.bytes.len);

    if (reader.bit() == 0) return 1;
    if (reader.bit() == 0) return 2;

    const short = reader.bits(2);
    const medium = if (short == 3) reader.bits(5) else 0;
    const long = if (medium == 31) reader.bits(7) else 0;
    const result = if (short < 3)
        3 + short
    else if (medium < 31)
        6 + medium
    else
        37 + long;

    assert(result <= 164);

    return result;
}

fn precinct_body_read(packets: *Packets, precinct_band: *const PrecinctBand) Error!void {
    assert(packets.position <= packets.data.len);
    assert(packets.contributions_used <= packets.contributions.len);

    for (0..precinct_band.block_count()) |leaf| {
        const block = &packets.geometry.codeblocks[precinct_band.blocks_first + leaf];

        if (block.pending_passes == 0) continue;
        if (packets.position + block.pending_length > packets.data.len) return error.ImageInvalid;
        if (packets.contributions_used >= packets.contributions.len) return error.ImageInvalid;

        const index = packets.contributions_used;

        packets.contributions[index] = .{
            .length = block.pending_length,
            .next = contribution_none,
            .offset = @intCast(packets.position),
        };

        packets.contributions_used += 1;

        if (block.contribution_tail == contribution_none) {
            block.contribution_head = index;
        } else {
            packets.contributions[block.contribution_tail].next = index;
        }

        block.contribution_tail = index;
        block.passes += block.pending_passes;
        block.pending_passes = 0;
        packets.position += block.pending_length;
    }
}

const TreeQuery = struct {
    leaf: u32,
    root_offset: u32,
    threshold: u32,
};

fn tree_decode(nodes: []Node, query: TreeQuery, reader: *BitReader) bool {
    assert(query.root_offset < nodes.len);
    assert(query.threshold <= 1 << 16);

    var stack: [32]u32 = undefined;
    var depth: u32 = 0;
    var current = query.root_offset + query.leaf;

    for (0..32) |_| {
        const parent = nodes[current].parent;

        if (parent == node_none) break;

        stack[depth] = current;
        depth += 1;
        current = parent;
    }

    var low: u32 = 0;

    for (0..33) |_| {
        const node = &nodes[current];

        if (low > node.low) node.low = low else low = node.low;

        for (0..query.threshold + 1) |_| {
            if (low >= query.threshold) break;
            if (low >= node.value) break;

            if (reader.bit() == 1) node.value = low else low += 1;
        }

        node.low = low;

        if (depth == 0) break;

        depth -= 1;
        current = stack[depth];
    }

    return nodes[current].value < query.threshold;
}

const BlockBuffers = struct {
    block_data: []u8,
    block_output: []i32,
    contributions: []const Contribution,
    data: []const u8,
    workspace: *tier1.Workspace,
};

fn blocks_decode(
    main: *const Main,
    geometry: *const Geometry,
    buffers: *const BlockBuffers,
) Error!void {
    assert(buffers.block_output.len == tier1.block_area_max);
    assert(main.component_count > 0);

    for (main.components[0..main.component_count], 0..) |*component, component_index| {
        const tile_component = &geometry.components[component_index];
        const levels = @as(u32, component.coding.levels) + 1;
        const resolutions = geometry.resolutions[tile_component.resolutions_first..][0..levels];

        for (resolutions) |*resolution| {
            for (geometry.bands[resolution.bands_first..][0..resolution.band_count]) |*band| {
                const target: BlockTarget = .{
                    .band = band,
                    .buffers = buffers,
                    .coefficients = tile_component.coefficients,
                    .reversible = component.coding.reversible,
                    .stride = tile_component.rectangle.width(),
                    .style = component.coding.codeblock_style,
                };

                try band_decode(geometry, &target, resolution.precinct_count());
            }
        }
    }
}

fn band_decode(
    geometry: *const Geometry,
    target: *const BlockTarget,
    precinct_count: u32,
) Error!void {
    assert(target.stride > 0);
    assert(precinct_count <= geometry.precinct_bands.len);

    const first = target.band.precincts_first;
    const precinct_bands = geometry.precinct_bands[first..][0..precinct_count];

    for (precinct_bands) |*precinct_band| {
        const count = precinct_band.block_count();

        for (geometry.codeblocks[precinct_band.blocks_first..][0..count]) |*block| {
            try block_decode(block, target);
        }
    }
}

const BlockTarget = struct {
    band: *const Band,
    buffers: *const BlockBuffers,
    coefficients: []i32,
    reversible: bool,
    stride: u32,
    style: u8,
};

fn block_decode(block: *const Codeblock, target: *const BlockTarget) Error!void {
    assert(block.rectangle.right >= block.rectangle.left);
    assert(target.stride > 0);

    const width = block.rectangle.width();
    const height = block.rectangle.height();

    if (width == 0) return;
    if (height == 0) return;
    if (block.passes == 0) return;

    const data = block_data_gather(block, target.buffers);
    const output = target.buffers.block_output[0 .. width * height];

    const coded: tier1.Block = .{
        .bitplanes = block.bitplanes,
        .data = data,
        .height = height,
        .orientation = target.band.orientation,
        .passes = block.passes,
        .style = target.style,
        .width = width,
    };

    tier1.decode(&coded, target.buffers.workspace, output);

    const origin_left = block.rectangle.left - target.band.rectangle.left +
        target.band.offset_horizontal;
    const origin_top = block.rectangle.top - target.band.rectangle.top +
        target.band.offset_vertical;

    for (0..height) |row| {
        for (0..width) |column| {
            const index = (origin_top + row) * target.stride + origin_left + column;
            const value = output[row * width + column];
            const scaled = @as(f32, @floatFromInt(value)) * target.band.step;

            target.coefficients[index] = if (target.reversible)
                @divTrunc(value, 2)
            else
                @bitCast(scaled);
        }
    }
}

fn block_data_gather(block: *const Codeblock, buffers: *const BlockBuffers) []const u8 {
    assert(block.passes > 0);
    assert(buffers.block_data.len >= buffers.data.len);

    var length: u64 = 0;
    var current = block.contribution_head;

    for (0..buffers.contributions.len) |_| {
        if (current == contribution_none) break;

        const contribution = buffers.contributions[current];
        const source = buffers.data[contribution.offset..][0..contribution.length];

        @memcpy(buffers.block_data[@intCast(length)..][0..source.len], source);
        length += source.len;
        current = contribution.next;
    }

    const result = buffers.block_data[0..@intCast(length)];

    assert(result.len <= buffers.data.len);

    return result;
}

const Reconstruction = struct {
    index: u32,
    lifting: []i32,
};

fn component_reconstruct(
    geometry: *const Geometry,
    component: *const Component,
    reconstruction: *const Reconstruction,
) void {
    assert(reconstruction.index < components_max);
    assert(reconstruction.lifting.len >= geometry.components[0].rectangle.width());

    const tile_component = &geometry.components[reconstruction.index];
    const levels = component.coding.levels;
    const resolutions = geometry.resolutions[tile_component.resolutions_first + 1 ..][0..levels];

    for (resolutions) |*resolution| {
        if (resolution.rectangle.width() == 0) continue;
        if (resolution.rectangle.height() == 0) continue;

        const level: Level = .{
            .coefficients = tile_component.coefficients,
            .lifting = reconstruction.lifting,
            .rectangle = resolution.rectangle,
            .stride = tile_component.rectangle.width(),
        };

        if (component.coding.reversible) {
            level_reversible(&level);
        } else {
            level_irreversible(&level);
        }
    }
}

const Level = struct {
    coefficients: []i32,
    lifting: []i32,
    rectangle: Rectangle,
    stride: u32,
};

fn level_reversible(level: *const Level) void {
    assert(level.stride >= level.rectangle.width());
    assert(level.lifting.len >= level.rectangle.width());

    const width = level.rectangle.width();
    const height = level.rectangle.height();

    for (0..height) |row| {
        const samples = level.coefficients[row * level.stride ..];

        wavelet.reversible_inverse(
            &.{ .samples = samples, .workspace = level.lifting[0..width] },
            .{ .start = level.rectangle.left, .stride = 1 },
        );
    }

    for (0..width) |column| {
        const samples = level.coefficients[column..];

        wavelet.reversible_inverse(
            &.{ .samples = samples, .workspace = level.lifting[0..height] },
            .{ .start = level.rectangle.top, .stride = level.stride },
        );
    }
}

fn level_irreversible(level: *const Level) void {
    assert(level.stride >= level.rectangle.width());
    assert(level.lifting.len >= level.rectangle.width());

    const width = level.rectangle.width();
    const height = level.rectangle.height();
    const floats = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(level.coefficients));
    const workspace = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(level.lifting));

    for (0..height) |row| {
        const samples = floats[row * level.stride ..];

        wavelet.irreversible_inverse(
            &.{ .samples = samples, .workspace = workspace[0..width] },
            .{ .start = level.rectangle.left, .stride = 1 },
        );
    }

    for (0..width) |column| {
        const samples = floats[column..];

        wavelet.irreversible_inverse(
            &.{ .samples = samples, .workspace = workspace[0..height] },
            .{ .start = level.rectangle.top, .stride = level.stride },
        );
    }
}

fn tile_store(main: *const Main, geometry: *const Geometry, pixels: []u8) void {
    assert(main.component_count > 0);
    assert(pixels.len == @as(u64, main.image_width()) * main.image_height() * 3);

    const rectangle = geometry.components[0].rectangle;
    const colour = main.component_count >= 3;

    for (0..rectangle.height()) |row| {
        for (0..rectangle.width()) |column| {
            const index = row * rectangle.width() + column;
            const target_column = rectangle.left + column - main.origin_left;
            const target_row = rectangle.top + row - main.origin_top;
            const pixel = pixels[(target_row * main.image_width() + target_column) * 3 ..][0..3];

            if (!colour) {
                const sample = sample_of(main, geometry, .{ .component = 0, .index = index });

                @memset(pixel, level_of(sample));

                continue;
            }

            const values = colour_of(main, geometry, index);

            for (pixel, values) |*channel, value| channel.* = level_of(value);
        }
    }
}

const SamplePlace = struct {
    component: u32,
    index: u64,
};

fn sample_of(main: *const Main, geometry: *const Geometry, place: SamplePlace) i64 {
    assert(place.component < main.component_count);
    assert(place.index < geometry.components[place.component].coefficients.len);

    const raw = geometry.components[place.component].coefficients[@intCast(place.index)];
    const reversible = main.components[place.component].coding.reversible;
    const result: i64 = if (reversible) raw else wavelet.round_even(@bitCast(raw));

    if (reversible) assert(result == raw);

    return result;
}

fn colour_of(main: *const Main, geometry: *const Geometry, index: u64) [3]i64 {
    assert(main.component_count >= 3);
    assert(index < geometry.components[0].coefficients.len);

    if (!main.multiple_component_transform) {
        return .{
            sample_of(main, geometry, .{ .component = 0, .index = index }),
            sample_of(main, geometry, .{ .component = 1, .index = index }),
            sample_of(main, geometry, .{ .component = 2, .index = index }),
        };
    }

    const position: usize = @intCast(index);

    if (main.components[0].coding.reversible) {
        const luma: i64 = geometry.components[0].coefficients[position];
        const blue: i64 = geometry.components[1].coefficients[position];
        const red: i64 = geometry.components[2].coefficients[position];
        const green = luma - ((blue + red) >> 2);

        return .{ red + green, green, blue + green };
    }

    const luma: f32 = @bitCast(geometry.components[0].coefficients[position]);
    const blue: f32 = @bitCast(geometry.components[1].coefficients[position]);
    const red: f32 = @bitCast(geometry.components[2].coefficients[position]);

    return .{
        wavelet.round_even(luma + red * 1.402),
        wavelet.round_even(luma - blue * 0.34413 - red * 0.71414),
        wavelet.round_even(luma + blue * 1.772),
    };
}

fn level_of(value: i64) u8 {
    assert(value < 1 << 40);
    assert(value > -(1 << 40));

    const result: u8 = @intCast(std.math.clamp(value + 128, 0, 255));

    assert((result >= 128) == (value >= 0));

    return result;
}

const fixtures = [_]image.Fixture{
    image.fixture(.{ .extension = "jp2", .stem = "jpeg2000_lossless" }),
    image.fixture(.{ .extension = "j2k", .stem = "jpeg2000_codestream" }),
    image.fixture(.{ .extension = "jp2", .stem = "jpeg2000_tiled" }),
    image.fixture(.{ .extension = "jp2", .stem = "jpeg2000_offset" }),
    image.fixture(.{ .extension = "jp2", .stem = "jpeg2000_precincts" }),
    image.fixture(.{ .extension = "jp2", .stem = "jpeg2000_layers" }),
    image.fixture(.{ .extension = "jp2", .stem = "jpeg2000_gray" }),
    image.fixture(.{ .extension = "jp2", .stem = "jpeg2000_lossy" }),
    image.fixture(.{ .extension = "jp2", .stem = "jpeg2000_lossy_layers" }),
    image.fixture(.{ .extension = "jp2", .stem = "jpeg2000_lossy_gray" }),
    image.fixture(.{ .extension = "jp2", .stem = "jpeg2000_lossy_large" }),
};

test "jpeg2000 decodes every fixture to the pixels OpenJPEG decodes" {
    const allocator = std.testing.allocator;
    const pixels = try allocator.alloc(u8, 1 << 16);
    defer allocator.free(pixels);

    const scratch = try allocator.alignedAlloc(u8, .fromByteUnits(image.alignment_bytes), 1 << 20);
    defer allocator.free(scratch);

    for (fixtures) |case| {
        try image.fixture_check(@This(), &case, &.{ .pixels = pixels, .scratch = scratch });
    }
}

test "jpeg2000 rejects a codestream without a size marker" {
    try std.testing.expectError(error.ImageInvalid, header("\xff\x4f\xff\x51\x00\x02\xff\x90"));
}

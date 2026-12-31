const std = @import("std");

const assert = std.debug.assert;

pub const Orientation = enum {
    high_high,
    high_low,
    low_high,
    low_low,
};

pub const Block = struct {
    bitplanes: u32,
    data: []const u8,
    height: u32,
    orientation: Orientation,
    passes: u32,
    style: u8,
    width: u32,
};

pub const Workspace = struct {
    flags: [flags_count_max]u8,
};

pub const style_reset: u8 = 2;
pub const style_segmentation: u8 = 32;
pub const styles_supported: u8 = style_reset | style_segmentation;
pub const block_area_max: u32 = 4096;

const flags_count_max: u32 = 6400;
const image_bytes_max: u64 = 1 << 36;
const flag_significant: u8 = 1;
const flag_negative: u8 = 2;
const flag_visited: u8 = 4;
const flag_refined: u8 = 8;
const context_run: u8 = 17;
const context_uniform: u8 = 18;
const context_count: u32 = 19;

const State = struct {
    probability: u16,
    index_most: u8,
    index_least: u8,
    switch_symbol: bool,
};

const states = [47]State{
    .{ .probability = 0x5601, .index_most = 1, .index_least = 1, .switch_symbol = true },
    .{ .probability = 0x3401, .index_most = 2, .index_least = 6, .switch_symbol = false },
    .{ .probability = 0x1801, .index_most = 3, .index_least = 9, .switch_symbol = false },
    .{ .probability = 0x0ac1, .index_most = 4, .index_least = 12, .switch_symbol = false },
    .{ .probability = 0x0521, .index_most = 5, .index_least = 29, .switch_symbol = false },
    .{ .probability = 0x0221, .index_most = 38, .index_least = 33, .switch_symbol = false },
    .{ .probability = 0x5601, .index_most = 7, .index_least = 6, .switch_symbol = true },
    .{ .probability = 0x5401, .index_most = 8, .index_least = 14, .switch_symbol = false },
    .{ .probability = 0x4801, .index_most = 9, .index_least = 14, .switch_symbol = false },
    .{ .probability = 0x3801, .index_most = 10, .index_least = 14, .switch_symbol = false },
    .{ .probability = 0x3001, .index_most = 11, .index_least = 17, .switch_symbol = false },
    .{ .probability = 0x2401, .index_most = 12, .index_least = 18, .switch_symbol = false },
    .{ .probability = 0x1c01, .index_most = 13, .index_least = 20, .switch_symbol = false },
    .{ .probability = 0x1601, .index_most = 29, .index_least = 21, .switch_symbol = false },
    .{ .probability = 0x5601, .index_most = 15, .index_least = 14, .switch_symbol = true },
    .{ .probability = 0x5401, .index_most = 16, .index_least = 14, .switch_symbol = false },
    .{ .probability = 0x5101, .index_most = 17, .index_least = 15, .switch_symbol = false },
    .{ .probability = 0x4801, .index_most = 18, .index_least = 16, .switch_symbol = false },
    .{ .probability = 0x3801, .index_most = 19, .index_least = 17, .switch_symbol = false },
    .{ .probability = 0x3401, .index_most = 20, .index_least = 18, .switch_symbol = false },
    .{ .probability = 0x3001, .index_most = 21, .index_least = 19, .switch_symbol = false },
    .{ .probability = 0x2801, .index_most = 22, .index_least = 19, .switch_symbol = false },
    .{ .probability = 0x2401, .index_most = 23, .index_least = 20, .switch_symbol = false },
    .{ .probability = 0x2201, .index_most = 24, .index_least = 21, .switch_symbol = false },
    .{ .probability = 0x1c01, .index_most = 25, .index_least = 22, .switch_symbol = false },
    .{ .probability = 0x1801, .index_most = 26, .index_least = 23, .switch_symbol = false },
    .{ .probability = 0x1601, .index_most = 27, .index_least = 24, .switch_symbol = false },
    .{ .probability = 0x1401, .index_most = 28, .index_least = 25, .switch_symbol = false },
    .{ .probability = 0x1201, .index_most = 29, .index_least = 26, .switch_symbol = false },
    .{ .probability = 0x1101, .index_most = 30, .index_least = 27, .switch_symbol = false },
    .{ .probability = 0x0ac1, .index_most = 31, .index_least = 28, .switch_symbol = false },
    .{ .probability = 0x09c1, .index_most = 32, .index_least = 29, .switch_symbol = false },
    .{ .probability = 0x08a1, .index_most = 33, .index_least = 30, .switch_symbol = false },
    .{ .probability = 0x0521, .index_most = 34, .index_least = 31, .switch_symbol = false },
    .{ .probability = 0x0441, .index_most = 35, .index_least = 32, .switch_symbol = false },
    .{ .probability = 0x02a1, .index_most = 36, .index_least = 33, .switch_symbol = false },
    .{ .probability = 0x0221, .index_most = 37, .index_least = 34, .switch_symbol = false },
    .{ .probability = 0x0141, .index_most = 38, .index_least = 35, .switch_symbol = false },
    .{ .probability = 0x0111, .index_most = 39, .index_least = 36, .switch_symbol = false },
    .{ .probability = 0x0085, .index_most = 40, .index_least = 37, .switch_symbol = false },
    .{ .probability = 0x0049, .index_most = 41, .index_least = 38, .switch_symbol = false },
    .{ .probability = 0x0025, .index_most = 42, .index_least = 39, .switch_symbol = false },
    .{ .probability = 0x0015, .index_most = 43, .index_least = 40, .switch_symbol = false },
    .{ .probability = 0x0009, .index_most = 44, .index_least = 41, .switch_symbol = false },
    .{ .probability = 0x0005, .index_most = 45, .index_least = 42, .switch_symbol = false },
    .{ .probability = 0x0001, .index_most = 45, .index_least = 43, .switch_symbol = false },
    .{ .probability = 0x5601, .index_most = 46, .index_least = 46, .switch_symbol = false },
};

const Arithmetic = struct {
    bytes: []const u8,
    code: u32,
    contexts: [context_count]Context,
    count: u32,
    interval: u32,
    position: u64,

    const Context = struct {
        index: u8,
        symbol: u1,
    };

    fn init(bytes: []const u8) Arithmetic {
        assert(bytes.len <= image_bytes_max);
        assert(states.len == 47);

        var decoder: Arithmetic = .{
            .bytes = bytes,
            .code = 0,
            .contexts = undefined,
            .count = 0,
            .interval = 0x8000,
            .position = 0,
        };

        decoder.contexts_reset();
        decoder.code = @as(u32, decoder.byte_at(0)) << 16;
        decoder.byte_in();
        decoder.code <<= 7;
        decoder.count -= 7;

        return decoder;
    }

    fn contexts_reset(decoder: *Arithmetic) void {
        assert(decoder.contexts.len == context_count);
        assert(context_uniform == 18);

        @memset(&decoder.contexts, .{ .index = 0, .symbol = 0 });

        decoder.contexts[0].index = 4;
        decoder.contexts[context_run].index = 3;
        decoder.contexts[context_uniform].index = 46;
    }

    fn byte_at(decoder: *const Arithmetic, position: u64) u8 {
        assert(position <= decoder.bytes.len + 2);
        assert(decoder.bytes.len <= image_bytes_max);

        const inside = position < decoder.bytes.len;
        const result: u8 = if (inside) decoder.bytes[@intCast(position)] else 0xff;

        if (!inside) assert(result == 0xff);

        return result;
    }

    fn byte_in(decoder: *Arithmetic) void {
        assert(decoder.count <= 8);
        assert(decoder.position <= decoder.bytes.len + 1);

        if (decoder.byte_at(decoder.position) == 0xff) {
            if (decoder.byte_at(decoder.position + 1) > 0x8f) {
                decoder.code +%= 0xff00;
                decoder.count = 8;
            } else {
                decoder.position += 1;
                decoder.code +%= @as(u32, decoder.byte_at(decoder.position)) << 9;
                decoder.count = 7;
            }
        } else {
            decoder.position += 1;
            decoder.code +%= @as(u32, decoder.byte_at(decoder.position)) << 8;
            decoder.count = 8;
        }
    }

    fn decode(decoder: *Arithmetic, index: u8) u1 {
        assert(index < context_count);
        assert(decoder.interval <= 0xffff);

        const context = &decoder.contexts[index];
        const state = states[context.index];
        const probability: u32 = state.probability;

        var result: u1 = undefined;

        decoder.interval -= probability;

        if ((decoder.code >> 16) < probability) {
            if (decoder.interval < probability) {
                result = context.symbol;
                context.index = state.index_most;
            } else {
                result = 1 - context.symbol;

                if (state.switch_symbol) context.symbol = 1 - context.symbol;

                context.index = state.index_least;
            }

            decoder.interval = probability;
        } else {
            decoder.code -= probability << 16;

            if (decoder.interval & 0x8000 != 0) return context.symbol;

            if (decoder.interval < probability) {
                result = 1 - context.symbol;

                if (state.switch_symbol) context.symbol = 1 - context.symbol;

                context.index = state.index_least;
            } else {
                result = context.symbol;
                context.index = state.index_most;
            }
        }

        decoder.renormalize();

        if (std.debug.runtime_safety) {
            if (context.index != state.index_least) assert(result == context.symbol);
        }

        return result;
    }

    fn renormalize(decoder: *Arithmetic) void {
        assert(decoder.interval > 0);
        assert(decoder.interval < 0x10000);

        for (0..16) |_| {
            if (decoder.count == 0) decoder.byte_in();

            decoder.interval <<= 1;
            decoder.code <<= 1;
            decoder.count -= 1;

            if (decoder.interval & 0x8000 != 0) return;
        }
    }
};

const Coder = struct {
    arithmetic: Arithmetic,
    block: *const Block,
    flags: []u8,
    output: []i32,
    stride: u32,

    const Column = struct {
        column: u32,
        magnitude: i32,
        stripe: u32,
    };

    fn flag(coder: *const Coder, cell: Cell) *u8 {
        assert(cell.column < coder.block.width);
        assert(cell.row < coder.block.height);

        return &coder.flags[(cell.row + 1) * coder.stride + cell.column + 1];
    }

    fn neighbor(coder: *const Coder, cell: Cell, offset: Offset) u8 {
        assert(cell.column < coder.block.width);
        assert(offset.row >= -1);

        const row = @as(i64, cell.row) + 1 + offset.row;
        const index = row * coder.stride + cell.column + 1 + offset.column;
        const result = coder.flags[@intCast(index)];

        assert(result < 16);

        return result;
    }

    fn significance_context(coder: *const Coder, cell: Cell) u8 {
        assert(cell.column < coder.block.width);
        assert(cell.row < coder.block.height);

        var horizontal: u32 = 0;
        var vertical: u32 = 0;
        var diagonal: u32 = 0;

        for (neighbors) |offset| {
            if (coder.neighbor(cell, offset) & flag_significant == 0) continue;

            if (offset.row == 0) {
                horizontal += 1;
            } else if (offset.column == 0) {
                vertical += 1;
            } else {
                diagonal += 1;
            }
        }

        const counts: Counts = .{
            .diagonal = diagonal,
            .horizontal = horizontal,
            .vertical = vertical,
        };

        return context_of(coder.block.orientation, counts);
    }

    fn sign_decode(coder: *Coder, cell: Cell) bool {
        assert(cell.column < coder.block.width);
        assert(cell.row < coder.block.height);

        const left = contribution(coder.neighbor(cell, .{ .column = -1, .row = 0 }));
        const right = contribution(coder.neighbor(cell, .{ .column = 1, .row = 0 }));
        const above = contribution(coder.neighbor(cell, .{ .column = 0, .row = -1 }));
        const below = contribution(coder.neighbor(cell, .{ .column = 0, .row = 1 }));

        const sign = sign_context_of(.{
            .horizontal = std.math.clamp(left + right, -1, 1),
            .vertical = std.math.clamp(above + below, -1, 1),
        });

        const bit = coder.arithmetic.decode(sign.context);

        return (bit ^ sign.flip) == 1;
    }

    fn significant_set(coder: *Coder, cell: Cell, magnitude: i32) void {
        assert(magnitude > 0);
        assert(cell.column < coder.block.width);

        const negative = coder.sign_decode(cell);
        const target = coder.flag(cell);

        target.* |= flag_significant;

        if (negative) target.* |= flag_negative;

        const index = cell.row * coder.block.width + cell.column;

        coder.output[index] = if (negative) -magnitude else magnitude;
    }

    fn significance_pass(coder: *Coder, plane: u5) void {
        assert(plane >= 1);
        assert(coder.block.height > 0);

        const magnitude = (@as(i32, 1) << plane) | (@as(i32, 1) << (plane - 1));

        var stripe: u32 = 0;

        for (0..coder.block.height) |_| {
            if (stripe >= coder.block.height) break;

            for (0..coder.block.width) |column_index| {
                const column: u32 = @intCast(column_index);
                const rows = @min(4, coder.block.height - stripe);

                for (stripe..stripe + rows) |row_index| {
                    const cell: Cell = .{ .column = column, .row = @intCast(row_index) };
                    const target = coder.flag(cell);

                    if (target.* & flag_significant != 0) continue;

                    const context = coder.significance_context(cell);

                    if (context == 0) continue;

                    const bit = coder.arithmetic.decode(context);

                    if (bit == 1) coder.significant_set(cell, magnitude);

                    target.* |= flag_visited;
                }
            }

            stripe += 4;
        }
    }

    fn refinement_pass(coder: *Coder, plane: u5) void {
        assert(plane >= 1);
        assert(coder.block.width > 0);

        const half = @as(i32, 1) << (plane - 1);

        var stripe: u32 = 0;

        for (0..coder.block.height) |_| {
            if (stripe >= coder.block.height) break;

            for (0..coder.block.width) |column_index| {
                const column: u32 = @intCast(column_index);
                const rows = @min(4, coder.block.height - stripe);

                for (stripe..stripe + rows) |row_index| {
                    const cell: Cell = .{ .column = column, .row = @intCast(row_index) };
                    const target = coder.flag(cell);

                    if (target.* & flag_significant == 0) continue;
                    if (target.* & flag_visited != 0) continue;

                    const context: u8 = if (target.* & flag_refined != 0)
                        16
                    else if (coder.significance_context_any(cell))
                        15
                    else
                        14;
                    const step = if (coder.arithmetic.decode(context) == 1) half else -half;
                    const value = &coder.output[cell.row * coder.block.width + cell.column];

                    value.* += if (value.* < 0) -step else step;
                    target.* |= flag_refined;
                }
            }

            stripe += 4;
        }
    }

    fn significance_context_any(coder: *const Coder, cell: Cell) bool {
        assert(cell.column < coder.block.width);
        assert(cell.row < coder.block.height);

        for (neighbors) |offset| {
            if (coder.neighbor(cell, offset) & flag_significant != 0) return true;
        }

        return false;
    }

    fn cleanup_pass(coder: *Coder, plane: u5) void {
        assert(plane >= 1);
        assert(coder.block.width > 0);

        const magnitude = (@as(i32, 1) << plane) | (@as(i32, 1) << (plane - 1));

        var stripe: u32 = 0;

        for (0..coder.block.height) |_| {
            if (stripe >= coder.block.height) break;

            for (0..coder.block.width) |column_index| {
                const column: u32 = @intCast(column_index);

                coder.cleanup_column(.{
                    .column = column,
                    .magnitude = magnitude,
                    .stripe = stripe,
                });
            }

            stripe += 4;
        }

        for (coder.flags) |*value| value.* &= ~flag_visited;
    }

    fn cleanup_column(coder: *Coder, options: Column) void {
        assert(options.stripe < coder.block.height);
        assert(options.column < coder.block.width);

        const column = options.column;
        const rows = @min(4, coder.block.height - options.stripe);

        var start: u32 = 0;

        if (rows == 4) {
            if (coder.run_possible(.{ .column = column, .row = options.stripe })) {
                if (coder.arithmetic.decode(context_run) == 0) return;

                const high: u32 = coder.arithmetic.decode(context_uniform);
                const low: u32 = coder.arithmetic.decode(context_uniform);
                const offset = (high << 1) | low;
                const found: Cell = .{ .column = column, .row = options.stripe + offset };

                coder.significant_set(found, options.magnitude);
                start = offset + 1;
            }
        }

        for (start..rows) |offset| {
            const row = options.stripe + @as(u32, @intCast(offset));
            const cell: Cell = .{ .column = column, .row = row };
            const target = coder.flag(cell);

            if (target.* & (flag_significant | flag_visited) != 0) continue;

            const context = coder.significance_context(cell);
            const bit = coder.arithmetic.decode(context);

            if (bit == 1) coder.significant_set(cell, options.magnitude);
        }
    }

    fn run_possible(coder: *const Coder, top: Cell) bool {
        assert(top.row + 4 <= coder.block.height);
        assert(top.column < coder.block.width);

        for (top.row..top.row + 4) |row_index| {
            const cell: Cell = .{ .column = top.column, .row = @intCast(row_index) };

            if (coder.flag(cell).* & (flag_significant | flag_visited) != 0) return false;
            if (coder.significance_context_any(cell)) return false;
        }

        return true;
    }
};

const Cell = struct {
    column: u32,
    row: u32,
};

const Offset = struct {
    column: i32,
    row: i32,
};

const neighbors = [8]Offset{
    .{ .column = -1, .row = -1 },
    .{ .column = 0, .row = -1 },
    .{ .column = 1, .row = -1 },
    .{ .column = -1, .row = 0 },
    .{ .column = 1, .row = 0 },
    .{ .column = -1, .row = 1 },
    .{ .column = 0, .row = 1 },
    .{ .column = 1, .row = 1 },
};

const Counts = struct {
    diagonal: u32,
    horizontal: u32,
    vertical: u32,
};

fn context_of(orientation: Orientation, counts: Counts) u8 {
    assert(counts.diagonal <= 4);
    assert(counts.horizontal <= 2);

    switch (orientation) {
        .low_low, .low_high => return context_low(counts),
        .high_low => return context_low(.{
            .diagonal = counts.diagonal,
            .horizontal = counts.vertical,
            .vertical = counts.horizontal,
        }),
        .high_high => {
            const sum = counts.horizontal + counts.vertical;

            if (counts.diagonal >= 3) return 8;
            if (counts.diagonal == 2) return if (sum >= 1) 7 else 6;
            if (counts.diagonal == 1) return if (sum >= 2) 5 else if (sum == 1) 4 else 3;

            return if (sum >= 2) 2 else if (sum == 1) 1 else 0;
        },
    }
}

fn context_low(counts: Counts) u8 {
    assert(counts.horizontal <= 2);
    assert(counts.vertical <= 2);

    const horizontal = counts.horizontal;
    const vertical = counts.vertical;
    const diagonal = counts.diagonal;

    if (horizontal == 2) return 8;
    if (horizontal == 1) return if (vertical >= 1) 7 else if (diagonal >= 1) 6 else 5;
    if (vertical == 2) return 4;
    if (vertical == 1) return 3;
    if (diagonal >= 2) return 2;

    return if (diagonal == 1) 1 else 0;
}

fn contribution(flags: u8) i32 {
    assert(flags < 16);
    assert(flag_negative == 2);

    if (flags & flag_significant == 0) return 0;
    if (flags & flag_negative != 0) return -1;

    return 1;
}

const SignContext = struct {
    context: u8,
    flip: u1,
};

const Contributions = struct {
    horizontal: i32,
    vertical: i32,
};

fn sign_context_of(contributions: Contributions) SignContext {
    assert(contributions.horizontal >= -1);
    assert(contributions.vertical <= 1);

    const horizontal = contributions.horizontal;
    const vertical = contributions.vertical;
    const vertical_negative = vertical < 0;
    const vertical_flip = horizontal == 0 and vertical_negative;
    const flip: u1 = if (horizontal < 0) 1 else if (vertical_flip) 1 else 0;
    const signed_vertical = if (flip == 1) -vertical else vertical;
    const vertical_absolute: i32 = @intCast(@abs(vertical));
    const context: i32 = if (horizontal == 0) 9 + vertical_absolute else 12 + signed_vertical;
    const result: SignContext = .{ .context = @intCast(context), .flip = flip };

    assert(result.context >= 9);

    return result;
}

pub fn decode(block: *const Block, workspace: *Workspace, output: []i32) void {
    assert(output.len == @as(u64, block.width) * block.height);
    assert(@as(u64, block.width + 2) * (block.height + 2) <= flags_count_max);

    @memset(output, 0);

    const stride = block.width + 2;
    const flags = workspace.flags[0 .. stride * (block.height + 2)];

    @memset(flags, 0);

    if (block.bitplanes == 0) return;
    if (block.passes == 0) return;

    var coder: Coder = .{
        .arithmetic = .init(block.data),
        .block = block,
        .flags = flags,
        .output = output,
        .stride = stride,
    };

    var plane: u32 = block.bitplanes;
    var kind: u2 = 2;

    for (0..block.passes) |_| {
        if (plane == 0) break;
        if (plane > 30) break;

        switch (kind) {
            0 => coder.significance_pass(@intCast(plane)),
            1 => coder.refinement_pass(@intCast(plane)),
            else => {
                coder.cleanup_pass(@intCast(plane));

                if (block.style & style_segmentation != 0) {
                    for (0..4) |_| _ = coder.arithmetic.decode(context_uniform);
                }
            },
        }

        if (block.style & style_reset != 0) coder.arithmetic.contexts_reset();

        if (kind == 2) {
            plane -= 1;
            kind = 0;
        } else {
            kind += 1;
        }
    }
}

test "sign context follows the T.800 table" {
    const Case = struct {
        expected: SignContext,
        horizontal: i32,
        vertical: i32,
    };

    const cases = [_]Case{
        .{ .expected = .{ .context = 13, .flip = 0 }, .horizontal = 1, .vertical = 1 },
        .{ .expected = .{ .context = 11, .flip = 0 }, .horizontal = 1, .vertical = -1 },
        .{ .expected = .{ .context = 9, .flip = 0 }, .horizontal = 0, .vertical = 0 },
        .{ .expected = .{ .context = 10, .flip = 1 }, .horizontal = 0, .vertical = -1 },
        .{ .expected = .{ .context = 11, .flip = 1 }, .horizontal = -1, .vertical = 1 },
        .{ .expected = .{ .context = 13, .flip = 1 }, .horizontal = -1, .vertical = -1 },
    };

    for (cases) |case| {
        const contributions: Contributions = .{
            .horizontal = case.horizontal,
            .vertical = case.vertical,
        };

        try std.testing.expectEqual(case.expected, sign_context_of(contributions));
    }
}

test "significance context swaps axes for the HL band" {
    const counts: Counts = .{ .diagonal = 0, .horizontal = 2, .vertical = 0 };

    try std.testing.expectEqual(@as(u8, 8), context_of(.low_low, counts));
    try std.testing.expectEqual(@as(u8, 4), context_of(.high_low, counts));
    try std.testing.expectEqual(@as(u8, 2), context_of(.high_high, counts));
}

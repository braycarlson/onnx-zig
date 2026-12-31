const std = @import("std");

const Tensor = @import("tensor.zig");

const assert = std.debug.assert;

const Planner = @This();

blocks: []Block,
count: u32,
extent: u64,
high: u64,

pub const Block = struct {
    offset: u64,
    size: u64,
};

pub fn of(blocks: []Block) Planner {
    assert(blocks.len < std.math.maxInt(u32));
    assert(@intFromPtr(blocks.ptr) != 0);

    return .{ .blocks = blocks, .count = 0, .extent = 0, .high = 0 };
}

pub fn take(planner: *Planner, size: u64) u64 {
    assert(planner.count <= planner.blocks.len);
    assert(size <= Tensor.bytes_max);

    const rounded = std.mem.alignForward(u64, @max(size, 1), Tensor.alignment_bytes);

    var best: ?u32 = null;

    for (planner.blocks[0..planner.count], 0..) |block, index| {
        if (block.size < rounded) continue;

        const better = if (best) |chosen| block.size < planner.blocks[chosen].size else true;

        if (better) best = @intCast(index);
    }

    const chosen = best orelse {
        const result = planner.extent;

        planner.extent += rounded;
        planner.high = @max(planner.high, planner.extent);

        return result;
    };

    const block = &planner.blocks[chosen];
    const result = block.offset;

    block.offset += rounded;
    block.size -= rounded;

    if (block.size == 0) planner.remove(chosen);

    assert(result % Tensor.alignment_bytes == 0);

    return result;
}

pub fn give(planner: *Planner, released: Block) void {
    assert(released.offset + released.size <= planner.extent);
    assert(planner.count < planner.blocks.len);

    const rounded: Block = .{
        .offset = released.offset,
        .size = std.mem.alignForward(u64, @max(released.size, 1), Tensor.alignment_bytes),
    };

    var merged = rounded;
    var index: u32 = 0;

    while (index < planner.count) {
        const block = planner.blocks[index];
        const before = block.offset + block.size == merged.offset;
        const after = merged.offset + merged.size == block.offset;
        const adjacent = before or after;

        if (adjacent) {
            merged = .{
                .offset = @min(block.offset, merged.offset),
                .size = block.size + merged.size,
            };

            planner.remove(index);

            continue;
        }

        index += 1;
    }

    if (merged.offset + merged.size == planner.extent) {
        planner.extent = merged.offset;

        return;
    }

    planner.blocks[planner.count] = merged;
    planner.count += 1;
}

fn remove(planner: *Planner, index: u32) void {
    assert(index < planner.count);
    assert(planner.count > 0);

    planner.blocks[index] = planner.blocks[planner.count - 1];
    planner.count -= 1;
}

test "a released block is reused and neighbours coalesce" {
    var blocks: [8]Block = undefined;
    var planner = of(&blocks);

    const first = planner.take(100);
    const second = planner.take(100);
    const third = planner.take(100);

    try std.testing.expectEqual(@as(u64, 0), first);
    try std.testing.expect(second > first);
    try std.testing.expect(third > second);

    planner.give(.{ .offset = first, .size = 100 });
    planner.give(.{ .offset = second, .size = 100 });

    try std.testing.expectEqual(@as(u32, 1), planner.count);

    const reused = planner.take(200);

    try std.testing.expectEqual(first, reused);

    planner.give(.{ .offset = third, .size = 100 });

    try std.testing.expectEqual(@as(u64, 208), planner.extent);
    try std.testing.expectEqual(3 * @as(u64, 112), planner.high);
}

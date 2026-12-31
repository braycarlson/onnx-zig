const std = @import("std");

const Tensor = @import("tensor.zig");

const assert = std.debug.assert;

const Region = @This();

buffer: []align(Tensor.alignment_bytes) u8,
used: usize,

pub const Error = error{CapacityExceeded};

pub const empty: Region = .{ .buffer = &.{}, .used = 0 };
pub const tensors_max: u32 = 1 << 24;

pub fn of(buffer: []align(Tensor.alignment_bytes) u8) Region {
    assert(buffer.len % Tensor.alignment_bytes == 0);

    return .{ .buffer = buffer, .used = 0 };
}

pub fn reset(region: *Region) void {
    assert(region.used <= region.buffer.len);

    region.used = 0;
}

pub fn take(region: *Region, size: u64) Error![]align(Tensor.alignment_bytes) u8 {
    assert(region.used <= region.buffer.len);
    assert(size <= Tensor.bytes_max);

    const rounded = std.mem.alignForward(u64, size, Tensor.alignment_bytes);

    if (rounded > region.buffer.len - region.used) return error.CapacityExceeded;

    const start = region.used;

    region.used += @intCast(rounded);

    const length: usize = @intCast(size);
    const chosen = region.buffer[start..][0..length];
    const result: []align(Tensor.alignment_bytes) u8 = @alignCast(chosen);

    assert(region.used <= region.buffer.len);

    return result;
}

test "take hands out aligned disjoint slices and refuses past capacity" {
    var storage: [64]u8 align(Tensor.alignment_bytes) = undefined;
    var region = of(&storage);

    const first = try region.take(3);
    const second = try region.take(20);
    const oversized = region.take(64);

    try std.testing.expect(std.mem.isAligned(@intFromPtr(second.ptr), Tensor.alignment_bytes));
    try std.testing.expect(@intFromPtr(second.ptr) >= @intFromPtr(first.ptr) + 16);
    try std.testing.expectError(error.CapacityExceeded, oversized);

    region.reset();

    _ = try region.take(64);
}

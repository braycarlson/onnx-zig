const std = @import("std");

const assert = std.debug.assert;

pub const Signal = struct {
    start: u32,
    stride: u64,
};

pub const IntegerLines = struct {
    samples: []i32,
    workspace: []i32,
};

pub const FloatLines = struct {
    samples: []f32,
    workspace: []f32,
};

pub const Span = struct {
    length: u32,
    start: u32,
};

pub fn reversible_inverse(lines: *const IntegerLines, signal: Signal) void {
    assert(lines.workspace.len > 0);
    assert(lines.samples.len >= (lines.workspace.len - 1) * signal.stride + 1);

    const samples = lines.samples;
    const workspace = lines.workspace;
    const length = workspace.len;
    const low_count = low_count_of(.{ .length = @intCast(length), .start = signal.start });
    const odd_start = signal.start & 1 == 1;

    if (length == 1) {
        if (odd_start) samples[0] = @divTrunc(samples[0], 2);

        return;
    }

    for (0..length) |index| {
        const low = (index & 1 == 0) != odd_start;
        const source = if (low) index >> 1 else low_count + (index >> 1);

        workspace[index] = samples[source * signal.stride];
    }

    for (0..length) |index| {
        if ((index & 1 == 0) == odd_start) continue;

        const before = workspace[mirror(@as(i64, @intCast(index)) - 1, length)];
        const after = workspace[mirror(@as(i64, @intCast(index)) + 1, length)];

        workspace[index] -= (before + after + 2) >> 2;
    }

    for (0..length) |index| {
        if ((index & 1 == 0) != odd_start) continue;

        const before = workspace[mirror(@as(i64, @intCast(index)) - 1, length)];
        const after = workspace[mirror(@as(i64, @intCast(index)) + 1, length)];

        workspace[index] += (before + after) >> 1;
    }

    for (workspace, 0..) |value, index| samples[index * signal.stride] = value;
}

pub fn irreversible_inverse(lines: *const FloatLines, signal: Signal) void {
    assert(lines.workspace.len > 0);
    assert(lines.samples.len >= (lines.workspace.len - 1) * signal.stride + 1);

    const samples = lines.samples;
    const workspace = lines.workspace;
    const length = workspace.len;
    const low_count = low_count_of(.{ .length = @intCast(length), .start = signal.start });
    const odd_start = signal.start & 1 == 1;

    if (length == 1) return;

    for (0..length) |index| {
        const low = (index & 1 == 0) != odd_start;
        const source = if (low) index >> 1 else low_count + (index >> 1);
        const scale: f32 = if (low) scale_low else scale_high;

        workspace[index] = samples[source * signal.stride] * scale;
    }

    lift(workspace, .{ .coefficient = -lifting_delta, .low = true, .odd_start = odd_start });
    lift(workspace, .{ .coefficient = -lifting_gamma, .low = false, .odd_start = odd_start });
    lift(workspace, .{ .coefficient = -lifting_beta, .low = true, .odd_start = odd_start });
    lift(workspace, .{ .coefficient = -lifting_alpha, .low = false, .odd_start = odd_start });

    for (workspace, 0..) |value, index| samples[index * signal.stride] = value;
}

const Lift = struct {
    coefficient: f32,
    low: bool,
    odd_start: bool,
};

fn lift(values: []f32, options: Lift) void {
    assert(values.len >= 2);
    assert(!std.math.isNan(options.coefficient));

    const length = values.len;

    for (0..length) |index| {
        const low = (index & 1 == 0) != options.odd_start;

        if (low != options.low) continue;

        const before = values[mirror(@as(i64, @intCast(index)) - 1, length)];
        const after = values[mirror(@as(i64, @intCast(index)) + 1, length)];

        values[index] = values[index] + (before + after) * options.coefficient;
    }
}

const lifting_alpha: f32 = -1.586134342;
const lifting_beta: f32 = -0.052980118;
const lifting_gamma: f32 = 0.882911075;
const lifting_delta: f32 = 0.443506852;
const scale_low: f32 = 1.230174105;
const scale_high: f32 = 1.625732422;

pub fn round_even(value: f32) i64 {
    assert(!std.math.isNan(value));
    assert(@abs(value) < 1 << 40);

    const floor = @floor(value);
    const fraction = value - floor;
    const base: i64 = @intFromFloat(floor);
    const result = if (fraction > 0.5)
        base + 1
    else if (fraction < 0.5)
        base
    else
        base + (base & 1);

    assert(result - base <= 1);

    return result;
}

pub fn low_count_of(span: Span) u32 {
    assert(span.length <= 1 << 24);
    assert(span.start <= std.math.maxInt(u32) - span.length);

    const end = span.start + span.length;
    const result = ((end + 1) >> 1) - ((span.start + 1) >> 1);

    assert(result <= span.length);

    return result;
}

fn mirror(index: i64, length: u64) u64 {
    assert(length >= 2);
    assert(index >= -1);

    const reflected: i64 = if (index < 0)
        -index
    else if (index < length)
        index
    else
        2 * @as(i64, @intCast(length)) - 2 - index;
    const result: u64 = @intCast(reflected);

    assert(result < length);

    return result;
}

test "round even breaks ties toward the even neighbor" {
    try std.testing.expectEqual(@as(i64, 2), round_even(2.5));
    try std.testing.expectEqual(@as(i64, 4), round_even(3.5));
    try std.testing.expectEqual(@as(i64, -2), round_even(-2.5));
    try std.testing.expectEqual(@as(i64, -3), round_even(-2.6));
}

test "reversible inverse undoes the forward 5/3 lifting" {
    const original = [_]i32{ 12, -7, 30, 4, 4, 99, -50, 8, 1 };

    for (0..2) |start| {
        var interleaved = original;

        const odd_start = start == 1;
        const length = interleaved.len;

        for (0..length) |index| {
            if ((index & 1 == 0) != odd_start) continue;

            const before = interleaved[mirror(@as(i64, @intCast(index)) - 1, length)];
            const after = interleaved[mirror(@as(i64, @intCast(index)) + 1, length)];

            interleaved[index] -= (before + after) >> 1;
        }

        for (0..length) |index| {
            if ((index & 1 == 0) == odd_start) continue;

            const before = interleaved[mirror(@as(i64, @intCast(index)) - 1, length)];
            const after = interleaved[mirror(@as(i64, @intCast(index)) + 1, length)];

            interleaved[index] += (before + after + 2) >> 2;
        }

        var samples: [9]i32 = undefined;
        var workspace: [9]i32 = undefined;

        const low_count = low_count_of(.{ .length = length, .start = @intCast(start) });

        var low: u32 = 0;
        var high: u32 = 0;

        for (interleaved, 0..) |value, index| {
            if ((index & 1 == 0) == odd_start) {
                samples[low_count + high] = value;
                high += 1;
            } else {
                samples[low] = value;
                low += 1;
            }
        }

        reversible_inverse(
            &.{ .samples = &samples, .workspace = &workspace },
            .{ .start = @intCast(start), .stride = 1 },
        );

        try std.testing.expectEqualSlices(i32, &original, &samples);
    }
}

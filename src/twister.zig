const std = @import("std");

const assert = std.debug.assert;

const Twister = @This();

gauss: ?f64,
index: u32,
state: [state_count]u32,

const state_count = 624;
const shift_count = 397;
const attempts_max: u32 = 1 << 20;

pub fn init(seed: u64) Twister {
    assert(seed <= std.math.maxInt(u32));

    var result: Twister = .{
        .gauss = null,
        .index = state_count,
        .state = undefined,
    };

    result.state[0] = @intCast(seed);

    for (1..state_count) |position| {
        const previous = result.state[position - 1];
        const mixed = 1812433253 *% (previous ^ (previous >> 30));

        result.state[position] = mixed +% @as(u32, @intCast(position));
    }

    assert(result.index == state_count);

    return result;
}

fn regenerate(twister: *Twister) void {
    assert(twister.index >= state_count);

    for (0..state_count) |position| {
        const next = (position + 1) % state_count;
        const upper = twister.state[position] & 0x80000000;
        const lower = twister.state[next] & 0x7fffffff;
        const combined = upper | lower;
        const twisted = combined >> 1;
        const odd: u32 = if (combined & 1 == 0) 0 else 0x9908b0df;
        const source = twister.state[(position + shift_count) % state_count];

        twister.state[position] = source ^ twisted ^ odd;
    }

    twister.index = 0;

    assert(twister.index < state_count);
}

pub fn next_word(twister: *Twister) u32 {
    assert(twister.index <= state_count);

    if (twister.index >= state_count) twister.regenerate();

    var result = twister.state[twister.index];

    twister.index += 1;
    result ^= result >> 11;
    result ^= (result << 7) & 0x9d2c5680;
    result ^= (result << 15) & 0xefc60000;

    const tempered = result ^ (result >> 18);

    assert(twister.index <= state_count);
    assert(tempered ^ (tempered >> 18) == result);

    return tempered;
}

pub fn uniform(twister: *Twister) f64 {
    assert(twister.index <= state_count);

    const high: f64 = @floatFromInt(twister.next_word() >> 5);
    const low: f64 = @floatFromInt(twister.next_word() >> 6);
    const result = (high * 67108864.0 + low) / 9007199254740992.0;

    assert(result >= 0);
    assert(result < 1);

    return result;
}

pub fn normal(twister: *Twister) f64 {
    assert(twister.index <= state_count);

    if (twister.gauss) |cached| {
        twister.gauss = null;

        return cached;
    }

    var attempts: u32 = 0;

    while (attempts < attempts_max) : (attempts += 1) {
        const first = 2 * twister.uniform() - 1;
        const second = 2 * twister.uniform() - 1;
        const radius = first * first + second * second;

        if (radius >= 1) continue;
        if (radius == 0) continue;

        const reciprocal = 1.0 / radius;
        const factor = @sqrt(-2.0 * @log(radius) * reciprocal);
        const result = factor * second;

        twister.gauss = factor * first;

        assert(std.math.isFinite(result));

        return result;
    }

    unreachable;
}

test "the generator reproduces numpy's RandomState(0) sequence" {
    var twister: Twister = .init(0);

    try std.testing.expectApproxEqAbs(@as(f64, 0.5488135039273248), twister.uniform(), 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, 0.7151893663724195), twister.uniform(), 1e-15);

    var gaussian: Twister = .init(0);

    try std.testing.expectApproxEqAbs(@as(f64, 1.764052345967664), gaussian.normal(), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.4001572083672233), gaussian.normal(), 1e-12);
}

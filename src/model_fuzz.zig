const std = @import("std");

const fuzz = @import("testing/fuzz.zig");
const Model = @import("model.zig");
const Session = @import("session.zig");
const Tensor = @import("tensor.zig");

const FixedBufferAllocator = std.heap.FixedBufferAllocator;
const assert = std.debug.assert;

pub const State = struct {
    heap: [heap_bytes]u8 align(Tensor.alignment_bytes),
};

const seed_model = @embedFile("fixtures/function_call.onnx");
const corpus = @embedFile("fixtures/corpus.bin");

pub const model_bytes_max: u32 = 16384;
pub const corpus_models_max: u32 = 512;
pub const heap_bytes: u32 = 64 << 20;
pub const region_bytes: u64 = 1 << 20;

comptime {
    assert(seed_model.len <= model_bytes_max);
    assert(region_bytes < heap_bytes);
}

pub fn main(state: *State, arguments: fuzz.Arguments) void {
    assert(arguments.events_max >= 1);
    assert(heap_bytes > model_bytes_max);

    var seeds: [corpus_models_max][]const u8 = undefined;

    const seed_count = corpus_split(&seeds);

    var prng = std.Random.DefaultPrng.init(arguments.seed);
    var storage: [model_bytes_max]u8 = undefined;
    var event: u32 = 0;
    var parsed: u32 = 0;

    const random = prng.random();

    while (event < arguments.events_max) : (event += 1) {
        const seed = seeds[random.uintLessThan(u32, seed_count)];
        const input = if (random.uintLessThan(u32, 8) == 0)
            fuzz.random_bytes(random, &storage)
        else
            fuzz.mutate(random, seed, &storage);

        var fixed: FixedBufferAllocator = .init(&state.heap);

        if (check_model(&fixed, input)) parsed += 1;
    }

    assert(event == arguments.events_max);

    std.log.info("events={d} parsed={d}", .{ event, parsed });
}

fn corpus_split(seeds: *[corpus_models_max][]const u8) u32 {
    assert(corpus.len > 0);
    assert(seed_model.len <= model_bytes_max);

    var count: u32 = 1;
    var offset: u64 = 0;

    seeds[0] = seed_model;

    while (offset + 4 <= corpus.len) : (count += 1) {
        assert(count < corpus_models_max);

        const length = std.mem.readInt(u32, corpus[@intCast(offset)..][0..4], .little);
        const start = offset + 4;

        assert(length <= model_bytes_max);
        assert(start + length <= corpus.len);

        seeds[count] = corpus[@intCast(start)..][0..length];
        offset = start + length;
    }

    assert(offset == corpus.len);

    return count;
}

fn check_model(fixed: *FixedBufferAllocator, input: []const u8) bool {
    assert(fixed.end_index == 0);
    assert(input.len <= model_bytes_max);
    assert(@intFromPtr(input.ptr) != 0);

    var model: Model = undefined;

    model_load(&model, fixed, input) catch |err| switch (err) {
        error.ModelRejected => return false,
    };

    defer model.deinit();

    model_check(&model, input);

    session_check(fixed, &model) catch |err| switch (err) {
        error.SessionRejected => {},
    };

    return true;
}

fn model_load(
    model: *Model,
    fixed: *FixedBufferAllocator,
    input: []const u8,
) error{ModelRejected}!void {
    assert(fixed.end_index == 0);
    assert(input.len <= model_bytes_max);

    const allocator = fixed.allocator();

    model.init(allocator, input, .embedded) catch return error.ModelRejected;
}

fn model_check(model: *const Model, input: []const u8) void {
    assert(model.graphs.len > 0);
    assert(input.len <= model_bytes_max);

    const start = @intFromPtr(input.ptr);
    const end = start + input.len;

    for (model.graphs) |*graph| {
        for (graph.nodes) |*node| {
            assert(node.operator.len > 0);

            for (node.inputs) |name| {
                if (name.len > 0) assert(@intFromPtr(name.ptr) >= start);
                if (name.len > 0) assert(@intFromPtr(name.ptr) + name.len <= end);
            }
        }

        for (graph.initializers) |*initializer| {
            const tensor = &initializer.tensor;

            assert(tensor.bytes.len == tensor.count() * tensor.data_type.size());
        }
    }
}

fn session_check(
    fixed: *FixedBufferAllocator,
    model: *const Model,
) error{SessionRejected}!void {
    assert(fixed.end_index > 0);
    assert(model.graphs.len > 0);
    assert(model.graph.nodes.len < Session.slots_max);

    const allocator = fixed.allocator();

    const options: Session.Options = .{
        .constant_bytes = region_bytes,
        .dynamic_bytes = region_bytes,
        .inputs = &.{},
        .scratch_bytes = region_bytes,
        .steps_max = 1 << 16,
    };

    var session: Session = undefined;

    session.init(allocator, model, &options) catch return error.SessionRejected;
    defer session.deinit();

    for (0..2) |_| {
        session.run() catch return error.SessionRejected;
    }
}

test "the runtime model fuzzer survives a smoke run" {
    const state = try std.testing.allocator.create(State);
    defer std.testing.allocator.destroy(state);

    main(state, .{ .events_max = fuzz.events_max_smoke, .seed = 123 });
}

const std = @import("std");

const onnx = @import("onnx.zig");

const Allocator = std.mem.Allocator;
const FixedBufferAllocator = std.heap.FixedBufferAllocator;
const Tensor = onnx.Tensor;
const Value = onnx.value.Value;
const assert = std.debug.assert;
const cast = onnx.operators.cast;

const usage =
    \\usage: conformance <directory> [--filter <text>] [--ratchet <file>] [--update]
    \\                   [--region <mebibytes>] [--absolute <tolerance>]
    \\
;

const tolerance_relative: f64 = 1e-3;
const tolerance_absolute_default: f64 = 1e-7;
const tests_max: u32 = 1 << 14;
const names_bytes_max: u64 = tests_max * std.Io.Dir.max_name_bytes;
const file_bytes_max: u32 = 1 << 30;
const memory_bytes_default: u64 = 1 << 34;
const datasets_max: u32 = 64;
const values_max: u32 = 256;
const path_bytes_max: u32 = 4096;
const reason_bytes_max: u32 = 512;
const region_mebibytes_default: u64 = 4;
const region_mebibytes_max: u64 = 1 << 14;
const runs_per_case: u32 = 2;

const Error = error{ArgumentsInvalid};

const Options = struct {
    directory: []const u8,
    filter: []const u8,
    ratchet: ?[]const u8,
    region_bytes: u64,
    tolerance_absolute: f64,
    update: bool,
};

const Outcome = enum {
    pass,
    fail,
    unsupported,
    failure,
};

const Result = struct {
    outcome: Outcome,
    reason: Reason,

    const passed: Result = .{ .outcome = .pass, .reason = .empty };
};

const Reason = struct {
    bytes: [reason_bytes_max]u8,
    length: u32,

    const empty: Reason = .{ .bytes = undefined, .length = 0 };

    fn of(comptime format: []const u8, arguments: anytype) Reason {
        comptime assert(format.len > 0);
        comptime assert(@typeInfo(@TypeOf(arguments)) == .@"struct");

        var result: Reason = .empty;

        const written = std.mem.print(&result.bytes, format, arguments) catch |err| switch (err) {
            error.NoSpaceLeft => "reason too long",
        };

        assert(written.len <= reason_bytes_max);

        if (written.ptr != &result.bytes) @memcpy(result.bytes[0..written.len], written);

        result.length = @intCast(written.len);

        return result;
    }

    fn text(reason: *const Reason) []const u8 {
        assert(reason.length <= reason_bytes_max);

        return reason.bytes[0..reason.length];
    }
};

const Tally = struct {
    counts: [4]u32,
    names: []const []const u8,
    passing: std.ArrayList([]const u8),
};

const Location = struct {
    dataset: u32,
    directory: []const u8,
    name: []const u8,
    options: *const Options,
};

const Case = struct {
    absolute: f64,
    directory: std.Io.Dir,
    expected: []const Value,
    io: std.Io,
    inputs: []const Value,
    model: onnx.Model,
    session: onnx.Session,

    fn init(
        case: *Case,
        fixed: *FixedBufferAllocator,
        io: std.Io,
        location: *const Location,
    ) !void {
        assert(fixed.end_index == 0);
        assert(location.name.len > 0);
        assert(location.dataset < datasets_max);

        const allocator = fixed.allocator();

        var path: [path_bytes_max]u8 = undefined;

        const model_path = try std.mem.print(&path, "{s}/{s}/model.onnx", .{
            location.directory,
            location.name,
        });

        const limit: std.Io.Limit = .limited(file_bytes_max);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, model_path, allocator, limit);

        case.absolute = location.options.tolerance_absolute;

        var model_directory_path: [path_bytes_max]u8 = undefined;

        const model_directory = try std.mem.print(&model_directory_path, "{s}/{s}", .{
            location.directory,
            location.name,
        });

        case.directory = try std.Io.Dir.cwd().openDir(io, model_directory, .{ .iterate = false });
        errdefer case.directory.close(io);

        case.io = io;

        try case.model.init(allocator, bytes, .{ .directory = case.directory, .io = io });
        errdefer case.model.deinit();

        case.inputs = try values_read(fixed, io, location, .input, case.model.graph.inputs);
        case.expected = try values_read(fixed, io, location, .output, case.model.graph.outputs);

        const overrides = try allocator.alloc(onnx.Session.Input, case.inputs.len);
        const bound = try overrides_fill(&case.model, case.inputs, overrides);

        const options: onnx.Session.Options = .{
            .constant_bytes = location.options.region_bytes,
            .dynamic_bytes = location.options.region_bytes,
            .inputs = overrides[0..bound],
            .scratch_bytes = location.options.region_bytes,
            .steps_max = 1 << 24,
        };

        try case.session.init(allocator, &case.model, &options);
    }

    fn deinit(case: *Case) void {
        assert(case.inputs.len <= values_max);

        case.session.deinit();
        case.model.deinit();
        case.directory.close(case.io);
    }

    fn run(case: *Case) Result {
        assert(case.inputs.len <= values_max);
        assert(case.expected.len <= values_max);

        for (0..case.session.input_count()) |index| {
            const position: u32 = @intCast(index);

            if (case.session.input_kind(position) == .value) {
                case.session.input_bind(position, case.inputs[index]);

                continue;
            }

            const target = case.session.input(position);
            const source = case.inputs[index].tensor_of() orelse return failure("input absent");

            if (target.data_type != source.data_type) return failure("input type mismatch");
            if (target.bytes.len != source.bytes.len) return failure("input size mismatch");

            @memcpy(target.bytes, source.bytes);
        }

        if (case.expected.len != case.model.graph.outputs.len) {
            return failure("output count mismatch");
        }

        for (0..runs_per_case) |run_index| {
            case.session.run() catch |err| {
                return classify(err, &case.session.diagnostic);
            };

            const result = case.compare(@intCast(run_index));

            if (result.outcome != .pass) return result;
        }

        return .passed;
    }

    fn compare(case: *const Case, run_index: u32) Result {
        assert(run_index < runs_per_case);
        assert(case.expected.len == case.model.graph.outputs.len);

        for (case.expected, 0..) |*reference, index| {
            const actual = case.session.output(@intCast(index));

            const comparison: Comparison = .{
                .absolute = case.absolute,
                .actual = actual,
                .expected = reference,
            };

            if (!value_equal(&comparison)) {
                return .{
                    .outcome = .fail,
                    .reason = .of("output {d} differs on run {d}", .{ index, run_index + 1 }),
                };
            }
        }

        return .passed;
    }
};

const Direction = enum {
    input,
    output,
};

pub fn main(init: std.process.Init) !void {
    assert(init.minimal.args.vector.len > 0);

    const arena = init.arena.allocator();
    const arguments = try init.minimal.args.toSlice(arena);

    const options = options_parse(arguments) catch |err| {
        std.debug.print("{s}", .{usage});

        return err;
    };

    const names = try test_names(arena, init.io, &options);

    var tally: Tally = .{ .counts = @splat(0), .names = names, .passing = .empty };

    try tally.passing.ensureTotalCapacity(arena, names.len);

    var fixed: FixedBufferAllocator = .init(try case_memory_reserve());

    for (names) |name| {
        const location: Location = .{
            .dataset = 0,
            .directory = options.directory,
            .name = name,
            .options = &options,
        };

        const result = test_run(&fixed, init.io, &location);

        tally.counts[@backingInt(result.outcome)] += 1;

        if (result.outcome == .pass) {
            tally.passing.appendAssumeCapacity(name);
        } else {
            std.debug.print("{s} {s}: {s}\n", .{
                @tagName(result.outcome),
                name,
                result.reason.text(),
            });
        }
    }

    std.debug.print("\npass {d}, fail {d}, unsupported {d}, error {d}, total {d}\n", .{
        tally.counts[0],
        tally.counts[1],
        tally.counts[2],
        tally.counts[3],
        names.len,
    });

    if (options.ratchet) |path| try ratchet_apply(arena, init.io, path, &tally, options.update);
}

fn case_memory_reserve() error{OutOfMemory}![]u8 {
    const installed = std.process.totalSystemMemory() catch |err| switch (err) {
        error.UnknownTotalSystemMemory => memory_bytes_default,
    };

    const size: usize = @intCast(@divFloor(installed, 2));
    const pages = std.heap.page_allocator;

    const memory = pages.rawAlloc(size, Tensor.alignment, @returnAddress()) orelse {
        return error.OutOfMemory;
    };

    assert(std.mem.isAligned(@intFromPtr(memory), Tensor.alignment_bytes));

    return memory[0..size];
}

fn options_parse(arguments: []const []const u8) Error!Options {
    assert(arguments.len > 0);
    assert(arguments.len < std.math.maxInt(u32));

    if (arguments.len < 2) return error.ArgumentsInvalid;

    var result: Options = .{
        .directory = arguments[1],
        .filter = "",
        .ratchet = null,
        .region_bytes = region_mebibytes_default << 20,
        .tolerance_absolute = tolerance_absolute_default,
        .update = false,
    };

    var index: u32 = 2;

    while (index < arguments.len) : (index += 1) {
        const argument = arguments[index];

        if (std.mem.eql(u8, argument, "--update")) {
            result.update = true;

            continue;
        }

        if (index + 1 == arguments.len) return error.ArgumentsInvalid;

        index += 1;

        const flag = flag_of(argument) orelse return error.ArgumentsInvalid;

        try flag_apply(&result, flag, arguments[index]);
    }

    return result;
}

const Flag = enum {
    absolute,
    filter,
    ratchet,
    region,
};

fn flag_of(argument: []const u8) ?Flag {
    assert(argument.len > 0);
    assert(argument.len < path_bytes_max);

    if (!std.mem.startsWith(u8, argument, "--")) return null;

    return std.meta.stringToEnum(Flag, argument[2..]);
}

fn flag_apply(options: *Options, flag: Flag, text: []const u8) Error!void {
    assert(text.len < path_bytes_max);
    assert(options.directory.len > 0);

    switch (flag) {
        .filter => options.filter = text,
        .ratchet => options.ratchet = text,
        .region => {
            const mebibytes = std.fmt.parseUnsigned(u64, text, 10) catch
                return error.ArgumentsInvalid;

            if (mebibytes > region_mebibytes_max) return error.ArgumentsInvalid;

            options.region_bytes = mebibytes << 20;
        },
        .absolute => options.tolerance_absolute = std.fmt.parseFloat(f64, text) catch
            return error.ArgumentsInvalid,
    }
}

fn test_names(arena: Allocator, io: std.Io, options: *const Options) ![]const []const u8 {
    assert(options.directory.len > 0);
    assert(options.directory.len < path_bytes_max);

    var handle = try std.Io.Dir.cwd().openDir(io, options.directory, .{ .iterate = true });
    defer handle.close(io);

    var names: std.ArrayList([]const u8) = try .initCapacity(arena, tests_max);
    var text: std.ArrayList(u8) = try .initCapacity(arena, names_bytes_max);
    var iterator = handle.iterate();
    var visited: u32 = 0;

    while (try iterator.next(io)) |entry| : (visited += 1) {
        if (visited == tests_max) return error.ArgumentsInvalid;
        if (entry.kind != .directory) continue;
        if (std.mem.find(u8, entry.name, options.filter) == null) continue;

        const start = text.items.len;

        text.appendSliceAssumeCapacity(entry.name);
        names.appendAssumeCapacity(text.items[start..]);
    }

    std.mem.sort([]const u8, names.items, {}, name_less);

    return names.items;
}

fn name_less(_: void, left: []const u8, right: []const u8) bool {
    assert(left.len > 0);
    assert(right.len > 0);

    return std.mem.order(u8, left, right) == .lt;
}

fn test_run(fixed: *FixedBufferAllocator, io: std.Io, location: *const Location) Result {
    assert(fixed.end_index == 0);
    assert(location.name.len > 0);
    assert(location.directory.len > 0);

    var dataset: u32 = 0;

    while (dataset < datasets_max) : (dataset += 1) {
        var path: [path_bytes_max]u8 = undefined;

        const base = std.mem.print(&path, "{s}/{s}/test_data_set_{d}", .{
            location.directory,
            location.name,
            dataset,
        }) catch return failure("path too long");

        path_access(io, base) catch |err| switch (err) {
            error.PathMissing => break,
        };

        defer fixed.reset();

        var case: Case = undefined;
        var current = location.*;

        current.dataset = dataset;
        case.session.diagnostic = .empty;

        case.init(fixed, io, &current) catch |err| {
            return classify(err, &case.session.diagnostic);
        };

        defer case.deinit();

        const result = case.run();

        if (result.outcome != .pass) return result;
    }

    if (dataset == 0) return failure("no test data");

    return .passed;
}

fn path_access(io: std.Io, path: []const u8) error{PathMissing}!void {
    assert(path.len > 0);
    assert(path.len <= path_bytes_max);

    std.Io.Dir.cwd().access(io, path, .{ .read = true }) catch return error.PathMissing;
}

fn values_read(
    fixed: *FixedBufferAllocator,
    io: std.Io,
    location: *const Location,
    direction: Direction,
    declarations: []const onnx.Model.ValueInfo,
) ![]const Value {
    assert(fixed.end_index > 0);
    assert(location.name.len > 0);
    assert(declarations.len <= values_max);

    const allocator = fixed.allocator();
    const count = try values_count(io, location, direction);
    const values = try allocator.alloc(Value, count);

    for (values, 0..) |*value, index| {
        var path: [path_bytes_max]u8 = undefined;

        const file: ValueFile = .{ .direction = direction, .index = @intCast(index) };
        const file_path = try value_path(&path, location, file);
        const limit: std.Io.Limit = .limited(file_bytes_max);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, file_path, allocator, limit);
        const kind = value_kind(declarations, index);

        var decoded: onnx.decode.DecodedValue = undefined;

        try decoded.init(allocator, bytes, kind);

        value.* = decoded.value;
    }

    return values;
}

const ValueFile = struct {
    direction: Direction,
    index: u32,
};

fn value_path(buffer: *[path_bytes_max]u8, location: *const Location, file: ValueFile) ![]const u8 {
    assert(location.name.len > 0);
    assert(file.index < values_max);

    return std.mem.print(buffer, "{s}/{s}/test_data_set_{d}/{s}_{d}.pb", .{
        location.directory,
        location.name,
        location.dataset,
        @tagName(file.direction),
        file.index,
    });
}

fn values_count(io: std.Io, location: *const Location, direction: Direction) !u32 {
    assert(location.name.len > 0);
    assert(location.dataset < datasets_max);

    var result: u32 = 0;

    while (result < values_max) : (result += 1) {
        var path: [path_bytes_max]u8 = undefined;

        const file: ValueFile = .{ .direction = direction, .index = result };
        const file_path = try value_path(&path, location, file);

        path_access(io, file_path) catch |err| switch (err) {
            error.PathMissing => break,
        };
    }

    assert(result <= values_max);

    return result;
}

fn value_kind(
    declarations: []const onnx.Model.ValueInfo,
    index: u64,
) onnx.decode.DecodedValue.Kind {
    assert(declarations.len <= values_max);
    assert(index < values_max);

    if (index >= declarations.len) return .tensor;

    return switch (declarations[@intCast(index)].type.kind) {
        .sequence => .sequence,
        .optional => .optional,
        else => .tensor,
    };
}

fn overrides_fill(
    model: *const onnx.Model,
    inputs: []const Value,
    overrides: []onnx.Session.Input,
) !u32 {
    assert(overrides.len == inputs.len);
    assert(inputs.len <= values_max);

    var bound: u32 = 0;
    var position: u32 = 0;

    for (model.graph.inputs) |*declaration| {
        if (initializer_named(model, declaration.name)) continue;
        if (position == inputs.len) return error.InputMissing;

        const value = &inputs[position];

        position += 1;

        const tensor = value.tensor_of() orelse continue;

        overrides[bound] = .{ .name = declaration.name, .shape = tensor.shape };
        bound += 1;
    }

    assert(bound <= position);

    return bound;
}

fn initializer_named(model: *const onnx.Model, name: []const u8) bool {
    assert(name.len > 0);
    assert(model.graph.initializers.len < std.math.maxInt(u32));

    for (model.graph.initializers) |initializer| {
        if (std.mem.eql(u8, initializer.name, name)) return true;
    }

    return false;
}

const Comparison = struct {
    absolute: f64,
    actual: *const Value,
    expected: *const Value,
};

fn value_equal(comparison: *const Comparison) bool {
    assert(@intFromPtr(comparison.actual) != 0);
    assert(@intFromPtr(comparison.expected) != 0);

    switch (comparison.expected.*) {
        .absent => return comparison.actual.* == .absent,
        .map => |*map| {
            const actual = switch (comparison.actual.*) {
                .map => |*candidate| candidate,
                else => return false,
            };

            const pair: MapComparison = .{
                .absolute = comparison.absolute,
                .actual = actual,
                .expected = map,
            };

            return map_equal(&pair);
        },
        .tensor => |*tensor| {
            const actual = comparison.actual.tensor_of() orelse return false;

            return tensor_equal(&.{
                .absolute = comparison.absolute,
                .actual = actual,
                .expected = tensor,
            });
        },
        .sequence => |sequence| {
            const actual = switch (comparison.actual.*) {
                .sequence => |candidate| candidate,
                else => return false,
            };

            if (actual.tensors.len != sequence.tensors.len) return false;

            for (actual.tensors, sequence.tensors) |*left, *right| {
                const pair: TensorComparison = .{
                    .absolute = comparison.absolute,
                    .actual = left,
                    .expected = right,
                };

                if (!tensor_equal(&pair)) return false;
            }

            return true;
        },
    }
}

const MapComparison = struct {
    absolute: f64,
    actual: *const onnx.value.Map,
    expected: *const onnx.value.Map,
};

fn map_equal(comparison: *const MapComparison) bool {
    assert(comparison.absolute >= 0);
    assert(comparison.expected.keys.shape.rank == 1);

    const keys: TensorComparison = .{
        .absolute = comparison.absolute,
        .actual = &comparison.actual.keys,
        .expected = &comparison.expected.keys,
    };

    const values: TensorComparison = .{
        .absolute = comparison.absolute,
        .actual = &comparison.actual.values,
        .expected = &comparison.expected.values,
    };

    return tensor_equal(&keys) and tensor_equal(&values);
}

const TensorComparison = struct {
    absolute: f64,
    actual: *const Tensor,
    expected: *const Tensor,
};

fn tensor_equal(comparison: *const TensorComparison) bool {
    assert(comparison.expected.data_type != .undefined);
    assert(comparison.actual.data_type != .undefined);

    const actual = comparison.actual;
    const expected = comparison.expected;

    if (actual.data_type != expected.data_type) return false;
    if (!actual.shape.equal(expected.shape.slice())) return false;

    if (expected.data_type == .string) {
        for (actual.items([]const u8), expected.items([]const u8)) |left, right| {
            if (!std.mem.eql(u8, left, right)) return false;
        }

        return true;
    }

    if (!expected.data_type.is_float()) return std.mem.eql(u8, actual.bytes, expected.bytes);

    for (0..@intCast(expected.count())) |index| {
        const equal = element_equal(comparison, index) catch |err| switch (err) {
            error.ElementUnsupported => return false,
        };

        if (!equal) return false;
    }

    return true;
}

fn element_equal(
    comparison: *const TensorComparison,
    index: u64,
) error{ElementUnsupported}!bool {
    assert(index < comparison.actual.count());
    assert(index < comparison.expected.count());

    const left = try element_load(comparison.actual, index);
    const right = try element_load(comparison.expected, index);

    if (std.math.isNan(right)) return std.math.isNan(left);
    if (std.math.isInf(right)) return left == right;
    if (std.math.isNan(left)) return false;

    const gap: Gap = .{
        .absolute = comparison.absolute,
        .difference = @abs(left - right),
        .magnitude = @abs(right),
    };

    return within_tolerance(&gap);
}

fn element_load(tensor: *const Tensor, index: u64) error{ElementUnsupported}!f64 {
    assert(index < tensor.count());
    assert(tensor.data_type.is_float());

    return cast.load_float(tensor, index) catch return error.ElementUnsupported;
}

const Gap = struct {
    absolute: f64,
    difference: f64,
    magnitude: f64,
};

fn within_tolerance(gap: *const Gap) bool {
    assert(gap.absolute >= 0);
    assert(gap.difference >= 0);
    assert(gap.magnitude >= 0);

    return gap.difference <= gap.absolute + tolerance_relative * gap.magnitude;
}

fn classify(err: anyerror, diagnostic: *const onnx.Session.Diagnostic) Result {
    assert(diagnostic.operator.len <= path_bytes_max);
    assert(diagnostic.value.len <= path_bytes_max);

    const outcome: Outcome = switch (err) {
        error.OperatorUnsupported,
        error.TypeUnsupported,
        error.ExternalDataUnsupported,
        => .unsupported,
        else => .failure,
    };

    return .{
        .outcome = outcome,
        .reason = .of("{s} at {s} {s}", .{
            @errorName(err),
            diagnostic.operator,
            diagnostic.value,
        }),
    };
}

fn failure(text: []const u8) Result {
    assert(text.len > 0);
    assert(text.len < reason_bytes_max);

    return .{ .outcome = .failure, .reason = .of("{s}", .{text}) };
}

fn ratchet_apply(
    arena: Allocator,
    io: std.Io,
    path: []const u8,
    tally: *const Tally,
    update: bool,
) !void {
    assert(path.len > 0);
    assert(tally.passing.items.len <= tests_max);

    if (update) {
        var length: u64 = 0;

        for (tally.passing.items) |name| length += name.len + 1;

        var text: std.ArrayList(u8) = try .initCapacity(arena, @intCast(length));

        for (tally.passing.items) |name| {
            text.appendSliceAssumeCapacity(name);
            text.appendAssumeCapacity('\n');
        }

        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = text.items, .flags = .{} });

        return;
    }

    const listed = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(file_bytes_max));

    var lines = std.mem.tokenizeScalar(u8, listed, '\n');
    var regressions: u32 = 0;
    var read: u32 = 0;

    while (lines.next()) |name| : (read += 1) {
        assert(read < tests_max);

        if (!contains(tally.names, name)) continue;
        if (contains(tally.passing.items, name)) continue;

        std.debug.print("regression {s}\n", .{name});
        regressions += 1;
    }

    if (regressions > 0) return error.ConformanceRegressed;
}

fn contains(names: []const []const u8, name: []const u8) bool {
    assert(name.len > 0);
    assert(names.len <= tests_max);

    for (names) |candidate| {
        if (std.mem.eql(u8, candidate, name)) return true;
    }

    return false;
}

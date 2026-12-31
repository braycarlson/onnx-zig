const std = @import("std");

const broadcast = @import("broadcast.zig");
const context_module = @import("context.zig");
const Operator = @import("../operator.zig").Operator;
const pattern_module = @import("pattern.zig");
const Shape = @import("../shape.zig");
const Tensor = @import("../tensor.zig");
const Value = @import("../value.zig").Value;

const Context = context_module.Context;
const Error = context_module.Error;
const Operand = context_module.Operand;
const Output = context_module.Output;
const assert = std.debug.assert;

pub const operators = [_]Operator{
    .regular_expression_full_match,
    .string_concatenate,
    .string_normalizer,
    .string_split,
    .tfidf_vectorizer,
};

const Normalization = struct {
    case_sensitive: bool,
    change: Change,
    stopwords: []const []const u8,

    const Change = enum {
        lower,
        none,
        upper,
    };
};

const Split = struct {
    delimiter: []const u8,
    limit: ?u64,
};

pub const pieces_max: u32 = 1 << 12;

pub fn infer(
    operator: Operator,
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    switch (operator) {
        .string_concatenate => {
            const left = try string_operand(inputs, 0);
            const right = try string_operand(inputs, 1);

            outputs[0].set(.string, try left.shape.broadcast(right.shape.slice()));
        },
        .regular_expression_full_match => {
            const input = try string_operand(inputs, 0);

            outputs[0].set(.bool, input.shape);
        },
        .string_split => try infer_split(context, inputs, outputs),
        .string_normalizer => try infer_normalizer(context, inputs, outputs),
        .tfidf_vectorizer => try infer_tfidf(context, inputs, outputs),
        else => unreachable,
    }
}

pub fn execute(
    operator: Operator,
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    switch (operator) {
        .string_concatenate => try execute_concatenate(context, inputs, outputs),
        .regular_expression_full_match => try execute_match(context, inputs, outputs),
        .string_split => try execute_split(context, inputs, outputs),
        .string_normalizer => try execute_normalizer(context, inputs, outputs),
        .tfidf_vectorizer => try execute_tfidf(context, inputs, outputs),
        else => unreachable,
    }
}

fn string_operand(inputs: []const Operand, index: u32) Error!*const Operand {
    assert(inputs.len < std.math.maxInt(u32));
    assert(index < 2);

    const operand = try context_module.input(inputs, index);

    if (operand.data_type != .string) return error.TypeUnsupported;

    return operand;
}

fn execute_concatenate(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len == 2);

    const left = try context_module.tensor_input(inputs, 0);
    const right = try context_module.tensor_input(inputs, 1);
    const output = try context_module.tensor_output(outputs, 0);
    const left_items = left.items([]const u8);
    const right_items = right.items([]const u8);

    var walker: broadcast.Walker = .init(&output.shape, &.{ &left.shape, &right.shape });

    for (output.items([]const u8)) |*target| {
        const head = left_items[@intCast(walker.offsets[0])];
        const tail = right_items[@intCast(walker.offsets[1])];
        const joined = try context.region_text(head.len + tail.len);

        @memcpy(joined[0..head.len], head);
        @memcpy(joined[head.len..], tail);

        target.* = joined;
        walker.step();
    }
}

fn execute_match(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const source = try context.string(&.{ .name = "pattern", .default = "" });

    var program: pattern_module.Program = undefined;

    program.compile(source) catch return error.AttributeInvalid;

    for (output.items(bool), input.items([]const u8)) |*target, text| {
        target.* = program.full_match(text);
    }
}

fn split_of(context: *const Context) Error!Split {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 0);

    const limit_raw = try context.int("maxsplit", -1);
    const limit: ?u64 = if (limit_raw < 0) null else @intCast(limit_raw);

    return .{
        .delimiter = try context.string(&.{ .name = "delimiter", .default = "" }),
        .limit = limit,
    };
}

const Pieces = struct {
    count: u32,
    starts: [pieces_max]u32,
    ends: [pieces_max]u32,
};

fn pieces_of(text: []const u8, split: *const Split, pieces: *Pieces) Error!void {
    assert(text.len < std.math.maxInt(u32));
    assert(split.delimiter.len < std.math.maxInt(u32));

    pieces.count = 0;

    if (split.delimiter.len == 0) return whitespace_pieces(text, split.limit, pieces);

    const delimiter = split.delimiter;
    const limit = split.limit;

    var start: u32 = 0;
    var cursor: u32 = 0;

    while (cursor + delimiter.len <= text.len) {
        const limited = if (limit) |count_max| pieces.count >= count_max else false;

        if (limited) break;

        if (std.mem.eql(u8, text[cursor..][0..delimiter.len], delimiter)) {
            try piece_add(pieces, .{ start, cursor });
            cursor += @intCast(delimiter.len);
            start = cursor;
        } else {
            cursor += 1;
        }
    }

    try piece_add(pieces, .{ start, @intCast(text.len) });
}

fn whitespace_pieces(text: []const u8, limit: ?u64, pieces: *Pieces) Error!void {
    assert(text.len < std.math.maxInt(u32));
    assert(pieces.count == 0);

    if (limit) |bound| assert(bound < std.math.maxInt(u32));

    var cursor: u32 = 0;

    while (cursor < text.len) {
        if (std.ascii.isWhitespace(text[cursor])) {
            cursor += 1;

            continue;
        }

        const limited = if (limit) |bound| pieces.count >= bound else false;

        if (limited) {
            try piece_add(pieces, .{ cursor, trimmed_end(text) });

            return;
        }

        const start = cursor;

        while (cursor < text.len) : (cursor += 1) {
            if (std.ascii.isWhitespace(text[cursor])) break;
        }

        try piece_add(pieces, .{ start, cursor });
    }
}

fn trimmed_end(text: []const u8) u32 {
    assert(text.len < std.math.maxInt(u32));

    var end: u32 = @intCast(text.len);

    while (end > 0) : (end -= 1) {
        if (!std.ascii.isWhitespace(text[end - 1])) break;
    }

    assert(end <= text.len);

    return end;
}

fn piece_add(pieces: *Pieces, range: [2]u32) Error!void {
    assert(range[0] <= range[1]);
    assert(pieces.count <= pieces_max);

    if (pieces.count == pieces_max) return error.CapacityExceeded;

    pieces.starts[pieces.count] = range[0];
    pieces.ends[pieces.count] = range[1];
    pieces.count += 1;
}

fn infer_split(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const input = try string_operand(inputs, 0);
    const known = try input.known();
    const split = try split_of(context);

    var pieces: Pieces = undefined;
    var widest: u64 = 0;

    for (known.items([]const u8)) |text| {
        try pieces_of(text, &split, &pieces);

        widest = @max(widest, pieces.count);
    }

    if (input.shape.rank == Shape.rank_max) return error.RankExceeded;

    var shape = input.shape;

    shape.dimensions[shape.rank] = widest;
    shape.rank += 1;

    outputs[0].set(.string, shape);

    if (outputs.len > 1) outputs[1].set(.int64, input.shape);
}

fn execute_split(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const counts = context_module.tensor_output_optional(outputs, 1);
    const split = try split_of(context);
    const width = output.shape.dimensions[output.shape.rank - 1];
    const targets = output.items([]const u8);

    var pieces: Pieces = undefined;

    for (input.items([]const u8), 0..) |text, row| {
        try pieces_of(text, &split, &pieces);

        for (0..pieces.count) |index| {
            const offset: u64 = row * width + index;

            targets[@intCast(offset)] = text[pieces.starts[index]..pieces.ends[index]];
        }

        if (counts) |tensor| tensor.items(i64)[row] = pieces.count;
    }
}

fn normalization_of(context: *const Context) Error!Normalization {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 0);

    const action = try context.string(&.{ .name = "case_change_action", .default = "NONE" });
    const change: Normalization.Change = if (std.mem.eql(u8, action, "LOWER"))
        .lower
    else if (std.mem.eql(u8, action, "UPPER"))
        .upper
    else
        .none;

    return .{
        .case_sensitive = try context.int("is_case_sensitive", 0) != 0,
        .change = change,
        .stopwords = try context.strings("stopwords", &.{}),
    };
}

fn stopped(normalization: *const Normalization, text: []const u8) bool {
    assert(normalization.stopwords.len < std.math.maxInt(u32));
    assert(text.len < std.math.maxInt(u32));

    for (normalization.stopwords) |word| {
        if (normalization.case_sensitive) {
            if (std.mem.eql(u8, word, text)) return true;
        } else {
            if (std.ascii.eqlIgnoreCase(word, text)) return true;
        }
    }

    return false;
}

fn kept_count(normalization: *const Normalization, texts: []const []const u8) u64 {
    assert(texts.len < std.math.maxInt(u32));
    assert(normalization.stopwords.len < std.math.maxInt(u32));

    var result: u64 = 0;

    for (texts) |text| {
        if (!stopped(normalization, text)) result += 1;
    }

    assert(result <= texts.len);

    return result;
}

fn infer_normalizer(
    context: *const Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const input = try string_operand(inputs, 0);
    const known = try input.known();
    const normalization = try normalization_of(context);
    const kept = kept_count(&normalization, known.items([]const u8));
    const width: u64 = @max(1, kept);

    if (input.shape.rank == 2) {
        if (input.shape.dimensions[0] != 1) return error.ShapeInvalid;

        outputs[0].set(.string, try Shape.init(&.{ 1, width }));

        return;
    }

    if (input.shape.rank != 1) return error.ShapeInvalid;

    outputs[0].set(.string, try Shape.init(&.{width}));
}

fn execute_normalizer(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const normalization = try normalization_of(context);
    const targets = output.items([]const u8);

    var written: u64 = 0;

    for (input.items([]const u8)) |text| {
        if (stopped(&normalization, text)) continue;

        targets[@intCast(written)] = try case_changed(context, text, normalization.change);
        written += 1;
    }

    if (written == 0) targets[0] = "";
}

fn case_changed(
    context: *const Context,
    text: []const u8,
    change: Normalization.Change,
) Error![]const u8 {
    assert(text.len < std.math.maxInt(u32));
    assert(context.node.operator.len > 0);

    if (change == .none) return text;

    const result = try context.region_text(text.len);

    for (result, text) |*target, byte| {
        target.* = switch (change) {
            .lower => std.ascii.toLower(byte),
            .upper => std.ascii.toUpper(byte),
            .none => unreachable,
        };
    }

    return result;
}

const Vocabulary = struct {
    counts: []const i64,
    indexes: []const i64,
    integers: []const i64,
    length_max: u32,
    length_min: u32,
    mode: Mode,
    skip_max: u32,
    texts: []const []const u8,
    weights: []const f32,

    const Mode = enum {
        frequency,
        inverse,
        product,
    };

    fn pool_length(vocabulary: *const Vocabulary) u64 {
        assert(vocabulary.counts.len < std.math.maxInt(u32));
        assert(vocabulary.integers.len == 0 or vocabulary.texts.len == 0);

        return if (vocabulary.texts.len > 0) vocabulary.texts.len else vocabulary.integers.len;
    }

    fn width(vocabulary: *const Vocabulary) u64 {
        assert(vocabulary.indexes.len > 0);
        assert(vocabulary.indexes.len < std.math.maxInt(u32));

        var result: i64 = 0;

        for (vocabulary.indexes) |index| result = @max(result, index);

        const width_result: u64 = @intCast(result + 1);

        assert(width_result > 0);

        return width_result;
    }
};

fn vocabulary_of(context: *const Context) Error!Vocabulary {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 0);

    const mode_text = try context.string(&.{ .name = "mode", .default = "TF" });
    const mode: Vocabulary.Mode = if (std.mem.eql(u8, mode_text, "IDF"))
        .inverse
    else if (std.mem.eql(u8, mode_text, "TFIDF"))
        .product
    else
        .frequency;

    const result: Vocabulary = .{
        .counts = try context.ints("ngram_counts", &.{}),
        .indexes = try context.ints("ngram_indexes", &.{}),
        .integers = try context.ints("pool_int64s", &.{}),
        .length_max = try bounded_int(context, "max_gram_length"),
        .length_min = try bounded_int(context, "min_gram_length"),
        .mode = mode,
        .skip_max = try bounded_int(context, "max_skip_count"),
        .texts = try context.strings("pool_strings", &.{}),
        .weights = try context.floats("weights", &.{}),
    };

    if (result.indexes.len == 0) return error.AttributeInvalid;
    if (result.length_min == 0) return error.AttributeInvalid;
    if (result.length_min > result.length_max) return error.AttributeInvalid;
    if (result.length_max > gram_length_max) return error.AttributeInvalid;
    if (result.skip_max > skip_max) return error.AttributeInvalid;

    try vocabulary_check(&result);

    return result;
}

const gram_length_max: u32 = 64;
const skip_max: u32 = 1 << 12;

fn vocabulary_check(vocabulary: *const Vocabulary) Error!void {
    assert(vocabulary.length_min > 0);
    assert(vocabulary.indexes.len > 0);

    const pool = vocabulary.pool_length();

    var previous: i64 = 0;

    for (vocabulary.counts) |begin| {
        if (begin < previous) return error.AttributeInvalid;
        if (begin > pool) return error.AttributeInvalid;

        previous = begin;
    }

    var grams: u64 = 0;
    var size: u64 = 1;

    for (vocabulary.counts, 0..) |begin, level| {
        const end: u64 = if (level + 1 < vocabulary.counts.len)
            @intCast(vocabulary.counts[level + 1])
        else
            pool;

        grams += @divFloor(end - @as(u64, @intCast(begin)), size);
        size += 1;
    }

    if (grams > vocabulary.indexes.len) return error.AttributeInvalid;

    for (vocabulary.indexes) |index| {
        if (index < 0) return error.AttributeInvalid;
        if (index > std.math.maxInt(u32)) return error.AttributeInvalid;
    }
}

fn bounded_int(context: *const Context, name: []const u8) Error!u32 {
    assert(name.len > 0);
    assert(context.node.operator.len > 0);

    const value = try context.int_required(name);

    return std.math.cast(u32, value) orelse error.AttributeInvalid;
}

fn infer_tfidf(context: *const Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const input = try context_module.input(inputs, 0);
    const vocabulary = try vocabulary_of(context);
    const width = vocabulary.width();

    switch (input.shape.rank) {
        0, 1 => outputs[0].set(.float, try Shape.init(&.{width})),
        2 => outputs[0].set(.float, try Shape.init(&.{ input.shape.dimensions[0], width })),
        else => return error.ShapeInvalid,
    }
}

fn execute_tfidf(context: *const Context, inputs: []const Value, outputs: []Value) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const input = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const vocabulary = try vocabulary_of(context);
    const width = vocabulary.width();
    const rows: u64 = if (input.shape.rank == 2) input.shape.dimensions[0] else 1;
    const columns: u64 = if (rows == 0) 0 else @divExact(input.count(), rows);
    const frequencies = output.items(f32);

    @memset(frequencies, 0);

    for (0..@intCast(rows)) |row| {
        const counts = frequencies[@intCast(row * width)..][0..@intCast(width)];
        const start: u64 = row * columns;

        try tfidf_row(&vocabulary, &.{ .input = input, .start = start, .length = columns }, counts);
    }

    tfidf_weight(&vocabulary, frequencies);
}

const Row = struct {
    input: *const Tensor,
    length: u64,
    start: u64,
};

fn tfidf_row(vocabulary: *const Vocabulary, row: *const Row, counts: []f32) Error!void {
    assert(counts.len > 0);
    assert(row.start + row.length <= row.input.count());

    var minimum = vocabulary.length_min;

    for (1..vocabulary.skip_max + 2) |skip| {
        for (0..@intCast(row.length)) |start| {
            const walk: Walk = .{
                .minimum = minimum,
                .row = row,
                .skip = @intCast(skip),
                .start = @intCast(start),
            };

            try gram_walk(vocabulary, &walk, counts);
        }

        if (minimum == 1) {
            minimum = 2;

            if (minimum > vocabulary.length_max) break;
        }
    }
}

const Walk = struct {
    minimum: u32,
    row: *const Row,
    skip: u32,
    start: u32,
};

fn gram_walk(vocabulary: *const Vocabulary, walk: *const Walk, counts: []f32) Error!void {
    assert(walk.skip > 0);
    assert(walk.start < walk.row.length);
    assert(counts.len == vocabulary.width());

    const reach = walk.start + @as(u64, walk.skip) * (walk.minimum - 1);

    if (reach >= walk.row.length) return;

    var length: u32 = 1;

    while (length <= vocabulary.length_max) : (length += 1) {
        const last = walk.start + @as(u64, walk.skip) * (length - 1);

        if (last >= walk.row.length) return;

        const lookup = try gram_lookup(vocabulary, walk, length);

        if (!lookup.prefix) return;

        if (length >= walk.minimum) {
            if (lookup.identifier) |identifier| {
                const index = vocabulary.indexes[identifier];

                counts[@intCast(index)] += 1;
            }
        }
    }
}

const Lookup = struct {
    identifier: ?u64,
    prefix: bool,
};

fn gram_lookup(vocabulary: *const Vocabulary, walk: *const Walk, length: u32) Error!Lookup {
    assert(length > 0);
    assert(length <= vocabulary.length_max);
    assert(walk.skip > 0);

    var result: Lookup = .{ .identifier = null, .prefix = false };
    var identifier: u64 = 0;
    var size: u32 = 1;

    for (vocabulary.counts, 0..) |begin, level| {
        const end: u64 = if (level + 1 < vocabulary.counts.len)
            @intCast(vocabulary.counts[level + 1])
        else
            vocabulary.pool_length();
        const items: u64 = end - @as(u64, @intCast(begin));
        const grams = @divFloor(items, size);
        const allowed = size >= vocabulary.length_min and size <= vocabulary.length_max;
        const searched = allowed and size >= length;

        if (searched) {
            const level_grams: Level = .{
                .begin = @intCast(begin),
                .grams = grams,
                .identifier = identifier,
                .size = size,
            };

            const search: Search = .{ .length = length, .level = level_grams, .walk = walk.* };

            try level_search(vocabulary, &search, &result);
        }

        identifier += grams;
        size += 1;
    }

    return result;
}

const Level = struct {
    begin: u64,
    grams: u64,
    identifier: u64,
    size: u32,
};

const Search = struct {
    length: u32,
    level: Level,
    walk: Walk,
};

fn level_search(vocabulary: *const Vocabulary, search: *const Search, result: *Lookup) Error!void {
    assert(search.length > 0);
    assert(search.level.size >= search.length);

    const level = search.level;

    for (0..@intCast(level.grams)) |gram| {
        const candidate: Candidate = .{
            .length = search.length,
            .offset = level.begin + gram * level.size,
        };

        if (!try gram_equal(vocabulary, &search.walk, candidate)) continue;

        result.prefix = true;

        if (level.size == search.length) result.identifier = level.identifier + gram;
    }
}

const Candidate = struct {
    length: u32,
    offset: u64,
};

fn gram_equal(vocabulary: *const Vocabulary, walk: *const Walk, candidate: Candidate) Error!bool {
    assert(candidate.length > 0);
    assert(walk.skip > 0);

    const input = walk.row.input;

    for (0..candidate.length) |position| {
        const element = walk.row.start + walk.start + position * walk.skip;
        const pool = candidate.offset + position;

        if (input.data_type == .string) {
            const text = input.items([]const u8)[@intCast(element)];

            if (!std.mem.eql(u8, text, vocabulary.texts[@intCast(pool)])) return false;

            continue;
        }

        const value: i64 = switch (input.data_type) {
            .int64 => input.items(i64)[@intCast(element)],
            .int32 => input.items(i32)[@intCast(element)],
            else => return error.TypeUnsupported,
        };

        if (value != vocabulary.integers[@intCast(pool)]) return false;
    }

    return true;
}

fn tfidf_weight(vocabulary: *const Vocabulary, frequencies: []f32) void {
    assert(vocabulary.indexes.len > 0);
    assert(frequencies.len < std.math.maxInt(u32));

    const width = vocabulary.width();

    for (frequencies, 0..) |*frequency, index| {
        const column: u64 = index % width;
        const weighted = column < vocabulary.weights.len;
        const weight: f32 = if (weighted) vocabulary.weights[@intCast(column)] else 1;

        frequency.* = switch (vocabulary.mode) {
            .frequency => frequency.*,
            .inverse => if (frequency.* > 0) weight else 0,
            .product => weight * frequency.*,
        };
    }
}

test "pieces_of splits on a delimiter and honours maxsplit" {
    var pieces: Pieces = undefined;

    try pieces_of("a.b.c", &.{ .delimiter = ".", .limit = null }, &pieces);

    try std.testing.expectEqual(@as(u32, 3), pieces.count);

    try pieces_of("a b  c", &.{ .delimiter = "", .limit = 1 }, &pieces);

    try std.testing.expectEqual(@as(u32, 2), pieces.count);
    try std.testing.expectEqual(@as(u32, 2), pieces.starts[1]);
}

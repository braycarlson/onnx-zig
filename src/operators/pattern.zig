const std = @import("std");

const assert = std.debug.assert;

pub const Error = error{PatternInvalid};

pub const instructions_max: u32 = 2048;
pub const classes_max: u32 = 128;
pub const tokens_max: u32 = 4096;
pub const depth_max: u32 = 64;
pub const repeat_max: u32 = 64;

const Kind = enum(u8) {
    any,
    byte,
    class,
    jump,
    line_begin,
    line_end,
    match,
    split,
    word_boundary,
    word_boundary_not,
};

const Instruction = struct {
    argument: u16,
    kind: Kind,
    next: u16,
    other: u16,
};

const Token = struct {
    argument: u16,
    kind: TokenKind,
};

const TokenKind = enum(u8) {
    alternate,
    atom_any,
    atom_byte,
    atom_class,
    atom_empty,
    atom_line_begin,
    atom_line_end,
    atom_word_boundary,
    atom_word_boundary_not,
    concatenate,
    optional,
    plus,
    star,
};

const Class = [256]bool;

const Group = struct {
    alternates: u32,
    atoms: u32,
    start: u32,
};

const Fragment = struct {
    dangling: u32,
    start: u16,
};

const Repeat = struct {
    high: ?u32,
    low: u32,
};

const Visit = struct {
    instruction: u16,
    position: u32,
    text: []const u8,
};

const Transition = struct {
    byte: u8,
    instruction: Instruction,
};

const Chain = struct {
    head: u32,
    tail: u32,
};

const Parser = struct {
    cursor: u32,
    depth: u32,
    group: Group,
    groups: [depth_max]Group,
    last: u32,
    source: []const u8,
};

const Combination = struct {
    first: Fragment,
    kind: TokenKind,
    second: Fragment,
};

const Member = union(enum) {
    byte: u8,
    set,
};

const Field = enum {
    next,
    other,
};

const Threads = struct {
    count: u32,
    list: [instructions_max]u16,

    const empty: Threads = .{ .count = 0, .list = undefined };

    fn include(threads: *Threads, index: u16) void {
        assert(index < instructions_max);
        assert(threads.count < instructions_max);

        for (threads.list[0..threads.count]) |existing| {
            if (existing == index) return;
        }

        threads.list[threads.count] = index;
        threads.count += 1;
    }
};

const none: u32 = std.math.maxInt(u32);
const link_end: u16 = std.math.maxInt(u16);

const word_table: Class = table: {
    var result: Class = @splat(false);

    for (0..256) |byte| {
        const value: u8 = @intCast(byte);

        result[byte] = std.ascii.isAlphanumeric(value) or value == '_';
    }

    break :table result;
};

pub const Program = struct {
    class_count: u32,
    classes: [classes_max]Class,
    count: u32,
    instructions: [instructions_max]Instruction,
    start: u16,
    token_count: u32,
    tokens: [tokens_max]Token,

    pub fn compile(program: *Program, source: []const u8) Error!void {
        assert(source.len < std.math.maxInt(u16));
        assert(@intFromPtr(program) != 0);

        program.class_count = 0;
        program.count = 0;
        program.token_count = 0;

        try program.postfix(source);
        try program.assemble();

        assert(program.count <= instructions_max);
    }

    pub fn full_match(program: *const Program, text: []const u8) bool {
        assert(program.count > 0);
        assert(text.len < std.math.maxInt(u32));

        var current: Threads = .empty;
        var next: Threads = .empty;

        program.add(&current, &.{ .instruction = program.start, .position = 0, .text = text });

        for (text, 0..) |byte, position| {
            next.count = 0;

            for (current.list[0..current.count]) |index| {
                const instruction = program.instructions[index];

                if (!program.consumes(.{ .byte = byte, .instruction = instruction })) continue;

                program.add(&next, &.{
                    .instruction = instruction.next,
                    .position = @intCast(position + 1),
                    .text = text,
                });
            }

            std.mem.swap(Threads, &current, &next);

            if (current.count == 0) return false;
        }

        for (current.list[0..current.count]) |index| {
            if (program.instructions[index].kind == .match) return true;
        }

        return false;
    }

    fn consumes(program: *const Program, transition: Transition) bool {
        assert(program.count > 0);
        assert(transition.instruction.kind != .split);

        const instruction = transition.instruction;

        return switch (instruction.kind) {
            .any => transition.byte != '\n',
            .byte => transition.byte == instruction.argument,
            .class => program.classes[instruction.argument][transition.byte],
            else => false,
        };
    }

    fn add(program: *const Program, threads: *Threads, visit: *const Visit) void {
        assert(visit.position <= visit.text.len);
        assert(threads.count <= instructions_max);

        var stack: [instructions_max]u16 = undefined;
        var seen: [instructions_max]bool = @splat(false);
        var depth: u32 = 1;
        var visited: u32 = 0;

        stack[0] = visit.instruction;

        while (depth > 0) : (visited += 1) {
            assert(visited < 2 * instructions_max);

            depth -= 1;

            const index = stack[depth];

            if (seen[index]) continue;

            seen[index] = true;

            const instruction = program.instructions[index];

            switch (instruction.kind) {
                .jump => depth = push(&stack, depth, instruction.next),
                .split => {
                    depth = push(&stack, depth, instruction.other);
                    depth = push(&stack, depth, instruction.next);
                },
                .line_begin, .line_end, .word_boundary, .word_boundary_not => {
                    if (assertion_passes(instruction.kind, visit)) {
                        depth = push(&stack, depth, instruction.next);
                    }
                },
                .any, .byte, .class, .match => threads.include(index),
            }
        }
    }

    fn postfix(program: *Program, source: []const u8) Error!void {
        assert(program.token_count == 0);
        assert(source.len < std.math.maxInt(u16));

        var parser: Parser = .{
            .cursor = 0,
            .depth = 0,
            .group = .{ .alternates = 0, .atoms = 0, .start = 0 },
            .groups = undefined,
            .last = none,
            .source = source,
        };

        var steps: u32 = 0;

        while (parser.cursor < source.len) : (steps += 1) {
            assert(steps < source.len);

            try program.parse_byte(&parser);
        }

        if (parser.depth != 0) return error.PatternInvalid;

        try program.group_close(&parser.group);
    }

    fn parse_byte(program: *Program, parser: *Parser) Error!void {
        assert(parser.cursor < parser.source.len);
        assert(parser.depth <= depth_max);

        const byte = parser.source[parser.cursor];

        parser.cursor += 1;

        switch (byte) {
            '(' => try program.group_open(parser),
            ')' => try program.group_end(parser),
            '|' => {
                try program.group_seal(&parser.group);

                parser.group.alternates += 1;
                parser.group.atoms = 0;
            },
            '*', '+', '?' => {
                if (parser.last == none) return error.PatternInvalid;

                const kind: TokenKind = switch (byte) {
                    '*' => .star,
                    '+' => .plus,
                    else => .optional,
                };

                try program.token(kind, 0);
            },
            '{' => {
                if (parser.last == none) return error.PatternInvalid;

                try program.repeat_expand(parser.last, try repeat_of(parser));
            },
            else => {
                try program.concatenate_pending(&parser.group);

                parser.last = program.token_count;

                try program.atom(parser, byte);

                parser.group.atoms += 1;
            },
        }
    }

    fn concatenate_pending(program: *Program, group: *Group) Error!void {
        assert(group.atoms <= tokens_max);
        assert(program.token_count <= tokens_max);

        if (group.atoms > 1) {
            try program.token(.concatenate, 0);

            group.atoms -= 1;
        }
    }

    fn group_open(program: *Program, parser: *Parser) Error!void {
        assert(parser.depth <= depth_max);
        assert(parser.cursor <= parser.source.len);

        if (parser.depth == depth_max) return error.PatternInvalid;

        try program.concatenate_pending(&parser.group);

        parser.groups[parser.depth] = parser.group;
        parser.depth += 1;
        parser.group = .{ .alternates = 0, .atoms = 0, .start = program.token_count };

        if (std.mem.startsWith(u8, parser.source[parser.cursor..], "?:")) parser.cursor += 2;
    }

    fn group_end(program: *Program, parser: *Parser) Error!void {
        assert(parser.depth <= depth_max);
        assert(parser.cursor <= parser.source.len);

        if (parser.depth == 0) return error.PatternInvalid;

        try program.group_close(&parser.group);

        parser.last = parser.group.start;
        parser.depth -= 1;
        parser.group = parser.groups[parser.depth];
        parser.group.atoms += 1;
    }

    fn group_seal(program: *Program, group: *Group) Error!void {
        assert(group.atoms <= tokens_max);
        assert(program.token_count <= tokens_max);

        if (group.atoms == 0) {
            try program.token(.atom_empty, 0);

            group.atoms = 1;
        }

        while (group.atoms > 1) : (group.atoms -= 1) {
            try program.token(.concatenate, 0);
        }
    }

    fn group_close(program: *Program, group: *Group) Error!void {
        assert(group.alternates <= tokens_max);
        assert(program.token_count <= tokens_max);

        try program.group_seal(group);

        while (group.alternates > 0) : (group.alternates -= 1) {
            try program.token(.alternate, 0);
        }
    }

    fn token(program: *Program, kind: TokenKind, argument: u16) Error!void {
        assert(program.token_count <= tokens_max);
        assert(argument < std.math.maxInt(u16));

        if (program.token_count == tokens_max) return error.PatternInvalid;

        program.tokens[program.token_count] = .{ .argument = argument, .kind = kind };
        program.token_count += 1;
    }

    fn atom(program: *Program, parser: *Parser, byte: u8) Error!void {
        assert(parser.cursor <= parser.source.len);
        assert(parser.cursor > 0);
        assert(parser.source[parser.cursor - 1] == byte);

        switch (byte) {
            '.' => try program.token(.atom_any, 0),
            '^' => try program.token(.atom_line_begin, 0),
            '$' => try program.token(.atom_line_end, 0),
            '[' => try program.token(.atom_class, try program.bracket(parser)),
            '\\' => try program.escape(parser),
            else => try program.token(.atom_byte, byte),
        }
    }

    fn escape(program: *Program, parser: *Parser) Error!void {
        assert(parser.cursor <= parser.source.len);
        assert(parser.cursor > 0);

        if (parser.cursor == parser.source.len) return error.PatternInvalid;

        const letter = parser.source[parser.cursor];

        parser.cursor += 1;

        switch (letter) {
            'b' => try program.token(.atom_word_boundary, 0),
            'B' => try program.token(.atom_word_boundary_not, 0),
            'w', 'W', 'd', 'D', 's', 'S' => {
                const index = try program.class_new();

                shorthand_fill(&program.classes[index], parser);

                try program.token(.atom_class, index);
            },
            else => try program.token(.atom_byte, escaped_byte(parser)),
        }
    }

    fn class_new(program: *Program) Error!u16 {
        assert(program.class_count <= classes_max);
        assert(program.token_count <= tokens_max);

        if (program.class_count == classes_max) return error.PatternInvalid;

        const result: u16 = @intCast(program.class_count);

        program.classes[result] = @splat(false);
        program.class_count += 1;

        assert(result < program.class_count);

        return result;
    }

    fn bracket(program: *Program, parser: *Parser) Error!u16 {
        assert(parser.cursor <= parser.source.len);
        assert(parser.cursor > 0);

        const index = try program.class_new();
        const class = &program.classes[index];
        const negated = std.mem.startsWith(u8, parser.source[parser.cursor..], "^");

        if (negated) parser.cursor += 1;

        var first = true;

        while (parser.cursor < parser.source.len) : (first = false) {
            const byte = parser.source[parser.cursor];

            parser.cursor += 1;

            if (byte == ']') {
                if (!first) break;
            }

            const member = try class_member(class, parser, byte);

            switch (member) {
                .set => {},
                .byte => try class_range(class, parser, member),
            }
        } else {
            return error.PatternInvalid;
        }

        if (negated) {
            for (class) |*member| member.* = !member.*;
        }

        return index;
    }

    fn assemble(program: *Program) Error!void {
        assert(program.count == 0);
        assert(program.token_count <= tokens_max);

        var stack: [tokens_max]Fragment = undefined;
        var depth: u32 = 0;

        for (program.tokens[0..program.token_count]) |entry| {
            depth = try program.assemble_token(&stack, depth, entry);
        }

        if (depth != 1) return error.PatternInvalid;

        const finish = try program.emit(.{
            .argument = 0,
            .kind = .match,
            .next = link_end,
            .other = link_end,
        });

        program.patch(stack[0].dangling, finish);
        program.start = stack[0].start;
    }

    fn assemble_token(program: *Program, stack: []Fragment, depth: u32, entry: Token) Error!u32 {
        assert(depth <= stack.len);
        assert(@backingInt(entry.kind) <= @backingInt(TokenKind.star));

        switch (entry.kind) {
            .concatenate, .alternate => {
                if (depth < 2) return error.PatternInvalid;

                stack[depth - 2] = try program.combine(&.{
                    .first = stack[depth - 2],
                    .kind = entry.kind,
                    .second = stack[depth - 1],
                });
            },
            .star, .plus, .optional => {
                if (depth < 1) return error.PatternInvalid;

                stack[depth - 1] = try program.quantify(stack[depth - 1], entry.kind);
            },
            else => {
                if (depth == stack.len) return error.PatternInvalid;

                stack[depth] = try program.atom_fragment(entry);
            },
        }

        const result = switch (entry.kind) {
            .concatenate, .alternate => depth - 1,
            .star, .plus, .optional => depth,
            else => depth + 1,
        };

        assert(result > 0);

        return result;
    }

    fn combine(program: *Program, combination: *const Combination) Error!Fragment {
        assert(combination.first.start < program.count);
        assert(combination.second.start < program.count);

        const first = combination.first;
        const second = combination.second;

        if (combination.kind == .concatenate) {
            program.patch(first.dangling, second.start);

            return .{ .dangling = second.dangling, .start = first.start };
        }

        const fork = try program.emit(.{
            .argument = 0,
            .kind = .split,
            .next = first.start,
            .other = second.start,
        });

        const dangling = program.join(.{ .head = first.dangling, .tail = second.dangling });

        return .{ .dangling = dangling, .start = fork };
    }

    fn quantify(program: *Program, fragment: Fragment, kind: TokenKind) Error!Fragment {
        assert(fragment.start < instructions_max);
        assert(program.count < instructions_max);

        const fork = try program.emit(.{
            .argument = 0,
            .kind = .split,
            .next = fragment.start,
            .other = link_end,
        });

        const fork_other = dangling_reference(fork, .other);

        switch (kind) {
            .star => {
                program.patch(fragment.dangling, fork);

                return .{ .dangling = fork_other, .start = fork };
            },
            .plus => {
                program.patch(fragment.dangling, fork);

                return .{ .dangling = fork_other, .start = fragment.start };
            },
            .optional => {
                const dangling = program.join(.{ .head = fragment.dangling, .tail = fork_other });

                return .{ .dangling = dangling, .start = fork };
            },
            else => unreachable,
        }
    }

    fn atom_fragment(program: *Program, entry: Token) Error!Fragment {
        assert(program.count < instructions_max);
        assert(entry.argument < std.math.maxInt(u16));

        const kind: Kind = switch (entry.kind) {
            .atom_any => .any,
            .atom_byte => .byte,
            .atom_class => .class,
            .atom_empty => .jump,
            .atom_line_begin => .line_begin,
            .atom_line_end => .line_end,
            .atom_word_boundary => .word_boundary,
            .atom_word_boundary_not => .word_boundary_not,
            else => unreachable,
        };

        const index = try program.emit(.{
            .argument = entry.argument,
            .kind = kind,
            .next = link_end,
            .other = link_end,
        });

        return .{ .dangling = dangling_reference(index, .next), .start = index };
    }

    fn emit(program: *Program, instruction: Instruction) Error!u16 {
        assert(program.count <= instructions_max);
        assert(@backingInt(instruction.kind) <= @backingInt(Kind.word_boundary_not));

        if (program.count == instructions_max) return error.PatternInvalid;

        const result: u16 = @intCast(program.count);

        program.instructions[result] = instruction;
        program.count += 1;

        assert(result < program.count);

        return result;
    }

    fn patch(program: *Program, dangling: u32, target: u16) void {
        assert(target < program.count);
        assert(dangling == none or (dangling >> 1) < program.count);

        var reference = dangling;
        var steps: u32 = 0;

        while (reference != none) : (steps += 1) {
            assert(steps < 2 * instructions_max);

            const instruction = &program.instructions[reference >> 1];
            const field = if (reference & 1 == 0) &instruction.next else &instruction.other;
            const following = field.*;

            field.* = target;
            reference = if (following == link_end) none else following;
        }
    }

    fn join(program: *Program, chain: Chain) u32 {
        assert(chain.head == none or (chain.head >> 1) < program.count);
        assert(chain.tail == none or (chain.tail >> 1) < program.count);

        if (chain.head == none) return chain.tail;

        var reference = chain.head;
        var steps: u32 = 0;

        while (steps < 2 * instructions_max) : (steps += 1) {
            const instruction = &program.instructions[reference >> 1];
            const field = if (reference & 1 == 0) &instruction.next else &instruction.other;

            if (field.* == link_end) {
                field.* = if (chain.tail == none) link_end else @intCast(chain.tail);

                return chain.head;
            }

            reference = field.*;
        }

        unreachable;
    }

    fn repeat_expand(program: *Program, start: u32, repeat: Repeat) Error!void {
        assert(start < program.token_count);
        assert(repeat.low <= repeat_max);

        const length = program.token_count - start;

        var copy: [tokens_max]Token = undefined;

        @memcpy(copy[0..length], program.tokens[start..program.token_count]);

        program.token_count = start;

        var pieces: u32 = 0;

        for (0..repeat.low) |_| {
            try program.tokens_append(copy[0..length]);
            try program.piece_join(&pieces);
        }

        if (repeat.high) |high| {
            if (high < repeat.low) return error.PatternInvalid;

            for (repeat.low..high) |_| {
                try program.tokens_append(copy[0..length]);
                try program.token(.optional, 0);
                try program.piece_join(&pieces);
            }
        } else {
            try program.tokens_append(copy[0..length]);
            try program.token(.star, 0);
            try program.piece_join(&pieces);
        }

        if (pieces == 0) try program.token(.atom_empty, 0);
    }

    fn piece_join(program: *Program, pieces: *u32) Error!void {
        assert(pieces.* <= repeat_max + 1);
        assert(program.token_count > 0);

        if (pieces.* > 0) try program.token(.concatenate, 0);

        pieces.* += 1;
    }

    fn tokens_append(program: *Program, tokens: []const Token) Error!void {
        assert(tokens.len > 0);
        assert(program.token_count <= tokens_max);

        if (program.token_count + tokens.len > tokens_max) return error.PatternInvalid;

        @memcpy(program.tokens[program.token_count..][0..tokens.len], tokens);

        program.token_count += @intCast(tokens.len);
    }
};

fn dangling_reference(index: u16, field: Field) u32 {
    assert(index < instructions_max);
    assert(@backingInt(field) < 2);

    const result = (@as(u32, index) << 1) | @backingInt(field);

    assert(result >> 1 == index);

    return result;
}

fn push(stack: *[instructions_max]u16, depth: u32, index: u16) u32 {
    assert(depth < instructions_max);
    assert(index < instructions_max);

    stack[depth] = index;

    const result = depth + 1;

    assert(result <= instructions_max);

    return result;
}

fn assertion_passes(kind: Kind, visit: *const Visit) bool {
    assert(visit.position <= visit.text.len);
    assert(visit.text.len < std.math.maxInt(u32));

    const before = visit.position > 0 and word_table[visit.text[visit.position - 1]];
    const after = visit.position < visit.text.len and word_table[visit.text[visit.position]];

    return switch (kind) {
        .line_begin => visit.position == 0,
        .line_end => visit.position == visit.text.len,
        .word_boundary => before != after,
        .word_boundary_not => before == after,
        else => false,
    };
}

fn shorthand_fill(class: *Class, parser: *const Parser) void {
    assert(parser.cursor > 0);
    assert(parser.cursor <= parser.source.len);

    const letter = parser.source[parser.cursor - 1];

    for (class, 0..) |*member, byte| {
        const value: u8 = @intCast(byte);

        const positive = switch (std.ascii.toLower(letter)) {
            'w' => word_table[byte],
            'd' => std.ascii.isDigit(value),
            's' => std.ascii.isWhitespace(value),
            else => unreachable,
        };

        member.* = if (std.ascii.isUpper(letter)) !positive else positive;
    }
}

fn escaped_byte(parser: *const Parser) u8 {
    assert(parser.cursor > 0);
    assert(parser.cursor <= parser.source.len);

    const letter = parser.source[parser.cursor - 1];

    return switch (letter) {
        'n' => '\n',
        't' => '\t',
        'r' => '\r',
        else => letter,
    };
}

fn class_member(class: *Class, parser: *Parser, byte: u8) Error!Member {
    assert(parser.cursor <= parser.source.len);
    assert(parser.source[parser.cursor - 1] == byte);

    if (byte != '\\') return .{ .byte = byte };
    if (parser.cursor == parser.source.len) return error.PatternInvalid;

    const escaped = parser.source[parser.cursor];

    parser.cursor += 1;

    switch (escaped) {
        'w', 'W', 'd', 'D', 's', 'S' => {
            var shorthand: Class = @splat(false);

            shorthand_fill(&shorthand, parser);

            for (class, shorthand) |*member, included| {
                if (included) member.* = true;
            }

            return .set;
        },
        else => return .{ .byte = escaped_byte(parser) },
    }
}

fn class_range(class: *Class, parser: *Parser, member: Member) Error!void {
    assert(parser.cursor <= parser.source.len);
    assert(member == .byte);

    const low = member.byte;

    const rest = parser.source[parser.cursor..];
    const ranged = rest.len > 1 and rest[0] == '-' and rest[1] != ']';

    if (!ranged) {
        class[low] = true;

        return;
    }

    parser.cursor += 2;

    const high = switch (try class_member(class, parser, rest[1])) {
        .byte => |value| value,
        .set => return error.PatternInvalid,
    };

    if (high < low) return error.PatternInvalid;

    for (low..@as(u32, high) + 1) |byte| class[byte] = true;
}

fn repeat_of(parser: *Parser) Error!Repeat {
    assert(parser.cursor <= parser.source.len);
    assert(parser.cursor > 0);

    const source = parser.source;
    const close = std.mem.findScalarPos(u8, source, parser.cursor, '}') orelse
        return error.PatternInvalid;
    const body = source[parser.cursor..close];

    parser.cursor = @intCast(close + 1);

    const comma = std.mem.findScalar(u8, body, ',');
    const low_text = if (comma) |position| body[0..position] else body;
    const low = std.fmt.parseUnsigned(u32, low_text, 10) catch return error.PatternInvalid;

    var result: Repeat = .{ .high = low, .low = low };

    if (comma) |position| {
        const high_text = body[position + 1 ..];

        result.high = if (high_text.len == 0)
            null
        else
            std.fmt.parseUnsigned(u32, high_text, 10) catch return error.PatternInvalid;
    }

    if (low > repeat_max) return error.PatternInvalid;

    if (result.high) |high| {
        if (high > repeat_max) return error.PatternInvalid;
    }

    return result;
}

test "full_match handles classes, groups, alternation, and repeats" {
    var program: Program = undefined;

    try program.compile("www\\.[\\w.-]+\\.\\bcom\\b");

    try std.testing.expect(program.full_match("www.google.com"));
    try std.testing.expect(!program.full_match("www.google.co"));

    try program.compile("(\\W|^)[\\w.\\-]{0,25}@(yahoo|gmail)\\.com(\\W|$)");

    try std.testing.expect(program.full_match("account@gmail.com"));
    try std.testing.expect(!program.full_match("account@hotmail.com"));

    try program.compile("a(b|c)*d?");

    try std.testing.expect(program.full_match("abcbc"));
    try std.testing.expect(program.full_match("ad"));
    try std.testing.expect(!program.full_match("abx"));
}

test "a malformed pattern is refused" {
    var program: Program = undefined;

    try std.testing.expectError(error.PatternInvalid, program.compile("(ab"));
    try std.testing.expectError(error.PatternInvalid, program.compile("*a"));
    try std.testing.expectError(error.PatternInvalid, program.compile("[a-"));
}

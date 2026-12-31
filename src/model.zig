const std = @import("std");

const DataType = @import("data_type.zig").DataType;
const decode = @import("decode.zig");
const protobuf = @import("protobuf.zig");
const Shape = @import("shape.zig");
const Tensor = @import("tensor.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const Model = @This();

arena: std.heap.ArenaAllocator,
functions: []const Function,
graph: *const Graph,
graphs: []const Graph,
ir_version: i64,
opsets: []const Opset,

pub const Error = decode.Error || Allocator.Error || std.Io.File.OpenError ||
    std.Io.File.ReadPositionalError || error{
    AttributeInvalid,
    ExternalLocationInvalid,
    GraphMissing,
    NestingExceeded,
    TypeInvalid,
};

pub const Opset = struct {
    domain: []const u8,
    version: i64,
};

pub const Graph = struct {
    initializers: []const Initializer,
    inputs: []const ValueInfo,
    name: []const u8,
    nodes: []const Node,
    outputs: []const ValueInfo,
    value_infos: []const ValueInfo,

    pub const empty: Graph = .{
        .initializers = &.{},
        .inputs = &.{},
        .name = "",
        .nodes = &.{},
        .outputs = &.{},
        .value_infos = &.{},
    };
};

pub const Initializer = struct {
    name: []const u8,
    tensor: Tensor,
};

pub const Node = struct {
    attributes: []const Attribute,
    domain: []const u8,
    inputs: []const []const u8,
    name: []const u8,
    operator: []const u8,
    outputs: []const []const u8,

    pub fn attribute(node: *const Node, name: []const u8) ?*const Attribute {
        assert(name.len > 0);
        assert(node.operator.len > 0);

        for (node.attributes) |*candidate| {
            if (std.mem.eql(u8, candidate.name, name)) return candidate;
        }

        return null;
    }
};

pub const Attribute = struct {
    float: f32,
    floats: []const f32,
    graph: ?*const Graph,
    graphs: []const *const Graph,
    int: i64,
    ints: []const i64,
    kind: Kind,
    name: []const u8,
    reference: []const u8,
    string: []const u8,
    strings: []const []const u8,
    tensor: ?Tensor,
    tensors: []const Tensor,
    type: ?*const Type,

    pub const Kind = enum(u8) {
        undefined = 0,
        float = 1,
        int = 2,
        string = 3,
        tensor = 4,
        graph = 5,
        floats = 6,
        ints = 7,
        strings = 8,
        tensors = 9,
        graphs = 10,
        sparse_tensor = 11,
        sparse_tensors = 12,
        type = 13,
        types = 14,
    };

    pub const empty: Attribute = .{
        .float = 0,
        .floats = &.{},
        .graph = null,
        .graphs = &.{},
        .int = 0,
        .ints = &.{},
        .kind = .undefined,
        .name = "",
        .reference = "",
        .string = "",
        .strings = &.{},
        .tensor = null,
        .tensors = &.{},
        .type = null,
    };
};

pub const ValueInfo = struct {
    name: []const u8,
    type: Type,
};

pub const Type = struct {
    element: ?*const Type,
    element_type: DataType,
    key_type: DataType,
    kind: Kind,
    shape: ?[]const Dimension,

    pub const Kind = enum {
        map,
        optional,
        sequence,
        sparse_tensor,
        tensor,
        unknown,
    };

    pub const unknown: Type = .{
        .element = null,
        .element_type = .undefined,
        .key_type = .undefined,
        .kind = .unknown,
        .shape = null,
    };
};

pub const Dimension = struct {
    parameter: []const u8,
    value: ?i64,
};

pub const Function = struct {
    attribute_defaults: []const Attribute,
    attributes: []const []const u8,
    domain: []const u8,
    inputs: []const []const u8,
    name: []const u8,
    nodes: []const Node,
    opsets: []const Opset,
    outputs: []const []const u8,
};

const Counts = struct {
    main: ?[]const u8,
    attributes: u32,
    dimensions: u32,
    floats: u32,
    functions: u32,
    graph_references: u32,
    graphs: u32,
    initializers: u32,
    ints: u32,
    names: u32,
    nodes: u32,
    opsets: u32,
    payload_bytes: u64,
    strings: u32,
    tensors: u32,
    types: u32,
    value_infos: u32,

    const zero: Counts = .{
        .main = null,
        .attributes = 0,
        .dimensions = 0,
        .floats = 0,
        .functions = 0,
        .graph_references = 0,
        .graphs = 0,
        .initializers = 0,
        .ints = 0,
        .names = 0,
        .nodes = 0,
        .opsets = 0,
        .payload_bytes = 0,
        .strings = 0,
        .tensors = 0,
        .types = 0,
        .value_infos = 0,
    };
};

const Pending = struct {
    bytes: []const u8,
    graph: *Graph,
};

const Pools = struct {
    options: Options,
    attributes: PoolType(Attribute),
    dimensions: PoolType(Dimension),
    floats: PoolType(f32),
    functions: PoolType(Function),
    graph_references: PoolType(*const Graph),
    graphs: PoolType(Graph),
    initializers: PoolType(Initializer),
    ints: PoolType(i64),
    names: PoolType([]const u8),
    nodes: PoolType(Node),
    opsets: PoolType(Opset),
    payload: PoolType(u8),
    pending: PoolType(Pending),
    strings: PoolType([]const u8),
    tensors: PoolType(Tensor),
    types: PoolType(Type),
    value_infos: PoolType(ValueInfo),
};

const Frame = struct {
    kind: FrameKind,
    reader: protobuf.Reader,
};

const FrameKind = enum {
    attribute,
    function,
    graph,
    leaf,
    model,
    node,
};

const Contents = struct {
    attributes: u32,
    floats: u32,
    graphs: u32,
    initializers: u32,
    inputs: u32,
    ints: u32,
    nodes: u32,
    opsets: u32,
    outputs: u32,
    strings: u32,
    tensors: u32,
    value_infos: u32,
    attribute_names: u32,

    const zero: Contents = .{
        .attributes = 0,
        .floats = 0,
        .graphs = 0,
        .initializers = 0,
        .inputs = 0,
        .ints = 0,
        .nodes = 0,
        .opsets = 0,
        .outputs = 0,
        .strings = 0,
        .tensors = 0,
        .value_infos = 0,
        .attribute_names = 0,
    };
};

pub const Domains = struct {
    left: []const u8,
    right: []const u8,
};

const Level = struct {
    child: []const u8,
    dimensions: u32,
};

const GraphCursor = struct {
    initializers: []Initializer,
    inputs: []ValueInfo,
    nodes: []Node,
    outputs: []ValueInfo,
    value_infos: []ValueInfo,
    used: Contents,
};

const Encoding = enum {
    dense,
    sparse,
};

const AttributeCursor = struct {
    floats: []f32,
    graphs: []*const Graph,
    ints: []i64,
    kind_raw: i64,
    strings: [][]const u8,
    tensors: []Tensor,
    used: Contents,
};

const Repeated = struct {
    field: protobuf.Field,
    used: u32,
};

const FunctionCursor = struct {
    attribute_names: [][]const u8,
    defaults: []Attribute,
    inputs: [][]const u8,
    nodes: []Node,
    opsets: []Opset,
    outputs: [][]const u8,
    used: Contents,
};

pub const frames_max: u32 = 96;
pub const type_depth_max: u32 = 16;
pub const model_bytes_max: u64 = protobuf.message_bytes_max;

pub const Options = struct {
    directory: ?std.Io.Dir,
    io: ?std.Io,

    pub const embedded: Options = .{ .directory = null, .io = null };
};

fn PoolType(comptime T: type) type {
    return struct {
        items: []T,
        used: u32,

        const Pool = @This();

        fn take(pool: *Pool, count: u32) []T {
            assert(pool.used <= pool.items.len);
            assert(count <= pool.items.len - pool.used);

            const result = pool.items[pool.used..][0..count];

            pool.used += count;

            assert(result.len == count);

            return result;
        }

        fn full(pool: *const Pool) bool {
            assert(pool.used <= pool.items.len);

            return pool.used == pool.items.len;
        }
    };
}

pub fn init(model: *Model, allocator: Allocator, bytes: []const u8, options: Options) Error!void {
    assert(bytes.len <= model_bytes_max);
    assert((options.directory == null) == (options.io == null));

    const counts = try model_count(bytes);

    model.arena = .init(allocator);
    errdefer model.arena.deinit();

    var pools: Pools = undefined;

    pools.options = options;

    try reserve(&pools, model.arena.allocator(), &counts);
    try model.model_fill(&pools, bytes);

    model.graphs = pools.graphs.items;

    assert(pools.graphs.full());
    assert(pools.nodes.full());
    assert(pools.attributes.full());
}

pub fn deinit(model: *Model) void {
    assert(model.graph.nodes.len < std.math.maxInt(u32));

    model.arena.deinit();
    model.* = undefined;
}

pub fn graph_index(model: *const Model, graph: *const Graph) u32 {
    assert(model.graphs.len > 0);
    assert(@intFromPtr(graph) >= @intFromPtr(model.graphs.ptr));

    const offset = @intFromPtr(graph) - @intFromPtr(model.graphs.ptr);
    const result: u32 = @intCast(@divExact(offset, @sizeOf(Graph)));

    assert(result < model.graphs.len);

    return result;
}

pub fn opset_version(opsets: []const Opset, domain: []const u8) ?i64 {
    assert(opsets.len < std.math.maxInt(u32));
    assert(domain.len <= protobuf.message_bytes_max);

    for (opsets) |opset| {
        if (domain_equal(&.{ .left = opset.domain, .right = domain })) return opset.version;
    }

    return null;
}

pub fn domain_equal(domains: *const Domains) bool {
    assert(domains.left.len <= protobuf.message_bytes_max);
    assert(domains.right.len <= protobuf.message_bytes_max);

    const left = if (std.mem.eql(u8, domains.left, "ai.onnx")) "" else domains.left;
    const right = if (std.mem.eql(u8, domains.right, "ai.onnx")) "" else domains.right;

    return std.mem.eql(u8, left, right);
}

fn reserve(pools: *Pools, allocator: Allocator, counts: *const Counts) Error!void {
    assert(counts.graphs > 0);
    assert(counts.payload_bytes <= Tensor.bytes_max);

    pools.attributes = .{ .items = try allocator.alloc(Attribute, counts.attributes), .used = 0 };
    pools.dimensions = .{ .items = try allocator.alloc(Dimension, counts.dimensions), .used = 0 };
    pools.floats = .{ .items = try allocator.alloc(f32, counts.floats), .used = 0 };
    pools.functions = .{ .items = try allocator.alloc(Function, counts.functions), .used = 0 };

    pools.graph_references = .{
        .items = try allocator.alloc(*const Graph, counts.graph_references),
        .used = 0,
    };

    pools.graphs = .{ .items = try allocator.alloc(Graph, counts.graphs), .used = 0 };

    pools.initializers = .{
        .items = try allocator.alloc(Initializer, counts.initializers),
        .used = 0,
    };

    pools.ints = .{ .items = try allocator.alloc(i64, counts.ints), .used = 0 };
    pools.names = .{ .items = try allocator.alloc([]const u8, counts.names), .used = 0 };
    pools.nodes = .{ .items = try allocator.alloc(Node, counts.nodes), .used = 0 };
    pools.opsets = .{ .items = try allocator.alloc(Opset, counts.opsets), .used = 0 };

    pools.payload = .{
        .items = try allocator.alignedAlloc(u8, Tensor.alignment, @intCast(counts.payload_bytes)),
        .used = 0,
    };

    pools.pending = .{ .items = try allocator.alloc(Pending, counts.graphs), .used = 0 };
    pools.strings = .{ .items = try allocator.alloc([]const u8, counts.strings), .used = 0 };
    pools.tensors = .{ .items = try allocator.alloc(Tensor, counts.tensors), .used = 0 };
    pools.types = .{ .items = try allocator.alloc(Type, counts.types), .used = 0 };
    pools.value_infos = .{ .items = try allocator.alloc(ValueInfo, counts.value_infos), .used = 0 };
}

fn model_count(bytes: []const u8) Error!Counts {
    assert(bytes.len <= model_bytes_max);

    var counts: Counts = .zero;
    var stack: [frames_max]Frame = undefined;
    var depth: u32 = 1;
    var steps: u64 = 0;

    counts.main = main_graph_bytes(bytes) catch |err| switch (err) {
        error.GraphMissing => null,
        else => return err,
    };

    stack[0] = .{ .kind = .model, .reader = protobuf.Reader.init(bytes) };

    while (depth > 0) : (steps += 1) {
        assert(steps <= 2 * bytes.len + frames_max);

        const frame = &stack[depth - 1];

        const field = switch (try frame.reader.next()) {
            .end => {
                depth -= 1;

                continue;
            },
            .field => |field| field,
        };

        const child = try field_count(&counts, frame.kind, field);

        if (child == .leaf) continue;

        if (depth == frames_max) return error.NestingExceeded;

        const reader = protobuf.Reader.init(try decode.delimited(field));

        stack[depth] = .{ .kind = child, .reader = reader };
        depth += 1;
    }

    if (counts.graphs == 0) return error.GraphMissing;

    return counts;
}

fn field_count(counts: *Counts, kind: FrameKind, field: protobuf.Field) Error!FrameKind {
    assert(field.number > 0);
    assert(counts.graphs <= protobuf.message_bytes_max);

    return switch (kind) {
        .model => model_field_count(counts, field),
        .graph => try graph_field_count(counts, field),
        .node => node_field_count(counts, field),
        .attribute => try attribute_field_count(counts, field),
        .function => function_field_count(counts, field),
        .leaf => unreachable,
    };
}

fn model_field_count(counts: *Counts, field: protobuf.Field) FrameKind {
    assert(field.number > 0);
    assert(counts.opsets <= protobuf.message_bytes_max);

    switch (field.number) {
        7 => {
            const main = counts.main orelse return .leaf;

            const bytes = switch (field.value) {
                .bytes => |raw| raw,
                else => return .leaf,
            };

            if (bytes.ptr != main.ptr) return .leaf;

            counts.graphs += 1;

            return .graph;
        },
        8 => counts.opsets += 1,
        25 => {
            counts.functions += 1;

            return .function;
        },
        else => {},
    }

    return .leaf;
}

fn graph_field_count(counts: *Counts, field: protobuf.Field) Error!FrameKind {
    assert(field.number > 0);
    assert(counts.nodes <= protobuf.message_bytes_max);

    switch (field.number) {
        1 => {
            counts.nodes += 1;

            return .node;
        },
        5 => {
            counts.initializers += 1;
            counts.payload_bytes += try header_bytes(field);
        },
        15 => {
            counts.initializers += 1;
            counts.payload_bytes += try sparse_bytes(field);
        },
        11, 12, 13 => {
            counts.value_infos += 1;

            try declaration_count(counts, try decode.delimited(field));
        },
        else => {},
    }

    return .leaf;
}

fn node_field_count(counts: *Counts, field: protobuf.Field) FrameKind {
    assert(field.number > 0);
    assert(counts.names <= protobuf.message_bytes_max);

    switch (field.number) {
        1, 2 => counts.names += 1,
        5 => {
            counts.attributes += 1;

            return .attribute;
        },
        else => {},
    }

    return .leaf;
}

fn function_field_count(counts: *Counts, field: protobuf.Field) FrameKind {
    assert(field.number > 0);
    assert(counts.names <= protobuf.message_bytes_max);

    switch (field.number) {
        4, 5, 6 => counts.names += 1,
        7 => {
            counts.nodes += 1;

            return .node;
        },
        9 => counts.opsets += 1,
        11 => {
            counts.attributes += 1;

            return .attribute;
        },
        else => {},
    }

    return .leaf;
}

fn attribute_field_count(counts: *Counts, field: protobuf.Field) Error!FrameKind {
    assert(field.number > 0);
    assert(counts.attributes > 0);

    switch (field.number) {
        5 => counts.payload_bytes += try header_bytes(field),
        22 => counts.payload_bytes += try sparse_bytes(field),
        6 => {
            counts.graphs += 1;

            return .graph;
        },
        7 => counts.floats += try decode.element_count(field, .fixed32),
        8 => counts.ints += try decode.element_count(field, .varint),
        9 => counts.strings += 1,
        10 => {
            counts.tensors += 1;
            counts.payload_bytes += try header_bytes(field);
        },
        11 => {
            counts.graphs += 1;
            counts.graph_references += 1;

            return .graph;
        },
        14 => try type_count(counts, try decode.delimited(field)),
        else => {},
    }

    return .leaf;
}

fn header_bytes(field: protobuf.Field) Error!u64 {
    assert(field.number > 0);

    const header = try decode.header_of(try decode.delimited(field));
    const result = header.payload_bytes();

    assert(result % Tensor.alignment_bytes == 0);

    return result;
}

fn sparse_bytes(field: protobuf.Field) Error!u64 {
    assert(field.number > 0);

    const sparse = try decode.sparse_of(try decode.delimited(field));
    const result = sparse.payload_bytes();

    assert(result % Tensor.alignment_bytes == 0);

    return result;
}

fn declaration_count(counts: *Counts, bytes: []const u8) Error!void {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(counts.value_infos > 0);

    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        if (field.number == 2) try type_count(counts, try decode.delimited(field));
    }

    assert(reader.offset == bytes.len);
}

fn type_count(counts: *Counts, bytes: []const u8) Error!void {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(counts.types <= protobuf.message_bytes_max);

    var remaining = bytes;
    var depth: u32 = 0;

    while (depth < type_depth_max) : (depth += 1) {
        counts.types += 1;

        const level = try type_level_scan(remaining);

        counts.dimensions += level.dimensions;

        if (level.child.len == 0) return;

        remaining = level.child;
    }

    return error.TypeInvalid;
}

fn type_level_scan(bytes: []const u8) Error!Level {
    assert(bytes.len <= protobuf.message_bytes_max);

    var result: Level = .{ .child = "", .dimensions = 0 };
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            1, 8 => {
                const tensor_type = try decode.delimited(field);

                result.dimensions += try tensor_type_dimensions(tensor_type);
            },
            4, 9 => result.child = try wrapper_child(try decode.delimited(field), 1),
            5 => result.child = try wrapper_child(try decode.delimited(field), 2),
            else => {},
        }
    }

    assert(reader.offset == bytes.len);

    return result;
}

fn tensor_type_dimensions(bytes: []const u8) Error!u32 {
    assert(bytes.len <= protobuf.message_bytes_max);

    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        if (field.number == 2) return decode.field_count(try decode.delimited(field), 1);
    }

    return 0;
}

fn wrapper_child(bytes: []const u8, number: u32) Error![]const u8 {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(number > 0);

    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        if (field.number == number) return try decode.delimited(field);
    }

    return "";
}

fn model_fill(model: *Model, pools: *Pools, bytes: []const u8) Error!void {
    assert(bytes.len <= model_bytes_max);
    assert(pools.graphs.used == 0);

    const opsets = pools.opsets.take(try decode.field_count(bytes, 8));
    const functions = pools.functions.take(try decode.field_count(bytes, 25));

    model.ir_version = 0;

    var opsets_filled: u32 = 0;
    var functions_filled: u32 = 0;
    var graph: ?*const Graph = null;

    graph = try graph_reserve(pools, try main_graph_bytes(bytes));

    assert(graph == null or graph.? == &pools.graphs.items[0]);
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            1 => model.ir_version = try decode.signed(field),
            7 => {},
            8 => {
                opsets[opsets_filled] = try opset_fill(try decode.delimited(field));
                opsets_filled += 1;
            },
            25 => {
                try function_fill(pools, &functions[functions_filled], field);
                functions_filled += 1;
            },
            else => {},
        }
    }

    assert(opsets_filled == opsets.len);
    assert(functions_filled == functions.len);

    model.opsets = opsets;
    model.functions = functions;
    model.graph = graph orelse return error.GraphMissing;

    try pending_fill(pools);
}

fn main_graph_bytes(bytes: []const u8) Error![]const u8 {
    assert(bytes.len <= model_bytes_max);

    var result: []const u8 = "";
    var found = false;
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        if (field.number == 7) {
            result = try decode.delimited(field);
            found = true;
        }
    }

    if (!found) return error.GraphMissing;

    return result;
}

fn opset_fill(bytes: []const u8) Error!Opset {
    assert(bytes.len <= protobuf.message_bytes_max);

    var result: Opset = .{ .domain = "", .version = 0 };
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            1 => result.domain = try decode.delimited(field),
            2 => result.version = try decode.signed(field),
            else => {},
        }
    }

    assert(reader.offset == bytes.len);

    return result;
}

fn graph_reserve(pools: *Pools, bytes: []const u8) Error!*const Graph {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(pools.pending.used == pools.graphs.used);

    const graph = &pools.graphs.take(1)[0];
    const pending = &pools.pending.take(1)[0];

    graph.* = .empty;
    pending.* = .{ .bytes = bytes, .graph = graph };

    assert(pools.pending.used == pools.graphs.used);

    return graph;
}

fn pending_fill(pools: *Pools) Error!void {
    assert(pools.pending.used > 0);
    assert(pools.pending.used <= pools.pending.items.len);

    var head: u32 = 0;

    while (head < pools.pending.used) : (head += 1) {
        assert(head < pools.pending.items.len);

        const pending = pools.pending.items[head];

        try graph_fill(pools, pending.graph, pending.bytes);
    }

    assert(head == pools.pending.items.len);
}

fn graph_contents(bytes: []const u8) Error!Contents {
    assert(bytes.len <= protobuf.message_bytes_max);

    var result: Contents = .zero;
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            1 => result.nodes += 1,
            5, 15 => result.initializers += 1,
            11 => result.inputs += 1,
            12 => result.outputs += 1,
            13 => result.value_infos += 1,
            else => {},
        }
    }

    assert(reader.offset == bytes.len);

    return result;
}

fn graph_fill(pools: *Pools, graph: *Graph, bytes: []const u8) Error!void {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(graph.nodes.len == 0);

    const contents = try graph_contents(bytes);

    var cursor: GraphCursor = .{
        .initializers = pools.initializers.take(contents.initializers),
        .inputs = pools.value_infos.take(contents.inputs),
        .nodes = pools.nodes.take(contents.nodes),
        .outputs = pools.value_infos.take(contents.outputs),
        .value_infos = pools.value_infos.take(contents.value_infos),
        .used = .zero,
    };

    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        if (field.number == 2) graph.name = try decode.delimited(field);

        try graph_field_fill(pools, &cursor, field);
    }

    assert(cursor.used.nodes == contents.nodes);
    assert(cursor.used.initializers == contents.initializers);

    graph.initializers = cursor.initializers;
    graph.inputs = cursor.inputs;
    graph.nodes = cursor.nodes;
    graph.outputs = cursor.outputs;
    graph.value_infos = cursor.value_infos;
}

fn graph_field_fill(pools: *Pools, cursor: *GraphCursor, field: protobuf.Field) Error!void {
    assert(field.number > 0);
    assert(cursor.used.nodes <= cursor.nodes.len);

    const used = &cursor.used;

    switch (field.number) {
        1 => {
            try node_fill(pools, &cursor.nodes[used.nodes], try decode.delimited(field));
            used.nodes += 1;
        },
        5, 15 => {
            const encoding: Encoding = if (field.number == 5) .dense else .sparse;

            cursor.initializers[used.initializers] = try initializer_fill(pools, field, encoding);
            used.initializers += 1;
        },
        11 => {
            cursor.inputs[used.inputs] = try declaration_fill(pools, try decode.delimited(field));
            used.inputs += 1;
        },
        12 => {
            cursor.outputs[used.outputs] = try declaration_fill(pools, try decode.delimited(field));
            used.outputs += 1;
        },
        13 => {
            const declaration = try declaration_fill(pools, try decode.delimited(field));

            cursor.value_infos[used.value_infos] = declaration;
            used.value_infos += 1;
        },
        else => {},
    }
}

fn initializer_fill(pools: *Pools, field: protobuf.Field, encoding: Encoding) Error!Initializer {
    assert(field.number > 0);
    assert(pools.payload.used % Tensor.alignment_bytes == 0);

    const bytes = try decode.delimited(field);

    switch (encoding) {
        .dense => {
            const header = try decode.header_of(bytes);
            const payload = payload_take(pools, header.payload_bytes());

            if (header.external) |external| {
                const tensor = try external_fill(pools, &header, external, payload);

                return .{ .name = header.name, .tensor = tensor };
            }

            const tensor = try decode.tensor_fill(&header, bytes, payload);

            return .{ .name = header.name, .tensor = tensor };
        },
        .sparse => {
            const sparse = try decode.sparse_of(bytes);
            const payload = payload_take(pools, sparse.payload_bytes());
            const tensor = try decode.sparse_fill(&sparse, payload);

            return .{ .name = sparse.values.name, .tensor = tensor };
        },
    }
}

fn external_fill(
    pools: *const Pools,
    header: *const decode.Header,
    external: decode.External,
    payload: []align(Tensor.alignment_bytes) u8,
) Error!Tensor {
    assert(payload.len >= header.payload_bytes());
    assert(header.data_type != .undefined);

    const directory = pools.options.directory orelse return error.ExternalDataUnsupported;
    const io = pools.options.io.?;

    if (!location_valid(external.location)) return error.ExternalLocationInvalid;

    const packed_bits = header.data_type.packed_bits();
    const count = header.shape.count();
    const stored: u64 = if (packed_bits < 8)
        @divFloor(count * packed_bits + 8 - 1, 8)
    else
        count * header.data_type.size();

    if (external.length) |length| {
        if (length != stored) return error.TensorInvalid;
    }

    const file = try directory.openFile(io, external.location, .{ .mode = .read_only });
    defer file.close(io);

    const size: usize = @intCast(count * header.data_type.size());

    const tensor: Tensor = .{
        .data_type = header.data_type,
        .shape = header.shape,
        .bytes = payload[0..size],
    };

    if (packed_bits >= 8) {
        const read = try file.readPositionalAll(io, tensor.bytes, external.offset);

        if (read != stored) return error.TensorInvalid;
        if (header.data_type == .bool) decode.booleans_normalize(&tensor);

        return tensor;
    }

    const staging = payload[payload.len - @as(usize, @intCast(stored)) ..];
    const read = try file.readPositionalAll(io, staging, external.offset);

    if (read != stored) return error.TensorInvalid;

    try decode.raw_decode(&tensor, staging);

    return tensor;
}

fn location_valid(location: []const u8) bool {
    assert(location.len < protobuf.message_bytes_max);

    if (location.len == 0) return false;
    if (location[0] == '/') return false;

    var parts = std.mem.splitScalar(u8, location, '/');
    var visited: u32 = 0;

    while (parts.next()) |part| : (visited += 1) {
        assert(visited <= location.len);

        if (std.mem.eql(u8, part, "..")) return false;
    }

    return true;
}

fn payload_take(pools: *Pools, size: u64) []align(Tensor.alignment_bytes) u8 {
    assert(size % Tensor.alignment_bytes == 0);
    assert(pools.payload.used % Tensor.alignment_bytes == 0);

    const taken = pools.payload.take(@intCast(size));
    const result: []align(Tensor.alignment_bytes) u8 = @alignCast(taken);

    assert(result.len == size);

    return result;
}

fn node_contents(bytes: []const u8) Error!Contents {
    assert(bytes.len <= protobuf.message_bytes_max);

    var result: Contents = .zero;
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            1 => result.inputs += 1,
            2 => result.outputs += 1,
            5 => result.attributes += 1,
            else => {},
        }
    }

    assert(reader.offset == bytes.len);

    return result;
}

fn node_fill(pools: *Pools, node: *Node, bytes: []const u8) Error!void {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(pools.nodes.used > 0);

    const contents = try node_contents(bytes);
    const inputs = pools.names.take(contents.inputs);
    const outputs = pools.names.take(contents.outputs);
    const attributes = pools.attributes.take(contents.attributes);

    var used: Contents = .zero;
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    node.* = .{
        .attributes = attributes,
        .domain = "",
        .inputs = inputs,
        .name = "",
        .operator = "",
        .outputs = outputs,
    };

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            1 => {
                inputs[used.inputs] = try decode.delimited(field);
                used.inputs += 1;
            },
            2 => {
                outputs[used.outputs] = try decode.delimited(field);
                used.outputs += 1;
            },
            3 => node.name = try decode.delimited(field),
            4 => node.operator = try decode.delimited(field),
            5 => {
                const attribute_bytes = try decode.delimited(field);

                attributes[used.attributes] = try attribute_fill(pools, attribute_bytes);
                used.attributes += 1;
            },
            7 => node.domain = try decode.delimited(field),
            else => {},
        }
    }

    assert(used.attributes == contents.attributes);

    if (node.operator.len == 0) return error.AttributeInvalid;
}

fn attribute_contents(bytes: []const u8) Error!Contents {
    assert(bytes.len <= protobuf.message_bytes_max);

    var result: Contents = .zero;
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            7 => result.floats += try decode.element_count(field, .fixed32),
            8 => result.ints += try decode.element_count(field, .varint),
            9 => result.strings += 1,
            10 => result.tensors += 1,
            11 => result.graphs += 1,
            else => {},
        }
    }

    assert(reader.offset == bytes.len);

    return result;
}

fn attribute_fill(pools: *Pools, bytes: []const u8) Error!Attribute {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(pools.attributes.used > 0);

    const contents = try attribute_contents(bytes);

    var result: Attribute = .empty;

    var cursor: AttributeCursor = .{
        .floats = pools.floats.take(contents.floats),
        .graphs = pools.graph_references.take(contents.graphs),
        .ints = pools.ints.take(contents.ints),
        .kind_raw = 0,
        .strings = pools.strings.take(contents.strings),
        .tensors = pools.tensors.take(contents.tensors),
        .used = .zero,
    };

    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        try attribute_field_fill(pools, &result, &cursor, field);
    }

    assert(cursor.used.floats == contents.floats);
    assert(cursor.used.ints == contents.ints);

    if (result.name.len == 0) return error.AttributeInvalid;

    result.kind = attribute_kind(cursor.kind_raw, &result) orelse return error.AttributeInvalid;
    result.floats = cursor.floats;
    result.graphs = cursor.graphs;
    result.ints = cursor.ints;
    result.strings = cursor.strings;
    result.tensors = cursor.tensors;

    return result;
}

fn attribute_field_fill(
    pools: *Pools,
    attribute: *Attribute,
    cursor: *AttributeCursor,
    field: protobuf.Field,
) Error!void {
    assert(field.number > 0);
    assert(cursor.used.floats <= cursor.floats.len);

    const used = &cursor.used;

    switch (field.number) {
        1 => attribute.name = try decode.delimited(field),
        2 => attribute.float = @bitCast(try decode.fixed32(field)),
        3 => attribute.int = try decode.signed(field),
        4 => attribute.string = try decode.delimited(field),
        5 => attribute.tensor = (try initializer_fill(pools, field, .dense)).tensor,
        6 => attribute.graph = try graph_reserve(pools, try decode.delimited(field)),
        7 => used.floats = try floats_fill(cursor.floats, .{ .field = field, .used = used.floats }),
        8 => used.ints = try ints_fill(cursor.ints, .{ .field = field, .used = used.ints }),
        9 => {
            cursor.strings[used.strings] = try decode.delimited(field);
            used.strings += 1;
        },
        10 => {
            cursor.tensors[used.tensors] = (try initializer_fill(pools, field, .dense)).tensor;
            used.tensors += 1;
        },
        11 => {
            cursor.graphs[used.graphs] = try graph_reserve(pools, try decode.delimited(field));
            used.graphs += 1;
        },
        14 => attribute.type = try type_fill(pools, try decode.delimited(field)),
        20 => cursor.kind_raw = try decode.signed(field),
        21 => attribute.reference = try decode.delimited(field),
        22 => attribute.tensor = (try initializer_fill(pools, field, .sparse)).tensor,
        else => {},
    }
}

fn floats_fill(target: []f32, repeated: Repeated) Error!u32 {
    assert(repeated.used <= target.len);
    assert(repeated.field.number == 7);

    var elements: decode.Elements = .of(repeated.field, .fixed32);
    var used = repeated.used;

    while (used <= target.len) {
        const raw = switch (try elements.next()) {
            .end => break,
            .element => |element| element,
        };

        if (used == target.len) return error.AttributeInvalid;

        target[used] = @bitCast(@as(u32, @truncate(raw)));
        used += 1;
    }

    assert(used <= target.len);

    return used;
}

fn ints_fill(target: []i64, repeated: Repeated) Error!u32 {
    assert(repeated.used <= target.len);
    assert(repeated.field.number == 8);

    var elements: decode.Elements = .of(repeated.field, .varint);
    var used = repeated.used;

    while (used <= target.len) {
        const raw = switch (try elements.next()) {
            .end => break,
            .element => |element| element,
        };

        if (used == target.len) return error.AttributeInvalid;

        target[used] = @bitCast(raw);
        used += 1;
    }

    assert(used <= target.len);

    return used;
}

fn attribute_kind(raw: i64, attribute: *const Attribute) ?Attribute.Kind {
    assert(attribute.name.len > 0);

    if (raw < 0) return null;
    if (raw > @backingInt(Attribute.Kind.types)) return null;
    if (raw > 0) return std.enums.fromInt(Attribute.Kind, @as(u8, @intCast(raw)));

    if (attribute.graph != null) return .graph;
    if (attribute.tensor != null) return .tensor;
    if (attribute.type != null) return .type;
    if (attribute.string.len > 0) return .string;
    if (attribute.float != 0) return .float;

    return .int;
}

fn declaration_fill(pools: *Pools, bytes: []const u8) Error!ValueInfo {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(pools.value_infos.used > 0);

    var result: ValueInfo = .{ .name = "", .type = .unknown };
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            1 => result.name = try decode.delimited(field),
            2 => result.type = (try type_fill(pools, try decode.delimited(field))).*,
            else => {},
        }
    }

    assert(reader.offset == bytes.len);

    return result;
}

fn type_fill(pools: *Pools, bytes: []const u8) Error!*const Type {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(pools.types.used < pools.types.items.len);

    const root = &pools.types.take(1)[0];

    var level = root;
    var remaining = bytes;
    var depth: u32 = 0;

    while (depth < type_depth_max) : (depth += 1) {
        level.* = .unknown;

        const child_bytes = try type_level_fill(pools, level, remaining);

        if (child_bytes.len == 0) return root;

        const child = &pools.types.take(1)[0];

        level.element = child;
        level = child;
        remaining = child_bytes;
    }

    return error.TypeInvalid;
}

fn type_level_fill(pools: *Pools, target: *Type, bytes: []const u8) Error![]const u8 {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(target.kind == .unknown);

    var child: []const u8 = "";
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            1, 8 => try tensor_type_fill(pools, target, field),
            4 => {
                target.kind = .sequence;
                child = try wrapper_child(try decode.delimited(field), 1);
            },
            9 => {
                target.kind = .optional;
                child = try wrapper_child(try decode.delimited(field), 1);
            },
            5 => {
                target.kind = .map;
                target.key_type = try map_key_type(try decode.delimited(field));
                child = try wrapper_child(try decode.delimited(field), 2);
            },
            else => {},
        }
    }

    assert(reader.offset == bytes.len);

    return child;
}

fn map_key_type(bytes: []const u8) Error!DataType {
    assert(bytes.len <= protobuf.message_bytes_max);

    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        if (field.number == 1) {
            return DataType.from_proto(try decode.signed(field)) orelse error.TypeInvalid;
        }
    }

    return error.TypeInvalid;
}

fn tensor_type_fill(pools: *Pools, target: *Type, field: protobuf.Field) Error!void {
    assert(field.number == 1 or field.number == 8);
    assert(pools.dimensions.used <= pools.dimensions.items.len);

    const bytes = try decode.delimited(field);

    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    target.kind = if (field.number == 1) .tensor else .sparse_tensor;

    while (fields <= bytes.len) : (fields += 1) {
        const entry = switch (try reader.next()) {
            .end => break,
            .field => |entry| entry,
        };

        switch (entry.number) {
            1 => target.element_type = DataType.from_proto(try decode.signed(entry)) orelse
                return error.TypeInvalid,
            2 => target.shape = try shape_fill(pools, try decode.delimited(entry)),
            else => {},
        }
    }

    assert(reader.offset == bytes.len);
}

fn shape_fill(pools: *Pools, bytes: []const u8) Error![]const Dimension {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(pools.dimensions.used <= pools.dimensions.items.len);

    const count = try decode.field_count(bytes, 1);

    if (count > Shape.rank_max) return error.TypeInvalid;

    const dimensions = pools.dimensions.take(count);

    var used: u32 = 0;
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        if (field.number != 1) continue;

        dimensions[used] = try dimension_fill(try decode.delimited(field));
        used += 1;
    }

    assert(used == count);

    return dimensions;
}

fn dimension_fill(bytes: []const u8) Error!Dimension {
    assert(bytes.len <= protobuf.message_bytes_max);

    var result: Dimension = .{ .parameter = "", .value = null };
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            1 => result.value = try decode.signed(field),
            2 => result.parameter = try decode.delimited(field),
            else => {},
        }
    }

    assert(reader.offset == bytes.len);

    return result;
}

fn function_contents(bytes: []const u8) Error!Contents {
    assert(bytes.len <= protobuf.message_bytes_max);

    var result: Contents = .zero;
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            4 => result.inputs += 1,
            5 => result.outputs += 1,
            6 => result.attribute_names += 1,
            7 => result.nodes += 1,
            9 => result.opsets += 1,
            11 => result.attributes += 1,
            else => {},
        }
    }

    assert(reader.offset == bytes.len);

    return result;
}

fn function_fill(pools: *Pools, function: *Function, field: protobuf.Field) Error!void {
    assert(field.number == 25);
    assert(pools.functions.used > 0);

    const bytes = try decode.delimited(field);
    const contents = try function_contents(bytes);

    var cursor: FunctionCursor = .{
        .attribute_names = pools.names.take(contents.attribute_names),
        .defaults = pools.attributes.take(contents.attributes),
        .inputs = pools.names.take(contents.inputs),
        .nodes = pools.nodes.take(contents.nodes),
        .opsets = pools.opsets.take(contents.opsets),
        .outputs = pools.names.take(contents.outputs),
        .used = .zero,
    };

    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    function.name = "";
    function.domain = "";

    while (fields <= bytes.len) : (fields += 1) {
        const entry = switch (try reader.next()) {
            .end => break,
            .field => |entry| entry,
        };

        try function_field_fill(pools, function, &cursor, entry);
    }

    assert(cursor.used.nodes == contents.nodes);

    function.attribute_defaults = cursor.defaults;
    function.attributes = cursor.attribute_names;
    function.inputs = cursor.inputs;
    function.nodes = cursor.nodes;
    function.opsets = cursor.opsets;
    function.outputs = cursor.outputs;
}

fn function_field_fill(
    pools: *Pools,
    function: *Function,
    cursor: *FunctionCursor,
    field: protobuf.Field,
) Error!void {
    assert(field.number > 0);
    assert(cursor.used.nodes <= cursor.nodes.len);

    const used = &cursor.used;

    switch (field.number) {
        1 => function.name = try decode.delimited(field),
        4 => {
            cursor.inputs[used.inputs] = try decode.delimited(field);
            used.inputs += 1;
        },
        5 => {
            cursor.outputs[used.outputs] = try decode.delimited(field);
            used.outputs += 1;
        },
        6 => {
            cursor.attribute_names[used.attribute_names] = try decode.delimited(field);
            used.attribute_names += 1;
        },
        7 => {
            try node_fill(pools, &cursor.nodes[used.nodes], try decode.delimited(field));
            used.nodes += 1;
        },
        9 => {
            cursor.opsets[used.opsets] = try opset_fill(try decode.delimited(field));
            used.opsets += 1;
        },
        10 => function.domain = try decode.delimited(field),
        11 => {
            const attribute_bytes = try decode.delimited(field);

            cursor.defaults[used.attributes] = try attribute_fill(pools, attribute_bytes);
            used.attributes += 1;
        },
        else => {},
    }
}

test "domain_equal treats the empty domain as ai.onnx" {
    try std.testing.expect(domain_equal(&.{ .left = "", .right = "ai.onnx" }));
    try std.testing.expect(domain_equal(&.{ .left = "ai.onnx", .right = "" }));
    try std.testing.expect(!domain_equal(&.{ .left = "ai.onnx.ml", .right = "" }));
}

test "a model with a subgraph parses into exact pools" {
    var buffers: [6][256]u8 = undefined;
    var branch = protobuf.Writer.init(&buffers[0]);
    var branch_node = protobuf.Writer.init(&buffers[1]);

    try branch_node.field(&.{ .number = 4, .value = .{ .bytes = "Identity" } });
    try branch.field(&.{ .number = 1, .value = .{ .bytes = branch_node.written() } });

    var attribute = protobuf.Writer.init(&buffers[2]);

    try attribute.field(&.{ .number = 1, .value = .{ .bytes = "then_branch" } });
    try attribute.field(&.{ .number = 6, .value = .{ .bytes = branch.written() } });
    try attribute.field(&.{ .number = 20, .value = .{ .varint = 5 } });

    var node = protobuf.Writer.init(&buffers[3]);

    try node.field(&.{ .number = 1, .value = .{ .bytes = "condition" } });
    try node.field(&.{ .number = 4, .value = .{ .bytes = "If" } });
    try node.field(&.{ .number = 5, .value = .{ .bytes = attribute.written() } });

    var graph = protobuf.Writer.init(&buffers[4]);

    try graph.field(&.{ .number = 1, .value = .{ .bytes = node.written() } });

    var model_bytes = protobuf.Writer.init(&buffers[5]);

    try model_bytes.field(&.{ .number = 7, .value = .{ .bytes = graph.written() } });

    var model: Model = undefined;

    try model.init(std.testing.allocator, model_bytes.written(), .embedded);
    defer model.deinit();

    try std.testing.expectEqual(@as(usize, 1), model.graph.nodes.len);

    const branch_graph = model.graph.nodes[0].attribute("then_branch").?.graph.?;

    try std.testing.expectEqualStrings("Identity", branch_graph.nodes[0].operator);
    try std.testing.expectEqualStrings("condition", model.graph.nodes[0].inputs[0]);
}

test "an external location that escapes the model directory is refused" {
    try std.testing.expect(location_valid("weights.bin"));
    try std.testing.expect(location_valid("parts/weights.bin"));
    try std.testing.expect(!location_valid("../weights.bin"));
    try std.testing.expect(!location_valid("parts/../../weights.bin"));
    try std.testing.expect(!location_valid("/etc/passwd"));
    try std.testing.expect(!location_valid(""));
}

test "the main graph is the first graph even when a function with a subgraph comes first" {
    var buffers: [6][256]u8 = undefined;
    var branch = protobuf.Writer.init(&buffers[0]);
    var attribute = protobuf.Writer.init(&buffers[1]);

    try attribute.field(&.{ .number = 1, .value = .{ .bytes = "then_branch" } });
    try attribute.field(&.{ .number = 6, .value = .{ .bytes = branch.written() } });
    try attribute.field(&.{ .number = 20, .value = .{ .varint = 5 } });

    var node = protobuf.Writer.init(&buffers[2]);

    try node.field(&.{ .number = 4, .value = .{ .bytes = "If" } });
    try node.field(&.{ .number = 5, .value = .{ .bytes = attribute.written() } });

    var function = protobuf.Writer.init(&buffers[3]);

    try function.field(&.{ .number = 1, .value = .{ .bytes = "Wrapped" } });
    try function.field(&.{ .number = 7, .value = .{ .bytes = node.written() } });

    var main_node = protobuf.Writer.init(&buffers[4]);

    try main_node.field(&.{ .number = 4, .value = .{ .bytes = "Identity" } });

    var graph = protobuf.Writer.init(&buffers[5]);

    try graph.field(&.{ .number = 1, .value = .{ .bytes = main_node.written() } });

    var model_buffer: [512]u8 = undefined;
    var model_bytes = protobuf.Writer.init(&model_buffer);

    try model_bytes.field(&.{ .number = 25, .value = .{ .bytes = function.written() } });
    try model_bytes.field(&.{ .number = 7, .value = .{ .bytes = graph.written() } });

    var model: Model = undefined;

    try model.init(std.testing.allocator, model_bytes.written(), .embedded);
    defer model.deinit();

    try std.testing.expectEqual(@as(usize, 2), model.graphs.len);
    try std.testing.expectEqual(&model.graphs[0], model.graph);
    try std.testing.expectEqualStrings("Identity", model.graph.nodes[0].operator);
}

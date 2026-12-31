const std = @import("std");

const DataType = @import("data_type.zig").DataType;
const protobuf = @import("protobuf.zig");
const Shape = @import("shape.zig");
const Tensor = @import("tensor.zig");
const value_module = @import("value.zig");

const Allocator = std.mem.Allocator;
const Value = value_module.Value;
const assert = std.debug.assert;

pub const Error = protobuf.Error || Shape.Error || error{
    ExternalDataUnsupported,
    TensorInvalid,
    TensorTooLarge,
    TypeUnsupported,
};

pub const External = struct {
    length: ?u64,
    location: []const u8,
    offset: u64,
};

const empty_external: External = .{ .length = null, .location = "", .offset = 0 };

pub const Header = struct {
    data_type: DataType,
    external: ?External,
    name: []const u8,
    raw: ?[]const u8,
    shape: Shape,

    pub fn payload_bytes(header: *const Header) u64 {
        assert(header.data_type != .undefined);
        assert(header.shape.rank <= Shape.rank_max);

        const size = header.shape.count() * header.data_type.size();
        const result = std.mem.alignForward(u64, size, Tensor.alignment_bytes);

        assert(result >= size);

        return result;
    }
};

pub const Sparse = struct {
    indices: Header,
    indices_bytes: []const u8,
    shape: Shape,
    values: Header,
    values_bytes: []const u8,

    pub fn payload_bytes(sparse: *const Sparse) u64 {
        assert(sparse.shape.rank <= Shape.rank_max);
        assert(sparse.values.data_type != .undefined);

        const size = sparse.shape.count() * sparse.values.data_type.size();
        const dense = std.mem.alignForward(u64, size, Tensor.alignment_bytes);
        const result = dense + sparse.values.payload_bytes() + sparse.indices.payload_bytes();

        assert(result >= dense);

        return result;
    }
};

pub const Decoded = struct {
    name: []const u8,
    tensor: Tensor,

    pub fn init(decoded: *Decoded, allocator: Allocator, bytes: []const u8) InitError!void {
        assert(bytes.len <= protobuf.message_bytes_max);

        const header = try header_of(bytes);
        const size = header.payload_bytes();

        if (size > Tensor.bytes_max) return error.TensorTooLarge;

        const payload = try allocator.alignedAlloc(u8, Tensor.alignment, @intCast(size));

        decoded.name = header.name;
        decoded.tensor = try tensor_fill(&header, bytes, payload);

        assert(decoded.tensor.data_type == header.data_type);
    }
};

pub const InitError = Error || Allocator.Error;

pub const DecodedValue = struct {
    name: []const u8,
    value: Value,

    pub const Kind = enum {
        optional,
        sequence,
        tensor,
    };

    pub fn init(
        decoded: *DecodedValue,
        allocator: Allocator,
        bytes: []const u8,
        kind: Kind,
    ) InitError!void {
        assert(bytes.len <= protobuf.message_bytes_max);

        decoded.name = "";
        decoded.value = .absent;

        const payload: OptionalPayload = switch (kind) {
            .tensor => .{ .tensor = bytes },
            .sequence => .{ .sequence = bytes },
            .optional => try optional_payload(bytes),
        };

        switch (payload) {
            .empty => {},
            .tensor => |tensor_bytes| {
                var tensor: Decoded = undefined;

                try tensor.init(allocator, tensor_bytes);

                decoded.name = tensor.name;
                decoded.value = .{ .tensor = tensor.tensor };
            },
            .sequence => |sequence_bytes| {
                try sequence_check(sequence_bytes);

                const tensors = try allocator.alloc(Tensor, try field_count(sequence_bytes, 3));

                try sequence_fill(allocator, sequence_bytes, tensors);

                const element_type: DataType = if (tensors.len > 0)
                    tensors[0].data_type
                else
                    .float;

                decoded.value = .{
                    .sequence = .of_tensors(element_type, tensors),
                };
            },
        }

        assert(decoded.value != .sequence or kind != .tensor);
    }
};

fn sequence_fill(allocator: Allocator, bytes: []const u8, tensors: []Tensor) InitError!void {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(tensors.len <= bytes.len);

    var filled: u32 = 0;
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        if (field.number != 3) continue;

        var child: Decoded = undefined;

        try child.init(allocator, try delimited(field));

        tensors[filled] = child.tensor;
        filled += 1;
    }

    assert(filled == tensors.len);
}

pub const Width = enum {
    fixed32,
    fixed64,
    varint,
};

pub const Elements = struct {
    field: protobuf.Field,
    reader: protobuf.Reader,
    single: bool,
    width: Width,

    pub const Step = union(enum) {
        element: u64,
        end,
    };

    pub fn of(field: protobuf.Field, width: Width) Elements {
        assert(field.number > 0);

        const packed_bytes: []const u8 = switch (field.value) {
            .bytes => |raw| raw,
            else => "",
        };

        return .{
            .field = field,
            .reader = protobuf.Reader.init(packed_bytes),
            .single = field.value != .bytes,
            .width = width,
        };
    }

    pub fn next(elements: *Elements) Error!Step {
        assert(elements.reader.offset <= elements.reader.bytes.len);

        if (elements.single) {
            elements.single = false;

            return switch (elements.field.value) {
                .varint => |raw| .{ .element = raw },
                .fixed32 => |raw| .{ .element = raw },
                .fixed64 => |raw| .{ .element = raw },
                .bytes => unreachable,
            };
        }

        if (elements.field.value != .bytes) return .end;
        if (elements.reader.offset == elements.reader.bytes.len) return .end;

        return switch (elements.width) {
            .varint => .{ .element = try elements.reader.varint() },
            .fixed32 => .{ .element = try elements.fixed(4) },
            .fixed64 => .{ .element = try elements.fixed(8) },
        };
    }

    fn fixed(elements: *Elements, size: u32) Error!u64 {
        assert(size == 4 or size == 8);
        assert(elements.reader.offset <= elements.reader.bytes.len);

        const reader = &elements.reader;

        if (reader.bytes.len - reader.offset < size) return error.Truncated;

        const chunk = reader.bytes[reader.offset..][0..size];

        reader.offset += size;

        if (size == 4) return std.mem.readInt(u32, chunk[0..4], .little);

        return std.mem.readInt(u64, chunk[0..8], .little);
    }
};

const OptionalPayload = union(enum) {
    empty,
    sequence: []const u8,
    tensor: []const u8,
};

const Packed = struct {
    byte: u8,
    position: u32,
};

const Typed = struct {
    field: protobuf.Field,
    width: Width,
    written: u64,
};

const Element = struct {
    index: u64,
    raw: u64,
};

const Scatter = struct {
    indices: *const Tensor,
    values: *const Tensor,
};

const Coordinate = struct {
    coordinates: []const i64,
    entry: u64,
    linear: bool,
    rank: u8,
    strides: [Shape.rank_max]u64,
};

comptime {
    assert(std.mem.readInt(u16, &[2]u8{ 1, 0 }, .native) == 1);
}

pub fn delimited(field: protobuf.Field) Error![]const u8 {
    assert(field.number > 0);

    return switch (field.value) {
        .bytes => |raw| raw,
        else => error.FieldInvalid,
    };
}

pub fn signed(field: protobuf.Field) Error!i64 {
    assert(field.number > 0);

    return switch (field.value) {
        .varint => |raw| @bitCast(raw),
        else => error.FieldInvalid,
    };
}

pub fn fixed32(field: protobuf.Field) Error!u32 {
    assert(field.number > 0);

    return switch (field.value) {
        .fixed32 => |raw| raw,
        else => error.FieldInvalid,
    };
}

pub fn field_count(bytes: []const u8, number: u32) Error!u32 {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(number > 0);

    var result: u32 = 0;
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        if (field.number == number) result += 1;
    }

    assert(result <= bytes.len);

    return result;
}

pub fn element_count(field: protobuf.Field, width: Width) Error!u32 {
    assert(field.number > 0);

    const result: u32 = switch (field.value) {
        .varint, .fixed32, .fixed64 => 1,
        .bytes => |packed_bytes| switch (width) {
            .varint => try varints_count(packed_bytes),
            .fixed32 => try fixed_count(packed_bytes.len, 4),
            .fixed64 => try fixed_count(packed_bytes.len, 8),
        },
    };

    assert(result <= protobuf.message_bytes_max);

    return result;
}

fn fixed_count(bytes: u64, size: u32) Error!u32 {
    assert(size > 0);
    assert(bytes <= protobuf.message_bytes_max);

    if (bytes % size != 0) return error.FieldInvalid;

    const result: u32 = @intCast(@divExact(bytes, size));

    assert(result * size == bytes);

    return result;
}

fn varints_count(bytes: []const u8) Error!u32 {
    assert(bytes.len <= protobuf.message_bytes_max);

    var result: u32 = 0;

    for (bytes) |byte| {
        if (byte & 0x80 == 0) result += 1;
    }

    if (bytes.len > 0) {
        if (bytes[bytes.len - 1] & 0x80 != 0) return error.Truncated;
    }

    assert(result <= bytes.len);

    return result;
}

pub fn header_of(bytes: []const u8) Error!Header {
    assert(bytes.len <= protobuf.message_bytes_max);

    var result: Header = .{
        .data_type = .undefined,
        .external = null,
        .name = "",
        .raw = null,
        .shape = Shape.scalar,
    };

    var data_type_raw: i64 = 0;
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            1 => try dimensions_append(&result.shape, field),
            2 => data_type_raw = try signed(field),
            8 => result.name = try delimited(field),
            9 => result.raw = try delimited(field),
            13 => try external_entry(&result, try delimited(field)),
            14 => {
                if (try signed(field) == 1) {
                    if (result.external == null) result.external = empty_external;
                }
            },
            else => {},
        }
    }

    assert(reader.offset == bytes.len);

    result.data_type = DataType.from_proto(data_type_raw) orelse return error.TypeUnsupported;

    if (result.data_type == .undefined) return error.TensorInvalid;

    _ = try result.shape.count_checked();

    if (result.payload_bytes() > Tensor.bytes_max) return error.TensorTooLarge;

    return result;
}

fn external_entry(header: *Header, bytes: []const u8) Error!void {
    assert(bytes.len <= protobuf.message_bytes_max);
    assert(header.shape.rank <= Shape.rank_max);

    var key: []const u8 = "";
    var text: []const u8 = "";
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            1 => key = try delimited(field),
            2 => text = try delimited(field),
            else => {},
        }
    }

    var external = header.external orelse empty_external;

    if (std.mem.eql(u8, key, "location")) {
        external.location = text;
    } else if (std.mem.eql(u8, key, "offset")) {
        external.offset = std.fmt.parseUnsigned(u64, text, 10) catch return error.TensorInvalid;
    } else if (std.mem.eql(u8, key, "length")) {
        external.length = std.fmt.parseUnsigned(u64, text, 10) catch return error.TensorInvalid;
    } else {
        return;
    }

    header.external = external;
}

fn dimensions_append(shape: *Shape, field: protobuf.Field) Error!void {
    assert(field.number == 1 or field.number == 3);
    assert(shape.rank <= Shape.rank_max);

    var elements: Elements = .of(field, .varint);
    var count: u32 = 0;

    while (count <= protobuf.message_bytes_max) : (count += 1) {
        const raw = switch (try elements.next()) {
            .end => break,
            .element => |element| element,
        };

        const dimension: i64 = @bitCast(raw);

        if (dimension < 0) return error.TensorInvalid;
        if (shape.rank == Shape.rank_max) return error.RankExceeded;

        shape.dimensions[shape.rank] = @intCast(dimension);
        shape.rank += 1;
    }
}

pub fn raw_decode(tensor: *const Tensor, raw: []const u8) Error!void {
    assert(tensor.data_type != .undefined);
    assert(raw.len <= Tensor.bytes_max);

    try raw_fill(tensor, raw);
}

pub fn tensor_fill(
    header: *const Header,
    bytes: []const u8,
    payload: []align(Tensor.alignment_bytes) u8,
) Error!Tensor {
    assert(header.data_type != .undefined);
    assert(payload.len >= header.payload_bytes());
    assert(bytes.len <= protobuf.message_bytes_max);

    const size: usize = @intCast(header.shape.count() * header.data_type.size());

    const result: Tensor = .{
        .data_type = header.data_type,
        .shape = header.shape,
        .bytes = payload[0..size],
    };

    @memset(result.bytes, 0);

    if (header.data_type == .string) {
        @memset(std.mem.bytesAsSlice([]const u8, result.bytes), "");
    }

    if (header.external != null) return error.ExternalDataUnsupported;

    if (header.raw) |raw| {
        try raw_fill(&result, raw);
    } else {
        try typed_fill(&result, bytes);
    }

    assert(result.count() == header.shape.count());

    return result;
}

fn raw_fill(tensor: *const Tensor, raw: []const u8) Error!void {
    assert(tensor.data_type != .undefined);
    assert(raw.len <= Tensor.bytes_max);

    if (tensor.data_type == .string) return error.TensorInvalid;

    const bits = tensor.data_type.packed_bits();

    if (bits >= 8) {
        if (raw.len != tensor.bytes.len) return error.TensorInvalid;

        @memcpy(tensor.bytes, raw);

        if (tensor.data_type == .bool) booleans_normalize(tensor);

        return;
    }

    const per_byte: u32 = @divExact(8, bits);
    const expected = @divFloor(tensor.count() + per_byte - 1, per_byte);

    if (raw.len != expected) return error.TensorInvalid;

    for (tensor.bytes, 0..) |*target, index| {
        const source: Packed = .{
            .byte = raw[@divFloor(index, per_byte)],
            .position = @intCast(index % per_byte),
        };

        target.* = unpack(tensor.data_type, source);
    }
}

pub fn booleans_normalize(tensor: *const Tensor) void {
    assert(tensor.data_type == .bool);
    assert(tensor.bytes.len == tensor.count());

    for (tensor.bytes) |*byte| {
        byte.* = @intFromBool(byte.* != 0);
    }
}

fn unpack(data_type: DataType, source: Packed) u8 {
    assert(source.position < 4);
    assert(data_type.packed_bits() < 8);

    const bits = data_type.packed_bits();
    const shift: u3 = @intCast(source.position * bits);
    const mask: u8 = @intCast((@as(u16, 1) << @intCast(bits)) - 1);
    const field = (source.byte >> shift) & mask;

    const result: u8 = switch (data_type) {
        .int4 => @bitCast(@as(i8, @bitCast(field << 4)) >> 4),
        .int2 => @bitCast(@as(i8, @bitCast(field << 6)) >> 6),
        .uint4, .uint2, .float4e2m1 => field,
        else => unreachable,
    };

    assert(field <= mask);
    assert(result & mask == field);

    return result;
}

fn typed_number(data_type: DataType) u32 {
    assert(data_type != .undefined);

    return switch (data_type) {
        .float, .complex64 => 4,
        .double, .complex128 => 10,
        .int64 => 7,
        .uint32, .uint64 => 11,
        .string => 6,
        else => 5,
    };
}

fn typed_width(data_type: DataType) Width {
    assert(data_type != .undefined);

    return switch (data_type) {
        .float, .complex64 => .fixed32,
        .double, .complex128 => .fixed64,
        else => .varint,
    };
}

fn typed_fill(tensor: *const Tensor, bytes: []const u8) Error!void {
    assert(tensor.data_type != .undefined);
    assert(bytes.len <= protobuf.message_bytes_max);

    const number = typed_number(tensor.data_type);
    const width = typed_width(tensor.data_type);
    const slots = typed_slots(tensor);

    var written: u64 = 0;
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        if (field.number != number) continue;

        if (tensor.data_type == .string) {
            if (written == slots) return error.TensorInvalid;

            tensor.items([]const u8)[@intCast(written)] = try delimited(field);
            written += 1;

            continue;
        }

        const typed: Typed = .{ .field = field, .width = width, .written = written };

        written = try typed_elements(tensor, typed);
    }

    if (written != slots) return error.TensorInvalid;
}

fn typed_slots(tensor: *const Tensor) u64 {
    assert(tensor.data_type != .undefined);

    const count = tensor.count();

    if (tensor.data_type == .string) return count;

    const bits = tensor.data_type.packed_bits();

    if (bits < 8) {
        const per_byte: u64 = @divExact(8, bits);
        const packed_count = @divFloor(count + per_byte - 1, per_byte);

        assert(packed_count * per_byte >= count);

        return packed_count;
    }

    const result = switch (tensor.data_type) {
        .complex64, .complex128 => 2 * count,
        else => count,
    };

    assert(result >= count);

    return result;
}

fn typed_elements(tensor: *const Tensor, typed: Typed) Error!u64 {
    assert(typed.field.number > 0);
    assert(tensor.data_type != .string);

    const slots = typed_slots(tensor);

    var elements: Elements = .of(typed.field, typed.width);
    var written = typed.written;

    while (written <= slots) {
        const raw = switch (try elements.next()) {
            .end => break,
            .element => |element| element,
        };

        if (written == slots) return error.TensorInvalid;

        element_write(tensor, .{ .index = written, .raw = raw });
        written += 1;
    }

    assert(written <= slots);

    return written;
}

fn element_write(tensor: *const Tensor, element: Element) void {
    assert(tensor.data_type != .string);
    assert(element.index < typed_slots(tensor));

    const index: usize = @intCast(element.index);
    const low: u32 = @truncate(element.raw);

    switch (tensor.data_type) {
        .float, .complex64 => words_of(u32, tensor)[index] = low,
        .double, .complex128, .int64, .uint64 => words_of(u64, tensor)[index] = element.raw,
        .uint32, .int32 => tensor.items(u32)[index] = low,
        .int16, .uint16, .float16, .bfloat16 => tensor.items(u16)[index] = @truncate(low),
        .bool => tensor.bytes[index] = @intFromBool(low != 0),
        .int4, .uint4, .float4e2m1, .int2, .uint2 => packed_write(tensor, element),
        else => tensor.bytes[index] = @truncate(low),
    }
}

fn words_of(comptime T: type, tensor: *const Tensor) []T {
    assert(tensor.bytes.len % @sizeOf(T) == 0);
    assert(@alignOf(T) <= Tensor.alignment_bytes);

    const aligned: []align(@alignOf(T)) u8 = @alignCast(tensor.bytes);

    return std.mem.bytesAsSlice(T, aligned);
}

fn packed_write(tensor: *const Tensor, element: Element) void {
    assert(tensor.data_type.packed_bits() < 8);
    assert(element.index < tensor.count());

    const per_byte: u64 = @divExact(8, tensor.data_type.packed_bits());
    const count = tensor.count();
    const byte: u8 = @truncate(element.raw);

    for (0..@intCast(per_byte)) |position| {
        const target = element.index * per_byte + position;

        if (target >= count) break;

        const source: Packed = .{ .byte = byte, .position = @intCast(position) };

        tensor.bytes[@intCast(target)] = unpack(tensor.data_type, source);
    }
}

pub fn sparse_of(bytes: []const u8) Error!Sparse {
    assert(bytes.len <= protobuf.message_bytes_max);

    var values: ?[]const u8 = null;
    var indices: ?[]const u8 = null;
    var shape = Shape.scalar;
    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            1 => values = try delimited(field),
            2 => indices = try delimited(field),
            3 => try dimensions_append(&shape, field),
            else => {},
        }
    }

    assert(reader.offset == bytes.len);

    const values_bytes = values orelse return error.TensorInvalid;
    const indices_bytes = indices orelse return error.TensorInvalid;

    return .{
        .indices = try header_of(indices_bytes),
        .indices_bytes = indices_bytes,
        .shape = shape,
        .values = try header_of(values_bytes),
        .values_bytes = values_bytes,
    };
}

pub fn sparse_fill(
    sparse: *const Sparse,
    payload: []align(Tensor.alignment_bytes) u8,
) Error!Tensor {
    assert(payload.len >= sparse.payload_bytes());
    assert(sparse.values.data_type != .undefined);

    const element_size = sparse.values.data_type.size();
    const dense_size = sparse.shape.count() * element_size;
    const values_offset = std.mem.alignForward(u64, dense_size, Tensor.alignment_bytes);
    const indices_offset = values_offset + sparse.values.payload_bytes();

    const values_payload: []align(Tensor.alignment_bytes) u8 = @alignCast(
        payload[@intCast(values_offset)..],
    );

    const indices_payload: []align(Tensor.alignment_bytes) u8 = @alignCast(
        payload[@intCast(indices_offset)..],
    );

    const values = try tensor_fill(&sparse.values, sparse.values_bytes, values_payload);
    const indices = try tensor_fill(&sparse.indices, sparse.indices_bytes, indices_payload);

    const result: Tensor = .{
        .data_type = sparse.values.data_type,
        .shape = sparse.shape,
        .bytes = payload[0..@intCast(dense_size)],
    };

    @memset(result.bytes, 0);

    try sparse_scatter(&result, .{ .indices = &indices, .values = &values });

    assert(result.bytes.len == dense_size);

    return result;
}

fn sparse_scatter(result: *const Tensor, scatter: Scatter) Error!void {
    assert(result.data_type == scatter.values.data_type);
    assert(result.shape.rank <= Shape.rank_max);

    if (scatter.indices.data_type != .int64) return error.TensorInvalid;
    if (scatter.values.shape.rank != 1) return error.TensorInvalid;

    const nonzero = scatter.values.shape.dimensions[0];
    const coordinates = scatter.indices.items(i64);
    const linear = coordinates.len == nonzero;

    if (!linear) {
        if (coordinates.len != nonzero * result.shape.rank) return error.TensorInvalid;
    }

    const size = result.data_type.size();
    const strides = result.shape.strides();
    const total = result.shape.count();

    for (0..@intCast(nonzero)) |entry| {
        const offset = try sparse_offset(&.{
            .coordinates = coordinates,
            .entry = entry,
            .linear = linear,
            .rank = result.shape.rank,
            .strides = strides,
        });

        if (offset >= total) return error.TensorInvalid;

        const target: usize = @intCast(offset * size);

        @memcpy(result.bytes[target..][0..size], scatter.values.bytes[entry * size ..][0..size]);
    }
}

fn sparse_offset(coordinate: *const Coordinate) Error!u64 {
    assert(coordinate.rank <= Shape.rank_max);
    assert(coordinate.coordinates.len > 0);

    const entry: usize = @intCast(coordinate.entry);

    if (coordinate.linear) {
        return std.math.cast(u64, coordinate.coordinates[entry]) orelse error.TensorInvalid;
    }

    var position: u64 = 0;
    var result: u64 = 0;

    for (0..coordinate.rank) |axis| {
        const raw = coordinate.coordinates[entry * coordinate.rank + axis];

        position = std.math.cast(u64, raw) orelse return error.TensorInvalid;
        result += position * coordinate.strides[axis];
    }

    assert(result >= position);

    return result;
}

fn optional_payload(bytes: []const u8) Error!OptionalPayload {
    assert(bytes.len <= protobuf.message_bytes_max);

    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            3 => return .{ .tensor = try delimited(field) },
            5 => return .{ .sequence = try delimited(field) },
            6, 7 => return error.TypeUnsupported,
            else => {},
        }
    }

    return .empty;
}

fn sequence_check(bytes: []const u8) Error!void {
    assert(bytes.len <= protobuf.message_bytes_max);

    var reader = protobuf.Reader.init(bytes);
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            4, 5, 6, 7 => return error.TypeUnsupported,
            else => {},
        }
    }

    assert(reader.offset == bytes.len);
}

test "header_of reads the shape, type, and raw payload of a tensor" {
    var buffer: [64]u8 = undefined;
    var writer = protobuf.Writer.init(&buffer);

    try writer.field(&.{ .number = 1, .value = .{ .varint = 2 } });
    try writer.field(&.{ .number = 1, .value = .{ .varint = 3 } });
    try writer.field(&.{ .number = 2, .value = .{ .varint = @backingInt(DataType.int8) } });
    try writer.field(&.{ .number = 9, .value = .{ .bytes = &.{ 1, 2, 3, 4, 5, 6 } } });

    const header = try header_of(writer.written());

    try std.testing.expectEqualSlices(u64, &.{ 2, 3 }, header.shape.slice());

    var payload: [16]u8 align(Tensor.alignment_bytes) = undefined;

    const tensor = try tensor_fill(&header, writer.written(), &payload);

    try std.testing.expectEqualSlices(i8, &.{ 1, 2, 3, 4, 5, 6 }, tensor.items(i8));
}

test "typed int4 data unpacks two elements per entry and sign extends" {
    var buffer: [64]u8 = undefined;
    var writer = protobuf.Writer.init(&buffer);

    try writer.field(&.{ .number = 1, .value = .{ .varint = 3 } });
    try writer.field(&.{ .number = 2, .value = .{ .varint = @backingInt(DataType.int4) } });
    try writer.field(&.{ .number = 5, .value = .{ .varint = 0xf1 } });
    try writer.field(&.{ .number = 5, .value = .{ .varint = 0x07 } });

    const header = try header_of(writer.written());

    var payload: [16]u8 align(Tensor.alignment_bytes) = undefined;

    const tensor = try tensor_fill(&header, writer.written(), &payload);

    try std.testing.expectEqualSlices(i8, &.{ 1, -1, 7 }, tensor.items(i8));
}

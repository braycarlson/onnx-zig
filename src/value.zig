const std = @import("std");

const DataType = @import("data_type.zig").DataType;
const Tensor = @import("tensor.zig");

const assert = std.debug.assert;

pub const Value = union(enum) {
    absent,
    map: Map,
    sequence: Sequence,
    tensor: Tensor,

    pub fn tensor_of(value: *const Value) ?*const Tensor {
        assert(@intFromPtr(value) != 0);

        const result: ?*const Tensor = switch (value.*) {
            .tensor => |*tensor| tensor,
            .absent, .map, .sequence => null,
        };

        if (result) |tensor| assert(tensor.data_type != .undefined);

        return result;
    }

    pub fn present(value: *const Value) bool {
        assert(@intFromPtr(value) != 0);

        return value.* != .absent;
    }
};

pub const Map = struct {
    keys: Tensor,
    values: Tensor,

    pub fn count(map: *const Map) u64 {
        assert(map.keys.shape.rank == 1);
        assert(map.values.count() == map.keys.count());

        return map.keys.count();
    }
};

pub const Sequence = struct {
    element_type: DataType,
    maps: []const Map,
    tensors: []const Tensor,

    pub fn of_tensors(element_type: DataType, tensors: []const Tensor) Sequence {
        assert(element_type != .undefined);
        assert(tensors.len < std.math.maxInt(u32));

        return .{ .element_type = element_type, .maps = &.{}, .tensors = tensors };
    }

    pub fn of_maps(maps: []const Map) Sequence {
        assert(maps.len < std.math.maxInt(u32));
        assert(maps.len == 0 or maps[0].keys.shape.rank == 1);

        const element_type: DataType = if (maps.len > 0) maps[0].values.data_type else .float;

        return .{ .element_type = element_type, .maps = maps, .tensors = &.{} };
    }

    pub fn count(sequence: *const Sequence) u32 {
        assert(sequence.tensors.len <= std.math.maxInt(u32));
        assert(sequence.element_type != .undefined);

        const result: u32 = @intCast(sequence.tensors.len);

        assert(result == sequence.tensors.len);

        return result;
    }
};

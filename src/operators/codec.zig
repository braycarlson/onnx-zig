const std = @import("std");

const codec = @import("../codec.zig");
const context_module = @import("context.zig");
const Operator = @import("../operator.zig").Operator;
const Shape = @import("../shape.zig");
const Value = @import("../value.zig").Value;

const Context = context_module.Context;
const Error = context_module.Error;
const Operand = context_module.Operand;
const Output = context_module.Output;
const assert = std.debug.assert;

pub const operators = [_]Operator{
    .image_decoder,
};

const Format = enum {
    bmp,
    jpeg,
    jpeg2000,
    png,
    pnm,
    tiff,
    webp,
};

const PixelFormat = enum {
    bgr,
    grayscale,
    rgb,

    fn channels(pixel_format: PixelFormat) u32 {
        return switch (pixel_format) {
            .bgr, .rgb => 3,
            .grayscale => 1,
        };
    }
};

pub fn infer(
    operator: Operator,
    context: *Context,
    inputs: []const Operand,
    outputs: []Output,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));

    switch (operator) {
        .image_decoder => try infer_image_decoder(context, inputs, outputs),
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
        .image_decoder => try execute_image_decoder(context, inputs, outputs),
        else => unreachable,
    }
}

fn infer_image_decoder(context: *Context, inputs: []const Operand, outputs: []Output) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len < std.math.maxInt(u32));
    assert(context.node.operator.len > 0);

    const pixel_format = try pixel_format_of(context);
    const operand = try context_module.input(inputs, 0);

    if (operand.data_type != .uint8) return error.TypeUnsupported;
    if (operand.shape.rank != 1) return error.ShapeInvalid;

    const encoded = try operand.known();
    const bytes = encoded.items(u8);
    const header = try header_of(bytes);
    const shape = try Shape.init(&.{ header.height, header.width, pixel_format.channels() });

    context.scratch_request(scratch_bytes_of(header, pixel_format));
    outputs[0].set(.uint8, shape);
}

fn execute_image_decoder(
    context: *const Context,
    inputs: []const Value,
    outputs: []Value,
) Error!void {
    assert(outputs.len > 0);
    assert(inputs.len > 0);

    const pixel_format = try pixel_format_of(context);
    const encoded = try context_module.tensor_input(inputs, 0);
    const output = try context_module.tensor_output(outputs, 0);
    const bytes = encoded.items(u8);
    const header = try header_of(bytes);
    const scratch = try context.scratch_take(u8, scratch_bytes_of(header, pixel_format));
    const decoder_scratch = scratch[0..@intCast(header.scratch_bytes)];
    const pixel_count = @as(u64, header.width) * header.height;
    const target = output.items(u8);

    if (target.len != pixel_count * pixel_format.channels()) return error.ShapeInvalid;

    const pixels = switch (pixel_format) {
        .bgr, .rgb => target,
        .grayscale => scratch[@intCast(header.scratch_bytes)..][0..@intCast(pixel_count * 3)],
    };

    try decode(bytes, .{ .pixels = pixels, .scratch = decoder_scratch });

    switch (pixel_format) {
        .rgb => {},
        .bgr => for (0..@intCast(pixel_count)) |index| {
            std.mem.swap(u8, &target[index * 3], &target[index * 3 + 2]);
        },
        .grayscale => for (target, 0..) |*level, index| {
            level.* = codec.image.luma_of(pixels[index * 3 ..][0..3]);
        },
    }
}

fn pixel_format_of(context: *const Context) Error!PixelFormat {
    assert(context.node.operator.len > 0);
    assert(context.opset >= 0);

    const name = try context.string(&.{ .name = "pixel_format", .default = "RGB" });

    if (std.mem.eql(u8, name, "RGB")) return .rgb;
    if (std.mem.eql(u8, name, "BGR")) return .bgr;
    if (std.mem.eql(u8, name, "Grayscale")) return .grayscale;

    return error.AttributeInvalid;
}

fn scratch_bytes_of(header: codec.image.Header, pixel_format: PixelFormat) u64 {
    assert(header.width > 0);
    assert(header.scratch_bytes <= codec.image.scratch_bytes_max);

    const pixels_bytes: u64 = switch (pixel_format) {
        .bgr, .rgb => 0,
        .grayscale => @as(u64, header.width) * header.height * 3,
    };

    const result = codec.image.size_aligned(header.scratch_bytes) + pixels_bytes;

    assert(result >= header.scratch_bytes);

    return result;
}

fn format_of(bytes: []const u8) Error!Format {
    assert(bytes.len <= codec.image.encoded_bytes_max);
    assert(@typeInfo(Format).@"enum".field_names.len == 7);

    if (codec.bmp.matches(bytes)) return .bmp;
    if (codec.jpeg.matches(bytes)) return .jpeg;
    if (codec.jpeg2000.matches(bytes)) return .jpeg2000;
    if (codec.png.matches(bytes)) return .png;
    if (codec.pnm.matches(bytes)) return .pnm;
    if (codec.tiff.matches(bytes)) return .tiff;
    if (codec.webp.matches(bytes)) return .webp;

    return error.ValueInvalid;
}

fn header_of(bytes: []const u8) Error!codec.image.Header {
    assert(bytes.len <= codec.image.encoded_bytes_max);
    assert(codec.image.dimension_max > 0);

    const format = try format_of(bytes);

    const result = switch (format) {
        .bmp => codec.bmp.header(bytes),
        .jpeg => codec.jpeg.header(bytes),
        .jpeg2000 => codec.jpeg2000.header(bytes),
        .png => codec.png.header(bytes),
        .pnm => codec.pnm.header(bytes),
        .tiff => codec.tiff.header(bytes),
        .webp => codec.webp.header(bytes),
    } catch return error.ValueInvalid;

    assert(result.width > 0);
    assert(result.height > 0);

    return result;
}

fn decode(bytes: []const u8, buffers: codec.image.Buffers) Error!void {
    assert(bytes.len <= codec.image.encoded_bytes_max);
    assert(buffers.pixels.len % 3 == 0);

    const format = try format_of(bytes);

    const result = switch (format) {
        .bmp => codec.bmp.decode(bytes, buffers),
        .jpeg => codec.jpeg.decode(bytes, buffers),
        .jpeg2000 => codec.jpeg2000.decode(bytes, buffers),
        .png => codec.png.decode(bytes, buffers),
        .pnm => codec.pnm.decode(bytes, buffers),
        .tiff => codec.tiff.decode(bytes, buffers),
        .webp => codec.webp.decode(bytes, buffers),
    };

    result catch return error.ValueInvalid;
}

# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["imagecodecs", "numpy", "pillow", "tifffile"]
# ///
import math
import random
import struct

import numpy

from PIL import Image

from fixture import fixture_write, image_encode, pixels_write, samples_draw, samples_pack


color_shape = (5, 7, 3)
depths = (1, 4, 8, 16, 24, 32)
gray_shape = (5, 7)
run_lengths_4 = '0512 0000 000534567000 02ab 0000 00020201 03cd 0000 07ef 0001'
run_lengths_8 = '0309 000401020304 0000 0232 00020101 053c 0000 000307080900 0446 0000 0721 0001'
size = (7, 5)


def main() -> None:
    draw = random.Random(7).randrange
    colors = samples_draw(color_shape, 256, draw)
    nibbles = samples_draw(gray_shape, 16, draw)
    bits = samples_draw(gray_shape, 2, draw)
    red, green, blue = numpy.moveaxis(colors, 2, 0)
    opacity = numpy.full(gray_shape, 0x55)
    rows_1 = samples_pack(bits, 1)
    rows_4 = samples_pack(nibbles, 4)
    rows_555 = (red >> 3 << 10) | (green >> 3 << 5) | (blue >> 3)
    rows_565 = (red >> 3 << 11) | (green >> 2 << 5) | (blue >> 3)
    rows_24 = numpy.dstack((blue, green, red)).astype(numpy.uint8)
    rows_32 = numpy.dstack((blue, green, red, opacity)).astype(numpy.uint8)
    body_1 = rows_join(rows_1[::-1])
    body_4 = rows_join(rows_4[::-1])
    body_555 = rows_join(rows_555[::-1].astype('<u2'))
    body_565 = rows_join(rows_565[::-1].astype('<u2'))
    body_24 = rows_join(rows_24)
    body_32 = rows_join(rows_32[::-1])
    body_rle4 = bytes.fromhex(run_lengths_4)
    body_rle8 = bytes.fromhex(run_lengths_8)
    masks = struct.pack('<III', 0xF800, 0x7E0, 0x1F)
    palette_2 = bytes((10, 200, 30, 0, 250, 5, 99, 0))
    picture = Image.fromarray(colors.astype(numpy.uint8))

    palette_16 = bytes(
        channel % 256
        for index in range(16)
        for channel in (index * 13, index * 37, index * 91, 0)
    )

    palette_256 = bytes(
        channel % 256
        for index in range(256)
        for channel in (index, 255 - index, index * 7, 0)
    )

    cases = (
        ('bmp_24.bmp', image_encode(picture, 'BMP')),
        ('bmp_32.bmp', bitmap_build(body_32, depth=32)),
        ('bmp_8.bmp', image_encode(picture.quantize(200), 'BMP')),
        ('bmp_4.bmp', bitmap_build(body_4, depth=4, palette=palette_16)),
        ('bmp_1.bmp', bitmap_build(body_1, depth=1, palette=palette_2)),
        ('bmp_565.bmp', bitmap_build(body_565, depth=16, compression=3, masks=masks)),
        ('bmp_555.bmp', bitmap_build(body_555, depth=16)),
        ('bmp_top.bmp', bitmap_build(body_24, depth=24, top_down=True)),
        ('bmp_rle8.bmp', bitmap_build(body_rle8, depth=8, compression=1, palette=palette_256)),
        ('bmp_rle4.bmp', bitmap_build(body_rle4, depth=4, compression=2, palette=palette_16)),
    )

    for name, data in cases:
        image = fixture_write(name, data)

        assert image.format == 'BMP'
        assert image.size == size

        pixels_write(name, image.convert('RGB').tobytes())

        print(name, image.mode, image.size, len(data))


def bitmap_build(
    body: bytes,
    *,
    depth: int,
    compression: int = 0,
    masks: bytes = b'',
    palette: bytes = b'',
    top_down: bool = False,
) -> bytes:
    assert len(body) > 0
    assert depth in depths
    assert (compression == 3) == (len(masks) == 12)
    assert len(palette) % 4 == 0
    assert len(palette) <= 4 << depth

    width, height = size
    offset = 54 + len(masks) + len(palette)
    header = struct.pack('<2sIHHI', b'BM', offset + len(body), 0, 0, offset)

    information = struct.pack(
        '<IiiHHIIiiII',
        40,
        width,
        -height if top_down else height,
        1,
        depth,
        compression,
        len(body),
        2835,
        2835,
        len(palette) // 4,
        0,
    )

    return header + information + masks + palette + body


def rows_join(rows: numpy.ndarray) -> bytes:
    assert len(rows) == size[1]
    assert rows.itemsize < 3

    stride = math.ceil(rows[0].nbytes / 4) * 4

    return b''.join(row.tobytes().ljust(stride, b'\0') for row in rows)


if __name__ == '__main__':
    main()

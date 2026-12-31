# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["imagecodecs", "numpy", "pillow", "tifffile"]
# ///
import random
import struct
import zlib

import numpy

from fixture import fixture_write, pixels_write, samples_draw, samples_pack


color_types = (0, 4, 2, 6)
depths = (1, 2, 4, 8, 16)

passes_adam7 = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)

passes_single = ((0, 0, 1, 1),)
signature = b'\x89PNG\r\n\x1a\n'
size = (11, 9)


def main() -> None:
    draw = random.Random(13).randrange
    colors = samples_draw((9, 11, 3), 256, draw)
    colors_alpha = samples_draw((9, 11, 4), 256, draw)
    grays = samples_draw((9, 11, 1), 256, draw)
    grays_2 = samples_draw((9, 11, 1), 4, draw)
    grays_alpha = samples_draw((9, 11, 2), 256, draw)
    palette = bytes(draw(256) for _ in range(48))
    indexes_4 = samples_draw((9, 11, 1), 16, draw)
    indexes_1 = samples_draw((9, 11, 1), 2, draw)
    colors_interlaced = samples_draw((9, 11, 3), 256, draw)
    colors_16 = samples_draw((9, 11, 3), 65536, draw)
    grays_16 = samples_draw((9, 11, 1), 65536, draw)
    pixels_16 = numpy.repeat(grays_16 >> 8, 3).astype(numpy.uint8).tobytes()

    cases = (
        ('png_rgb.png', png_build(colors, 8)),
        ('png_rgba.png', png_build(colors_alpha, 8)),
        ('png_gray.png', png_build(grays, 8)),
        ('png_gray2.png', png_build(grays_2, 2)),
        ('png_gray_alpha.png', png_build(grays_alpha, 8)),
        ('png_palette4.png', png_build(indexes_4, 4, palette)),
        ('png_palette1.png', png_build(indexes_1, 1, palette[:6])),
        ('png_interlaced.png', png_build(colors_interlaced, 8, interlaced=True)),
        ('png_rgb16.png', png_build(colors_16, 16)),
        ('png_gray16.png', png_build(grays_16, 16)),
    )

    for name, data in cases:
        image = fixture_write(name, data)
        pixels = pixels_16 if image.mode == 'I;16' else image.convert('RGB').tobytes()

        assert image.format == 'PNG'
        assert image.size == size

        pixels_write(name, pixels)

        print(name, image.mode, image.size, len(data))


def chunk_build(kind: bytes, *, data: bytes) -> bytes:
    assert len(kind) == 4
    assert len(data) < 1 << 31

    length = struct.pack('>I', len(data))
    checksum = struct.pack('>I', zlib.crc32(kind + data))

    return length + kind + data + checksum


def paeth(
    *,
    above: numpy.ndarray,
    corner: numpy.ndarray,
    left: numpy.ndarray,
) -> numpy.ndarray:
    assert above.shape == left.shape
    assert corner.shape == left.shape

    estimate = left + above - corner
    distance_left = numpy.abs(estimate - left)
    distance_above = numpy.abs(estimate - above)
    distance_corner = numpy.abs(estimate - corner)
    distance_least = numpy.minimum(distance_above, distance_corner)
    nearest = numpy.where(distance_above <= distance_corner, above, corner)

    return numpy.where(distance_left <= distance_least, left, nearest)


def png_build(
    samples: numpy.ndarray,
    depth: int,
    palette: bytes = b'',
    *,
    interlaced: bool = False,
) -> bytes:
    assert samples.ndim == 3
    assert depth in depths
    assert len(palette) % 3 == 0

    height, width, channels = samples.shape
    color_type = 3 if palette else color_types[channels - 1]
    passes = passes_adam7 if interlaced else passes_single
    stride = max(1, channels * depth // 8)
    header = struct.pack('>IIBBBBB', width, height, depth, color_type, 0, 0, interlaced)

    body = b''.join(
        rows_filter(samples_pack(samples[y_start::y_step, x_start::x_step], depth), stride)
        for x_start, y_start, x_step, y_step in passes
    )

    data = zlib.compress(body, 9)
    middle = len(data) // 2

    chunks = (
        chunk_build(b'IHDR', data=header),
        chunk_build(b'PLTE', data=palette) if palette else b'',
        chunk_build(b'tEXt', data=b'a\0b'),
        chunk_build(b'IDAT', data=data[:middle]),
        chunk_build(b'IDAT', data=data[middle:]),
        chunk_build(b'IEND', data=b''),
    )

    return signature + b''.join(chunks)


def rows_filter(rows: numpy.ndarray, stride: int) -> bytes:
    assert rows.dtype == numpy.uint8
    assert stride <= rows.shape[1]

    padded = numpy.pad(rows, ((1, 0), (stride, 0))).astype(numpy.int64)
    left = padded[1:, :-stride]
    above = padded[:-1, stride:]
    corner = padded[:-1, :-stride]
    average = (left + above) // 2
    kinds = numpy.arange(len(rows)).reshape(-1, 1) % 5
    nearest = paeth(above=above, corner=corner, left=left)
    predictions = numpy.choose(kinds, (0, left, above, average, nearest))
    residuals = (rows - predictions) % 256

    return numpy.hstack((kinds, residuals)).astype(numpy.uint8).tobytes()


if __name__ == '__main__':
    main()

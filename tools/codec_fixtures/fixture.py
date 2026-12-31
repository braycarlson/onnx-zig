import io
import math

import numpy

from collections.abc import Callable
from pathlib import Path

from PIL import Image


directory = Path(__file__).resolve().parents[2] / 'src' / 'codec' / 'fixtures'
encodings = ('BMP', 'JPEG', 'JPEG2000', 'PPM', 'TIFF', 'WEBP')


def fixture_write(name: str, data: bytes) -> Image.Image:
    assert Path(name).name == name
    assert len(data) > 0

    _ = (directory / name).write_bytes(data)

    file = io.BytesIO(data)
    image = Image.open(file)
    _ = image.load()

    return image


def image_encode(image: Image.Image, encoding: str, **options: object) -> bytes:
    assert 0 not in image.size
    assert encoding in encodings

    file = io.BytesIO()
    image.save(file, encoding, **options)

    return file.getvalue()


def picture_build(noise: numpy.ndarray) -> numpy.ndarray:
    assert noise.ndim == 3
    assert noise.shape[2] == 3

    height, width, _ = noise.shape
    rows, columns = numpy.mgrid[0:height, 0:width]
    red = (columns * 7 + rows * 3) % 256
    green = (rows * 11 + 40) % 256
    blue = (columns * rows) % 256
    colors = numpy.dstack((red, green, blue)) + noise

    return numpy.clip(colors, 0, 255).astype(numpy.uint8)


def pixels_write(name: str, pixels: bytes) -> None:
    assert Path(name).suffix != '.rgb'
    assert len(pixels) % 3 == 0

    _ = (directory / name).with_suffix('.rgb').write_bytes(pixels)


def samples_draw(
    shape: tuple[int, ...],
    limit: int,
    draw: Callable[[int], int],
) -> numpy.ndarray:
    assert len(shape) > 1
    assert limit > 1

    count = math.prod(shape)
    draws = (draw(limit) for _ in range(count))

    return numpy.fromiter(draws, dtype=numpy.int64, count=count).reshape(shape)


def samples_pack(samples: numpy.ndarray, depth: int) -> numpy.ndarray:
    assert samples.max() < 1 << depth
    assert depth in (1, 2, 4, 8, 16)

    shifts = numpy.arange(depth - 1, -1, -1)
    bits = (samples.reshape(len(samples), -1, 1) >> shifts) & 1

    return numpy.packbits(bits.reshape(len(samples), -1), axis=1)

# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["imagecodecs", "numpy", "pillow", "tifffile"]
# ///
import io

import numpy
import tifffile

from PIL import Image

from fixture import fixture_write, image_encode, pixels_write


def main() -> None:
    generator = numpy.random.default_rng(17)
    colors = (generator.integers(0, 256, (21, 37, 3)) // 16 * 16).astype(numpy.uint8)
    grays = generator.integers(0, 256, (21, 37)).astype(numpy.uint8)
    bits = generator.integers(0, 2, (21, 37)).astype(bool)
    indexes = generator.integers(0, 256, (21, 37)).astype(numpy.uint8)
    palette = generator.integers(0, 256, 768).astype(numpy.uint8)
    colors_big = generator.integers(0, 256, (200, 90, 3)).astype(numpy.uint8)
    colors_alpha = generator.integers(0, 256, (21, 37, 4)).astype(numpy.uint8)
    planes = numpy.ascontiguousarray(numpy.moveaxis(colors, 2, 0))
    colors_big[:, :45] = colors_big[:, :1]
    picture = Image.fromarray(colors)
    picture_big = Image.fromarray(colors_big)
    picture_bilevel = Image.fromarray(bits)
    picture_palette = Image.fromarray(indexes).convert('P')
    picture_palette.putpalette(palette.tobytes())
    alpha = {'compression': 'packbits', 'extrasamples': ('unassalpha',), 'photometric': 'rgb'}
    planar = {'photometric': 'rgb', 'planarconfig': 'separate', 'rowsperstrip': 8}
    predictor = {'byteorder': '>', 'compression': 'zlib', 'predictor': 2, 'rowsperstrip': 4}
    sizes = (picture.size, picture_big.size)
    tiled = {'compression': 'lzw', 'photometric': 'rgb', 'tile': (16, 16)}

    cases = (
        ('tiff_raw.tif', image_encode(picture, 'TIFF')),
        ('tiff_lzw.tif', image_encode(picture, 'TIFF', compression='tiff_lzw')),
        ('tiff_deflate.tif', image_encode(picture, 'TIFF', compression='tiff_adobe_deflate')),
        ('tiff_packbits.tif', image_encode(picture, 'TIFF', compression='packbits')),
        ('tiff_predictor.tif', array_encode(colors, photometric='rgb', **predictor)),
        ('tiff_planar.tif', array_encode(planes, **planar)),
        ('tiff_tiled.tif', array_encode(colors, **tiled)),
        ('tiff_gray.tif', array_encode(grays, photometric='minisblack', rowsperstrip=5)),
        ('tiff_bilevel.tif', image_encode(picture_bilevel, 'TIFF')),
        ('tiff_palette.tif', image_encode(picture_palette, 'TIFF', compression='tiff_lzw')),
        ('tiff_big.tif', image_encode(picture_big, 'TIFF', compression='tiff_lzw')),
        ('tiff_rgba.tif', array_encode(colors_alpha, **alpha)),
    )

    for name, data in cases:
        image = fixture_write(name, data)

        assert image.format == 'TIFF'
        assert image.size in sizes

        pixels_write(name, image.convert('RGB').tobytes())

        print(name, image.mode, image.size, len(data), image.info.get('compression'))


def array_encode(samples: numpy.ndarray, **options: object) -> bytes:
    assert samples.size > 0
    assert 'photometric' in options

    file = io.BytesIO()
    _ = tifffile.imwrite(file, samples, **options)

    return file.getvalue()


if __name__ == '__main__':
    main()

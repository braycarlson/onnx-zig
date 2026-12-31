# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["imagecodecs", "numpy", "pillow", "tifffile"]
# ///
import struct

import numpy

from PIL import Image

from fixture import fixture_write, image_encode, picture_build, pixels_write


def main() -> None:
    generator = numpy.random.default_rng(29)
    noise = generator.integers(-30, 30, (21, 37, 3))
    opacity = generator.integers(0, 256, (21, 37)).astype(numpy.uint8)
    colors = picture_build(noise)
    rows, columns = numpy.mgrid[0:21, 0:37]
    green = rows * 9 % 256
    blue = (columns + rows) * 5 % 256
    pattern = numpy.dstack((columns * 3 % 256, green, blue)).astype(numpy.uint8)
    pattern_shifted = numpy.dstack(((columns * 3 + rows) % 256, green, blue)).astype(numpy.uint8)
    large = pattern_shifted.repeat(7, axis=0).repeat(7, axis=1)
    smooth = pattern.repeat(3, axis=0).repeat(3, axis=1)
    picture = Image.fromarray(colors)
    picture_alpha = Image.fromarray(numpy.dstack((colors, opacity)))
    picture_even = picture.crop((0, 0, 36, 20))
    picture_large = Image.fromarray(large).crop((0, 0, 230, 140))
    picture_palette = picture.quantize(12).convert('RGB')
    picture_smooth = Image.fromarray(smooth).crop((0, 0, 70, 50))
    picture_two = picture.quantize(2).convert('RGB')

    cases = (
        ('webp_lossy.webp', picture, {'method': 4, 'quality': 60}),
        ('webp_lossy_low.webp', picture, {'method': 6, 'quality': 5}),
        ('webp_lossy_smooth.webp', picture_smooth, {'method': 2, 'quality': 90}),
        ('webp_lossy_even.webp', picture_even, {'quality': 75}),
        ('webp_lossless.webp', picture, {'lossless': True, 'method': 4}),
        ('webp_lossless_fast.webp', picture, {'lossless': True, 'method': 0, 'quality': 0}),
        (
            'webp_lossless_best.webp',
            picture_smooth,
            {'lossless': True, 'method': 6, 'quality': 100},
        ),
        ('webp_lossless_palette.webp', picture_palette, {'lossless': True}),
        ('webp_lossless_two.webp', picture_two, {'lossless': True}),
        ('webp_lossless_alpha.webp', picture_alpha, {'exact': True, 'lossless': True}),
        ('webp_lossy_alpha.webp', picture_alpha, {'quality': 70}),
        ('webp_lossless_large.webp', picture_large, {'lossless': True, 'method': 5}),
    )

    for name, source, options in cases:
        data = image_encode(source, 'WEBP', **options)
        image = fixture_write(name, data)
        kind = struct.unpack_from('4s', data, 12)[0]

        assert image.format == 'WEBP'
        assert image.size == source.size

        pixels_write(name, image.convert('RGB').tobytes())

        print(name, image.mode, image.size, len(data), kind)


if __name__ == '__main__':
    main()

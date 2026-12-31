# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["imagecodecs", "numpy", "pillow", "tifffile"]
# ///
import random

import numpy

from PIL import Image

from fixture import fixture_write, image_encode, pixels_write, samples_draw


color_shape = (5, 7, 3)
gray_shape = (5, 7)
size = (7, 5)


def main() -> None:
    draw = random.Random(11).randrange
    bits = samples_draw(gray_shape, 2, draw)
    grays_40 = samples_draw(gray_shape, 41, draw)
    colors_200 = samples_draw(color_shape, 201, draw)
    grays = samples_draw(gray_shape, 256, draw)
    colors = samples_draw(color_shape, 256, draw)
    colors_100 = samples_draw(color_shape, 101, draw)
    colors_1000 = samples_draw(color_shape, 1001, draw)
    bit_text = '\n'.join(' '.join(str(bit) for bit in row) for row in bits)
    gray_text = ' '.join(str(gray) for gray in grays_40.flat)
    color_text = '\n'.join(str(sample) for sample in colors_200.flat)
    bilevel_image = Image.fromarray(bits.astype(bool))
    gray_image = Image.fromarray(grays.astype(numpy.uint8))
    color_image = Image.fromarray(colors.astype(numpy.uint8))

    cases = (
        ('pnm_p1.pbm', f'P1\n# comment\n7 5\n{bit_text}\n'.encode()),
        ('pnm_p2.pgm', f'P2 7 5 40\n{gray_text}\n'.encode()),
        ('pnm_p3.ppm', f'P3\n7 5\n# max\n200\n{color_text}\n'.encode()),
        ('pnm_p4.pbm', image_encode(bilevel_image, 'PPM')),
        ('pnm_p5.pgm', image_encode(gray_image, 'PPM')),
        ('pnm_p6.ppm', image_encode(color_image, 'PPM')),
        ('pnm_p6_100.ppm', b'P6\n7 5\n100\n' + colors_100.astype(numpy.uint8).tobytes()),
        ('pnm_p6_1000.ppm', b'P6\n7 5\n1000\n' + colors_1000.astype('>u2').tobytes()),
    )

    for name, data in cases:
        image = fixture_write(name, data)

        assert image.size == size

        if image.mode == 'I':
            raise SystemExit('mode I')

        pixels_write(name, image.convert('RGB').tobytes())

        print(name, image.mode, image.size, len(data))


if __name__ == '__main__':
    main()

# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["imagecodecs", "numpy", "pillow", "tifffile"]
# ///
import numpy

from PIL import Image

from fixture import fixture_write, image_encode, picture_build, pixels_write


def main() -> None:
    generator = numpy.random.default_rng(31)
    noise = generator.integers(-30, 30, (21, 37, 3))
    noise_large = generator.integers(-5, 5, (63, 111, 3))
    colors = picture_build(noise)
    colors_large = colors.repeat(3, axis=0).repeat(3, axis=1) + noise_large
    picture = Image.fromarray(colors)
    picture_gray = picture.convert('L')
    picture_large = Image.fromarray(numpy.clip(colors_large, 0, 255).astype(numpy.uint8))
    codestream = {'no_jp2': True, 'num_resolutions': 3}
    gray = {'num_resolutions': 2}
    layers = {'progression': 'RLCP', 'quality_layers': (30, 10, 0), 'quality_mode': 'rates'}
    lossless = {'no_jp2': False}
    lossy = {'irreversible': True, 'quality_layers': (8,), 'quality_mode': 'rates'}
    lossy_gray = lossy | {'quality_layers': (4,), 'tile_size': (16, 16)}
    lossy_large = lossy | {'quality_layers': (20, 5)}
    lossy_layers = lossy | {'quality_layers': (30, 40, 50), 'quality_mode': 'dB'}
    offset = {'offset': (5, 3), 'progression': 'PCRL', 'tile_offset': (2, 1), 'tile_size': (20, 12)}
    precincts = {'codeblock_size': (8, 8), 'precinct_size': (16, 16), 'progression': 'CPRL'}
    tiled = {'progression': 'RPCL', 'tile_size': (16, 16)}

    cases = (
        ('jpeg2000_lossless.jp2', picture, lossless),
        ('jpeg2000_codestream.j2k', picture, codestream),
        ('jpeg2000_tiled.jp2', picture, tiled),
        ('jpeg2000_offset.jp2', picture, offset),
        ('jpeg2000_precincts.jp2', picture, precincts),
        ('jpeg2000_layers.jp2', picture, layers),
        ('jpeg2000_gray.jp2', picture_gray, gray),
        ('jpeg2000_lossy.jp2', picture, lossy),
        ('jpeg2000_lossy_layers.jp2', picture, lossy_layers),
        ('jpeg2000_lossy_gray.jp2', picture_gray, lossy_gray),
        ('jpeg2000_lossy_large.jp2', picture_large, lossy_large),
    )

    for name, source, options in cases:
        data = image_encode(source, 'JPEG2000', **options)
        image = fixture_write(name, data)

        assert image.format == 'JPEG2000'
        assert image.size == source.size

        pixels_write(name, image.convert('RGB').tobytes())

        print(name, image.mode, image.size, len(data))


if __name__ == '__main__':
    main()

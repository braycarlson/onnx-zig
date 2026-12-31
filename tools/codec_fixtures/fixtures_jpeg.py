# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["imagecodecs", "numpy", "pillow", "tifffile"]
# ///
import struct
import subprocess
import tempfile

import numpy

from pathlib import Path

from PIL import Image

from fixture import fixture_write, image_encode, picture_build, pixels_write


marker_frame = 0xC0
marker_scan = 0xDA
segment_count_max = 16


def main() -> None:
    generator = numpy.random.default_rng(23)
    noise = generator.integers(-30, 30, (21, 37, 3))
    workspace = Path(tempfile.mkdtemp())
    picture = Image.fromarray(picture_build(noise))
    picture_gray = picture.convert('L')
    picture_tiny = picture.crop((0, 0, 3, 2))
    data_rgb = image_encode(picture, 'JPEG', quality=90, subsampling=0)
    options_411 = ('-quality', '85', '-sampling-factor', '4x1')
    options_440 = ('-quality', '85', '-sampling-factor', '1x2')
    options_rgb = ('-quality', '90', '-define', 'jpeg:colorspace=2', '-sampling-factor', '1x1')
    sizes = (picture.size, picture_tiny.size)

    cases = (
        ('jpeg_420.jpg', image_encode(picture, 'JPEG', quality=80, subsampling=2)),
        ('jpeg_422.jpg', image_encode(picture, 'JPEG', quality=90, subsampling=1)),
        ('jpeg_444.jpg', image_encode(picture, 'JPEG', quality=95, subsampling=0)),
        ('jpeg_440.jpg', magick_encode(picture, workspace, options_440)),
        ('jpeg_411.jpg', magick_encode(picture, workspace, options_411)),
        ('jpeg_gray.jpg', image_encode(picture_gray, 'JPEG', quality=75)),
        ('jpeg_progressive.jpg', image_encode(picture, 'JPEG', quality=85, progressive=True)),
        ('jpeg_restart.jpg', image_encode(picture, 'JPEG', quality=85, restart_marker_blocks=3)),
        (
            'jpeg_progressive_gray.jpg',
            image_encode(picture_gray, 'JPEG', quality=60, progressive=True),
        ),
        ('jpeg_rgb.jpg', magick_encode(picture, workspace, options_rgb)),
        ('jpeg_tiny.jpg', image_encode(picture_tiny, 'JPEG', quality=70)),
        ('jpeg_rgb.jpg', components_rename(data_rgb)),
    )

    for name, data in cases:
        image = fixture_write(name, data)
        progressive = image.info.get('progressive')
        layers = getattr(image, 'layer', None)

        assert image.format == 'JPEG'
        assert image.size in sizes

        pixels_write(name, image.convert('RGB').tobytes())

        print(name, image.mode, image.size, len(data), progressive, layers)


def components_rename(data: bytes) -> bytes:
    assert data[2:4] == b'\xff\xe0'

    stream = bytearray(data)
    length = struct.unpack_from('>H', stream, 4)[0]
    offset = 2

    del stream[2:4 + length]

    for _ in range(segment_count_max):
        marker, length = struct.unpack_from('>xBH', stream, offset)

        if marker == marker_scan:
            break

        if marker == marker_frame:
            stream[offset + 10:offset + 19:3] = b'RGB'

        offset += 2 + length

    assert marker == marker_scan

    stream[offset + 5:offset + 11:2] = b'RGB'

    return bytes(stream)


def magick_encode(image: Image.Image, workspace: Path, options: tuple[str, ...]) -> bytes:
    assert image.mode == 'RGB'
    assert workspace.is_dir()
    assert len(options) % 2 == 0

    source = workspace / 'in.png'
    target = workspace / 'out.jpg'
    image.save(source)
    _ = subprocess.run(('magick', source, *options, target), check=True)

    return target.read_bytes()


if __name__ == '__main__':
    main()

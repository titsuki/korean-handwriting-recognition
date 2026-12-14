import io

import numpy as np
import pytest
from PIL import Image

from hangul_verifier.hangul import InputError, compose, decompose, normalize_expected
from hangul_verifier.images import decode_image, preprocess_image, resize_image


def test_unicode_roundtrip_and_normalization():
    for code in range(0xAC00, 0xD7A4):
        char = chr(code)
        assert compose(*decompose(char)) == char
    assert normalize_expected('가') == '가'
    assert decompose('가') == (0, 0, 0)
    assert decompose('힣') == (18, 20, 27)


@pytest.mark.parametrize('text', ['', ' 가', '가 ', '가나', 'ㄱ', 'A', '1', 'ᄀ'])
def test_invalid_expected_is_not_silently_corrected(text):
    with pytest.raises(InputError) as error:
        normalize_expected(text)
    assert error.value.code == 'invalid_expected_char'


def test_image_white_alpha_and_normalization():
    rgba = Image.new('RGBA', (16, 32), (0, 0, 0, 0))
    pixels = resize_image(rgba)
    assert pixels.shape == (64, 64)
    assert np.all(pixels == 255)
    assert preprocess_image(rgba).shape == (1, 64, 64)
    assert preprocess_image(rgba).min().item() == 1.0
    assert preprocess_image(Image.new('L', (64,64), 0)).max().item() == -1.0


def test_exif_orientation_is_applied():
    image = Image.new('L', (16,32), 255)
    image.paste(0,(0,0,16,8))
    image.getexif()[274] = 3
    result = resize_image(image)
    assert result[-1].mean() < result[0].mean()


def test_decode_valid_and_truncated_images():
    buf = io.BytesIO(); Image.new('L',(32,32),255).save(buf,format='PNG')
    assert decode_image(buf.getvalue()).size == (32,32)
    for raw in [b'not an image',buf.getvalue()[:30]]:
        with pytest.raises(InputError): decode_image(raw)
    gif = io.BytesIO();Image.new('L',(16,16)).save(gif,format='GIF')
    with pytest.raises(InputError) as error: decode_image(gif.getvalue())
    assert error.value.status == 415


import io

import pytest
import torch
from PIL import Image

from backend.ml.preprocessing.image_processor import preprocess_image


def create_test_image():
    image = Image.new("RGB", (100, 100), "white")

    pixels = image.load()

    for x in range(40, 60):
        for y in range(20, 80):
            pixels[x, y] = (0, 0, 0)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return buffer.getvalue()


def test_output_shape():
    result = preprocess_image(create_test_image())

    assert result.shape == (1, 1, 28, 28)


def test_output_type():
    result = preprocess_image(create_test_image())

    assert result.dtype == torch.float32


def test_output_range():
    result = preprocess_image(create_test_image())

    assert result.min() >= -1.0
    assert result.max() <= 1.0


def test_empty_image():
    image = Image.new("RGB", (100, 100), "white")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    with pytest.raises(ValueError, match="No digit detected"):
        preprocess_image(buffer.getvalue())

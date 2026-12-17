
import io

import torch
from PIL import Image, ImageOps


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    image = Image.open(io.BytesIO(image_bytes)).convert("L")

    image = ImageOps.invert(image)

    mask = image.point(lambda pixel: 255 if pixel > 30 else 0)
    bbox = mask.getbbox()

    if bbox is None:
        raise ValueError("No digit detected in image")

    image = image.crop(bbox)
    image.thumbnail((20, 20))

    canvas = Image.new("L", (28, 28), 0)

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    tensor = torch.tensor(
    list(canvas.get_flattened_data()),
    dtype=torch.float32
).reshape(1, 1, 28, 28) / 255.0

    tensor = (tensor - 0.5) / 0.5

    return tensor


from pathlib import Path

import torch
from PIL import Image, ImageDraw

from backend.app.services.model_service import ModelService
from backend.ml.preprocessing.image_processor import preprocess_image


BASE_DIR = Path(__file__).resolve().parents[1]
IMAGES_DIR = BASE_DIR / "experiments" / "test_images"
OUTPUT_PATH = BASE_DIR / "experiments" / "results" / "preprocessing_preview.png"

model = ModelService()

files = sorted(IMAGES_DIR.glob("digit_*.png"))

cell_width = 280
cell_height = 190

preview = Image.new(
    "RGB",
    (cell_width * 2, cell_height * len(files)),
    "white"
)

draw = ImageDraw.Draw(preview)

for index, file_path in enumerate(files):
    image_bytes = file_path.read_bytes()

    original = Image.open(file_path).convert("L")
    original.thumbnail((130, 130))

    tensor = preprocess_image(image_bytes)

    with torch.inference_mode():
        output = model.predict(tensor)
        probabilities = output.softmax(dim=1)

    prediction = probabilities.argmax(dim=1).item()
    confidence = probabilities[0, prediction].item()

    processed = tensor.squeeze().cpu()
    processed = ((processed * 0.5 + 0.5) * 255).clamp(0, 255)
    processed = processed.to(torch.uint8).numpy()

    processed_image = Image.fromarray(processed).resize(
        (130, 130),
        Image.Resampling.NEAREST
    )

    y = index * cell_height

    preview.paste(
        original.convert("RGB").resize((130, 130)),
        (10, y + 25)
    )

    preview.paste(
        processed_image.convert("RGB"),
        (cell_width + 10, y + 25)
    )

    draw.text((10, y + 5), file_path.name, fill="black")
    draw.text((cell_width + 10, y + 5), "Model input", fill="black")

    draw.text(
        (cell_width + 10, y + 160),
        f"Prediction: {prediction} | Confidence: {confidence:.2%}",
        fill="black"
    )

    print(
        f"{file_path.name}: "
        f"predicted={prediction}, "
        f"confidence={confidence:.2%}"
    )

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
preview.save(OUTPUT_PATH)

print(f"\nPreview saved to: {OUTPUT_PATH}")
print(f"Images processed: {len(files)}")
    
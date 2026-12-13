from pathlib import Path

import torch

from backend.ml.models.digit_classifier import DigitClassifier


BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_PATH = BASE_DIR / "backend" / "artifacts" / "digit_classifier.pth"


class ModelService:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = DigitClassifier().to(self.device)

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        self.model.eval()

    def predict(self, image: torch.Tensor) -> torch.Tensor:
        image = image.to(self.device)

        with torch.inference_mode():
            output = self.model(image)

        return output
    
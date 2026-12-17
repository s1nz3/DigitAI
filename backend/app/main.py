from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import UnidentifiedImageError

from backend.app.services.model_service import ModelService
from backend.ml.preprocessing.image_processor import preprocess_image


app = FastAPI(
    title="DigitAI API",
    description="Handwritten digit recognition API",
    version="1.0.0"
)

model_service = ModelService()


@app.get("/")
def root():
    return {
        "message": "DigitAI API is running",
        "status": "ok"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Empty image file"
        )

    try:
        image_tensor = preprocess_image(image_bytes)
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    output = model_service.predict(image_tensor)
    probabilities = output.softmax(dim=1)

    predicted_digit = probabilities.argmax(dim=1).item()
    confidence = probabilities[0, predicted_digit].item()

    return {
        "prediction": predicted_digit,
        "confidence": round(confidence, 4)
    }
import io

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app


client = TestClient(app)


def create_blank_image():
    image = Image.new("RGB", (100, 100), "white")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return buffer.getvalue()


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_without_file():
    response = client.post("/predict")

    assert response.status_code == 422


def test_predict_without_digit():
    response = client.post(
        "/predict",
        files={
            "file": (
                "blank.png",
                create_blank_image(),
                "image/png"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "No digit detected in image"
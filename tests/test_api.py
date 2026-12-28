import io
import os
import base64

import pytest

from PIL import Image

from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:

        yield test_client


@pytest.fixture(scope="module")
def sample_image():

    image = Image.new(
        "RGB",
        (224, 224),
        color=(180, 130, 110)
    )

    buffer = io.BytesIO()

    image.save(buffer, format="PNG")

    return buffer.getvalue()


@pytest.fixture(scope="module")
def prediction(client, sample_image):

    response = client.post(
        "/predict",
        files={
            "file": (
                "sample.png",
                sample_image,
                "image/png"
            )
        }
    )

    assert response.status_code == 200

    return response.json()


def test_root(client):

    response = client.get("/")

    assert response.status_code == 200


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["num_classes"] == 7


def test_prediction(prediction):

    assert prediction["predicted_class"] in {
        "akiec", "bcc", "bkl", "df",
        "mel", "nv", "vasc"
    }


def test_class_probabilities(prediction):

    probabilities = prediction[
        "class_probabilities"
    ]

    assert set(probabilities) == {
        "akiec", "bcc", "bkl", "df",
        "mel", "nv", "vasc"
    }

    assert len(probabilities) == 7

    assert all(
        0 <= p <= 1
        for p in probabilities.values()
    )

    assert sum(probabilities.values()) == (
        pytest.approx(1.0, abs=1e-6)
    )


def test_top_class(prediction):

    probabilities = prediction[
        "class_probabilities"
    ]

    assert prediction["predicted_class"] == max(
        probabilities,
        key=probabilities.get
    )


def test_calibration(prediction):

    assert prediction["calibration"][
        "method"
    ] == "Temperature Scaling"

    assert prediction["calibration"][
        "temperature"
    ] > 0


def test_melanoma_threshold(prediction):

    expected = (
        prediction["melanoma_probability"]
        >= prediction["melanoma_threshold"]
    )

    assert prediction[
        "melanoma_threshold_exceeded"
    ] == expected


def test_gradcam(prediction):

    gradcam = prediction["gradcam"]

    assert gradcam["format"] == "png"

    assert gradcam["encoding"] == "base64"

    assert gradcam["target_class"] == (
        prediction["predicted_class"]
    )

    image_bytes = base64.b64decode(
        gradcam["image_base64"],
        validate=True
    )

    with Image.open(
        io.BytesIO(image_bytes)
    ) as image:

        assert image.format == "PNG"

        assert image.size == (224, 224)

        image.verify()


def test_disclaimer(prediction):

    assert "not a diagnostic tool" in (
        prediction["disclaimer"].lower()
    )


def test_inference_time(prediction):

    assert prediction["inference_time_ms"] >= 0


def test_invalid_image(client):

    response = client.post(
        "/predict",
        files={
            "file": (
                "invalid.jpg",
                b"invalid image",
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 400


def test_unsupported_file(client):

    response = client.post(
        "/predict",
        files={
            "file": (
                "test.txt",
                b"test",
                "text/plain"
            )
        }
    )

    assert response.status_code == 415


def test_empty_file(client):

    response = client.post(
        "/predict",
        files={
            "file": (
                "empty.jpg",
                b"",
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 400


def test_missing_file(client):

    response = client.post("/predict")

    assert response.status_code == 422


def test_large_file(client):

    response = client.post(
        "/predict",
        files={
            "file": (
                "large.jpg",
                b"x" * (10 * 1024 * 1024 + 1),
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 413


def test_swagger(client):

    response = client.get("/docs")

    assert response.status_code == 200

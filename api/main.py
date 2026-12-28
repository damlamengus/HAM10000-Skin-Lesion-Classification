import os
import io
import json
import time
import base64
import hashlib
import threading

from pathlib import Path

import numpy as np

import torch
import torch.nn as nn

from PIL import Image, UnidentifiedImageError

from torchvision import transforms
from torchvision.models import resnet18

from matplotlib import colormaps

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from starlette.concurrency import run_in_threadpool


# Model klasoru
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = Path(
    os.getenv(
        "MODEL_DIR",
        str(BASE_DIR / "model")
    )
)

CONFIG_PATH = MODEL_DIR / "model_config.json"


# Model konfigurasyonu
with open(
    CONFIG_PATH,
    "r",
    encoding="utf-8"
) as file:

    config = json.load(file)


CLASS_NAMES = config["class_names"]

NUM_CLASSES = config["num_classes"]

IMAGE_SIZE = config["image_size"]

TEMPERATURE = config["temperature"]

MELANOMA_THRESHOLD = config["melanoma_threshold"]

MEL_IDX = config["class_to_idx"]["mel"]

MAX_FILE_SIZE = 10 * 1024 * 1024

Image.MAX_IMAGE_PIXELS = 20_000_000

DEVICE = torch.device("cpu")

MODEL_LOCK = threading.Lock()


# Model agirliklarinin butunluk kontrolu
weights_path = MODEL_DIR / config["weights_file"]

with open(weights_path, "rb") as file:

    actual_hash = hashlib.sha256(
        file.read()
    ).hexdigest()

if actual_hash != config["weights_sha256"]:

    raise RuntimeError(
        "Model weights checksum mismatch."
    )


# Model mimarisi
model = resnet18(weights=None)

model.fc = nn.Sequential(

    nn.Dropout(config["dropout"]),

    nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )
)

model.load_state_dict(

    torch.load(
        weights_path,
        map_location=DEVICE,
        weights_only=True
    )
)

model.to(DEVICE)
model.eval()


# Goruntu on isleme
image_transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        mean=config["mean"],
        std=config["std"]
    )
])


# FastAPI uygulamasi
app = FastAPI(

    title="HAM10000 Skin Lesion Classification API",

    description=(
        "Research and education service for "
        "dermatoscopic image classification. "
        "This service is not a diagnostic tool."
    ),

    version=config["model_version"]
)


# Grad-CAM fonksiyonu
def generate_gradcam(
    image_tensor,
    original_image,
    target_class
):

    activations = {}
    gradients = {}

    def save_gradient(gradient):

        gradients["value"] = gradient.detach()

    def forward_hook(module, inputs, output):

        activations["value"] = output.detach()

        output.register_hook(save_gradient)

    handle = model.layer4[-1].register_forward_hook(
        forward_hook
    )

    try:

        model.zero_grad(set_to_none=True)

        with torch.enable_grad():

            logits = model(image_tensor)

            score = logits[0, target_class]

            score.backward()

        weights = gradients["value"].mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (
            weights * activations["value"]
        ).sum(dim=1)

        cam = torch.relu(cam)

        cam = cam.squeeze(0).cpu().numpy()

        cam = cam - cam.min()

        if cam.max() > 0:

            cam = cam / cam.max()

        cam_image = Image.fromarray(

            (cam * 255).astype(np.uint8)

        ).resize(

            (IMAGE_SIZE, IMAGE_SIZE),

            Image.Resampling.BILINEAR
        )

        heatmap = np.asarray(
            cam_image,
            dtype=np.float32
        ) / 255.0

        colored_heatmap = colormaps["jet"](
            heatmap
        )[:, :, :3]

        original_array = np.asarray(
            original_image,
            dtype=np.float32
        ) / 255.0

        overlay = np.clip(

            0.55 * original_array

            + 0.45 * colored_heatmap,

            0,
            1
        )

        overlay_image = Image.fromarray(
            (overlay * 255).astype(np.uint8)
        )

        buffer = io.BytesIO()

        overlay_image.save(
            buffer,
            format="PNG"
        )

        return base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

    finally:

        handle.remove()

        model.zero_grad(set_to_none=True)


# Tahmin fonksiyonu
def predict_image(image):

    start_time = time.perf_counter()

    # Egitim ile uyumlu yeniden boyutlandirma
    image = image.convert("RGB").resize(

        (IMAGE_SIZE, IMAGE_SIZE),

        Image.Resampling.LANCZOS
    )

    image_tensor = image_transform(
        image
    ).unsqueeze(0).to(DEVICE)

    # Es zamanli isteklerde Grad-CAM hook guvenligi
    with MODEL_LOCK:

        with torch.inference_mode():

            logits = model(image_tensor)

            probabilities = torch.softmax(

                logits / TEMPERATURE,

                dim=1

            )[0].cpu().numpy()

        predicted_idx = int(
            np.argmax(probabilities)
        )

        predicted_class = CLASS_NAMES[
            predicted_idx
        ]

        melanoma_probability = float(
            probabilities[MEL_IDX]
        )

        # Grad-CAM
        gradcam_base64 = generate_gradcam(

            image_tensor,

            image,

            predicted_idx
        )

    elapsed_ms = (

        time.perf_counter() - start_time

    ) * 1000

    return {

        "model": config["model_name"],

        "model_version": config["model_version"],

        "predicted_class": predicted_class,

        "predicted_class_description":
            config["class_descriptions"][
                predicted_class
            ],

        "confidence": float(
            probabilities[predicted_idx]
        ),

        "class_probabilities": {

            class_name: float(probabilities[i])

            for i, class_name in enumerate(
                CLASS_NAMES
            )
        },

        "melanoma_probability":
            melanoma_probability,

        "melanoma_threshold":
            MELANOMA_THRESHOLD,

        "melanoma_threshold_exceeded":
            melanoma_probability >= MELANOMA_THRESHOLD,

        "calibration": {

            "method": "Temperature Scaling",

            "temperature": TEMPERATURE
        },

        "gradcam": {

            "format": "png",

            "encoding": "base64",

            "target_class": predicted_class,

            "image_base64": gradcam_base64
        },

        "inference_time_ms": round(
            elapsed_ms, 2
        ),

        "disclaimer": config["disclaimer"]
    }


# Ana endpoint
@app.get("/")
def root():

    return {

        "service": "HAM10000 Classification API",

        "version": config["model_version"],

        "documentation": "/docs",

        "health": "/health",

        "prediction": "/predict",

        "disclaimer": config["disclaimer"]
    }


# Health endpoint
@app.get("/health")
def health():

    return {

        "status": "healthy",

        "model_loaded": True,

        "model": config["model_name"],

        "model_version": config["model_version"],

        "device": str(DEVICE),

        "num_classes": NUM_CLASSES
    }


# Prediction endpoint
@app.post("/predict")
async def predict(

    file: UploadFile = File(...)
):

    allowed_types = {

        "image/jpeg",

        "image/png",

        "image/webp"
    }

    try:

        if file.content_type not in allowed_types:

            raise HTTPException(

                status_code=415,

                detail="Unsupported image format."
            )

        contents = await file.read(
            MAX_FILE_SIZE + 1
        )

        if len(contents) > MAX_FILE_SIZE:

            raise HTTPException(

                status_code=413,

                detail="Maximum file size is 10 MB."
            )

        if not contents:

            raise HTTPException(

                status_code=400,

                detail="Empty image file."
            )

        try:

            with Image.open(
                io.BytesIO(contents)
            ) as uploaded_image:

                if uploaded_image.format not in {
                    "JPEG", "PNG", "WEBP"
                }:

                    raise ValueError(
                        "Unsupported image format."
                    )

                if (
                    uploaded_image.width
                    * uploaded_image.height
                    > Image.MAX_IMAGE_PIXELS
                ):

                    raise ValueError(
                        "Image dimensions too large."
                    )

                image = uploaded_image.convert("RGB")

        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Image.DecompressionBombError
        ):

            raise HTTPException(

                status_code=400,

                detail="Invalid image file."
            )

        result = await run_in_threadpool(
            predict_image,
            image
        )

        return result

    finally:

        await file.close()

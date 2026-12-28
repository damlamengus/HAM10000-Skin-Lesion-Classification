import json
import hashlib
import urllib.request

from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parent

CONFIG_PATH = MODEL_DIR / "model_config.json"

with open(
    CONFIG_PATH,
    "r",
    encoding="utf-8"
) as file:

    config = json.load(file)


MODEL_URL = (
    "https://github.com/damlamengus/"
    "HAM10000-Skin-Lesion-Classification/"
    "releases/download/v1.0.0/"
    "resnet18_weights.pth"
)

WEIGHTS_PATH = MODEL_DIR / config["weights_file"]

EXPECTED_HASH = config["weights_sha256"]


def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


def download_model():

    if WEIGHTS_PATH.exists():

        if calculate_sha256(
            WEIGHTS_PATH
        ) == EXPECTED_HASH:

            print("Model already exists.")
            print("SHA256 verification successful.")

            return

    temp_path = WEIGHTS_PATH.with_suffix(".tmp")

    print("Downloading model weights...")

    try:

        with urllib.request.urlopen(
            MODEL_URL,
            timeout=120
        ) as response:

            with open(temp_path, "wb") as file:

                while True:

                    chunk = response.read(
                        1024 * 1024
                    )

                    if not chunk:
                        break

                    file.write(chunk)

        if calculate_sha256(
            temp_path
        ) != EXPECTED_HASH:

            raise RuntimeError(
                "Model SHA256 mismatch."
            )

        temp_path.replace(WEIGHTS_PATH)

        print("Model downloaded successfully.")

        print("SHA256 verification successful.")

    finally:

        if temp_path.exists():

            temp_path.unlink()


if __name__ == "__main__":

    download_model()

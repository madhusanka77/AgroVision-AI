import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
import numpy as np
import json

from pathlib import Path
from functools import lru_cache
from PIL import Image, ImageOps


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "agrovision_final.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

IMG_SIZE = (224, 224)


@lru_cache(maxsize=1)
def load_model():

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


@lru_cache(maxsize=1)
def load_class_names():

    with open(CLASS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_metadata():

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def format_class_name(name):

    return (
        name.replace("Pepper,_bell", "Bell Pepper")
        .replace("___", " - ")
        .replace("_", " ")
        .title()
    )


def preprocess_image(image):

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    image = image.resize(
        IMG_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    input_tensor = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array, input_tensor


def predict_disease(image):

    model = load_model()
    class_names = load_class_names()

    image_array, input_tensor = preprocess_image(image)

    probabilities = model(
        input_tensor,
        training=False
    ).numpy()[0]

    if len(probabilities) != len(class_names):
        raise ValueError("Model output mismatch.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid model probabilities.")

    class_index = int(np.argmax(probabilities))

    confidence = float(
        probabilities[class_index]
    ) * 100

    top_indices = np.argsort(
        probabilities
    )[::-1][:3]

    top_predictions = [
        {
            "Disease": format_class_name(
                class_names[index]
            ),
            "Confidence": float(
                probabilities[index] * 100
            )
        }
        for index in top_indices
    ]

    return {
        "class_index": class_index,
        "class_name": class_names[class_index],
        "disease": format_class_name(
            class_names[class_index]
        ),
        "confidence": confidence,
        "probabilities": probabilities,
        "top_predictions": top_predictions,
        "image": image_array.astype(np.uint8)
    }
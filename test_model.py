import os

# Reduce TensorFlow log messages
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

print("=" * 60, flush=True)
print("AGROVISION AI - MODEL INFERENCE TEST", flush=True)
print("=" * 60, flush=True)

print("\n[1/6] Initializing TensorFlow...", flush=True)

import tensorflow as tf
import numpy as np
import json
import time

from pathlib import Path
from PIL import Image

print("TensorFlow initialized successfully!", flush=True)
print("TensorFlow Version:", tf.__version__, flush=True)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "agrovision_final.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"
SAMPLE_DIR = BASE_DIR / "sample_images"

print("\n[2/6] Checking project files...", flush=True)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not CLASS_PATH.exists():
    raise FileNotFoundError(f"Class names not found: {CLASS_PATH}")

if not SAMPLE_DIR.exists():
    raise FileNotFoundError(f"Sample folder not found: {SAMPLE_DIR}")

print("Model file: FOUND")
print("Class names file: FOUND")
print("Sample images folder: FOUND")


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

print("\n[3/6] Loading trained EfficientNetB0 model...", flush=True)

load_start = time.perf_counter()

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

load_time = time.perf_counter() - load_start

print("Model loaded successfully!", flush=True)
print("Model loading time:", round(load_time, 2), "seconds")
print("Input Shape:", model.input_shape)
print("Output Shape:", model.output_shape)


# ==========================================
# 3. LOAD CLASS NAMES
# ==========================================

with open(CLASS_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

print("Number of Classes:", len(class_names))

assert model.output_shape[-1] == len(class_names), \
    "Model output and class names do not match!"


# ==========================================
# 4. PREPARE SAMPLE IMAGE
# ==========================================

print("\n[4/6] Preparing sample leaf image...", flush=True)

sample_images = sorted(SAMPLE_DIR.glob("*.jpg"))

if not sample_images:
    raise FileNotFoundError("No sample JPG images found!")

sample_path = sample_images[0]

print("Selected image:", sample_path.name)

image = Image.open(sample_path).convert("RGB")

image = image.resize(
    (224, 224),
    Image.Resampling.BILINEAR
)

image_array = np.array(
    image,
    dtype=np.float32
)

image_array = np.expand_dims(
    image_array,
    axis=0
)

print("Image preprocessing completed!")
print("Image shape:", image_array.shape)


# ==========================================
# 5. MAKE PREDICTION
# ==========================================

print("\n[5/6] Running AI prediction...", flush=True)

prediction_start = time.perf_counter()

predictions = model(
    image_array,
    training=False
).numpy()[0]

prediction_time = time.perf_counter() - prediction_start

assert len(predictions) == len(class_names)
assert np.isfinite(predictions).all()
assert np.isclose(predictions.sum(), 1.0, atol=1e-5)

class_index = int(np.argmax(predictions))

predicted_class = class_names[class_index]

confidence = float(predictions[class_index]) * 100

actual_class = sample_path.stem

print("Prediction completed successfully!", flush=True)


# ==========================================
# 6. DISPLAY FINAL RESULTS
# ==========================================

print("\n[6/6] Generating prediction results...", flush=True)

print("\n" + "=" * 60)
print("AGROVISION AI - PREDICTION RESULTS")
print("=" * 60)

print("Model             : EfficientNetB0")
print("Actual Class      :", actual_class)
print("Predicted Class   :", predicted_class)
print(f"Confidence        : {confidence:.2f}%")
print(f"Prediction Time   : {prediction_time:.4f} seconds")

if actual_class == predicted_class:
    print("Prediction Status : CORRECT")
else:
    print("Prediction Status : INCORRECT")


# ==========================================
# 7. TOP 3 PREDICTIONS
# ==========================================

print("\nTop 3 Predictions:")
print("-" * 60)

top_indices = np.argsort(predictions)[::-1][:3]

for rank, index in enumerate(top_indices, start=1):

    name = class_names[index]
    probability = predictions[index] * 100

    print(f"{rank}. {name}: {probability:.2f}%")

print("\n" + "=" * 60)
print("MODEL INFERENCE TEST COMPLETED SUCCESSFULLY!")
print("=" * 60)
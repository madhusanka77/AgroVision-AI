import numpy as np
import tensorflow as tf

from matplotlib import colormaps

from utils.prediction import (
    load_model,
    preprocess_image
)


def generate_gradcam(image, class_index=None):

    model = load_model()

    image_array, input_tensor = preprocess_image(
        image
    )

    input_tensor = tf.convert_to_tensor(
        input_tensor,
        dtype=tf.float32
    )

    feature_base = model.get_layer(
        "efficientnetb0"
    )

    pooling_layer = model.get_layer(
        "global_pooling"
    )

    prediction_layer = model.get_layer(
        "predictions"
    )

    # Apply preprocessing layers
    x = input_tensor

    for layer in model.layers:

        if layer is feature_base:
            break

        if isinstance(
            layer,
            tf.keras.layers.InputLayer
        ):
            continue

        if isinstance(layer, tf.keras.Sequential):
            x = layer(x, training=False)
        else:
            x = layer(x)

    feature_maps = feature_base(
        x,
        training=False
    )

    # Calculate gradients
    with tf.GradientTape() as tape:

        tape.watch(feature_maps)

        pooled = pooling_layer(feature_maps)

        logits = (
            tf.matmul(
                pooled,
                prediction_layer.kernel
            )
            + prediction_layer.bias
        )

        if class_index is None:

            class_index = int(
                tf.argmax(logits[0]).numpy()
            )

        class_score = logits[:, class_index]

    gradients = tape.gradient(
        class_score,
        feature_maps
    )

    if gradients is None:
        raise RuntimeError(
            "Unable to calculate Grad-CAM gradients."
        )

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    heatmap = tf.reduce_sum(
        feature_maps[0] * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(heatmap)
    )

    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        (224, 224)
    )

    heatmap = tf.squeeze(
        heatmap
    ).numpy()

    return heatmap


def create_overlay(image, heatmap, alpha=0.45):

    original = image.astype(np.float32) / 255.0

    heatmap = np.clip(heatmap, 0, 1)

    colored_heatmap = colormaps["jet"](
        heatmap
    )[:, :, :3]

    transparency = (
        heatmap[..., np.newaxis] * alpha
    )

    overlay = (
        original * (1 - transparency)
        + colored_heatmap * transparency
    )

    return np.clip(
        overlay * 255,
        0,
        255
    ).astype(np.uint8)


def colorize_heatmap(heatmap):

    return (
        colormaps["jet"](heatmap)[:, :, :3] * 255
    ).astype(np.uint8)
"""
NeuroMap1 - Classification Preprocessing Module

Reusable image preprocessing and TensorFlow
dataset utilities for MobileNet classification.
"""

import numpy as np
import tensorflow as tf

from tensorflow.keras import layers

from tensorflow.keras.applications.mobilenet import (
    preprocess_input
)


SEED = 42

IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3

BATCH_SIZE = 32

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "no_tumor",
    "pituitary"
]

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

AUTOTUNE = tf.data.AUTOTUNE


def load_and_resize_image(file_path):
    """Load JPEG image and resize with padding."""

    image = tf.io.read_file(file_path)

    image = tf.io.decode_jpeg(
        image,
        channels=IMG_CHANNELS
    )

    image = tf.cast(image, tf.float32)

    image = tf.image.resize_with_pad(
        image,
        target_height=IMG_HEIGHT,
        target_width=IMG_WIDTH,
        method="bilinear",
        antialias=True
    )

    image = tf.clip_by_value(
        image, 0.0, 255.0
    )

    return tf.ensure_shape(
        image,
        [IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS]
    )


def normalize_image(image):
    """Apply MobileNet normalization."""

    image = tf.cast(image, tf.float32)

    return preprocess_input(image)


def create_augmentation_pipeline(seed=SEED):
    """Create conservative training augmentation."""

    return tf.keras.Sequential(
        [
            layers.RandomRotation(
                factor=0.025,
                fill_mode="constant",
                fill_value=0.0,
                interpolation="bilinear",
                seed=seed
            ),

            layers.RandomTranslation(
                height_factor=0.05,
                width_factor=0.05,
                fill_mode="constant",
                fill_value=0.0,
                interpolation="bilinear",
                seed=seed + 1
            ),

            layers.RandomZoom(
                height_factor=(-0.05, 0.05),
                width_factor=(-0.05, 0.05),
                fill_mode="constant",
                fill_value=0.0,
                interpolation="bilinear",
                seed=seed + 2
            ),

            layers.RandomContrast(
                factor=0.10,
                seed=seed + 3
            )
        ],

        name="neuromap1_data_augmentation"
    )


def load_image_and_label(file_path, label):
    """Load image and corresponding integer label."""

    image = load_and_resize_image(file_path)

    label = tf.cast(label, tf.int32)

    return image, label


def preprocess_evaluation_batch(images, labels):
    """Normalize evaluation images without augmentation."""

    return normalize_image(images), labels


def create_tf_dataset(
    dataframe,
    training=False,
    batch_size=BATCH_SIZE,
    seed=SEED
):
    """Build TensorFlow classification dataset."""

    file_paths = dataframe[
        "file_path"
    ].astype(str).tolist()

    labels = dataframe[
        "class_index"
    ].astype(np.int32).to_numpy()

    dataset = tf.data.Dataset.from_tensor_slices(
        (file_paths, labels)
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=seed,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_image_and_label,
        num_parallel_calls=AUTOTUNE,
        deterministic=True
    )

    dataset = dataset.batch(
        batch_size,
        drop_remainder=False
    )

    if training:

        augmentation = create_augmentation_pipeline(
            seed
        )

        def preprocess_training_batch(images, labels):

            images = augmentation(
                images,
                training=True
            )

            images = tf.clip_by_value(
                images, 0.0, 255.0
            )

            images = normalize_image(images)

            return images, labels

        dataset = dataset.map(
            preprocess_training_batch,
            num_parallel_calls=1
        )

    else:

        dataset = dataset.map(
            preprocess_evaluation_batch,
            num_parallel_calls=AUTOTUNE,
            deterministic=True
        )

    return dataset.prefetch(AUTOTUNE)


def preprocess_single_image(file_path):
    """Prepare one JPEG image for MobileNet inference."""

    image = load_and_resize_image(file_path)

    image = normalize_image(image)

    return tf.expand_dims(image, axis=0)

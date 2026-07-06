import argparse
import math
import os
from pathlib import Path

import tensorflow as tf


IMAGE_SIZE = (224, 224)
AUTOTUNE = tf.data.AUTOTUNE


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a pulmonary disease classifier from an image dataset."
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Path to dataset root with one subfolder per class.",
    )
    parser.add_argument(
        "--output",
        default="trained_pulmonary_model.keras",
        help="Where to save the trained Keras model.",
    )
    parser.add_argument("--epochs-head", type=int, default=5)
    parser.add_argument("--epochs-finetune", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate-head", type=float, default=1e-3)
    parser.add_argument("--learning-rate-finetune", type=float, default=1e-5)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def validate_dataset(data_dir: Path):
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    class_dirs = sorted([path for path in data_dir.iterdir() if path.is_dir()])
    if len(class_dirs) < 2:
        raise ValueError("Dataset must contain at least 2 class folders.")

    image_count = 0
    class_counts = {}
    valid_suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

    for class_dir in class_dirs:
        count = sum(
            1 for file_path in class_dir.rglob("*")
            if file_path.is_file() and file_path.suffix.lower() in valid_suffixes
        )
        class_counts[class_dir.name] = count
        image_count += count

    if image_count == 0:
        raise ValueError("No training images were found in the dataset directory.")

    print("Dataset summary:")
    for class_name, count in class_counts.items():
        print(f"  - {class_name}: {count} images")
    print(f"  Total images: {image_count}")

    return class_counts


def build_datasets(data_dir: Path, batch_size: int, validation_split: float, seed: int):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=validation_split,
        subset="training",
        seed=seed,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=validation_split,
        subset="validation",
        seed=seed,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
    )

    class_names = train_ds.class_names
    print(f"Classes: {class_names}")

    normalization = tf.keras.layers.Rescaling(1.0 / 255.0)

    train_ds = train_ds.map(
        lambda x, y: (normalization(x), y), num_parallel_calls=AUTOTUNE
    ).prefetch(AUTOTUNE)
    val_ds = val_ds.map(
        lambda x, y: (normalization(x), y), num_parallel_calls=AUTOTUNE
    ).prefetch(AUTOTUNE)

    return train_ds, val_ds, class_names


def compute_class_weights(class_counts, class_names):
    total = sum(class_counts[name] for name in class_names)
    num_classes = len(class_names)
    weights = {}

    for index, class_name in enumerate(class_names):
        count = class_counts[class_name]
        weights[index] = total / (num_classes * max(count, 1))

    print(f"Class weights: {weights}")
    return weights


def build_model(num_classes: int):
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )

    base_model = tf.keras.applications.DenseNet121(
        include_top=False,
        weights="imagenet",
        input_shape=IMAGE_SIZE + (3,),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,))
    x = data_augmentation(inputs)
    x = tf.keras.applications.densenet.preprocess_input(x * 255.0)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    return model, base_model


def compile_model(model, learning_rate: float):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc", multi_label=True),
        ],
    )


def train(model, train_ds, val_ds, class_weights, epochs, callbacks):
    return model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )


def main():
    args = parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    class_counts = validate_dataset(data_dir)
    train_ds, val_ds, class_names = build_datasets(
        data_dir, args.batch_size, args.validation_split, args.seed
    )
    class_weights = compute_class_weights(class_counts, class_names)

    model, base_model = build_model(len(class_names))
    compile_model(model, args.learning_rate_head)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_path),
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    print("\nPhase 1: training classification head")
    train(
        model,
        train_ds,
        val_ds,
        class_weights,
        args.epochs_head,
        callbacks,
    )

    print("\nPhase 2: fine-tuning DenseNet backbone")
    base_model.trainable = True
    for layer in base_model.layers[:-40]:
        layer.trainable = False

    compile_model(model, args.learning_rate_finetune)
    train(
        model,
        train_ds,
        val_ds,
        class_weights,
        args.epochs_finetune,
        callbacks,
    )

    print(f"\nTraining complete. Best model saved to: {output_path}")
    print(f"Detected class order: {class_names}")


if __name__ == "__main__":
    main()

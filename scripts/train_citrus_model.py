"""Train an experimental, tree-grouped citrus visual-category baseline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


# Fixed tree-level groups keep images from the same tree out of multiple splits.
# The test set contains only three trees, so its metrics are a small pilot estimate.
TREE_SPLITS = {
    "train": {"T01", "T02", "T04", "T08", "T10", "T11", "T12", "T13"},
    "validation": {"T03", "T07", "T09"},
    "test": {"T05", "T06", "T14"},
}


def read_manifest(manifest_path: Path, image_root: Path):
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No rows in {manifest_path}")

    classes = sorted({row["Class"] for row in rows})
    labels = {name: index for index, name in enumerate(classes)}
    split_rows = {split: [] for split in TREE_SPLITS}
    unknown_trees = set()

    for row in rows:
        split = next((name for name, trees in TREE_SPLITS.items() if row["Tree_ID"] in trees), None)
        if split is None:
            unknown_trees.add(row["Tree_ID"])
            continue
        image_path = image_root / row["Archive_Relative_Path"]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        split_rows[split].append((str(image_path), labels[row["Class"]]))

    if unknown_trees:
        raise ValueError(f"Tree IDs have no explicit split: {sorted(unknown_trees)}")
    for split, records in split_rows.items():
        present = {classes[label] for _, label in records}
        missing_classes = sorted(set(classes) - present)
        if missing_classes:
            raise ValueError(f"{split} does not contain all classes: {missing_classes}")

    return classes, split_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/morocco_citrus_manifest.csv"))
    parser.add_argument("--image-root", type=Path, default=Path("data/raw/unpacked"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/morocco-citrus-visual-v1"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    import numpy as np
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    classes, split_rows = read_manifest(args.manifest, args.image_root)
    image_size = (224, 224)

    def make_dataset(records, training=False):
        paths = [path for path, _ in records]
        labels = [label for _, label in records]
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
        if training:
            dataset = dataset.shuffle(len(records), seed=42, reshuffle_each_iteration=True)

        def load_image(path, label):
            image_bytes = tf.io.read_file(path)
            image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
            image.set_shape([None, None, 3])
            image = tf.image.resize(image, image_size)
            return image, label

        return dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    train_ds = make_dataset(split_rows["train"], training=True)
    validation_ds = make_dataset(split_rows["validation"])
    test_ds = make_dataset(split_rows["test"])

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.1),
    ], name="augmentation")
    backbone = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(*image_size, 3),
    )
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(*image_size, 3), name="leaf_image")
    images = augmentation(inputs)
    images = tf.keras.applications.mobilenet_v2.preprocess_input(images)
    features = backbone(images, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.25)(features)
    outputs = tf.keras.layers.Dense(len(classes), activation="softmax", name="visual_category")(features)
    model = tf.keras.Model(inputs, outputs, name="morocco_citrus_visual_categories")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    args.output.mkdir(parents=True, exist_ok=True)
    best_model_path = args.output / "best.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(best_model_path, monitor="val_loss", save_best_only=True),
    ]
    model.fit(train_ds, validation_data=validation_ds, epochs=args.epochs, callbacks=callbacks)
    model = tf.keras.models.load_model(best_model_path)

    probabilities = model.predict(test_ds, verbose=0)
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    y_pred = probabilities.argmax(axis=1)
    confusion = tf.math.confusion_matrix(y_true, y_pred, num_classes=len(classes)).numpy()
    train_counts = np.bincount(
        [label for _, label in split_rows["train"]], minlength=len(classes)
    )
    majority_class_index = int(train_counts.argmax())
    majority_baseline_accuracy = float((y_true == majority_class_index).mean())
    per_class = {}
    for index, name in enumerate(classes):
        true_positive = int(confusion[index, index])
        precision = true_positive / max(int(confusion[:, index].sum()), 1)
        recall = true_positive / max(int(confusion[index, :].sum()), 1)
        per_class[name] = {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-12)}

    report = {
        "model_name": model.name,
        "purpose": "experimental visual-category baseline; not a verified disease diagnosis",
        "classes": classes,
        "image_size": list(image_size),
        "split_tree_ids": {name: sorted(trees) for name, trees in TREE_SPLITS.items()},
        "split_image_counts": {name: len(records) for name, records in split_rows.items()},
        "test_accuracy": float((y_true == y_pred).mean()),
        "majority_class_baseline": {
            "class": classes[majority_class_index],
            "training_class_counts": {
                classes[index]: int(count) for index, count in enumerate(train_counts)
            },
            "test_accuracy": majority_baseline_accuracy,
            "test_correct": int((y_true == majority_class_index).sum()),
            "test_total": int(len(y_true)),
        },
        "macro_f1": float(np.mean([values["f1"] for values in per_class.values()])),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }
    (args.output / "class_names.json").write_text(json.dumps(classes, indent=2) + "\n", encoding="utf-8")
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    model.save(args.output / "model.keras")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

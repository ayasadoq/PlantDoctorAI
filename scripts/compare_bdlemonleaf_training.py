"""Compare Morocco-only vs small BDLemonLeaf supplement on fixed Morocco trees.

Both candidates start from the existing Morocco citrus checkpoint, use equal
optimizer steps, and are evaluated only on the existing untouched Morocco
tree split. Bangladesh labels are tentative; this is research, not diagnosis
validation or approval for farmer use.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from train_citrus_model import TREE_SPLITS, read_manifest


BD_MAP = {"Healthy": "Apparently_Healthy", "Greening": "Greening-like_Symptoms"}


def load_rgb(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    return tf.image.resize(image, (224, 224)), label


def metrics(model: tf.keras.Model, dataset: tf.data.Dataset, classes: list[str]) -> dict:
    probabilities = model.predict(dataset, verbose=0)
    y_true = np.concatenate([labels.numpy() for _, labels in dataset])
    y_pred = probabilities.argmax(axis=1)
    matrix = tf.math.confusion_matrix(y_true, y_pred, num_classes=len(classes)).numpy()
    per_class = {}
    for i, name in enumerate(classes):
        tp = int(matrix[i, i])
        precision = tp / max(int(matrix[:, i].sum()), 1)
        recall = tp / max(int(matrix[i, :].sum()), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1}
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "count": int(len(y_true)),
    }


def make_dataset(paths: list[str], labels: list[int], batch_size: int, *, training: bool, repeat: bool = False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(load_rgb, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)
    if repeat:
        ds = ds.repeat()
    return ds.prefetch(tf.data.AUTOTUNE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--morocco-manifest", type=Path, default=Path("data/processed/morocco_citrus_manifest.csv"))
    parser.add_argument("--morocco-root", type=Path, default=Path("data/raw/unpacked"))
    parser.add_argument("--bd-manifest", type=Path, default=Path("data/processed/bdlemonleaf_v5_manifest.csv"))
    parser.add_argument("--bd-root", type=Path, default=Path("data/raw/bdlemonleaf_v5"))
    parser.add_argument("--initial-model", type=Path, default=Path("artifacts/morocco-citrus-visual-v1/best.keras"))
    parser.add_argument("--class-names", type=Path, default=Path("artifacts/morocco-citrus-visual-v1/class_names.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/morocco-citrus-bd-supplement-v1"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(2026)
    classes, splits = read_manifest(args.morocco_manifest, args.morocco_root)
    class_index = {name: idx for idx, name in enumerate(classes)}
    names_from_file = json.loads(args.class_names.read_text(encoding="utf-8"))
    if classes != names_from_file:
        raise ValueError("Morocco manifest class order differs from checkpoint class names")

    train_paths = [p for p, _ in splits["train"]]
    train_labels = [int(y) for _, y in splits["train"]]
    test_paths = [p for p, _ in splits["test"]]
    test_labels = [int(y) for _, y in splits["test"]]
    val_paths = [p for p, _ in splits["validation"]]
    val_labels = [int(y) for _, y in splits["validation"]]
    test_ds = make_dataset(test_paths, test_labels, args.batch_size, training=False)
    val_ds = make_dataset(val_paths, val_labels, args.batch_size, training=False)

    bd_rows_by_label: dict[str, list[dict[str, str]]] = {key: [] for key in BD_MAP}
    with args.bd_manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["source_label"] in bd_rows_by_label:
                bd_rows_by_label[row["source_label"]].append(row)
    train_counts = {name: train_labels.count(class_index[name]) for name in classes}
    rng = np.random.default_rng(2026)
    supplement_paths: list[str] = []
    supplement_labels: list[int] = []
    supplement_counts: dict[str, int] = {}
    for source_label, target_label in BD_MAP.items():
        # Add half as many source images as there are Morocco training samples
        # in this class, limiting class/source imbalance in this first probe.
        target_count = max(1, train_counts[target_label] // 2)
        candidates = bd_rows_by_label[source_label]
        if len(candidates) < target_count:
            raise ValueError(f"Not enough {source_label} images for selected sample size")
        chosen_indices = rng.choice(len(candidates), size=target_count, replace=False)
        for i in chosen_indices:
            image_path = args.bd_root / candidates[int(i)]["relative_path"]
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            supplement_paths.append(str(image_path))
            supplement_labels.append(class_index[target_label])
        supplement_counts[source_label] = target_count

    val_ds_repeat = make_dataset(val_paths, val_labels, args.batch_size, training=False, repeat=True)
    train_steps = int(np.ceil(len(train_paths) / args.batch_size))
    args.output.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {
        "initial_checkpoint": metrics(tf.keras.models.load_model(args.initial_model), test_ds, classes),
    }

    for variant in ("morocco_only", "morocco_plus_bd_subset"):
        model = tf.keras.models.load_model(args.initial_model)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        paths = list(train_paths)
        labels = list(train_labels)
        if variant == "morocco_plus_bd_subset":
            paths.extend(supplement_paths)
            labels.extend(supplement_labels)
        train_ds = make_dataset(paths, labels, args.batch_size, training=True, repeat=True)
        model.fit(
            train_ds,
            validation_data=val_ds_repeat,
            steps_per_epoch=train_steps,
            validation_steps=max(1, int(np.ceil(len(val_paths) / args.batch_size))),
            epochs=args.epochs,
            verbose=2,
        )
        results[variant] = metrics(model, test_ds, classes)
        model.save(args.output / f"{variant}.keras")

    report = {
        "purpose": "exploratory controlled supplement comparison; not diagnostic validation",
        "initialization": str(args.initial_model),
        "evaluation": "same 113-image Morocco test split, grouped by held-out trees T05, T06, T14; never used for training or model selection",
        "training_tree_ids": sorted(TREE_SPLITS["train"]),
        "validation_tree_ids": sorted(TREE_SPLITS["validation"]),
        "test_tree_ids": sorted(TREE_SPLITS["test"]),
        "optimizer_steps_per_epoch": train_steps,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "bd_subset": {"source": "BDLemonLeaf v5, Dhaka, Bangladesh", "mapping": BD_MAP, "sample_counts": supplement_counts},
        "class_names": classes,
        "results": results,
        "caution": "Bangladesh source labels are tentative and not independently verified. A score change on the small Morocco test set is preliminary; do not use this experiment as a farmer-readiness claim.",
    }
    report_path = args.output / "comparison.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

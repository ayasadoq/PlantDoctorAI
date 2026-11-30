"""Measure calibration and abstention trade-offs for the citrus experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from train_citrus_model import read_manifest


def predict_split(model, records: list[tuple[str, int]], image_size: int):
    paths = [path for path, _ in records]
    labels = np.asarray([label for _, label in records], dtype=np.int64)
    dataset = tf.data.Dataset.from_tensor_slices(paths)

    def load_image(path):
        image_bytes = tf.io.read_file(path)
        image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(image, (image_size, image_size))

    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(16).prefetch(tf.data.AUTOTUNE)
    return labels, np.asarray(model.predict(dataset, verbose=0))


def summarize(labels: np.ndarray, probabilities: np.ndarray, tree_ids: list[str]) -> dict:
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    correct = predictions == labels
    one_hot = np.eye(probabilities.shape[1], dtype=np.float32)[labels]

    bins = []
    ece = 0.0
    for lower in np.linspace(0.0, 0.9, 10):
        upper = lower + 0.1
        selected = (confidences >= lower) & ((confidences < upper) if upper < 1.0 else (confidences <= upper))
        count = int(selected.sum())
        if count:
            accuracy = float(correct[selected].mean())
            mean_confidence = float(confidences[selected].mean())
            ece += count / len(labels) * abs(accuracy - mean_confidence)
        else:
            accuracy = None
            mean_confidence = None
        bins.append({"lower": float(lower), "upper": float(upper), "count": count,
                     "accuracy": accuracy, "mean_confidence": mean_confidence})

    threshold_rows = []
    for threshold in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
        selected = confidences >= threshold
        covered = int(selected.sum())
        threshold_rows.append({
            "threshold": threshold,
            "covered": covered,
            "total": int(len(labels)),
            "coverage": float(covered / len(labels)),
            "accuracy_when_covered": float(correct[selected].mean()) if covered else None,
            "errors_when_covered": int((~correct[selected]).sum()),
        })

    per_class = {}
    for class_index in range(probabilities.shape[1]):
        true_positive = int(((labels == class_index) & (predictions == class_index)).sum())
        predicted_count = int((predictions == class_index).sum())
        actual_count = int((labels == class_index).sum())
        precision = true_positive / max(predicted_count, 1)
        recall = true_positive / max(actual_count, 1)
        per_class[str(class_index)] = {
            "count": actual_count,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        }

    per_tree = {}
    for tree_id in sorted(set(tree_ids)):
        selected = np.asarray([value == tree_id for value in tree_ids])
        per_tree[tree_id] = {
            "count": int(selected.sum()),
            "accuracy": float(correct[selected].mean()),
        }

    return {
        "count": int(len(labels)),
        "accuracy": float(correct.mean()),
        "per_class_index_metrics": per_class,
        "per_tree_metrics": per_tree,
        "top_label_expected_calibration_error_10_bins": float(ece),
        "multiclass_brier_score": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "calibration_bins": bins,
        "abstention_tradeoffs": threshold_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/morocco-citrus-visual-v1/best.keras"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/morocco_citrus_manifest.csv"))
    parser.add_argument("--image-root", type=Path, default=Path("data/raw/unpacked"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/morocco-citrus-visual-v1/evaluation_analysis.json"))
    args = parser.parse_args()

    classes, split_rows = read_manifest(args.manifest, args.image_root)
    model = tf.keras.models.load_model(args.model, compile=False)
    image_size = int(model.input_shape[1])
    tree_by_image = {}
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            image_path = (args.image_root / row["Archive_Relative_Path"]).resolve()
            tree_by_image[str(image_path)] = row["Tree_ID"]
    results = {}
    for split in ("validation", "test"):
        records = split_rows[split]
        labels, probabilities = predict_split(model, records, image_size)
        tree_ids = [tree_by_image[str(Path(path).resolve())] for path, _ in records]
        results[split] = summarize(labels, probabilities, tree_ids)
        results[split]["per_class_metrics"] = {
            classes[int(index)]: metrics
            for index, metrics in results[split].pop("per_class_index_metrics").items()
        }
    results["interpretation"] = (
        "Exploratory only. Validation results describe three held-out trees; test results describe three different trees. "
        "Confidence thresholds are not approved for farmer use and must not be treated as calibrated probabilities."
    )
    results["classes"] = classes
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

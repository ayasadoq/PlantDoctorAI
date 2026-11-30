"""Probe the Morocco citrus model on candidate shared BDLemonLeaf classes.

This is a cross-source behavior audit, not an accuracy evaluation: Bangladesh
folder labels are not independently confirmed diagnoses and only two classes
have tentative visual/semantic overlap with the Morocco model.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf


LABEL_MAP = {
    "Healthy": "Apparently_Healthy",
    "Greening": "Greening-like_Symptoms",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/bdlemonleaf_v5_manifest.csv"))
    parser.add_argument("--image-root", type=Path, default=Path("data/raw/bdlemonleaf_v5"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/morocco-citrus-visual-v1/model.keras"))
    parser.add_argument("--class-names", type=Path, default=Path("artifacts/morocco-citrus-visual-v1/class_names.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/bdlemonleaf_v5_morocco_model_probe"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    class_names = json.loads(args.class_names.read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(args.model)
    if model.output_shape[-1] != len(class_names):
        raise ValueError("Model output count does not match class-name file")

    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["source_label"] in LABEL_MAP]
    if not rows:
        raise ValueError("No candidate shared labels found in manifest")

    paths = [args.image_root / r["relative_path"] for r in rows]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images; first: {missing[0]}")

    def load(path: tf.Tensor) -> tf.Tensor:
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(image, (224, 224))

    dataset = tf.data.Dataset.from_tensor_slices([str(p) for p in paths])
    dataset = dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    probabilities = model.predict(dataset, verbose=0)

    summaries: dict[str, dict] = {}
    by_label: dict[str, list[np.ndarray]] = defaultdict(list)
    prediction_counts: dict[str, Counter] = defaultdict(Counter)
    args.output.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output / "predictions.csv"
    with prediction_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_label", "tentative_target", "relative_path", "predicted_class", "top_score_uncalibrated"])
        writer.writeheader()
        for row, scores in zip(rows, probabilities):
            predicted_index = int(np.argmax(scores))
            predicted_class = class_names[predicted_index]
            by_label[row["source_label"]].append(scores)
            prediction_counts[row["source_label"]][predicted_class] += 1
            writer.writerow({
                "source_label": row["source_label"],
                "tentative_target": LABEL_MAP[row["source_label"]],
                "relative_path": row["relative_path"],
                "predicted_class": predicted_class,
                "top_score_uncalibrated": f"{float(scores[predicted_index]):.6f}",
            })

    for label, matrix_rows in by_label.items():
        matrix = np.stack(matrix_rows)
        target = LABEL_MAP[label]
        target_idx = class_names.index(target)
        summaries[label] = {
            "images": int(matrix.shape[0]),
            "tentative_target": target,
            "predicted_class_counts": dict(sorted(prediction_counts[label].items())),
            "fraction_predicted_as_tentative_target": float(np.mean(matrix.argmax(axis=1) == target_idx)),
            "mean_uncalibrated_score_for_tentative_target": float(matrix[:, target_idx].mean()),
            "mean_uncalibrated_top_score": float(matrix.max(axis=1).mean()),
        }

    report = {
        "purpose": "cross-source behavior probe only; not a Morocco accuracy or disease validation",
        "source": "BDLemonLeaf v5, Dhaka, Bangladesh",
        "model": str(args.model),
        "class_names": class_names,
        "candidate_mapping": LABEL_MAP,
        "summary_by_source_label": summaries,
        "interpretation": "Score patterns can reveal obvious domain mismatch or model bias, but do not establish that the source labels are correct or that the model diagnoses disease.",
        "predictions_csv": str(prediction_path),
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

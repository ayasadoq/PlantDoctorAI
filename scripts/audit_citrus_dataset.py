"""Audit the Morocco citrus dataset metadata and image archive before training."""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


SPLITS = {"train", "val", "test"}
METADATA_NAME = "metadata.csv"


def inspect(root: Path, archive: Path | None) -> dict[str, object]:
    metadata = root / METADATA_NAME
    if not metadata.is_file():
        metadata = root / "morocco_citrus_metadata.csv"
    if not metadata.is_file():
        raise FileNotFoundError(f"Could not find {METADATA_NAME} under {root}")

    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    required = {"Image_ID", "Leaf_ID", "Tree_ID", "Class", "Relative_Path"}
    missing_columns = sorted(required - set(rows[0] if rows else []))
    if missing_columns:
        raise ValueError(f"Metadata is missing required columns: {missing_columns}")

    counts: Counter[str] = Counter()
    split_classes: dict[str, Counter[str]] = defaultdict(Counter)
    trees_by_split: dict[str, set[str]] = defaultdict(set)
    tree_splits: dict[str, set[str]] = defaultdict(set)
    group_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    invalid_paths: list[str] = []
    missing_files: list[str] = []
    split_path_mismatches: list[dict[str, object]] = []
    archive_names: set[str] = set()
    archive_split_classes: Counter[tuple[str, str]] = Counter()
    archive_files_by_label_name: dict[tuple[str, str], list[str]] = defaultdict(list)

    if archive is not None:
        with zipfile.ZipFile(archive) as bundle:
            bad_member = bundle.testzip()
            if bad_member:
                raise ValueError(f"Archive integrity failed at {bad_member}")
            archive_names = {Path(name.replace("\\", "/")).as_posix() for name in bundle.namelist()}
            for name in archive_names:
                parts = Path(name).parts
                if len(parts) >= 4 and parts[-1].lower().endswith((".jpg", ".jpeg", ".png")):
                    split, label = parts[-3], parts[-2]
                    if split in SPLITS:
                        archive_split_classes[(split, label)] += 1
                        archive_files_by_label_name[(label, parts[-1])].append(name)

    for row in rows:
        relative = Path(row["Relative_Path"].replace("\\", "/"))
        parts = relative.parts
        if relative.is_absolute() or ".." in parts or len(parts) < 3:
            invalid_paths.append(row["Relative_Path"])
            continue
        label, split = parts[0], parts[1]
        if split not in SPLITS:
            invalid_paths.append(row["Relative_Path"])
            continue
        counts[split] += 1
        split_classes[split][row["Class"]] += 1
        actual_split = split
        if archive is None:
            if not (root / relative).is_file():
                missing_files.append(row["Relative_Path"])
        else:
            normalized = relative.as_posix()
            candidates = {normalized}
            if len(parts) == 3:
                # This Mendeley archive places split/class/file, while the CSV says class/split/file.
                candidates.add(f"{parts[1]}/{parts[0]}/{parts[2]}")
            matched_paths = [
                name for name in archive_names
                if any(name == candidate or name.endswith("/" + candidate) for candidate in candidates)
            ]
            same_class_files = archive_files_by_label_name.get((label, parts[-1]), [])
            selected_path = matched_paths[0] if matched_paths else (same_class_files[0] if len(same_class_files) == 1 else None)
            if selected_path is None:
                missing_files.append(row["Relative_Path"])
            else:
                actual_parts = Path(selected_path).parts
                actual_split = actual_parts[-3]
                if not matched_paths:
                    split_path_mismatches.append({"metadata_path": row["Relative_Path"], "archive_path": selected_path})

        trees_by_split[actual_split].add(row["Tree_ID"])
        tree_splits[row["Tree_ID"]].add(actual_split)
        group_splits[(row["Tree_ID"], row["Leaf_ID"])].add(actual_split)

    tree_overlap = {
        f"{left}-{right}": sorted(tree for tree, splits in tree_splits.items() if left in splits and right in splits)
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    leaf_overlap = {
        f"{left}-{right}": sorted(f"{tree}/{leaf}" for (tree, leaf), splits in group_splits.items() if left in splits and right in splits)
        for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
    }

    return {
        "metadata_file": str(metadata),
        "archive_file": str(archive) if archive else None,
        "image_rows": len(rows),
        "metadata_split_counts": dict(counts),
        "class_counts": dict(Counter(row["Class"] for row in rows)),
        "metadata_split_class_counts": {key: dict(value) for key, value in split_classes.items()},
        "archive_split_class_counts": {
            f"{split}/{label}": count for (split, label), count in sorted(archive_split_classes.items())
        },
        "trees_per_split": {key: len(value) for key, value in trees_by_split.items()},
        "tree_overlap": tree_overlap,
        "leaf_overlap": leaf_overlap,
        "invalid_paths": invalid_paths,
        "missing_file_count": len(missing_files),
        "missing_file_examples": missing_files[:20],
        "metadata_split_path_mismatch_count": len(split_path_mismatches),
        "metadata_split_path_mismatch_examples": split_path_mismatches[:20],
        "archive_integrity": "passed" if archive else "not checked",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw"), help="Extracted dataset folder or folder holding metadata.csv")
    parser.add_argument("--archive", type=Path, help="Optional downloaded ZIP to integrity-check and audit for image paths")
    parser.add_argument("--report", type=Path, default=Path("data/processed/morocco_citrus_audit.json"), help="Where to save the audit report")
    args = parser.parse_args()

    report = inspect(args.root, args.archive)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report["invalid_paths"] or report["missing_file_count"]:
        raise SystemExit("Dataset audit found invalid paths or missing images; do not train from this bundle yet.")


if __name__ == "__main__":
    main()

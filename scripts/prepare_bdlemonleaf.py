"""Safely extract and inventory the public BDLemonLeaf v5 archive."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import stat
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath


DATASET_ID = "643f5bbc2t"
VERSION = "5"
SOURCE_URL = "https://data.mendeley.com/datasets/643f5bbc2t/5"
DOI = "10.17632/643f5bbc2t.5"
LICENSE = "CC BY 4.0"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CSV_FIELDS = [
    "dataset_id",
    "dataset_version",
    "doi",
    "source_url",
    "license",
    "country",
    "region",
    "crop",
    "source_label",
    "relative_path",
    "sha256",
]


def safe_target(output_root: Path, member_name: str) -> Path:
    member = PurePosixPath(member_name)
    if member.is_absolute() or not member.parts or any(part in {"", ".", ".."} for part in member.parts):
        raise ValueError(f"Unsafe archive path: {member_name!r}")
    target = output_root.joinpath(*member.parts).resolve()
    root = output_root.resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Archive path escapes output folder: {member_name!r}")
    return target


def extract_and_inventory(archive: Path, output_root: Path, manifest_path: Path, audit_path: Path) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    class_counts: Counter[str] = Counter()
    with zipfile.ZipFile(archive) as zipped:
        corrupt = zipped.testzip()
        if corrupt:
            raise ValueError(f"Archive CRC check failed at {corrupt}")

        for info in zipped.infolist():
            target = safe_target(output_root, info.filename)
            unix_mode = info.external_attr >> 16
            if stat.S_ISLNK(unix_mode):
                raise ValueError(f"Symbolic links are not accepted in dataset archives: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(info) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)

            if target.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            relative = target.relative_to(output_root.resolve()).as_posix()
            parts = PurePosixPath(relative).parts
            if len(parts) >= 3 and parts[0].lower() == "disease":
                label = parts[1]
            elif len(parts) >= 2 and parts[0].lower() == "healthy":
                label = "Healthy"
            else:
                label = "Unsorted"
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            class_counts[label] += 1
            rows.append({
                "dataset_id": DATASET_ID,
                "dataset_version": VERSION,
                "doi": DOI,
                "source_url": SOURCE_URL,
                "license": LICENSE,
                "country": "Bangladesh",
                "region": "Dhaka",
                "crop": "lemon",
                "source_label": label,
                "relative_path": relative,
                "sha256": digest,
            })

    if not rows:
        raise ValueError("No supported image files were found in the archive")

    with manifest_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["relative_path"].casefold()))

    archive_digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    report = {
        "dataset": "BDLemonLeaf: Image Dataset of Healthy and Disease Lemon Leaves",
        "dataset_id": DATASET_ID,
        "version": VERSION,
        "doi": DOI,
        "source_url": SOURCE_URL,
        "license": LICENSE,
        "country": "Bangladesh",
        "region": "Dhaka",
        "crop": "lemon",
        "archive": str(archive),
        "archive_sha256": archive_digest,
        "archive_crc_check": "passed",
        "image_count": len(rows),
        "class_counts": dict(sorted(class_counts.items())),
        "manifest": str(manifest_path),
        "extracted_to": str(output_root),
        "use_note": "Supplementary Bangladesh data only; never include in Morocco-only evaluation.",
    }
    audit_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/Root.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/raw/bdlemonleaf_v5"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/bdlemonleaf_v5_manifest.csv"))
    parser.add_argument("--audit", type=Path, default=Path("data/processed/bdlemonleaf_v5_audit.json"))
    args = parser.parse_args()
    if not args.archive.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {args.archive}")
    print(json.dumps(extract_and_inventory(args.archive, args.output, args.manifest, args.audit), indent=2))


if __name__ == "__main__":
    main()

"""Extract and repair the manifest for the public Morocco citrus dataset."""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        try:
            target.relative_to(destination)
        except ValueError as exc:
            raise ValueError(f"Unsafe path in archive: {member.filename}") from exc
    archive.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/morocco_citrus_kzt9ksmtn2_v1.zip"))
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/morocco_citrus_metadata.csv"))
    parser.add_argument("--extract-to", type=Path, default=Path("data/raw/unpacked"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/morocco_citrus_manifest.csv"))
    args = parser.parse_args()

    with args.metadata.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Metadata CSV is empty")

    with zipfile.ZipFile(args.archive) as archive:
        corrupt_member = archive.testzip()
        if corrupt_member:
            raise ValueError(f"Archive integrity failed at {corrupt_member}")

        files_by_label_name: dict[tuple[str, str], list[str]] = defaultdict(list)
        split_counts: Counter[str] = Counter()
        for member in archive.namelist():
            path = Path(member.replace("\\", "/"))
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            parts = path.parts
            if len(parts) < 4:
                continue
            split, label, filename = parts[-3], parts[-2], parts[-1]
            if split not in {"train", "val", "test"}:
                continue
            files_by_label_name[(label, filename)].append(path.as_posix())
            split_counts[split] += 1

        repaired_rows = []
        split_mismatches = 0
        for row in rows:
            matches = files_by_label_name.get((row["Class"], Path(row["Relative_Path"]).name), [])
            if len(matches) != 1:
                raise ValueError(
                    f"Expected exactly one archive image for {row['Class']}/{Path(row['Relative_Path']).name}; "
                    f"found {len(matches)}"
                )
            archive_path = matches[0]
            split, label, _ = Path(archive_path).parts[-3:]
            if split != Path(row["Relative_Path"]).parts[1]:
                split_mismatches += 1
            repaired = dict(row)
            repaired["Original_Metadata_Path"] = row["Relative_Path"]
            repaired["Archive_Relative_Path"] = archive_path
            repaired["Archive_Split"] = split
            repaired_rows.append(repaired)

        args.extract_to.mkdir(parents=True, exist_ok=True)
        safe_extract(archive, args.extract_to)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) + ["Original_Metadata_Path", "Archive_Relative_Path", "Archive_Split"]
    with args.manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(repaired_rows)

    print(json.dumps({
        "images": len(repaired_rows),
        "archive_split_counts": dict(sorted(split_counts.items())),
        "metadata_split_path_mismatches_repaired": split_mismatches,
        "extracted_to": str(args.extract_to),
        "manifest": str(args.manifest),
    }, indent=2))


if __name__ == "__main__":
    main()

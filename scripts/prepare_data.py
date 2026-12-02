import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from zipfile import ZipFile

from common import ARCHIVE, MANIFEST, SPLITS, SPLIT_NAMES, read_csv, write_csv


def make_manifest(archive, metadata):
    by_filename = {}
    for row in read_csv(metadata):
        filename = row["filename"]
        if filename in by_filename and by_filename[filename] != row:
            raise ValueError(f"Conflicting metadata for {filename}")
        by_filename[filename] = row

    rows = []
    used_names = set()
    for entry in archive.infolist():
        path = PurePosixPath(entry.filename)
        if entry.is_dir() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
            continue
        if path.name.casefold() in used_names:
            raise ValueError(f"Duplicate image filename: {path.name}")
        used_names.add(path.name.casefold())
        row = by_filename.get(path.name, {})
        rows.append({
            "page_id": path.name, "zip_path": entry.filename,
            "archive_url": row.get("archive_url", ""), "date_text": row.get("date_text", ""),
        })
    return sorted(rows, key=lambda row: row["page_id"])


def choose_pages(rows, count, seed):
    groups = defaultdict(list)
    for row in rows:
        if not row["archive_url"]:
            raise ValueError(f"Missing archive group for {row['page_id']}")
        groups[row["archive_url"]].append(row["page_id"])
    if len(groups) < 3 or count > len(rows):
        raise ValueError("Need enough pages and at least three archive groups")

    rng = random.Random(seed)
    group_names = sorted(groups)
    rng.shuffle(group_names)
    partitions = {split: [] for split in SPLIT_NAMES}
    weights = {"train": 0.70, "val": 0.15, "test": 0.15}
    for group, split in zip(group_names[:3], SPLIT_NAMES):
        partitions[split].extend(groups[group])
    for group in group_names[3:]:
        split = min(SPLIT_NAMES, key=lambda name: len(partitions[name]) / weights[name])
        partitions[split].extend(groups[group])

    held_out = max(1, round(count * 0.15))
    targets = {"train": count - 2 * held_out, "val": held_out, "test": held_out}
    selected = []
    for split in SPLIT_NAMES:
        pages = partitions[split]
        if len(pages) < targets[split]:
            raise ValueError(f"Only {len(pages)} pages are available for {split}")
        for page_id in sorted(rng.sample(pages, targets[split])):
            selected.append({"page_id": page_id, "split": split})
    return selected


def main():
    parser = argparse.ArgumentParser(description="Index a YAT-19 ZIP and extract selected pages.")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/metadata.csv"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--sample-size", type=int, help="Create a reproducible annotation split if it is absent.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits", type=Path, default=SPLITS)
    parser.add_argument("--extract-to", type=Path)
    args = parser.parse_args()
    if args.sample_size is not None and args.sample_size < 3:
        parser.error("--sample-size must be at least 3")

    with ZipFile(args.archive) as archive:
        rows = make_manifest(archive, args.metadata)
        write_csv(args.manifest, ["page_id", "zip_path", "archive_url", "date_text"], rows)
        print(f"Indexed {len(rows)} pages in {args.manifest}")
        if args.sample_size is not None and not args.splits.exists():
            selected = choose_pages(rows, args.sample_size, args.seed)
            write_csv(args.splits, ["page_id", "split"], selected)
        if args.extract_to is not None:
            selected = read_csv(args.splits)
            by_id = {row["page_id"]: row["zip_path"] for row in rows}
            for row in selected:
                page_id, split = row["page_id"], row["split"]
                if split not in SPLIT_NAMES or page_id not in by_id:
                    raise ValueError(f"Invalid split row: {row}")
                target = args.extract_to / split / page_id
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(by_id[page_id]) as source, target.open("wb") as output:
                    copyfileobj(source, output)
            print(f"Extracted to {args.extract_to}: {dict(Counter(row['split'] for row in selected))}")


if __name__ == "__main__":
    main()

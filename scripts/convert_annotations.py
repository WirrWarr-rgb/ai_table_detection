import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from zipfile import ZipFile

import cv2
import yaml
from PIL import Image

from common import ARCHIVE, MANIFEST, SPLITS, SPLIT_NAMES, read_csv, validate_corners


def parse_annotations(sources):
    pages = {}
    for path in sources:
        for image in ET.parse(path).getroot().findall("image"):
            page_id = PurePosixPath(image.attrib["name"]).name
            if page_id in pages:
                raise ValueError(f"Duplicate annotation for {page_id}")
            width, height = int(image.attrib["width"]), int(image.attrib["height"])
            if width < 2 or height < 2:
                raise ValueError(f"Invalid image dimensions for {page_id}")
            tables = []
            for shape in image:
                if shape.get("label") != "table":
                    continue
                if shape.tag != "polygon":
                    raise ValueError(f"{page_id}: table annotation must be a polygon")
                corners = [[float(value) for value in point.split(",")]
                           for point in shape.attrib["points"].split(";")]
                points = validate_corners(corners)
                if cv2.contourArea(points, oriented=True) <= 0:
                    raise ValueError(f"{page_id}: start at the top left and continue clockwise")
                if not all(0 <= x <= width - 1 and 0 <= y <= height - 1 for x, y in corners):
                    raise ValueError(f"{page_id}: points lie outside the image")
                tables.append({"corners": corners})
            pages[page_id] = (width, height, tables)
    return pages


def yolo_line(table, width, height):
    corners = table["corners"]
    left, top = map(min, zip(*corners))
    right, bottom = map(max, zip(*corners))
    values = [
        (left + right) / (2 * width), (top + bottom) / (2 * height),
        (right - left) / width, (bottom - top) / height,
    ]
    for x, y in corners:
        values.extend((x / width, y / height))
    return "0 " + " ".join(f"{value:.9f}" for value in values)


def main():
    parser = argparse.ArgumentParser(description="Convert reviewed CVAT images into a YOLO pose dataset.")
    parser.add_argument("xml", nargs="+", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--splits", type=Path, default=SPLITS)
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()

    rows = read_csv(args.splits)
    manifest = {row["page_id"]: row for row in read_csv(args.manifest)}
    annotations = parse_annotations(args.xml)
    page_ids = {row["page_id"] for row in rows}
    if len(page_ids) != len(rows) or page_ids != annotations.keys():
        raise ValueError(
            "Split and reviewed annotations must cover the same pages. "
            f"Missing: {sorted(page_ids - annotations.keys())}. "
            f"Extra: {sorted(annotations.keys() - page_ids)}."
        )
    groups = {}
    filenames = set()
    for row in rows:
        page_id, split = row["page_id"], row["split"]
        if page_id not in manifest or split not in SPLIT_NAMES:
            raise ValueError(f"Invalid split row: {row}")
        group = manifest[page_id]["archive_url"]
        if not group or groups.setdefault(group, split) != split:
            raise ValueError(f"Missing group or archive group crosses splits: {page_id}")
        label_key = (split, Path(page_id).stem.casefold())
        if label_key in filenames:
            raise ValueError(f"Duplicate YOLO label filename for {page_id}")
        filenames.add(label_key)
    if {row["split"] for row in rows} != set(SPLIT_NAMES):
        raise ValueError("The reviewed dataset must include train, val and test pages")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Choose an empty output directory to avoid stale labels: {args.output}")

    with ZipFile(args.archive) as archive:
        for page_id, (width, height, _) in annotations.items():
            with archive.open(manifest[page_id]["zip_path"]) as source, Image.open(source) as image:
                if image.size != (width, height):
                    raise ValueError(f"CVAT and ZIP dimensions differ for {page_id}")

        for split in SPLIT_NAMES:
            (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
            (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)
        with (args.output / "ground_truth.jsonl").open("w", encoding="utf-8") as truth:
            for row in rows:
                page_id, split = row["page_id"], row["split"]
                width, height, tables = annotations[page_id]
                image_path = args.output / "images" / split / page_id
                with archive.open(manifest[page_id]["zip_path"]) as source, image_path.open("wb") as target:
                    copyfileobj(source, target)
                label = args.output / "labels" / split / image_path.with_suffix(".txt").name
                label.write_text("".join(yolo_line(table, width, height) + "\n" for table in tables),
                                 encoding="utf-8")
                truth.write(json.dumps({"page_id": page_id, "split": split, "tables": tables}) + "\n")
    dataset = {
        "path": args.output.resolve().as_posix(),
        **{split: f"images/{split}" for split in SPLIT_NAMES},
        "kpt_shape": [4, 2], "flip_idx": [1, 0, 3, 2], "names": {0: "table"},
    }
    (args.output / "dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    for split in SPLIT_NAMES:
        counts = [len(annotations[row["page_id"]][2]) for row in rows if row["split"] == split]
        print(f"{split}: {len(counts)} pages, {sum(count > 0 for count in counts)} positive, {sum(counts)} tables")


if __name__ == "__main__":
    main()

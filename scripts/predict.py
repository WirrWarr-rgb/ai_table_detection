import argparse
import json
import os
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from common import ARCHIVE, MANIFEST, SPLITS, SPLIT_NAMES, read_csv, validate_corners, write_csv


def table_record(score, corners, size):
    points = np.asarray(corners, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all() or not np.isfinite(score):
        return None
    points = np.clip(points, [0, 0], [size[0] - 1, size[1] - 1])
    try:
        validate_corners(points)
    except ValueError:
        return None
    return {"score": float(score), "corners": points.tolist()}


def box_corners(box):
    left, top, right, bottom = box
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def refine_box(table, keypoints, size):
    pose = table_record(table["score"], keypoints, size)
    if pose is None:
        return table
    points = np.asarray(pose["corners"])
    unit_points = (points - points.min(axis=0)) / np.ptp(points, axis=0)
    unit_box = np.asarray(box_corners([0, 0, 1, 1]))
    if (np.abs(unit_points - unit_box) > 0.45).any():
        return table
    rectangle = np.asarray(table["corners"])
    aligned = unit_points * np.ptp(rectangle, axis=0) + rectangle.min(axis=0)
    # Keep most of the box geometry while allowing the edges to follow the scan.
    adjusted = 0.70 * rectangle + 0.30 * aligned
    return table_record(table["score"], adjusted, size) or table


def load_detector(model, device, confidence, imgsz, geometry="keypoints"):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".cache/ultralytics").resolve()))
    from ultralytics import YOLO

    detector = YOLO(model, task="pose")

    def detect(image):
        result = detector.predict(
            image, conf=confidence, imgsz=imgsz, device=device, verbose=False,
        )[0]
        scores = result.boxes.conf.tolist()
        boxes = result.boxes.xyxy.tolist()
        keypoints = [None] * len(boxes)
        if geometry != "box":
            if result.keypoints is None or result.keypoints.xy.shape[1:] != (4, 2):
                raise ValueError("Model must return four pose keypoints per table")
            keypoints = result.keypoints.xy.tolist()
        tables = []
        for score, box, points in zip(scores, boxes, keypoints, strict=True):
            corners = points if geometry == "keypoints" else box_corners(box)
            table = table_record(score, corners, image.size)
            if table is not None:
                if geometry == "refined":
                    table = refine_box(table, points, image.size)
                tables.append(table)
        return tables

    return detect


def inference_arguments(parser, default_output):
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--splits", type=Path, default=SPLITS)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--split", choices=SPLIT_NAMES)
    subset.add_argument("--pages", type=Path, help="UTF-8 text file with one page ID per line.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=Path(default_output))
    parser.add_argument("--examples", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, default=0.5)


def selected_rows(args):
    rows = read_csv(args.manifest)
    if args.pages:
        page_ids = {line.strip() for line in args.pages.read_text(encoding="utf-8-sig").splitlines()
                    if line.strip()}
    elif args.split:
        page_ids = {row["page_id"] for row in read_csv(args.splits) if row["split"] == args.split}
    else:
        page_ids = None
    if page_ids is not None:
        missing = page_ids.difference(row["page_id"] for row in rows)
        if missing:
            raise ValueError(f"Page IDs missing from manifest: {sorted(missing)}")
        rows = [row for row in rows if row["page_id"] in page_ids]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No pages selected")
    return rows


def draw_tables(image, tables, color):
    draw = ImageDraw.Draw(image)
    for table in tables:
        points = [tuple(point) for point in table["corners"]]
        draw.line(points + points[:1], fill=color, width=max(2, min(image.size) // 300))
        if "score" in table:
            draw.text(points[0], f'{table["score"]:.2f}', fill=color, stroke_width=1)


def run_inference(args, detect, summary=None):
    if not 0 <= args.confidence <= 1:
        raise ValueError("--confidence must be between zero and one")
    rows = selected_rows(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.examples:
        args.examples.mkdir(parents=True, exist_ok=True)
    positive = []
    errors = 0
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with ZipFile(args.archive) as archive, temporary.open("w", encoding="utf-8") as output:
        for index, row in enumerate(rows, start=1):
            page_id = row["page_id"]
            record = {"page_id": page_id, "status": "ok", "tables": []}
            try:
                with Image.open(BytesIO(archive.read(row["zip_path"]))) as source:
                    image = source.convert("RGB")
            except (OSError, ValueError, KeyError, BadZipFile, Image.DecompressionBombError) as error:
                record.update(status="read_error", error=str(error))
                errors += 1
            else:
                tables = detect(image)
                record["tables"] = tables
                if tables:
                    positive.append({"page_id": page_id, "table_count": len(tables)})
                if args.examples:
                    draw_tables(image, tables, "lime")
                    image.thumbnail((1200, 1200))
                    image.save(args.examples / f"{page_id}.jpg", quality=82)
            output.write(json.dumps(record, allow_nan=False) + "\n")
            if index % 100 == 0:
                print(f"{index}/{len(rows)} pages", flush=True)
    temporary.replace(args.output)
    if summary is not None:
        write_csv(summary, ["page_id", "table_count"], positive)
    print(f"Pages: {len(rows)}. With tables: {len(positive)}. Read errors: {errors}.")


def main():
    parser = argparse.ArgumentParser(description="Run a trained YOLO pose model over YAT-19 pages.")
    inference_arguments(parser, "results/predictions.jsonl")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--geometry", choices=("keypoints", "box", "refined"), default="keypoints",
                        help="Use pose keypoints, box corners or box corners adjusted by keypoints.")
    parser.add_argument("--summary", type=Path, default=Path("results/pages_with_tables.csv"))
    args = parser.parse_args()
    detector = load_detector(args.weights, args.device, args.confidence, args.imgsz, args.geometry)
    run_inference(args, detector, args.summary)


if __name__ == "__main__":
    main()
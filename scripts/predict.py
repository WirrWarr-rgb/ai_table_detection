import argparse
import json
import os
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import cv2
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


def refine_with_lines(table, image):
    rectangle = np.asarray(table["corners"])
    left, top = rectangle[0]
    right, bottom = rectangle[2]
    crop = image.crop((int(left), int(top), int(np.ceil(right)), int(np.ceil(bottom)))).convert("L")
    crop.thumbnail((640, 640), Image.Resampling.LANCZOS)
    if min(crop.size) < 32:
        return table

    gray = cv2.GaussianBlur(np.asarray(crop), (3, 3), 0)
    edges = cv2.Canny(gray, 50, 150)
    segments = cv2.HoughLinesP(
        edges, 1, np.pi / 360, threshold=max(20, crop.width // 6),
        minLineLength=int(0.55 * crop.width), maxLineGap=max(2, crop.width // 12),
    )
    if segments is None:
        return table

    x1, y1, x2, y2 = segments.reshape(-1, 4).T
    dy = (y2 - y1) * np.sign(x2 - x1)
    angles = np.rad2deg(np.arctan2(dy, np.abs(x2 - x1)))
    heights = (y1 + y2) / 2
    near_horizontal = np.abs(angles) <= 8
    upper = angles[near_horizontal & (heights <= crop.height / 3)]
    lower = angles[near_horizontal & (heights >= 2 * crop.height / 3)]
    # A border or a single line of text is insufficient evidence of table tilt.
    if not len(upper) or not len(lower):
        return table
    upper_angle, lower_angle = np.median(upper), np.median(lower)
    angle = (upper_angle + lower_angle) / 2
    if abs(upper_angle - lower_angle) > 0.75 or abs(angle) < 0.75:
        return table

    radians = np.deg2rad(angle)
    cosine, sine = np.cos(radians), np.sin(radians)
    # Recover the dimensions of a rotated rectangle inside the original box.
    width, height = right - left, bottom - top
    system = [[cosine, abs(sine)], [abs(sine), cosine]]
    half_width, half_height = np.linalg.solve(system, [width, height]) / 2
    if half_width <= 0 or half_height <= 0:
        return table
    local = np.asarray(box_corners((-half_width, -half_height, half_width, half_height)))
    rotation = np.array([[cosine, sine], [-sine, cosine]])
    corners = local @ rotation + (rectangle[0] + rectangle[2]) / 2
    return table_record(table["score"], corners, image.size) or table


def load_detector(model, device, confidence, imgsz):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".cache/ultralytics").resolve()))
    from ultralytics import YOLO

    detector = YOLO(model, task="pose")

    def detect(image):
        result = detector.predict(
            image, conf=confidence, imgsz=imgsz, device=device, verbose=False,
        )[0]
        tables = []
        for score, box in zip(result.boxes.conf.tolist(), result.boxes.xyxy.tolist(), strict=True):
            table = table_record(score, box_corners(box), image.size)
            if table is not None:
                tables.append(refine_with_lines(table, image))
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
    parser.add_argument("--confidence", type=float, default=0.175)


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
    inference_arguments(parser, "data/final/predictions.jsonl")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--geometry", choices=("lines",), default="lines",
                        help="Use scan lines with box fallback.")
    parser.add_argument("--summary", type=Path, default=Path("data/final/pages_with_tables.csv"))
    args = parser.parse_args()
    detector = load_detector(args.weights, args.device, args.confidence, args.imgsz)
    run_inference(args, detector, args.summary)


if __name__ == "__main__":
    main()

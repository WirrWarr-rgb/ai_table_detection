import csv
import json
from pathlib import Path

import cv2
import numpy as np


ARCHIVE = Path("data/raw/images 0.zip")
MANIFEST = Path("data/manifest.csv")
SPLITS = Path("annotations/splits.csv")
SPLIT_NAMES = ("train", "val", "test")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_jsonl(path):
    records = {}
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            row = json.loads(line)
            page_id = row["page_id"]
            if page_id in records:
                raise ValueError(f"Duplicate page ID in {path}: {page_id}")
            records[page_id] = row
    return records


def validate_corners(corners):
    points = np.asarray(corners, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Expected four finite (x, y) points")
    if not cv2.isContourConvex(points) or abs(cv2.contourArea(points)) <= 0:
        raise ValueError("Expected a convex quadrilateral in perimeter order")
    return points

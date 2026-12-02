import argparse
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
from PIL import Image

from common import ARCHIVE, MANIFEST, read_csv, read_jsonl, validate_corners, write_csv
from predict import draw_tables


def polygon_iou(first, second):
    intersection, _ = cv2.intersectConvexConvex(first, second)
    union = cv2.contourArea(first) + cv2.contourArea(second) - intersection
    return max(0.0, min(1.0, intersection / union))


def match_count(predictions, targets, threshold):
    overlaps = [[polygon_iou(pred, target) for target in targets] for pred in predictions]
    neighbors = [
        [index for index in sorted(range(len(row)), key=row.__getitem__, reverse=True)
         if row[index] >= threshold]
        for row in overlaps
    ]
    assigned = {}

    def match(prediction, visited):
        for target in neighbors[prediction]:
            if target in visited:
                continue
            visited.add(target)
            if target not in assigned or match(assigned[target], visited):
                assigned[target] = prediction
                return True
        return False

    for prediction in range(len(predictions)):
        match(prediction, set())
    return len(assigned)


def measure(tp, fp, fn, **fields):
    return {
        **fields, "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else "",
        "recall": tp / (tp + fn) if tp + fn else "",
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else "",
    }


def evaluate(targets, predictions, confidence):
    pages = Counter()
    locations = {0.5: Counter(), 0.75: Counter()}
    examples = {}
    for page_id, target in targets.items():
        expected = target["tables"]
        prediction = predictions[page_id]
        found = [table for table in prediction["tables"] if table["score"] >= confidence]
        pages["tp"] += bool(expected and found)
        pages["fp"] += bool(found and not expected)
        pages["fn"] += bool(expected and not found)
        pages["read_errors"] += prediction["status"] == "read_error"
        truth_polygons = [validate_corners(table["corners"]) for table in expected]
        pred_polygons = [validate_corners(table["corners"]) for table in found]
        for threshold, counts in locations.items():
            matched = match_count(pred_polygons, truth_polygons, threshold)
            counts["tp"] += matched
            counts["fp"] += len(found) - matched
            counts["fn"] += len(expected) - matched
            if threshold == 0.5:
                if expected and found:
                    category = "match" if matched == len(expected) == len(found) else "localization"
                elif expected:
                    category = "miss"
                else:
                    category = "false_positive" if found else "negative"
                if prediction["status"] == "ok":
                    examples.setdefault(category, (page_id, expected, found))
    rows = [measure(pages["tp"], pages["fp"], pages["fn"], level="page", iou="")]
    rows.extend(measure(counts["tp"], counts["fp"], counts["fn"], level="table", iou=threshold)
                for threshold, counts in locations.items())
    return rows, pages["read_errors"], examples


def save_examples(examples, archive_path, manifest, output):
    output.mkdir(parents=True, exist_ok=True)
    paths = {row["page_id"]: row["zip_path"] for row in read_csv(manifest)}
    with ZipFile(archive_path) as archive:
        for category, (page_id, expected, found) in examples.items():
            with archive.open(paths[page_id]) as source, Image.open(source) as scan:
                image = scan.convert("RGB")
            draw_tables(image, expected, "cyan")
            draw_tables(image, found, "lime")
            image.thumbnail((1200, 1200))
            image.save(output / f"{category}_{Path(page_id).stem}.jpg", quality=82)


def main():
    parser = argparse.ArgumentParser(description="Evaluate page detection and quadrilateral localization.")
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--truth", type=Path, default=Path("data/prepared/ground_truth.jsonl"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--pages", type=Path, help="Evaluate only these page IDs within the split.")
    parser.add_argument("--output", type=Path, default=Path("data/final/metrics.csv"))
    parser.add_argument("--confidence", nargs="+", type=float, help="One confidence threshold per prediction file.")
    parser.add_argument("--examples", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    thresholds = args.confidence if args.confidence is not None else [0.0] * len(args.predictions)
    if len(thresholds) != len(args.predictions) or any(not 0 <= value <= 1 for value in thresholds):
        parser.error("Provide one confidence threshold in [0, 1] per prediction file.")
    targets = {page_id: row for page_id, row in read_jsonl(args.truth).items() if row["split"] == args.split}
    if args.pages:
        page_ids = set(args.pages.read_text(encoding="utf-8-sig").split())
        missing = page_ids - targets.keys()
        if missing:
            parser.error(f"{len(missing)} selected pages lack ground truth in {args.split}")
        targets = {page_id: row for page_id, row in targets.items() if page_id in page_ids}
    if not targets:
        parser.error(f"No ground-truth pages for {args.split}")
    names = [path.stem for path in args.predictions]
    if len(names) != len(set(names)):
        parser.error("Prediction filenames must have different stems.")

    all_rows = []
    for path, confidence in zip(args.predictions, thresholds, strict=True):
        predictions = read_jsonl(path)
        missing = targets.keys() - predictions.keys()
        if missing:
            raise ValueError(f"{path} is missing predictions for {len(missing)} pages")
        for page_id in targets:
            row = predictions[page_id]
            if row["status"] not in {"ok", "read_error"} or (row["status"] == "read_error" and row["tables"]):
                raise ValueError(f"Invalid prediction status or tables for {page_id}: {path}")
        rows, read_errors, examples = evaluate(targets, predictions, confidence)
        for row in rows:
            all_rows.append({"model": path.stem, "split": args.split, "confidence": confidence,
                             "pages": len(targets), "read_errors": read_errors, **row})
        if args.examples:
            save_examples(examples, args.archive, args.manifest, args.examples / path.stem)
    write_csv(args.output, [
        "model", "split", "confidence", "pages", "read_errors", "level", "iou",
        "tp", "fp", "fn", "precision", "recall", "f1",
    ], all_rows)
    print(f"Metrics for {len(targets)} {args.split} pages written to {args.output}")


if __name__ == "__main__":
    main()

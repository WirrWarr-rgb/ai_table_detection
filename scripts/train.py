import argparse
import os
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description="Train a four-keypoint YOLO pose model.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_cpu.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/prepared/dataset.yaml"))
    parser.add_argument("--device")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Dataset is missing: {args.data}. Run convert_annotations.py first.")
    options = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".cache/ultralytics").resolve()))

    from ultralytics import YOLO

    model = YOLO(options.pop("model"), task="pose")
    options["data"] = str(args.data.resolve())
    if args.device is not None:
        options["device"] = args.device
    model.train(**options)


if __name__ == "__main__":
    main()

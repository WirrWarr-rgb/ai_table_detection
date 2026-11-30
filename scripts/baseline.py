import argparse
import os
from pathlib import Path

from predict import box_corners, inference_arguments, run_inference, table_record


def load_detector(model_name, device, confidence):
    import torch
    from transformers import AutoImageProcessor, TableTransformerForObjectDetection

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = TableTransformerForObjectDetection.from_pretrained(model_name).to(device).eval()
    table_labels = {index for index, label in model.config.id2label.items() if "table" in label.lower()}

    def detect(image):
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        result = processor.post_process_object_detection(
            outputs, threshold=confidence, target_sizes=[(image.height, image.width)],
        )[0]
        tables = []
        for label, score, box in zip(
            result["labels"].tolist(), result["scores"].tolist(), result["boxes"].tolist(), strict=True,
        ):
            if label not in table_labels:
                continue
            table = table_record(score, box_corners(box), image.size)
            if table is not None:
                tables.append(table)
        return tables

    return detect


def main():
    parser = argparse.ArgumentParser(description="Run Microsoft Table Transformer on YAT-19 scans.")
    inference_arguments(parser, "results/baseline.jsonl")
    parser.add_argument("--model", default="microsoft/table-transformer-detection")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads.")
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))

    import torch

    torch.set_num_threads(args.threads)
    detector = load_detector(args.model, args.device, args.confidence)
    run_inference(args, detector, args.summary)


if __name__ == "__main__":
    main()
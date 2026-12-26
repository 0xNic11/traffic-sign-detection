"""Score a trained detector with the standard COCO metrics and measure its latency."""

import argparse
import contextlib
import io
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

METRICS = ("map50_95", "map50", "map75", "map_small", "map_medium", "map_large")


def score(gt: COCO, results: list[dict]) -> dict:
    if not results:
        return {**dict.fromkeys(METRICS, 0.0), "per_class": {}}
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(results), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    precision = ev.eval["precision"][:, :, :, 0, 2]  # IoU x recall x class, all areas
    per_class = {}
    for k, category_id in enumerate(ev.params.catIds):
        values = precision[:, :, k]
        if (values > -1).any():
            per_class[gt.cats[category_id]["name"]] = {
                "ap50_95": round(float(np.mean(values)), 4),
                "ap50": round(float(np.mean(values[0])), 4),
                "signs": len(gt.getAnnIds(catIds=[category_id])),
            }
    overall = {k: round(float(v), 4) for k, v in zip(METRICS, ev.stats[:6], strict=True)}
    return {**overall, "per_class": per_class}


def predict(model: YOLO, gt: COCO, image_dir: Path, size: int) -> tuple[list[dict], float]:
    results, latencies = [], []
    for step, image in enumerate(gt.dataset["images"]):
        frame = cv2.imread(str(image_dir / image["file_name"]))
        if frame is None:
            raise FileNotFoundError(image_dir / image["file_name"])
        scale_x = image["width"] / frame.shape[1]
        scale_y = image["height"] / frame.shape[0]
        torch.cuda.synchronize()
        start = time.perf_counter()
        boxes = model.predict(
            frame, imgsz=size, conf=0.001, max_det=100, device=0, quantize=16, verbose=False
        )[0].boxes.cpu()
        torch.cuda.synchronize()
        if step >= 10:  # skip GPU warm-up
            latencies.append((time.perf_counter() - start) * 1000)
        for (x1, y1, x2, y2), cls, conf in zip(
            boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), strict=True
        ):
            results.append({
                "image_id": image["id"], "category_id": int(cls), "score": conf,
                "bbox": [x1 * scale_x, y1 * scale_y, (x2 - x1) * scale_x, (y2 - y1) * scale_y],
            })
    return results, statistics.median(latencies)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="prepared dataset folder")
    p.add_argument("--split", default="test")
    p.add_argument("--sizes", type=int, nargs="+", default=[1280])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(args.data / "annotations" / f"{args.split}.json"))
    model = YOLO(args.weights, task="detect")
    report = {
        "weights": args.weights.name, "split": args.split,
        "gpu": torch.cuda.get_device_name(0), "images": len(gt.imgs), "signs": len(gt.anns),
        "runs": [],
    }
    for size in args.sizes:
        results, ms = predict(model, gt, args.data / "images" / args.split, size)
        report["runs"].append({"input_size": size, "latency_ms_median": round(ms, 1),
                               "fps": round(1000 / ms, 1), **score(gt, results)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for run in report["runs"]:
        print({k: v for k, v in run.items() if k != "per_class"})


if __name__ == "__main__":
    main()

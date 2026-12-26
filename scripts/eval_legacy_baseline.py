"""Measure the original (2023) Faster R-CNN on its held-out GTSDB road scenes.

Reads the legacy project only; writes a JSON report.
"""

import argparse
import contextlib
import csv
import io
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import cv2
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models.detection import fasterrcnn_resnet50_fpn


def load_classes(signnames_csv: Path) -> list[str]:
    with signnames_csv.open(encoding="utf-8") as f:
        return ["__background__"] + [row["SignName"] for row in csv.DictReader(f)]


def load_ground_truth(valid_csv: Path, classes: list[str]) -> tuple[COCO, dict[int, str]]:
    per_image = defaultdict(list)
    with valid_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            per_image[row["file_name"]].append(row)
    images, annotations, names = [], [], {}
    for image_id, (name, rows) in enumerate(sorted(per_image.items()), start=1):
        names[image_id] = name
        images.append({"id": image_id, "width": int(rows[0]["width"]),
                       "height": int(rows[0]["height"])})
        for r in rows:
            x1, y1, x2, y2 = (int(r[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "iscrowd": 0,
                "category_id": classes.index(r["class_name"]),
                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1),
            })
    coco = COCO()
    coco.dataset = {
        "info": {}, "images": images, "annotations": annotations,
        "categories": [{"id": i, "name": c} for i, c in enumerate(classes) if i],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco, names


@torch.inference_mode()
def predict(model, image_dir: Path, names: dict[int, str], size: int):
    results, latencies = [], []
    for step, (image_id, name) in enumerate(names.items()):
        bgr = cv2.imread(str(image_dir / name))
        if bgr is None:
            raise FileNotFoundError(image_dir / name)
        h, w = bgr.shape[:2]
        torch.cuda.synchronize()
        start = time.perf_counter()
        rgb = cv2.cvtColor(cv2.resize(bgr, (size, size)), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float() / 255
        out = {k: v.cpu() for k, v in model([tensor])[0].items()}
        torch.cuda.synchronize()
        if step >= 10:  # skip GPU warm-up
            latencies.append((time.perf_counter() - start) * 1000)
        for box, label, score in zip(out["boxes"], out["labels"], out["scores"], strict=True):
            x1, y1, x2, y2 = box.tolist()
            results.append({
                "image_id": image_id, "category_id": int(label), "score": float(score),
                "bbox": [x1 * w / size, y1 * h / size, (x2 - x1) * w / size, (y2 - y1) * h / size],
            })
    return results, statistics.median(latencies)


def score(gt: COCO, results: list[dict]) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(results), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    keys = ("map50_95", "map50", "map75", "map_small", "map_medium", "map_large")
    return {k: round(float(v), 4) for k, v in zip(keys, ev.stats[:6], strict=True)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="legacy 'inputdec' folder")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[512, 920])
    p.add_argument("--output", type=Path, default=Path("reports/legacy_baseline.json"))
    args = p.parse_args()

    classes = load_classes(args.data / "signnames.csv")
    gt, names = load_ground_truth(args.data / "valid.csv", classes)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=len(classes), box_score_thresh=0.001)
    model.load_state_dict(ckpt["model_state_dict"])
    model.cuda().eval()

    report = {
        "model": "Faster R-CNN ResNet50-FPN (2023)", "epochs": ckpt["epoch"],
        "gpu": torch.cuda.get_device_name(0), "images": len(names),
        "signs": len(gt.dataset["annotations"]),
        "classes_present": len({a["category_id"] for a in gt.dataset["annotations"]}),
        "runs": [],
    }
    for size in args.sizes:
        results, ms = predict(model, args.data / "valid_images", names, size)
        report["runs"].append({
            "input_size": size, **score(gt, results),
            "latency_ms_median": round(ms, 1), "fps": round(1000 / ms, 1)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Add missing sign labels to the training split using an already trained detector.

CanDOR images often show signs that nobody labelled, which teaches the model to ignore real
signs. Confident detections that overlap no existing label are added. Only the training split is
touched: validation and test keep their original labels, so scores stay independent of the model.
Run ``tsd.prepare`` again to restore the original labels.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from tsd.prepare import iou


def corner_box(cx: float, cy: float, width: float, height: float) -> list[float]:
    return [cx - width / 2, cy - height / 2, width, height]


def missing_labels(
    lines: list[str], detections: list[tuple[int, list[float]]], max_iou: float = 0.3
) -> list[str]:
    """YOLO lines for detections (class, [cx, cy, w, h]) that no existing label covers."""
    known = [corner_box(*map(float, line.split()[1:5])) for line in lines]
    added = []
    for cls, xywh in detections:
        box = corner_box(*xywh)
        if all(iou(box, k) < max_iou for k in known):
            known.append(box)
            added.append(f"{cls} " + " ".join(f"{v:.6f}" for v in xywh))
    return added


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/candor"))
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()

    label_dir = args.data / "labels" / "train"
    images = sorted((args.data / "images" / "train").iterdir())
    from ultralytics import YOLO  # imported here so the tests need no GPU packages

    model = YOLO(args.weights)
    counts: Counter = Counter()
    for start in range(0, len(images), args.batch):
        chunk = images[start : start + args.batch]
        results = model.predict(
            [str(path) for path in chunk], imgsz=args.imgsz, conf=args.conf, batch=args.batch,
            device=0, quantize=16, verbose=False,
        )
        for path, result in zip(chunk, results, strict=True):
            label_path = label_dir / f"{path.stem}.txt"
            lines = label_path.read_text().splitlines()
            boxes = result.boxes.cpu()
            detections = list(zip(boxes.cls.int().tolist(), boxes.xywhn.tolist(), strict=True))
            added = missing_labels(lines, detections)
            if added:
                label_path.write_text("\n".join(lines + added) + "\n")
                counts.update(result.names[int(line.split()[0])] for line in added)
        if start // args.batch % 200 == 0:
            print(f"{start + len(chunk)}/{len(images)} images, {counts.total()} added", flush=True)
    summary = {"weights": args.weights.name, "conf": args.conf, "images": len(images),
               "labels_added": counts.total(), "per_class": dict(counts.most_common())}
    (args.data / "autolabel.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"added {counts.total()} labels to {len(images)} training images")


if __name__ == "__main__":
    main()

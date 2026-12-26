"""Turn CanDOR 99 into a YOLO dataset whose splits do not share locations.

Consecutive frames of the same sign are common in this dataset, so a random split would leak.
Images are grouped into ~500 m map cells, whole cells are assigned to a split, and images within
``--buffer-m`` metres of a stricter split are dropped.
"""

import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from tsd.candor import basename

SPLITS = ("train", "val", "test")
METRES_PER_DEGREE = 111_320


def iou(a: list[float], b: list[float]) -> float:
    """Intersection over union of two [x, y, width, height] boxes."""
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def drop_duplicate_boxes(annotations: list[dict], threshold: float = 0.8) -> list[dict]:
    """Keep one of several same-class boxes drawn on the same sign."""
    kept: list[dict] = []
    for a in annotations:
        if not any(
            a["category_id"] == k["category_id"] and iou(a["bbox"], k["bbox"]) >= threshold
            for k in kept
        ):
            kept.append(a)
    return kept


def map_cell(lat: float, lon: float, metres: float) -> tuple[int, int]:
    """Grid cell containing a point. Longitude is scaled per latitude row to keep cells square."""
    row = math.floor(lat * METRES_PER_DEGREE / metres)
    row_latitude = math.radians(row * metres / METRES_PER_DEGREE)
    return row, math.floor(lon * METRES_PER_DEGREE * math.cos(row_latitude) / metres)


def distance_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    dy = (a[0] - b[0]) * METRES_PER_DEGREE
    dx = (a[1] - b[1]) * METRES_PER_DEGREE * math.cos(math.radians((a[0] + b[0]) / 2))
    return math.hypot(dx, dy)


def assign_groups(
    group_classes: dict, fractions: dict[str, float], seed: int = 0
) -> dict:
    """Assign whole groups to splits, rarest class first, so every split sees each class."""
    totals = sum(group_classes.values(), Counter())
    current = {split: Counter() for split in fractions}
    groups = sorted(group_classes)
    random.Random(seed).shuffle(groups)
    assignment = {}
    for cls, total in sorted(totals.items(), key=lambda item: (item[1], item[0])):
        for group in groups:
            if group in assignment or cls not in group_classes[group]:
                continue
            split = max(
                fractions, key=lambda s: 1 - current[s][cls] / max(fractions[s] * total, 1e-9)
            )
            assignment[group] = split
            current[split].update(group_classes[group])
    return assignment


def apply_buffer(
    split_of: dict[int, str], location: dict[int, tuple[float, float]], buffer_m: float
) -> set[int]:
    """Images to drop so train stays away from val/test, and val stays away from test."""
    dropped: set[int] = set()
    for protected, trimmed in (("test", ("train", "val")), ("val", ("train",))):
        nearby = defaultdict(list)
        for image_id, split in split_of.items():
            if split == protected and image_id not in dropped:
                lat, lon = location[image_id]
                nearby[math.floor(lat * METRES_PER_DEGREE / buffer_m)].append((lat, lon))
        for image_id, split in split_of.items():
            if split not in trimmed or image_id in dropped:
                continue
            row = math.floor(location[image_id][0] * METRES_PER_DEGREE / buffer_m)
            candidates = (p for r in (row - 1, row, row + 1) for p in nearby.get(r, ()))
            if any(distance_m(location[image_id], p) < buffer_m for p in candidates):
                dropped.add(image_id)
    return dropped


def yolo_line(cls: int, bbox: list[float], width: int, height: int) -> str:
    x1, y1 = max(bbox[0], 0), max(bbox[1], 0)
    x2, y2 = min(bbox[0] + bbox[2], width), min(bbox[1] + bbox[3], height)
    values = ((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height)
    return f"{cls} " + " ".join(f"{v:.6f}" for v in values)


def link_or_copy(source: Path, target: Path) -> None:
    target.unlink(missing_ok=True)
    os.link(source, target)


def write_split(
    out: Path, split: str, images: list[dict], boxes: dict, names: list[str], source: Path
) -> None:
    """Write hard-linked images, YOLO labels, and a COCO file for evaluation."""
    image_dir, label_dir = out / "images" / split, out / "labels" / split
    for folder in (image_dir, label_dir, out / "annotations"):
        folder.mkdir(parents=True, exist_ok=True)
    for old in (*image_dir.iterdir(), *label_dir.iterdir()):
        old.unlink()
    coco = {"info": {}, "images": [], "annotations": [],
            "categories": [{"id": i, "name": n} for i, n in enumerate(names)]}
    for image in images:
        name = basename(image["file_name"])
        link_or_copy(source / name, image_dir / name)
        lines = []
        for a in boxes[image["id"]]:
            lines.append(yolo_line(a["category_id"], a["bbox"], image["width"], image["height"]))
            coco["annotations"].append({
                "id": len(coco["annotations"]) + 1, "image_id": image["id"], "iscrowd": 0,
                "category_id": a["category_id"], "bbox": a["bbox"],
                "area": a["bbox"][2] * a["bbox"][3],
            })
        (label_dir / f"{Path(name).stem}.txt").write_text("\n".join(lines) + "\n")
        coco["images"].append({"id": image["id"], "file_name": name,
                               "width": image["width"], "height": image["height"]})
    (out / "annotations" / f"{split}.json").write_text(json.dumps(coco), encoding="utf-8")


def write_data_yaml(out: Path, names: list[str], splits: dict[str, str]) -> None:
    config = {"path": out.resolve().as_posix(), **splits, "names": dict(enumerate(names))}
    (out / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/raw/candor"))
    p.add_argument("--out", type=Path, default=Path("data/candor"))
    p.add_argument("--cell-m", type=float, default=500)
    p.add_argument("--buffer-m", type=float, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report-only", action="store_true", help="plan from annotations, no files")
    args = p.parse_args()

    dataset = json.loads((args.root / "dataset_coco.json").read_text(encoding="utf-8"))
    names = [c["name"] for c in sorted(dataset["categories"], key=lambda c: c["id"])]
    if [c["id"] for c in sorted(dataset["categories"], key=lambda c: c["id"])] != list(
        range(len(names))
    ):
        raise SystemExit("category ids are not 0..N-1")

    raw_boxes, machine = defaultdict(list), set()
    for a in dataset["annotations"]:
        raw_boxes[a["image_id"]].append(a)
        if a.get("machine_labeled"):
            machine.add(a["image_id"])
    if args.report_only:
        available = {i["id"] for i in dataset["images"]} - machine
    else:
        on_disk = {f.name for f in (args.root / "images").glob("*.jpg")}
        available = {i["id"] for i in dataset["images"] if basename(i["file_name"]) in on_disk}
    images = {i["id"]: i for i in dataset["images"] if i["id"] in available}
    boxes = {i: drop_duplicate_boxes(raw_boxes[i]) for i in images}
    location = {i: (m["location"]["lat"], m["location"]["lon"]) for i, m in images.items()}

    # Only human-checked images decide the split, so adding extra images never reshuffles it.
    cells = {i: map_cell(*location[i], args.cell_m) for i in images}
    group_classes: dict = defaultdict(Counter)
    for i in images:
        if i not in machine:
            group_classes[cells[i]].update(a["category_id"] for a in boxes[i])
    assignment = assign_groups(group_classes, {"train": 0.8, "val": 0.1, "test": 0.1}, args.seed)
    split_of = {i: assignment.get(cells[i], "train") for i in images}
    # Classifier-labelled images may only be trained on, never used to measure accuracy.
    unusable = {i for i in images if i in machine and split_of[i] != "train"}
    split_of = {i: s for i, s in split_of.items() if i not in unusable}
    dropped = apply_buffer(split_of, location, args.buffer_m)

    report = {
        "duplicate_boxes_removed": sum(len(raw_boxes[i]) - len(boxes[i]) for i in images),
        "dropped_near_other_split": len(dropped), "dropped_machine_in_eval": len(unusable),
        "splits": {},
    }
    per_class = {}
    for split in SPLITS:
        chosen = [images[i] for i, s in split_of.items() if s == split and i not in dropped]
        counts = Counter(a["category_id"] for m in chosen for a in boxes[m["id"]])
        per_class[split] = {names[c]: counts[c] for c in range(len(names))}
        report["splits"][split] = {
            "images": len(chosen), "signs": sum(counts.values()), "classes": len(counts),
            "cities": dict(Counter(m["location"]["city"] for m in chosen)),
        }
        if not args.report_only:
            write_split(args.out, split, chosen, boxes, names, args.root / "images")
    report["signs_per_class"] = per_class
    print(json.dumps({k: v for k, v in report.items() if k != "signs_per_class"}, indent=2))
    print("fewest test signs:", sorted(per_class["test"].items(), key=lambda kv: kv[1])[:12])
    if not args.report_only:
        write_data_yaml(args.out, names, {s: f"images/{s}" for s in SPLITS})
        (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

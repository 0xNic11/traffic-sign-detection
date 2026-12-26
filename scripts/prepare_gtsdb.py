"""Convert the 2023 project's GTSDB split, unchanged, so YOLO26 is tested on the same images."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2

from tsd.prepare import write_data_yaml, yolo_line


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy", type=Path, required=True, help="legacy 'inputdec' folder")
    p.add_argument("--out", type=Path, default=Path("data/gtsdb"))
    args = p.parse_args()

    with (args.legacy / "signnames.csv").open(encoding="utf-8") as f:
        names = [row["SignName"] for row in csv.DictReader(f)]
    for source, split in (("train", "train"), ("valid", "test")):
        rows = defaultdict(list)
        with (args.legacy / f"{source}.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows[row["file_name"]].append(row)
        for kind in ("images", "labels"):
            (args.out / kind / split).mkdir(parents=True, exist_ok=True)
        (args.out / "annotations").mkdir(exist_ok=True)
        coco = {"info": {}, "images": [], "annotations": [],
                "categories": [{"id": i, "name": n} for i, n in enumerate(names)]}
        for image_id, (name, signs) in enumerate(sorted(rows.items()), start=1):
            image = cv2.imread(str(args.legacy / f"{source}_images" / name))
            if image is None:
                raise FileNotFoundError(name)
            height, width = image.shape[:2]
            stem = Path(name).stem
            cv2.imwrite(str(args.out / "images" / split / f"{stem}.png"), image)  # lossless
            lines = []
            for s in signs:
                x1, y1, x2, y2 = (int(s[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
                bbox, cls = [x1, y1, x2 - x1, y2 - y1], names.index(s["class_name"])
                lines.append(yolo_line(cls, bbox, width, height))
                coco["annotations"].append({
                    "id": len(coco["annotations"]) + 1, "image_id": image_id, "iscrowd": 0,
                    "category_id": cls, "bbox": bbox, "area": bbox[2] * bbox[3]})
            (args.out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
            coco["images"].append({"id": image_id, "file_name": f"{stem}.png",
                                   "width": width, "height": height})
        path = args.out / "annotations" / f"{split}.json"
        path.write_text(json.dumps(coco), encoding="utf-8")
        print(split, len(coco["images"]), "images", len(coco["annotations"]), "signs")
    # The held-out images are never used to pick a checkpoint: training validates on train.
    write_data_yaml(args.out, names, {"train": "images/train", "val": "images/train",
                                      "test": "images/test"})


if __name__ == "__main__":
    main()

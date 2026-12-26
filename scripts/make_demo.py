"""Draw detections on held-out test photos and tile them, with a credit for each photographer."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from tsd.candor import basename
from tsd.realtime import draw

TILE = (960, 540)


def crop_16_9(image, boxes: list[list[float]]):
    """Cut a 16:9 window around the detected signs so they stay readable in a small tile."""
    height, width = image.shape[:2]
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    w = min(max((x2 - x1) * 1.6, (y2 - y1) * 1.6 * 16 / 9, 1100), width, height * 16 / 9)
    h = w * 9 / 16
    left = min(max((x1 + x2 - w) / 2, 0), width - w)
    top = min(max((y1 + y2 - h) / 2, 0), height - h)
    return image[int(top):int(top + h), int(left):int(left + w)], left, top, TILE[0] / w


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--images", nargs="+", required=True, help="file names in the test split")
    p.add_argument("--data", type=Path, default=Path("data/candor"))
    p.add_argument("--source", type=Path, default=Path("data/raw/candor/dataset_coco.json"))
    p.add_argument("--columns", type=int, default=2)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    images = json.loads(args.source.read_text(encoding="utf-8"))["images"]
    info = {basename(i["file_name"]): i for i in images}
    model, tiles, credits = YOLO(args.weights), [], []
    for name in args.images:
        path = args.data / "images" / "test" / name
        result = model.predict(str(path), imgsz=1280, conf=args.conf, quantize=16,
                               device=0, verbose=False)[0]
        boxes = result.boxes.cpu()
        if not len(boxes):
            raise SystemExit(f"nothing detected in {name}")
        corners = boxes.xyxy.tolist()
        tile, left, top, scale = crop_16_9(result.orig_img, corners)
        tile = cv2.resize(tile, TILE, interpolation=cv2.INTER_AREA)
        for box, cls, conf in zip(corners, boxes.cls.int().tolist(), boxes.conf.tolist(),
                                  strict=True):
            moved = [(v - o) * scale for v, o in zip(box, (left, top) * 2, strict=True)]
            draw(tile, moved, f"{result.names[cls]} {conf:.0%}")
        tiles.append(tile)
        image = info[name]
        credits.append(f"{image['location']['city']}: {image['creator_name']} "
                       f"(Mapillary {Path(name).stem})")
    while len(tiles) % args.columns:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + args.columns]) for i in range(0, len(tiles), args.columns)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("\n".join(credits))


if __name__ == "__main__":
    main()

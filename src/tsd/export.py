"""Export trained weights to TensorRT. The .engine file only runs on the GPU type that built it."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--imgsz", type=int, default=1280)
    args = p.parse_args()
    print(YOLO(args.weights).export(format="engine", imgsz=args.imgsz, quantize=16, device=0))


if __name__ == "__main__":
    main()

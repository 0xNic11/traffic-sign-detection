"""Fine-tune YOLO26 from a YAML config."""

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO, settings


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("--resume", type=Path, help="last.pt of an interrupted run")
    args = p.parse_args()

    settings.update({"sync": False})  # no usage analytics
    if args.resume:
        YOLO(args.resume).train(resume=True)
        return
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    weights = Path("weights") / config.pop("model")
    weights.parent.mkdir(exist_ok=True)
    YOLO(weights).train(project=str(Path("runs").resolve()), name=args.config.stem, **config)


if __name__ == "__main__":
    main()

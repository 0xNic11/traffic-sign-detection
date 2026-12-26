"""Fine-tune YOLO26 from a YAML config."""

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO, settings
from ultralytics.models.yolo.detect import DetectionTrainer

VAL_WORKERS = 2


class Trainer(DetectionTrainer):
    """Use few validation workers: the default doubles them, and on Windows each reserves ~3 GB."""

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        workers = self.args.workers
        if mode == "val":
            self.args.workers = min(workers, VAL_WORKERS) // 2  # doubled again by the parent
        try:
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        finally:
            self.args.workers = workers


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("--resume", type=Path, help="last.pt of an interrupted run")
    args = p.parse_args()

    settings.update({"sync": False})  # no usage analytics
    if args.resume:
        YOLO(args.resume).train(trainer=Trainer, resume=True)
        return
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    weights = Path(config.pop("model"))
    if weights.parent == Path("."):  # a bare name is a pretrained model, downloaded on first use
        weights = Path("weights") / weights
        weights.parent.mkdir(exist_ok=True)
    project = str(Path("runs").resolve())
    YOLO(weights).train(trainer=Trainer, project=project, name=args.config.stem, **config)


if __name__ == "__main__":
    main()

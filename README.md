# Real-time traffic sign detection

Detects, tracks and names 99 types of Canadian road signs in live video, using YOLO26 on an
NVIDIA GPU.

This began in 2023 as a graduation project at the Faculty of Computer Science, MTI University,
built on Faster R-CNN. This repository is a full rebuild: new dataset, new detector, a real-time
application, tests, and a measured comparison with the original model.

![Detections on held-out test photos](docs/demo.jpg)

*Hand-picked photos from the test split, which the model never saw in training.
[Photo credits](#credits).*

## Results

### Canadian signs (final model)

YOLO26s at 1280 px on 2,422 held-out images with 2,625 signs, RTX 3080 Ti:

| mAP50 | mAP50-95 | Median latency | Speed |
|---|---|---|---|
| 64.0% | 50.8% | 22.1 ms | 45 FPS |

Test images come from different places than training images, so the model cannot score well by
recognising a street it has already seen. The test split was scored once, after all choices were
made on the validation split.

### Live speed

The whole application (reading, detecting, tracking, drawing) on a 1280x720 video, RTX 3080 Ti:

| Format | Speed | Median latency | 95th percentile | Validation mAP50 / mAP50-95 |
|---|---|---|---|---|
| PyTorch | 48 FPS | 20 ms | 26 ms | 65.0% / 51.7% |
| TensorRT | **126 FPS** | **7.5 ms** | 10 ms | 64.7% / 52.1% |

### 2023 model and the rebuild on the same data

Both models were trained on the same 425 images and scored on the same 81 images (128 signs) from
the German GTSDB dataset used by the original project.

| Model | Input | mAP50 | mAP50-95 | Median latency | Speed |
|---|---|---|---|---|---|
| Faster R-CNN ResNet50-FPN (2023) | 920 px | 63.8% | 53.1% | 27.2 ms | 37 FPS |
| YOLO26s | 1280 px | **75.9%** | **67.1%** | 17.9 ms | **56 FPS** |

The gain is not from the architecture alone: YOLO26s also ran at a higher resolution and in half
precision, while the 2023 model ran in full precision. The test set is small, so treat the gap as
approximate. These scores cannot be compared with the Canadian ones, which cover 99 sign types
instead of 43.

Full reports, including the score of every class, are in [`reports/`](reports).

## Quick start

You need an NVIDIA GPU, a recent driver and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Download `traffic-signs-canada-yolo26s.pt` from this repository's Releases page into `weights/`,
then:

```bash
# webcam
uv run python -m tsd.realtime --weights weights/traffic-signs-canada-yolo26s.pt --source 0

# video file or network stream, saving the annotated video and a log of the signs seen
uv run python -m tsd.realtime --weights weights/traffic-signs-canada-yolo26s.pt \
    --source drive.mp4 --save out.mp4 --events signs.jsonl
```

Press `q` to quit.

### Faster with TensorRT

TensorRT compiles the model for your exact GPU, which takes a few minutes once and a download of
about 2 GB:

```bash
uv sync --extra tensorrt
uv run --extra tensorrt python -m tsd.export weights/traffic-signs-canada-yolo26s.pt
uv run --extra tensorrt python -m tsd.realtime \
    --weights weights/traffic-signs-canada-yolo26s.engine --source 0
```

### Docker

The image runs without a display, so use `--save` or `--events` to get results. It needs the
NVIDIA Container Toolkit (included in Docker Desktop on Windows) and takes about 19 GB of disk.

```bash
docker build -t traffic-signs .
docker run --rm --gpus all --ipc=host --user root \
    -v ./weights:/weights:ro -v ./videos:/videos traffic-signs \
    --weights /weights/traffic-signs-canada-yolo26s.pt \
    --source /videos/drive.mp4 --save /videos/out.mp4
```

## How the live application works

- **No growing delay:** a camera thread keeps only the newest frame. If detection falls behind,
  old frames are skipped instead of queued.
- **Stable names:** ByteTrack follows each sign, and its recent frames vote on the name, with
  closer views counting for more. A sign gets no name until it is large enough, one label clearly
  leads, and the model has been at least 50% sure once.
- **One box per sign:** when two tracks cover the same sign, only the more confident one is shown.
- **Event log:** `--events` writes one JSON line per confirmed sign for use by other software.

## Reproduce the training

```bash
# 1. Human-checked images only: about 26 GB of transfer from the 118 GB archive
uv run python -m tsd.candor
uv run python -m tsd.prepare
uv run python -m tsd.train configs/candor_yolo26s.yaml

# 2. More images for weak classes, fill in missing labels, continue training
uv run python -m tsd.candor --extra-per-class 300 --extra-classes $(cat configs/weak_classes.txt)
uv run python -m tsd.prepare
uv run python -m tsd.autolabel --weights runs/candor_yolo26s/weights/best.pt
uv run python -m tsd.train configs/candor_yolo26s_round2.yaml

# 3. Score
uv run python -m tsd.evaluate --weights runs/candor_yolo26s_round2/weights/best.pt \
    --data data/candor --split test --output reports/candor_yolo26s.json
```

The two rounds took about 7.5 hours on an RTX 3080 Ti, plus downloads. The configs fit in 12 GB of
GPU memory.

### What the second round changed

| Validation split | mAP50 | mAP50-95 |
|---|---|---|
| Round 1: 14,935 images | 60.5% | 48.5% |
| Round 2: 25,449 images, 3,411 labels filled in | **65.0%** | **51.7%** |

Many signs in the dataset have no label. Of 28 confident "false" detections inspected by eye on the
validation split, nearly all were real signs with the right name. That lowers the measured score
and teaches a model to ignore real signs. Round 2 therefore adds images for the 45 weakest classes
and lets the round 1 model label missing signs. Only training labels are changed. Validation and
test labels are used as published.

### How the data is split

Consecutive photos of one sign are common, so a random split would leak. Images are grouped into
500 m map cells, whole cells go to one split, and images within 50 m of a stricter split are
dropped. Classifier-labelled images are used for training only.

## Limitations

- **Not for safety-critical use.** The model misses signs, above all small and distant ones:
  mAP50-95 is 28% for small signs and 72% for large ones.
- Some classes are weak, including no stopping, no parking, parking and dead end (left). Several
  have fewer than 10 test signs, so their individual scores are rough.
- Similar signs get confused, for example speed limits that differ by one digit.
- Trained on Canadian signs. Other countries need their own data.
- The live path was tested with video files and a simulated camera, not with a physical camera in
  a moving car.

## Project layout

| Path | Purpose |
|---|---|
| `src/tsd/realtime.py` | Live detection, tracking and logging |
| `src/tsd/candor.py`, `remote_zip.py` | Download only the needed images from the archive |
| `src/tsd/prepare.py` | Leak-free split and YOLO/COCO labels |
| `src/tsd/autolabel.py` | Fill in missing training labels |
| `src/tsd/train.py`, `evaluate.py`, `export.py` | Training, COCO scoring, TensorRT export |
| `scripts/` | 2023 baseline scoring, GTSDB preparation, demo picture |

Run the checks with `uv run pytest` and `uv run ruff check .`.

## Credits

- **CanDOR 99**: A. Pham, A. Zhou, N. Do Régo, P. Branco, W. Aiken, *CanDOR 99: A Canadian Dataset
  of On-Road Traffic Signs*, 2026, [doi:10.5281/zenodo.20739255](https://doi.org/10.5281/zenodo.20739255),
  CC BY-SA 4.0. Images come from [Mapillary](https://www.mapillary.com) contributors.
- **Demo photos** (cropped, detections added, CC BY-SA 4.0), left to right and top to bottom:
  sherjeel, lvl5, abcourier, daudrain, davidmetcalfe, alarobric, all on Mapillary.
- **GTSDB**: S. Houben et al., *Detection of Traffic Signs in Real-World Images: The German Traffic
  Sign Detection Benchmark*, IJCNN 2013.
- **[Ultralytics YOLO26](https://github.com/ultralytics/ultralytics)**, AGPL-3.0.
- The 2023 project was adapted from a public tutorial on traffic sign detection with a pretrained
  PyTorch Faster R-CNN. None of that code is included here.

## Licence

Code and trained weights: [AGPL-3.0](LICENSE), as required by Ultralytics YOLO. The dataset and the
demo picture are CC BY-SA 4.0.

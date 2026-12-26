"""Detect and track traffic signs live from a webcam, stream or video file."""

import argparse
import json
import statistics
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import cv2

WINDOW = "Traffic signs (press q to quit)"


@dataclass
class Frame:
    image: object
    index: int
    captured_at: float


class LiveSource:
    """Read a camera on its own thread and keep only the newest frame, so lag cannot build up."""

    def __init__(self, capture):
        self.capture = capture
        self.latest: Frame | None = None
        self.error_or_end = False
        self.condition = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        index = 0
        while not self.error_or_end:
            ok, image = self.capture.read()
            with self.condition:
                if ok:
                    self.latest = Frame(image, index, time.perf_counter())
                    index += 1
                else:
                    self.error_or_end = True
                self.condition.notify_all()

    def read(self) -> Frame | None:
        with self.condition:
            self.condition.wait_for(lambda: self.latest or self.error_or_end, timeout=10)
            frame, self.latest = self.latest, None
            return frame

    def close(self) -> None:
        self.error_or_end = True
        self.thread.join(timeout=2)
        self.capture.release()


class FileSource:
    """Read every frame of a video file in order."""

    def __init__(self, capture):
        self.capture = capture
        self.index = 0

    def read(self) -> Frame | None:
        started = time.perf_counter()
        ok, image = self.capture.read()
        if not ok:
            return None
        self.index += 1
        return Frame(image, self.index - 1, started)

    def close(self) -> None:
        self.capture.release()


class LabelVoter:
    """Give each tracked sign the label with the most confidence over its recent frames."""

    def __init__(self, window: int = 15, min_hits: int = 3, forget_after: int = 90):
        self.history = defaultdict(lambda: deque(maxlen=window))
        self.last_seen: dict[int, int] = {}
        self.min_hits = min_hits
        self.forget_after = forget_after

    def update(self, track_id: int, cls: int, confidence: float, frame: int) -> int | None:
        """Return the voted class, or None until the sign has been seen often enough."""
        self.history[track_id].append((cls, confidence))
        self.last_seen[track_id] = frame
        if len(self.history[track_id]) < self.min_hits:
            return None
        votes = Counter()
        for voted, weight in self.history[track_id]:
            votes[voted] += weight
        return votes.most_common(1)[0][0]

    def prune(self, frame: int) -> None:
        for track_id in [t for t, f in self.last_seen.items() if frame - f > self.forget_after]:
            del self.last_seen[track_id], self.history[track_id]


def open_source(source: str):
    """Return (source, fps, is_live). A number is a camera index; URLs are live streams."""
    live = source.isdigit() or "://" in source
    capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open video source: {source}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 240 else 30.0
    return (LiveSource(capture) if live else FileSource(capture)), fps, live


def draw(image, box, text: str) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    scale = max(image.shape[1] / 1920, 0.5)
    (width, height), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    top = y1 - height - base - 4 if y1 > height + base + 4 else y2
    left = max(0, min(x1, image.shape[1] - width - 6))  # keep the label inside the frame
    cv2.rectangle(image, (x1, y1), (x2, y2), (60, 200, 60), 2)
    cv2.rectangle(image, (left, top), (left + width + 6, top + height + base + 4),
                  (60, 200, 60), -1)
    cv2.putText(image, text, (left + 3, top + height + 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 2, cv2.LINE_AA)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True, help=".pt or TensorRT .engine file")
    p.add_argument("--source", default="0", help="camera index, stream URL or video file")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--save", type=Path, help="write the annotated video here")
    p.add_argument("--events", type=Path, help="write one JSON line per confirmed sign here")
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--max-frames", type=int)
    args = p.parse_args()

    import torch  # imported late so --help stays fast
    from ultralytics import YOLO, settings

    if not torch.cuda.is_available():
        raise SystemExit("An NVIDIA GPU with CUDA is required.")
    if not args.weights.exists():
        raise SystemExit(f"Weights not found: {args.weights}")
    settings.update({"sync": False})  # no usage analytics
    model = YOLO(args.weights, task="detect")
    source, fps, live = open_source(args.source)
    voter, announced = LabelVoter(), {}
    latencies: deque[float] = deque(maxlen=2000)
    writer = events = None
    frames, started = 0, None
    try:
        if args.events:
            args.events.parent.mkdir(parents=True, exist_ok=True)
            events = args.events.open("w", encoding="utf-8")
        while (frame := source.read()) is not None:
            result = model.track(
                frame.image, persist=True, tracker="bytetrack.yaml", imgsz=args.imgsz,
                conf=args.conf, device=0, quantize=16, verbose=False,
            )[0]
            boxes = result.boxes.cpu()
            ids = boxes.id.int().tolist() if boxes.id is not None else []
            for track_id, box, cls, conf in zip(
                ids, boxes.xyxy.tolist(), boxes.cls.int().tolist(), boxes.conf.tolist(),
                strict=False,
            ):
                voted = voter.update(track_id, cls, conf, frame.index)
                if voted is None:
                    continue
                label = result.names[voted]
                draw(frame.image, box, f"{label} {conf:.0%}")
                if events and announced.get(track_id) != voted:
                    announced[track_id] = voted
                    events.write(json.dumps({
                        "frame": frame.index, "track": track_id, "sign": label,
                        "confidence": round(conf, 3), "box": [round(v) for v in box]}) + "\n")
            voter.prune(frame.index)
            latency = (time.perf_counter() - frame.captured_at) * 1000
            frames += 1
            if frames > 10:  # skip GPU warm-up
                latencies.append(latency)
                started = started or time.perf_counter()
            cv2.putText(frame.image, f"{latency:.0f} ms", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (60, 200, 60), 2, cv2.LINE_AA)
            if args.save:
                if writer is None:
                    args.save.parent.mkdir(parents=True, exist_ok=True)
                    height, width = frame.image.shape[:2]
                    writer = cv2.VideoWriter(
                        str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                writer.write(frame.image)
            if not args.no_display:
                cv2.imshow(WINDOW, frame.image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames and frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        if writer:
            writer.release()
        if events:
            events.close()
        if not args.no_display:
            cv2.destroyAllWindows()
    if latencies:
        rate = (frames - 10) / (time.perf_counter() - started)
        ordered = sorted(latencies)
        print(json.dumps({
            "frames": frames, "live": live, "fps_end_to_end": round(rate, 1),
            "latency_ms_median": round(statistics.median(ordered), 1),
            "latency_ms_p95": round(ordered[int(0.95 * (len(ordered) - 1))], 1)}))


if __name__ == "__main__":
    main()

"""Download part of CanDOR 99 (CC BY-SA 4.0) without fetching the full 118 GB archive.

By default only images whose labels were all checked by a person are downloaded.
``--extra-classes`` adds classifier-labelled images for classes that need more data.
"""

import argparse
import json
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tsd.remote_zip import extract_member, fetch_range, open_remote_zip

ARCHIVE_URL = "https://zenodo.org/api/records/20739255/files/v1_dataset_candor_99.zip/content"
ARCHIVE_SIZE = 117_915_420_198
ANNOTATIONS = "v1_dataset_candor_99/dataset_coco.json"
HEADER_MARGIN = 400  # room for the local zip header that precedes each file
MAX_BLOCK = 32_000_000


@dataclass(frozen=True)
class Member:
    name: str
    offset: int
    size: int
    crc: int

    @property
    def end(self) -> int:
        return min(self.offset + self.size + HEADER_MARGIN, ARCHIVE_SIZE)


class RateLimiter:
    """Space out requests across threads to respect Zenodo's per-minute limit."""

    def __init__(self, per_minute: int):
        self.interval = 60 / per_minute
        self.next_slot = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + self.interval
        time.sleep(max(0.0, slot - now))


def basename(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def ensure_index(root: Path) -> tuple[dict, list[Member]]:
    """Fetch the annotations and archive index once, then reuse the local copies."""
    annotation_path, index_path = root / "dataset_coco.json", root / "index.json"
    if not (annotation_path.exists() and index_path.exists()):
        root.mkdir(parents=True, exist_ok=True)
        archive = open_remote_zip(ARCHIVE_URL, ARCHIVE_SIZE)
        rows = [
            [basename(i.filename), i.header_offset, i.compress_size, i.CRC]
            for i in archive.infolist()
            if i.filename.lower().endswith(".jpg")
        ]
        annotation_path.write_bytes(archive.read(ANNOTATIONS))
        index_path.write_text(json.dumps(rows), encoding="utf-8")
    dataset = json.loads(annotation_path.read_text(encoding="utf-8"))
    members = [Member(*row) for row in json.loads(index_path.read_text(encoding="utf-8"))]
    return dataset, members


def select_images(dataset: dict, extra_classes: list[str], extra_per_class: int) -> set[str]:
    """Human-checked images, plus up to N classifier-labelled images per requested class."""
    machine = {a["image_id"] for a in dataset["annotations"] if a.get("machine_labeled")}
    names = {i["id"]: basename(i["file_name"]) for i in dataset["images"]}
    selected = {name for image_id, name in names.items() if image_id not in machine}
    if extra_classes:
        class_names = {c["id"]: c["name"] for c in dataset["categories"]}
        unknown = set(extra_classes) - set(class_names.values())
        if unknown:
            raise ValueError(f"unknown classes: {sorted(unknown)}")
        by_class = defaultdict(set)
        for a in dataset["annotations"]:
            if a["image_id"] in machine:
                by_class[class_names[a["category_id"]]].add(names[a["image_id"]])
        for name in extra_classes:
            selected.update(sorted(by_class[name])[:extra_per_class])
    return selected


def group_members(members: list[Member], max_gap: int) -> list[list[Member]]:
    """Merge files that sit close together in the archive into single requests."""
    groups: list[list[Member]] = []
    for member in sorted(members, key=lambda m: m.offset):
        if (
            groups
            and member.offset - groups[-1][-1].end <= max_gap
            and member.end - groups[-1][0].offset <= MAX_BLOCK
        ):
            groups[-1].append(member)
        else:
            groups.append([member])
    return groups


def shrink(jpeg: bytes, max_side: int) -> bytes:
    """Downscale so the longest side is at most ``max_side``; smaller images pass through."""
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), flags)
    if image is None:
        raise ValueError("cannot decode image")
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale < 1:
        size = (round(width * scale), round(height * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    # Always re-encode: this drops EXIF rotation flags that would misalign the boxes.
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        raise ValueError("cannot encode image")
    return encoded.tobytes()


def download_group(group: list[Member], out: Path, max_side: int, limiter: RateLimiter) -> int:
    limiter.wait()
    start = group[0].offset
    blob = fetch_range(ARCHIVE_URL, start, group[-1].end - 1)
    for member in group:
        jpeg = extract_member(blob, member.offset - start, member.size, member.crc)
        partial = out / f"{member.name}.part"
        partial.write_bytes(shrink(jpeg, max_side))
        partial.replace(out / member.name)
    return len(blob)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/raw/candor"))
    p.add_argument("--max-side", type=int, default=2560)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--requests-per-minute", type=int, default=120)
    p.add_argument("--max-gap-kb", type=int, default=1000)
    p.add_argument("--extra-classes", nargs="*", default=[])
    p.add_argument("--extra-per-class", type=int, default=300)
    p.add_argument("--limit", type=int, help="download only the first N images (smoke test)")
    p.add_argument("--dry-run", action="store_true", help="report the size and exit")
    args = p.parse_args()

    dataset, members = ensure_index(args.root)
    out = args.root / "images"
    out.mkdir(parents=True, exist_ok=True)
    selected = select_images(dataset, args.extra_classes, args.extra_per_class)
    missing = selected - {f.name for f in out.glob("*.jpg")}
    todo = sorted((m for m in members if m.name in missing), key=lambda m: m.offset)
    todo = todo[: args.limit]
    groups = group_members(todo, args.max_gap_kb * 1000)
    total = sum(g[-1].end - g[0].offset for g in groups)
    print(f"{len(selected)} selected, {len(todo)} to fetch in {len(groups)} requests, "
          f"{total / 1e9:.1f} GB", flush=True)
    if args.dry_run:
        return

    limiter = RateLimiter(args.requests_per_minute)
    started, received, images, errors = time.monotonic(), 0, 0, Counter()
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(download_group, g, out, args.max_side, limiter): g for g in groups}
        for count, job in enumerate(as_completed(jobs), start=1):
            try:
                received += job.result()
                images += len(jobs[job])
            except (OSError, ValueError, RuntimeError) as error:
                errors[f"{type(error).__name__}: {error}"[:100]] += 1
            if count % 200 == 0 or count == len(groups):
                minutes = (time.monotonic() - started) / 60
                print(f"{count}/{len(groups)} requests, {images} images, "
                      f"{received / 1e9:.1f} GB, {minutes:.0f} min", flush=True)
    if errors:
        raise SystemExit(f"{sum(errors.values())} requests failed, run again: {dict(errors)}")


if __name__ == "__main__":
    main()

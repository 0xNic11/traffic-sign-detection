from collections import Counter

import pytest

from tsd.prepare import (
    apply_buffer,
    assign_groups,
    distance_m,
    drop_duplicate_boxes,
    map_cell,
    yolo_line,
)


def test_duplicate_boxes_are_removed_but_other_classes_and_places_stay():
    boxes = [
        {"category_id": 1, "bbox": [10, 10, 50, 50]},
        {"category_id": 1, "bbox": [11, 10, 50, 50]},
        {"category_id": 2, "bbox": [10, 10, 50, 50]},
        {"category_id": 1, "bbox": [200, 10, 50, 50]},
    ]
    assert drop_duplicate_boxes(boxes) == [boxes[0], boxes[2], boxes[3]]


def test_yolo_line_normalises_and_clips_to_image():
    assert yolo_line(3, [50, 25, 100, 50], 200, 100) == "3 0.500000 0.500000 0.500000 0.500000"
    assert yolo_line(0, [-10, 0, 20, 10], 100, 100) == "0 0.050000 0.050000 0.100000 0.100000"


def test_map_cells_are_about_the_requested_size_in_canada():
    lat, lon = 45.42, -75.69
    cell = map_cell(lat, lon, 500)
    assert map_cell(lat + 0.02, lon, 500) != cell
    assert map_cell(lat, lon + 0.02, 500) != cell
    assert distance_m((lat, lon), (lat, lon + 0.01)) == pytest.approx(781, rel=0.01)


def test_every_split_receives_each_class():
    groups = {(i, 0): Counter({i % 3: 1}) for i in range(90)}
    assignment = assign_groups(groups, {"train": 0.8, "val": 0.1, "test": 0.1})
    assert set(assignment) == set(groups)
    for split, expected in (("train", 24), ("val", 3), ("test", 3)):
        counts = Counter(g[0] % 3 for g, s in assignment.items() if s == split)
        assert counts == {0: expected, 1: expected, 2: expected}


def test_buffer_drops_training_images_next_to_evaluation_images():
    split_of = {1: "test", 2: "train", 3: "train", 4: "val"}
    location = {1: (45.0, -75.0), 2: (45.0001, -75.0), 3: (45.01, -75.0), 4: (45.0002, -75.0)}
    assert apply_buffer(split_of, location, 50) == {2, 4}

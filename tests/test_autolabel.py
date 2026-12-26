from tsd.autolabel import missing_labels


def test_only_uncovered_detections_are_added_once():
    labels = ["7 0.500000 0.500000 0.100000 0.100000"]
    detections = [
        (3, [0.51, 0.5, 0.1, 0.1]),  # same sign as the existing label, different class
        (4, [0.2, 0.2, 0.1, 0.1]),
        (5, [0.2, 0.2, 0.1, 0.1]),  # duplicate of the sign just added
    ]
    added = missing_labels(labels, detections)
    assert added == ["4 0.200000 0.200000 0.100000 0.100000"]
    assert missing_labels(labels + added, detections) == []

import io
import zipfile

import cv2
import numpy as np
import pytest

from tsd.candor import Member, group_members, select_images, shrink
from tsd.remote_zip import extract_member


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_extract_member_reads_file_from_middle_of_archive(method):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", method) as archive:
        archive.writestr("a.jpg", b"first" * 50)
        archive.writestr("b.jpg", b"second" * 50)
        info = archive.getinfo("b.jpg")
    blob = buffer.getvalue()
    data = extract_member(blob, info.header_offset, info.compress_size, info.CRC)
    assert data == b"second" * 50
    with pytest.raises(ValueError, match="CRC"):
        extract_member(blob, info.header_offset, info.compress_size, info.CRC ^ 1)


def test_group_members_merges_only_nearby_files():
    a, b, c = Member("a", 0, 1000, 0), Member("b", 1500, 1000, 0), Member("c", 900_000, 1000, 0)
    assert group_members([c, a, b], max_gap=1000) == [[a, b], [c]]


def test_shrink_limits_longest_side_and_never_enlarges():
    def encoded(height, width):
        return cv2.imencode(".jpg", np.zeros((height, width, 3), np.uint8))[1].tobytes()

    def shape(jpeg):
        return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape[:2]

    assert shape(shrink(encoded(300, 400), 200)) == (150, 200)
    assert shape(shrink(encoded(30, 40), 200)) == (30, 40)


def test_select_images_skips_machine_labels_unless_requested():
    dataset = {
        "images": [{"id": i, "file_name": f"images\\{i}.jpg"} for i in (1, 2, 3)],
        "categories": [{"id": 0, "name": "stop"}, {"id": 1, "name": "yield"}],
        "annotations": [
            {"image_id": 1, "category_id": 0, "machine_labeled": 0},
            {"image_id": 2, "category_id": 0, "machine_labeled": 1},
            {"image_id": 3, "category_id": 1, "machine_labeled": 1},
        ],
    }
    assert select_images(dataset, [], 10) == {"1.jpg"}
    assert select_images(dataset, ["yield"], 10) == {"1.jpg", "3.jpg"}
    with pytest.raises(ValueError, match="unknown"):
        select_images(dataset, ["nope"], 10)

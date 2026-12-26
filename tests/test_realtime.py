import time

import numpy as np

from tsd.realtime import LabelVoter, LiveSource, draw, one_box_per_sign


def see(voter, cls, count, size=50, start=0):
    for i in range(count):
        name = voter.update(1, cls, confidence=0.8, size=size, frame=start + i)
    return name


def test_voter_waits_then_outvotes_a_single_wrong_frame():
    voter = LabelVoter(min_hits=5)
    assert see(voter, cls=7, count=4) is None
    assert see(voter, cls=7, count=1) == 7
    assert see(voter, cls=9, count=1) == 7


def test_voter_does_not_name_a_distant_sign():
    voter = LabelVoter(min_size=20)
    assert see(voter, cls=7, count=30, size=12) is None


def test_voter_needs_one_confident_sighting():
    voter = LabelVoter(min_confidence=0.5)
    for frame in range(10):
        assert voter.update(1, 7, 0.4, 50, frame) is None
    assert voter.update(1, 7, 0.6, 50, frame=10) == 7


def test_voter_stays_silent_while_labels_disagree():
    voter = LabelVoter()
    for _ in range(10):
        see(voter, cls=7, count=1)
        name = see(voter, cls=9, count=1)
    assert name is None


def test_close_views_outweigh_distant_ones():
    voter = LabelVoter(window=30)
    see(voter, cls=9, count=20, size=20)
    assert see(voter, cls=7, count=6, size=80) == 7


def test_voter_forgets_old_tracks():
    voter = LabelVoter(forget_after=10)
    voter.update(1, 0, 0.9, 50, frame=0)
    voter.update(2, 0, 0.9, 50, frame=8)
    voter.prune(frame=11)
    assert set(voter.history) == {2}


def test_overlapping_boxes_keep_the_most_confident():
    signs = [
        (3, (0, 0, 10, 10), 5, 0.4),
        (8, (1, 1, 11, 11), 6, 0.9),
        (9, (50, 50, 60, 60), 5, 0.6),
    ]
    assert [s[0] for s in one_box_per_sign(signs)] == [8, 9]


class FakeCamera:
    def __init__(self, count):
        self.count, self.sent, self.released = count, 0, False

    def read(self):
        if self.sent >= self.count:
            return False, None
        self.sent += 1
        time.sleep(0.002)
        return True, np.full((2, 2, 3), self.sent, np.uint8)

    def release(self):
        self.released = True


def test_live_source_skips_stale_frames_and_ends_cleanly():
    camera = FakeCamera(20)
    source = LiveSource(camera)
    assert source.read() is not None
    source.thread.join(timeout=5)
    assert source.read().index == 19
    assert source.read() is None
    source.close()
    assert camera.released


def test_draw_handles_box_at_top_edge():
    image = np.zeros((100, 200, 3), np.uint8)
    draw(image, (5, 0, 40, 30), "stop-en 90%")
    assert image.any()


def test_draw_shifts_label_left_at_right_edge():
    image = np.zeros((200, 640, 3), np.uint8)
    draw(image, (600, 100, 630, 130), "turn_right_ahead 90%")
    label_row = image[90]
    assert label_row[500].any()

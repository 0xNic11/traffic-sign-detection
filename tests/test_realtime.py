import time

import numpy as np

from tsd.realtime import LabelVoter, LiveSource, draw


def test_voter_waits_then_outvotes_a_single_wrong_frame():
    voter = LabelVoter(window=5, min_hits=3)
    assert voter.update(1, cls=7, confidence=0.8, frame=0) is None
    assert voter.update(1, cls=7, confidence=0.8, frame=1) is None
    assert voter.update(1, cls=9, confidence=0.9, frame=2) == 7


def test_voter_forgets_old_tracks():
    voter = LabelVoter(forget_after=10)
    voter.update(1, 0, 0.9, frame=0)
    voter.update(2, 0, 0.9, frame=8)
    voter.prune(frame=11)
    assert set(voter.history) == {2}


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

"""Gate crossing logic: what counts as an entry, an exit, or nothing."""
import numpy as np
import pytest

LINE_X = 640          # vertical gate from (640, 0) to (640, 720)


@pytest.fixture
def gate(cm):
    return cm.Gate(0, LINE_X, 0, LINE_X, 720, (0, 220, 255))


def walk(gate, tid, xs, y=360, cross_dist=55):
    """Feed one track through the gate; return the events it produced."""
    return [e for e in (gate.update(tid, x, y, cross_dist) for x in xs) if e]


def test_walking_across_counts_one_entry(gate):
    assert walk(gate, 1, range(500, 800, 10)) == ["entry"]
    assert (gate.entry, gate.exit) == (1, 0)


def test_walking_back_counts_one_exit(gate):
    assert walk(gate, 1, range(800, 500, -10)) == ["exit"]
    assert (gate.entry, gate.exit) == (0, 1)


def test_reversed_gate_swaps_entry_and_exit(gate):
    gate.reverse_direction()
    assert walk(gate, 1, range(500, 800, 10)) == ["exit"]


def test_dithering_on_the_line_counts_at_most_once(gate):
    # Someone standing on the line, their box jittering a few pixels either way.
    xs = [LINE_X - 30] + [LINE_X - 4, LINE_X + 4] * 20
    assert len(walk(gate, 1, xs)) <= 1


def test_one_frame_across_is_not_a_crossing(gate):
    # A single frame inside the band is box jitter, not a person walking
    # through (MIN_CROSS_FRAMES): approach from far away, then jump over.
    assert walk(gate, 1, [400, LINE_X + 40, LINE_X + 200]) == []


def test_tracker_id_reassigned_across_the_line_is_not_counted(gate):
    # Track 1 is on the left, then the same id turns up 360 px away on the
    # right: a different person who inherited the id, not a crossing.
    walk(gate, 1, [LINE_X - 40] * 5)
    assert walk(gate, 1, [LINE_X + 320, LINE_X + 30, LINE_X + 20]) == []
    assert gate.total == 0


def test_separate_people_are_counted_separately(gate):
    for tid in (1, 2, 3):
        walk(gate, tid, range(500, 800, 10))
    assert gate.entry == 3


def test_same_person_must_leave_before_counting_again(gate):
    walk(gate, 1, range(500, 800, 10))
    # turns round just past the band and walks back: a real second crossing
    walk(gate, 1, range(800, 400, -10))
    assert (gate.entry, gate.exit) == (1, 1)


def test_manager_ignores_untracked_boxes(cm):
    cfg = cm.Config()
    gm = cm.GateManager(cfg)
    gm.gates = [cm.Gate(0, LINE_X, 0, LINE_X, 720, (0, 220, 255))]
    for x in range(500, 800, 10):
        box = np.array([[x - 20, 300, x + 20, 420]], dtype=np.float32)
        gm.update_tracking(box, None)            # no ids: nothing to follow
    assert gm.total_entry == 0
    for x in range(500, 800, 10):
        box = np.array([[x - 20, 300, x + 20, 420]], dtype=np.float32)
        gm.update_tracking(box, np.array([7]))
    assert gm.total_entry == 1


def test_only_the_drawn_segment_counts(cm):
    # Two gates on the same row, left and right halves of the frame: someone
    # crossing on the left must not be counted by the right-hand gate.
    left = cm.Gate(0, 100, 400, 600, 400, (0, 220, 255))
    right = cm.Gate(1, 700, 400, 1200, 400, (0, 220, 255))
    for g in (left, right):
        for y in range(300, 500, 10):
            g.update(1, 350, y)
    assert (left.entry + left.exit, right.entry + right.exit) == (1, 0)

"""Scene-drift score: bounded, quiet on small changes, loud on real ones."""
import numpy as np
import pytest


@pytest.fixture
def drift(cm, tmp_path):
    d = cm.DriftDetector(window=30, threshold=0.40, log_path=str(tmp_path / "drift.csv"))
    yield d
    d.close()


def frame(level):
    return np.full((180, 320), level, dtype=np.uint8)


def run(d, counts, brightness=120):
    fired = [d.update(frame(b), c) for c, b in zip(counts, np.broadcast_to(brightness, len(counts)))]
    return fired


def test_people_entering_an_empty_room_do_not_explode_the_score(drift):
    # The reported case: 30 empty frames, then two people. The old formula
    # divided by 1e-5 and showed 176666.67.
    run(drift, [0] * 30 + [2] * 30)
    assert 0.0 <= drift.drift_score <= 1.0
    assert drift.drift_events == 0


def test_one_person_coming_and_going_is_not_drift(drift):
    fired = run(drift, ([0] * 10 + [1] * 10) * 12)
    assert not any(fired)
    assert drift.drift_events == 0


def test_a_real_change_in_crowd_level_is_drift(drift):
    assert run(drift, [5] * 30 + [20] * 30)[-1]
    assert drift.drift_score == pytest.approx(0.75)
    assert drift.drift_events == 1


def test_lights_going_down_is_drift(drift):
    run(drift, [3] * 60, brightness=[140] * 30 + [40] * 30)
    assert drift.drift_score == pytest.approx(100 / 140)
    assert drift.drift_events == 1


def test_a_steady_scene_scores_zero(drift):
    run(drift, [12] * 60)
    assert drift.drift_score == 0.0


def test_nothing_is_judged_before_two_full_windows(drift):
    assert not any(run(drift, [0] * 30 + [50] * 29))
    assert drift.drift_score == 0.0


def test_a_long_drift_is_one_event(drift):
    run(drift, [5] * 30 + [20] * 200)
    assert drift.drift_events == 1


@pytest.mark.parametrize("before, after", [(0, 0), (0, 1), (0, 1000), (1000, 0), (3, 4)])
def test_change_is_always_between_0_and_1(cm, before, after):
    assert 0.0 <= cm.DriftDetector._change(before, after, 5.0) <= 1.0

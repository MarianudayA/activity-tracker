"""Tests for activity classification, logging and reporting.

A whole working day replays here in milliseconds: sit down, get up, walk out,
come back. That is the payoff of keeping the classifier away from the camera.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "p09_activity"))

import movement_tracker as mt  # noqa: E402
import report as rp  # noqa: E402
from activity import (ABSENT, ACTIVE, MOVING, POSTURE_UNKNOWN, SITTING,  # noqa: E402
                      STANDING, STILL, ActivityTracker, Dwell, MotionMeter,
                      Sample, SedentaryReminder, SessionLog, load_log,
                      segments_from_rows)

DT = 1 / 30


def still_points(n=7, at=(100.0, 100.0)) -> np.ndarray:
    return np.tile(np.array(at, dtype=np.float64), (n, 1))


def feed_state(tracker, state_motion, seconds, start=0.0, dt=0.1, present=True,
               posture=POSTURE_UNKNOWN):
    """Hold one motion level for a while; returns the end time."""
    t = start
    while t < start + seconds:
        tracker.update(Sample(at=t, present=present, motion=state_motion,
                              posture=posture))
        t += dt
    return t


# -- motion --------------------------------------------------------------
def test_a_motionless_body_reads_zero():
    meter = MotionMeter()
    points = still_points()
    t = 0.0
    for _ in range(30):
        value = meter.update(points, scale=200.0, now=t)
        t += DT
    assert value == pytest.approx(0.0, abs=1e-9)


def test_movement_registers():
    """The bug this guards: comparing a frame against itself, always zero."""
    meter = MotionMeter(smoothing=1.0)
    t = 0.0
    value = 0.0
    for i in range(30):
        value = meter.update(still_points(at=(100.0 + i * 20, 100.0)),
                             scale=200.0, now=t)
        t += DT
    assert value > 0.5


def test_motion_is_measured_in_body_widths():
    """The same movement close up and far away must read the same."""
    near, far = MotionMeter(smoothing=1.0), MotionMeter(smoothing=1.0)
    t = 0.0
    near_value = far_value = 0.0
    for i in range(20):
        near_value = near.update(still_points(at=(100.0 + i * 40, 0.0)),
                                 scale=400.0, now=t)
        far_value = far.update(still_points(at=(50.0 + i * 10, 0.0)),
                               scale=100.0, now=t)
        t += DT
    assert near_value == pytest.approx(far_value, rel=0.01)


def test_a_dropped_stretch_of_frames_is_not_teleportation():
    """A five-second gap must not read as a superhuman lunge."""
    meter = MotionMeter(smoothing=1.0)
    meter.update(still_points(at=(0.0, 0.0)), scale=100.0, now=0.0)
    meter.update(still_points(at=(50.0, 0.0)), scale=100.0, now=0.05)
    calm = meter.value
    meter.update(still_points(at=(900.0, 0.0)), scale=100.0, now=5.0)
    assert meter.value == pytest.approx(calm)


def test_reset_forgets_the_previous_frame():
    meter = MotionMeter(smoothing=1.0)
    meter.update(still_points(at=(0.0, 0.0)), scale=100.0, now=0.0)
    meter.reset()
    assert meter.update(still_points(at=(500.0, 0.0)), scale=100.0, now=0.03) == 0.0


# -- dwell ---------------------------------------------------------------
def test_dwell_ignores_a_brief_change():
    d = Dwell("a", seconds=1.0)
    assert d.update("b", 0.0) is False
    assert d.update("b", 0.5) is False
    assert d.value == "a"


def test_dwell_commits_after_the_hold():
    d = Dwell("a", seconds=1.0)
    d.update("b", 0.0)
    assert d.update("b", 1.1) is True
    assert d.value == "b"


def test_dwell_restarts_when_the_candidate_flips():
    d = Dwell("a", seconds=1.0)
    d.update("b", 0.0)
    d.update("c", 0.9)
    assert d.update("b", 1.2) is False, "the b timer restarted when c appeared"


# -- classification ------------------------------------------------------
def test_states_follow_the_movement_level():
    assert ActivityTracker.classify(Sample(0, present=False)) == ABSENT
    assert ActivityTracker.classify(Sample(0, present=True, motion=0.0)) == STILL
    assert ActivityTracker.classify(Sample(0, present=True, motion=0.3)) == MOVING
    assert ActivityTracker.classify(Sample(0, present=True, motion=1.4)) == ACTIVE


def test_a_session_becomes_a_handful_of_segments_not_thousands():
    """Without the dwell, every noisy frame would start a new segment."""
    tracker = ActivityTracker(dwell=1.0)
    t = feed_state(tracker, 0.0, seconds=10)
    t = feed_state(tracker, 1.0, seconds=10, start=t)
    t = feed_state(tracker, 0.0, seconds=10, start=t)
    tracker.close(t)
    assert 3 <= len(tracker.segments) <= 5


def test_a_flicker_of_movement_does_not_split_a_still_stretch():
    tracker = ActivityTracker(dwell=1.5)
    t = feed_state(tracker, 0.0, seconds=10)
    tracker.update(Sample(at=t, present=True, motion=2.0))     # one twitch
    t = feed_state(tracker, 0.0, seconds=10, start=t + 0.1)
    tracker.close(t)
    # The session opens in `absent` before the first sample confirms a person,
    # so what matters is that the still stretch was not cut in two.
    assert [s.state for s in tracker.segments if s.state == STILL] == [STILL]


def test_the_first_segment_starts_at_the_session_start():
    """A session beginning at t=0 must not lose its opening stretch."""
    tracker = ActivityTracker(dwell=1.0)
    t = feed_state(tracker, 0.0, seconds=10)
    tracker.close(t)
    assert tracker.segments[0].start == 0.0


def test_totals_add_up_to_the_session():
    tracker = ActivityTracker(dwell=1.0)
    t = feed_state(tracker, 0.0, seconds=20)
    t = feed_state(tracker, 1.5, seconds=10, start=t)
    tracker.close(t)
    totals = tracker.totals(t)
    assert sum(totals.values()) == pytest.approx(t, abs=0.5)
    assert totals[STILL] > totals[ACTIVE]


def test_leaving_the_frame_reads_as_absent():
    tracker = ActivityTracker(dwell=1.0)
    t = feed_state(tracker, 0.0, seconds=10)
    t = feed_state(tracker, 0.0, seconds=10, start=t, present=False)
    assert tracker.state.value == ABSENT


def test_posture_is_tracked_separately_and_may_stay_unknown():
    """At a desk the legs are never visible; that must not be a wrong answer."""
    tracker = ActivityTracker(dwell=1.0, posture_dwell=1.0)
    t = feed_state(tracker, 0.0, seconds=10, posture=POSTURE_UNKNOWN)
    assert tracker.state.value == STILL
    assert tracker.posture.value == POSTURE_UNKNOWN

    t = feed_state(tracker, 0.0, seconds=10, start=t, posture=SITTING)
    assert tracker.posture.value == SITTING
    t = feed_state(tracker, 0.6, seconds=10, start=t, posture=STANDING)
    assert tracker.posture.value == STANDING


def test_longest_still_stretch_is_reported():
    tracker = ActivityTracker(dwell=1.0)
    t = feed_state(tracker, 0.0, seconds=20)
    t = feed_state(tracker, 1.5, seconds=5, start=t)
    t = feed_state(tracker, 0.0, seconds=8, start=t)
    t = feed_state(tracker, 1.5, seconds=5, start=t)
    tracker.close(t)
    assert 15 < tracker.longest(STILL) < 25


def test_open_segment_is_included_in_totals():
    tracker = ActivityTracker(dwell=1.0)
    t = feed_state(tracker, 0.0, seconds=12)
    assert tracker.segments, "the absent-to-still turn should have closed one"
    assert tracker.totals(t)[STILL] > 5
    assert tracker.timeline(t)[-1].end == pytest.approx(t)


# -- reminder ------------------------------------------------------------
def test_reminder_fires_after_the_configured_stretch():
    r = SedentaryReminder(after_minutes=1.0, repeat_minutes=1.0)
    assert r.update(STILL, 0.0) is False
    assert r.update(STILL, 30.0) is False
    assert r.update(STILL, 61.0) is True
    assert r.nudges == 1


def test_reminder_does_not_repeat_immediately():
    r = SedentaryReminder(after_minutes=1.0, repeat_minutes=5.0)
    r.update(STILL, 0.0)
    r.update(STILL, 61.0)
    assert r.update(STILL, 90.0) is False
    assert r.update(STILL, 400.0) is True


def test_getting_up_resets_the_reminder():
    r = SedentaryReminder(after_minutes=1.0)
    r.update(STILL, 0.0)
    r.update(STILL, 40.0)
    r.update(ACTIVE, 45.0)              # stood up and moved
    assert r.update(STILL, 50.0) is False
    assert r.update(STILL, 80.0) is False, "the clock restarted when they moved"
    assert r.sitting_seconds(80.0) == pytest.approx(30.0)


def test_walking_away_also_resets_it():
    r = SedentaryReminder(after_minutes=1.0)
    r.update(STILL, 0.0)
    r.update(ABSENT, 30.0)
    assert r.sitting_seconds(30.0) == 0.0


# -- logging -------------------------------------------------------------
def test_log_writes_at_the_sampling_interval(tmp_path):
    log = SessionLog(directory=tmp_path, interval=1.0, filename="s.csv")
    t = 0.0
    for _ in range(300):                # 10 seconds at 30 fps
        log.write(Sample(at=t, present=True, motion=0.2), STILL)
        t += DT
    log.close()
    assert 9 <= log.rows <= 12, "one row a second, not one a frame"


def test_log_round_trips(tmp_path):
    log = SessionLog(directory=tmp_path, interval=0.0, filename="s.csv")
    for i in range(5):
        log.write(Sample(at=1_700_000_000 + i, present=True, motion=i * 0.1,
                         posture=SITTING), MOVING)
    path = log.close()

    rows = load_log(path)
    assert len(rows) == 5
    assert rows[0]["state"] == MOVING
    assert rows[0]["posture"] == SITTING
    assert rows[4]["motion"] == pytest.approx(0.4)
    assert rows[0]["present"] is True


def test_no_file_is_created_until_something_is_written(tmp_path):
    log = SessionLog(directory=tmp_path, filename="s.csv")
    assert log.close() is None
    assert not (tmp_path / "s.csv").exists()


def test_segments_are_rebuilt_from_the_log():
    rows = ([{"epoch": float(i), "state": STILL, "posture": SITTING,
              "motion": 0.0, "present": True, "iso": ""} for i in range(10)]
            + [{"epoch": float(10 + i), "state": ACTIVE, "posture": STANDING,
                "motion": 1.0, "present": True, "iso": ""} for i in range(5)])
    segments = segments_from_rows(rows)
    assert [s.state for s in segments] == [STILL, ACTIVE]
    assert segments[0].seconds == pytest.approx(9.0)


def test_segments_from_an_empty_log_are_empty():
    assert segments_from_rows([]) == []


# -- report --------------------------------------------------------------
def make_log(tmp_path) -> Path:
    log = SessionLog(directory=tmp_path, interval=0.0, filename="activity-test.csv")
    base = 1_700_000_000
    for i in range(40):
        state = STILL if i < 25 else ACTIVE
        log.write(Sample(at=base + i * 2, present=True,
                         motion=0.02 if i < 25 else 0.9, posture=SITTING), state)
    return log.close()


def test_report_writes_a_chart(tmp_path):
    path = make_log(tmp_path)
    out = tmp_path / "chart.png"
    assert rp.main([str(path), "--out", str(out)]) == 0
    assert out.exists() and out.stat().st_size > 5000


def test_report_summary_mentions_the_longest_still_stretch(tmp_path, capsys):
    path = make_log(tmp_path)
    rp.main([str(path), "--out", str(tmp_path / "c.png")])
    printed = capsys.readouterr().out
    assert "longest unbroken still stretch" in printed
    assert "still" in printed and "active" in printed


def test_report_refuses_a_log_with_nothing_in_it(tmp_path, capsys):
    log = SessionLog(directory=tmp_path, interval=0.0, filename="activity-tiny.csv")
    log.write(Sample(at=1.0, present=True), STILL)
    path = log.close()
    assert rp.main([str(path), "--out", str(tmp_path / "c.png")]) == 1
    assert "too few samples" in capsys.readouterr().out


def test_quitting_charts_the_session_and_opens_it(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(mt.os, "startfile", opened.append, raising=False)
    path = make_log(tmp_path)
    mt.open_chart(path)
    assert opened == [path.with_suffix(".png")]
    assert opened[0].exists()


def test_a_failed_chart_does_not_crash_the_exit(tmp_path, capsys):
    mt.open_chart(tmp_path / "missing.csv")
    assert "session data is safe" in capsys.readouterr().out


def test_clock_reads_as_minutes_and_seconds():
    assert [mt.clock(s) for s in (0, 7.9, 65, 3600)] == ["0:00", "0:07", "1:05", "60:00"]

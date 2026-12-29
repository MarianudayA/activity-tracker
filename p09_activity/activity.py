"""Activity classification and session logging.

Two lessons from earlier projects come together here.

From the posture detector: measure what is actually visible. Sitting and
standing can only be told apart when the knees are in frame, which at a desk
they never are -- so posture is reported separately from activity and is
allowed to be unknown, rather than being guessed and quietly poisoning the log.

From the rep counter: an instant is not a state. Motion measured on one frame
is noise; a person is "active" only once they have been moving for a while.
Every state here has to be held before it is committed, which is also what
makes the log readable -- without it a session becomes thousands of one-frame
segments instead of a dozen meaningful ones.

The output is a time series: one row per sample, and segments derived from it.
That is what makes the session answerable after the fact -- how long was I at
the desk, what was my longest unbroken sit, when did I actually move.
"""

from __future__ import annotations

import csv
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

# Activity states, in order of energy.
ABSENT, STILL, MOVING, ACTIVE = "absent", "still", "moving", "active"
# Posture, when the lower body can be seen.
SITTING, STANDING, POSTURE_UNKNOWN = "sitting", "standing", "unknown"

DEFAULT_LOG = Path(__file__).resolve().parent / "data"


@dataclass
class Sample:
    """One frame's measurements."""

    at: float
    present: bool
    motion: float = 0.0             # body-widths per second
    posture: str = POSTURE_UNKNOWN


@dataclass
class Segment:
    """A stretch of time in one state."""

    state: str
    posture: str
    start: float
    end: float

    @property
    def seconds(self) -> float:
        return max(0.0, self.end - self.start)


class MotionMeter:
    """How fast the body is moving, in body-widths per second.

    Dividing by shoulder width is what makes the number comparable: the same
    wave measured in pixels is four times larger up close than across the room.
    """

    LANDMARKS = None                # set by the caller; None means all of them

    def __init__(self, smoothing: float = 0.35, landmarks=None):
        self.smoothing = smoothing
        self.landmarks = landmarks
        self.value = 0.0
        self._previous = None
        self._previous_at = None

    def update(self, points: np.ndarray, scale: float, now: float) -> float:
        pts = points if self.landmarks is None else points[list(self.landmarks)]
        pts = np.asarray(pts, dtype=np.float64)
        scale = max(1e-6, float(scale))

        if self._previous is None or self._previous.shape != pts.shape:
            self._previous, self._previous_at = pts, now
            return self.value

        previous, elapsed = self._previous, now - self._previous_at
        self._previous, self._previous_at = pts, now
        if elapsed <= 1e-6 or elapsed > 1.0:
            # A long gap means frames were missed; the implied speed is fiction.
            return self.value

        travelled = float(np.mean(np.linalg.norm(pts - previous, axis=1)))
        instant = travelled / scale / elapsed
        self.value = self.smoothing * instant + (1 - self.smoothing) * self.value
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._previous = None
        self._previous_at = None


class Dwell:
    """Commits to a new value only once it has persisted long enough."""

    def __init__(self, initial: str, seconds: float = 1.5):
        self.seconds = seconds
        self.value = initial
        self.changed_at = 0.0
        self._candidate = initial
        self._since = 0.0

    def update(self, candidate: str, now: float) -> bool:
        """Returns True on the update where the committed value changes."""
        if candidate != self._candidate:
            self._candidate = candidate
            self._since = now
            return False
        if candidate == self.value:
            return False
        if now - self._since < self.seconds:
            return False
        self.value = candidate
        self.changed_at = now
        return True

    def held_for(self, now: float) -> float:
        return max(0.0, now - self.changed_at)


class ActivityTracker:
    """Classifies activity over time and slices the session into segments."""

    STILL_BELOW = 0.12              # body-widths per second
    ACTIVE_ABOVE = 0.55

    def __init__(self, dwell: float = 1.5, posture_dwell: float = 2.5):
        self.state = Dwell(ABSENT, dwell)
        self.posture = Dwell(POSTURE_UNKNOWN, posture_dwell)
        self.segments: list[Segment] = []
        self.history: deque[Sample] = deque(maxlen=20000)
        self._segment_start: float | None = None
        self.started_at: float | None = None
        self.last_at: float | None = None

    @classmethod
    def classify(cls, sample: Sample) -> str:
        if not sample.present:
            return ABSENT
        if sample.motion >= cls.ACTIVE_ABOVE:
            return ACTIVE
        if sample.motion >= cls.STILL_BELOW:
            return MOVING
        return STILL

    def update(self, sample: Sample) -> Segment | None:
        """Feed one frame. Returns the finished Segment when the state turns."""
        now = sample.at
        if self.started_at is None:
            self.started_at = now
            self._segment_start = now
            self.state.changed_at = now
            self.posture.changed_at = now
        self.last_at = now
        self.history.append(sample)

        self.posture.update(sample.posture, now)

        # Read the committed state before the dwell can flip it: the segment
        # being closed belongs to what came before, not what comes next.
        closing_state = self.state.value
        closing_posture = self.posture.value
        if not self.state.update(self.classify(sample), now):
            return None

        # `or now` would be wrong here: a segment starting at t=0.0 is falsy,
        # and the session would silently lose its first stretch.
        start = self._segment_start if self._segment_start is not None else now
        finished = Segment(state=closing_state, posture=closing_posture,
                           start=start, end=now)
        self._segment_start = now
        self.segments.append(finished)
        return finished

    def close(self, now: float | None = None) -> Segment | None:
        """End the open segment -- called when the session finishes."""
        now = time.time() if now is None else now
        if self._segment_start is None or now <= self._segment_start:
            return None
        segment = Segment(state=self.state.value, posture=self.posture.value,
                          start=self._segment_start, end=now)
        self.segments.append(segment)
        self._segment_start = now
        return segment

    def open_segment(self, now: float) -> Segment | None:
        """The segment still in progress, so callers need not poke at internals."""
        if self._segment_start is None or now <= self._segment_start:
            return None
        return Segment(state=self.state.value, posture=self.posture.value,
                       start=self._segment_start, end=now)

    def timeline(self, now: float) -> list[Segment]:
        """Every segment including the open one -- what a chart wants."""
        open_now = self.open_segment(now)
        return self.segments + ([open_now] if open_now else [])

    def totals(self, now: float | None = None) -> dict[str, float]:
        """Seconds spent in each state, including the segment still open."""
        now = self.last_at if now is None else now
        out: dict[str, float] = {}
        for segment in self.segments:
            out[segment.state] = out.get(segment.state, 0.0) + segment.seconds
        if self._segment_start is not None and now is not None and now > self._segment_start:
            out[self.state.value] = out.get(self.state.value, 0.0) + (now - self._segment_start)
        return out

    @property
    def session_seconds(self) -> float:
        if self.started_at is None or self.last_at is None:
            return 0.0
        return self.last_at - self.started_at

    def longest(self, state: str) -> float:
        spans = [s.seconds for s in self.segments if s.state == state]
        return max(spans) if spans else 0.0

    def summary(self) -> str:
        totals = self.totals()
        if not totals:
            return "no activity recorded"
        parts = [f"{state} {seconds / 60:.1f}m"
                 for state, seconds in sorted(totals.items(), key=lambda kv: -kv[1])]
        return f"{self.session_seconds / 60:.1f} min session: " + ", ".join(parts)


class SedentaryReminder:
    """Nudges after a stretch of sitting still, then waits before nudging again."""

    def __init__(self, after_minutes: float = 30.0, repeat_minutes: float = 10.0):
        self.after = after_minutes * 60
        self.repeat = repeat_minutes * 60
        self.still_since: float | None = None
        self.last_nudge: float | None = None
        self.nudges = 0

    def update(self, state: str, now: float) -> bool:
        """Returns True on the frame a nudge should fire."""
        if state in (ABSENT, ACTIVE) or (state == MOVING):
            self.still_since = None
            return False

        if self.still_since is None:
            self.still_since = now
            return False
        if now - self.still_since < self.after:
            return False
        if self.last_nudge is not None and now - self.last_nudge < self.repeat:
            return False
        self.last_nudge = now
        self.nudges += 1
        return True

    def sitting_seconds(self, now: float) -> float:
        return 0.0 if self.still_since is None else max(0.0, now - self.still_since)


class SessionLog:
    """Writes the time series to CSV, one row every `interval` seconds.

    Sampling rather than logging every frame keeps an hour's session to a few
    thousand rows while losing nothing that matters at this timescale.
    """

    HEADER = ["iso", "epoch", "state", "posture", "motion", "present"]

    def __init__(self, directory=DEFAULT_LOG, interval: float = 1.0,
                 filename: str | None = None):
        self.directory = Path(directory)
        self.interval = interval
        self.path = self.directory / (
            filename or f"activity-{time.strftime('%Y%m%d-%H%M%S')}.csv")
        self.rows = 0
        self._last_write: float | None = None
        self._handle = None
        self._writer = None

    def _open(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._handle)
        self._writer.writerow(self.HEADER)

    def write(self, sample: Sample, state: str, force: bool = False) -> bool:
        if not force and self._last_write is not None:
            if sample.at - self._last_write < self.interval:
                return False
        if self._writer is None:
            self._open()
        self._last_write = sample.at
        self._writer.writerow([
            datetime.fromtimestamp(sample.at).isoformat(timespec="seconds"),
            f"{sample.at:.3f}", state, sample.posture,
            f"{sample.motion:.4f}", int(sample.present),
        ])
        self.rows += 1
        return True

    def close(self) -> Path | None:
        if self._handle is None:
            return None
        self._handle.flush()
        self._handle.close()
        self._handle = None
        return self.path


def load_log(path) -> list[dict]:
    """Read a session CSV back into plain dictionaries."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as fh:
        rows = []
        for row in csv.DictReader(fh):
            rows.append({
                "iso": row["iso"],
                "epoch": float(row["epoch"]),
                "state": row["state"],
                "posture": row["posture"],
                "motion": float(row["motion"]),
                "present": bool(int(row["present"])),
            })
    return rows


def segments_from_rows(rows: list[dict]) -> list[Segment]:
    """Collapse a row-per-sample log into runs of the same state."""
    segments: list[Segment] = []
    if not rows:
        return segments
    start = rows[0]["epoch"]
    state = rows[0]["state"]
    posture = rows[0]["posture"]
    for previous, row in zip(rows, rows[1:]):
        if row["state"] != state:
            segments.append(Segment(state=state, posture=posture,
                                    start=start, end=previous["epoch"]))
            start, state, posture = previous["epoch"], row["state"], row["posture"]
    segments.append(Segment(state=state, posture=posture,
                            start=start, end=rows[-1]["epoch"]))
    return segments

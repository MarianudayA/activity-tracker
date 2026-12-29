"""Project 9, part 2 -- turn a session log into a chart.

    python p09_activity/report.py                 # the most recent session
    python p09_activity/report.py activity-20260819-141020.csv

Prints the numbers and writes a PNG next to the CSV: a timeline of what you
were doing, the movement trace underneath it, and where the time went.

This is the point of logging a time series rather than a running total. A
counter can tell you that you sat for four hours; only the series can tell you
that it was one unbroken four-hour block.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")               # write files, never open a window
import matplotlib.dates as mdates   # noqa: E402
import matplotlib.pyplot as plt     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from activity import (ABSENT, ACTIVE, DEFAULT_LOG, MOVING, STILL,  # noqa: E402
                      load_log, segments_from_rows)

COLORS = {ABSENT: "#5a5a5a", STILL: "#4a90d9", MOVING: "#5cc46f", ACTIVE: "#f0a132"}
ORDER = [ACTIVE, MOVING, STILL, ABSENT]


def latest_log(directory=DEFAULT_LOG) -> Path:
    directory = Path(directory)
    logs = sorted(directory.glob("activity-*.csv"))
    if not logs:
        raise SystemExit(
            f"no session logs in {directory}\n"
            "record one first:  python p09_activity/movement_tracker.py")
    return logs[-1]


def resolve(name: str | None) -> Path:
    if not name:
        return latest_log()
    path = Path(name)
    return path if path.exists() else DEFAULT_LOG / name


def describe(rows, segments) -> list[str]:
    """The numbers worth reading out loud."""
    span = rows[-1]["epoch"] - rows[0]["epoch"]
    totals: dict[str, float] = {}
    for segment in segments:
        totals[segment.state] = totals.get(segment.state, 0.0) + segment.seconds

    out = [
        f"session   {datetime.fromtimestamp(rows[0]['epoch']):%Y-%m-%d %H:%M}"
        f" for {span / 60:.1f} min",
        f"samples   {len(rows)} rows, {len(segments)} segments",
    ]
    for state in ORDER:
        if state in totals:
            share = totals[state] / span * 100 if span else 0
            out.append(f"{state:<9} {totals[state] / 60:6.1f} min  ({share:4.1f}%)")

    still = [s.seconds for s in segments if s.state == STILL]
    if still:
        out.append(f"longest unbroken still stretch: {max(still) / 60:.1f} min")
    moved = [s for s in segments if s.state in (MOVING, ACTIVE)]
    out.append(f"times you got moving: {len(moved)}")
    postures = {s.posture for s in segments} - {"unknown"}
    if postures:
        out.append(f"postures seen: {', '.join(sorted(postures))}")
    return out


def build_chart(rows, segments, out_path: Path) -> Path:
    times = [datetime.fromtimestamp(r["epoch"]) for r in rows]
    motion = [r["motion"] for r in rows]
    # Minutes are useless labels for a two-minute session and clutter for a
    # three-hour one, so the format follows the span.
    span = rows[-1]["epoch"] - rows[0]["epoch"]
    clock = mdates.DateFormatter("%H:%M:%S" if span < 600 else "%H:%M")

    fig, (timeline, trace, split) = plt.subplots(
        3, 1, figsize=(11, 7),
        gridspec_kw={"height_ratios": [1, 3, 2], "hspace": 0.45})
    fig.patch.set_facecolor("#141414")

    for axis in (timeline, trace, split):
        axis.set_facecolor("#1c1c1c")
        axis.tick_params(colors="#b0b0b0", labelsize=8)
        for spine in axis.spines.values():
            spine.set_color("#3a3a3a")

    # -- timeline strip --------------------------------------------------
    for segment in segments:
        start = mdates.date2num(datetime.fromtimestamp(segment.start))
        width = mdates.date2num(datetime.fromtimestamp(segment.end)) - start
        timeline.barh(0, width, left=start, height=1,
                      color=COLORS.get(segment.state, "#777"))
    timeline.set_yticks([])
    timeline.set_title("what you were doing", color="#e8e8e8", fontsize=10, loc="left")
    timeline.xaxis_date()
    timeline.xaxis.set_major_formatter(clock)
    timeline.set_xlim(mdates.date2num(times[0]), mdates.date2num(times[-1]))

    # -- movement trace --------------------------------------------------
    trace.plot(times, motion, color="#5cc46f", linewidth=1.0)
    trace.fill_between(times, motion, color="#5cc46f", alpha=0.18)
    trace.axhline(0.12, color="#4a90d9", linewidth=0.8, linestyle="--")
    trace.axhline(0.55, color="#f0a132", linewidth=0.8, linestyle="--")
    trace.set_ylabel("movement\n(body-widths/s)", color="#b0b0b0", fontsize=8)
    trace.set_xlim(times[0], times[-1])
    trace.xaxis.set_major_formatter(clock)

    # -- where the time went ---------------------------------------------
    totals: dict[str, float] = {}
    for segment in segments:
        totals[segment.state] = totals.get(segment.state, 0.0) + segment.seconds
    present = [s for s in ORDER if s in totals]
    split.barh(present, [totals[s] / 60 for s in present],
               color=[COLORS[s] for s in present])
    split.set_xlabel("minutes", color="#b0b0b0", fontsize=8)
    split.invert_yaxis()

    fig.suptitle(f"activity session  ·  {datetime.fromtimestamp(rows[0]['epoch']):%d %b %H:%M}",
                 color="#e8e8e8", fontsize=12, x=0.09, ha="left")
    fig.savefig(out_path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Chart an activity session")
    ap.add_argument("log", nargs="?", help="CSV file (default: the most recent)")
    ap.add_argument("--out", help="where to write the PNG")
    args = ap.parse_args(argv)

    path = resolve(args.log)
    rows = load_log(path)
    if len(rows) < 2:
        print(f"{path.name} has too few samples to chart")
        return 1

    segments = segments_from_rows(rows)
    print(f"reading {path}")
    for line in describe(rows, segments):
        print("  " + line)

    out = Path(args.out) if args.out else path.with_suffix(".png")
    build_chart(rows, segments, out)
    print(f"chart written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

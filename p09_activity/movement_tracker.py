"""Project 9 -- Movement / Activity Tracker.

Watches how much you actually move over a session, logs it as a time series,
and nudges you when you have been still too long.

    python p09_activity/movement_tracker.py
    python p09_activity/movement_tracker.py --sit-minutes 20 --no-sound

It beeps after 30 minutes without moving. When you quit, a chart of the session
opens by itself. The chart and its CSV stay in p09_activity/data/ on your
computer. To chart an older session:

    python p09_activity/report.py

Keys:  q / ESC quit  |  r reset session  |  s sound  |  d debug
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from activity import (ABSENT, ACTIVE, MOVING, POSTURE_UNKNOWN,  # noqa: E402
                      SITTING, STANDING, STILL, ActivityTracker, MotionMeter,
                      Sample, SedentaryReminder, SessionLog, load_log,
                      segments_from_rows)

from common.camera import CameraStream  # noqa: E402
from common.geometry import joint_angle  # noqa: E402
from common.hud import (AMBER, BLUE, FpsMeter, GREEN, GREY, WHITE, bar, lines, panel,  # noqa: E402
                        save_shot, status_bar, text)
from common.pose import (LEFT_ANKLE, LEFT_HIP, LEFT_KNEE, LEFT_SHOULDER,  # noqa: E402
                         LEFT_WRIST, NOSE, RIGHT_ANKLE, RIGHT_HIP, RIGHT_KNEE,
                         RIGHT_SHOULDER, RIGHT_WRIST, PoseTracker)

# Landmarks steady enough to measure movement from: torso corners, wrists, head.
MOTION_LANDMARKS = (NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_WRIST, RIGHT_WRIST,
                    LEFT_HIP, RIGHT_HIP)

STATE_COLORS = {ABSENT: (150, 150, 150), STILL: BLUE, MOVING: GREEN, ACTIVE: AMBER}
STATE_NAMES = {ABSENT: "not in view"}       # the others read fine as they are
TIMELINE_SECONDS = 300.0


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def read_posture(pose) -> str:
    """Sitting or standing, but only when the legs are actually visible."""
    for hip, knee, ankle in ((LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
                             (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE)):
        if pose.visible(hip, knee, ankle, threshold=0.6):
            angle = joint_angle(pose.pts[hip], pose.pts[knee], pose.pts[ankle])
            if angle < 125:
                return SITTING
            if angle > 155:
                return STANDING
            return POSTURE_UNKNOWN
    return POSTURE_UNKNOWN


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Track movement and activity over time")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--sit-minutes", type=float, default=30.0,
                    help="minutes of stillness before a nudge")
    ap.add_argument("--interval", type=float, default=1.0,
                    help="seconds between logged samples")
    ap.add_argument("--no-log", action="store_true", help="do not write a CSV")
    ap.add_argument("--sound", action=argparse.BooleanOptionalAction, default=True,
                    help="beep when it is time to move")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--selftest", type=int, default=0, metavar="N")
    ap.add_argument("--shot", metavar="PATH",
                    help="save one composed frame, overlay included, to PATH and exit")
    args = ap.parse_args(argv)
    # --shot reuses the selftest path, which builds exactly the frame imshow
    # would receive; 30 frames lets meters and state text settle first.
    if args.shot:
        args.selftest = args.selftest or 30
        if "camera" in vars(args):
            args.camera = -1     # synthetic backdrop: no webcam, nobody's room
    return args


def nudge() -> None:
    try:
        import winsound

        winsound.Beep(520, 200)
    except Exception:
        pass


def open_chart(log_path: Path) -> None:
    """Chart the finished session and show it; quitting must never crash over this."""
    try:
        from report import build_chart      # matplotlib is slow to load: only on exit

        rows = load_log(log_path)
        if len(rows) < 2:
            return
        chart = build_chart(rows, segments_from_rows(rows), log_path.with_suffix(".png"))
        print(f"your session chart: {chart}")
        if hasattr(os, "startfile"):        # Windows only
            os.startfile(chart)
    except Exception as exc:
        print(f"could not draw the chart ({exc}); the session data is safe")


def draw_timeline(frame, tracker, now: float, x: int, y: int, w: int, h: int) -> None:
    """The last few minutes as a coloured strip -- the session at a glance."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), (30, 30, 30), -1)
    span = TIMELINE_SECONDS
    start = now - span

    for segment in tracker.timeline(now):
        if segment.end < start:
            continue
        a = max(segment.start, start)
        x0 = x + int(w * (a - start) / span)
        x1 = x + int(w * (min(segment.end, now) - start) / span)
        cv2.rectangle(frame, (x0, y), (max(x1, x0 + 1), y + h),
                      STATE_COLORS.get(segment.state, GREY), -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 80, 80), 1)
    text(frame, f"last {span / 60:.0f} min", (x, y - 8), 0.55, WHITE)
    text(frame, "now", (x + w - 36, y - 8), 0.55, WHITE)


def main(argv=None) -> int:
    args = parse_args(argv)
    tracker = ActivityTracker()
    motion = MotionMeter(landmarks=MOTION_LANDMARKS)
    reminder = SedentaryReminder(after_minutes=args.sit_minutes)
    log = None if args.no_log else SessionLog(interval=args.interval)
    fps_meter = FpsMeter()
    sound = args.sound
    debug = args.debug

    with CameraStream(args.camera, args.width, args.height) as cam, \
            PoseTracker(model="pose_landmarker_lite.task") as poses:
        window = "Movement Tracker"
        if not args.selftest:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 1120, 630)

        rendered = 0
        while True:
            frame = cam.read()
            if frame is None:
                continue
            h, w = frame.shape[:2]
            now = time.time()
            fps = fps_meter.tick()

            pose = poses.process(frame)
            if pose is None:
                motion.reset()
                sample = Sample(at=now, present=False)
            else:
                scale = pose.shoulder_width or pose.torso_height
                speed = motion.update(pose.pts, scale, now)
                sample = Sample(at=now, present=True, motion=speed,
                                posture=read_posture(pose))
                poses.draw(frame, pose, STATE_COLORS.get(tracker.state.value, GREY),
                           upper_body_only=False)

            tracker.update(sample)
            if log is not None:
                log.write(sample, tracker.state.value)
            if reminder.update(tracker.state.value, now):
                if sound:
                    nudge()

            state = tracker.state.value
            colour = STATE_COLORS.get(state, GREY)

            # -- headline ---------------------------------------------------
            panel(frame, 0, 0, 360, 96, alpha=0.5)
            text(frame, STATE_NAMES.get(state, state).upper(), (16, 44), 1.0, colour, 2)
            held = tracker.state.held_for(now)
            text(frame, f"for {clock(held)}", (16, 78), 0.7, WHITE)
            if tracker.posture.value != POSTURE_UNKNOWN:
                text(frame, tracker.posture.value, (230, 44), 0.7, WHITE)

            # -- movement meter ---------------------------------------------
            text(frame, "movement", (16, 124), 0.6, WHITE)
            bar(frame, 130, 110, 220, 14, min(1.0, sample.motion / 1.2), color=colour)

            # -- totals -----------------------------------------------------
            totals = tracker.totals(now)
            # Drawn in the state colours, so it doubles as the timeline's legend.
            panel(frame, 8, 146, 260, 36 + 26 * len(totals), alpha=0.5)
            text(frame, "this session", (16, 170), 0.6, WHITE)
            for i, (name, seconds) in enumerate(sorted(totals.items(),
                                                       key=lambda kv: -kv[1])):
                y = 198 + i * 26
                text(frame, STATE_NAMES.get(name, name), (16, y), 0.6, STATE_COLORS[name])
                text(frame, clock(seconds), (180, y), 0.6, WHITE)

            sitting = reminder.sitting_seconds(now)
            overdue = sitting >= reminder.after
            text(frame, f"still for {clock(sitting)}   reminder at {args.sit_minutes:g} min",
                 (16, h - 112), 0.6, AMBER if overdue else WHITE)

            draw_timeline(frame, tracker, now, 16, h - 74, w - 32, 22)

            # Stays up until they move: a 3-second flash is missed by anyone
            # looking at another window.
            prompt = ("time to move" if overdue else
                      "sit where the camera sees your head and shoulders"
                      if pose is None and state == ABSENT else "")
            if prompt:
                scale = 1.4 if overdue else 1.0
                size = cv2.getTextSize(prompt, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0]
                text(frame, prompt, ((w - size[0]) // 2, h // 2), scale,
                     AMBER if overdue else WHITE, 2)

            if debug:
                lines(frame, [
                    f"segments {len(tracker.segments)}",
                    f"samples  {len(tracker.history)}",
                    f"logged   {0 if log is None else log.rows}",
                    f"nudges   {reminder.nudges}",
                ], x=w - 220, y=40, scale=0.45, line_h=18, color=GREY)

            status_bar(frame, fps, f"session {clock(tracker.session_seconds)}"
                                   f"   r restart   s sound {'on' if sound else 'off'}")

            rendered += 1
            if args.selftest:
                if rendered >= args.selftest:
                    print(f"selftest ok: {rendered} frames, {fps:.1f} FPS, "
                          f"state={state}, motion={sample.motion:.3f}, "
                          f"posture={sample.posture}, "
                          f"segments={len(tracker.segments)}, "
                          f"logged={0 if log is None else log.rows}")
                    if args.shot:
                        save_shot(args.shot, frame)
                    break
                continue

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                tracker = ActivityTracker()
                reminder = SedentaryReminder(after_minutes=args.sit_minutes)
                motion.reset()
            if key == ord("s"):
                sound = not sound
            if key == ord("d"):
                debug = not debug
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    tracker.close(time.time())
    cv2.destroyAllWindows()
    print(tracker.summary())
    if log is not None:
        path = log.close()
        if path is not None:
            print(f"logged {log.rows} samples to {path}")
            if not args.selftest:
                open_chart(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

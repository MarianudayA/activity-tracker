# Activity Tracker

Watches how much you actually move over a session, logs it as a time series,
and nudges you when you have been still too long.

## Try it — no coding needed (Windows)

1. Install [Python 3.12](https://www.python.org/downloads/release/python-31210/).
   During install, tick **"Add python.exe to PATH"**.
2. On this page, click **Code → Download ZIP**, then unzip it.
3. Double-click **`Start.bat`**. The first run sets everything up (a few
   minutes, once); after that it opens straight away.

You need a webcam. Everything runs on your computer — nothing is uploaded.

## Setup for developers (any OS)

```
git clone https://github.com/MarianudayA/activity-tracker.git
cd activity-tracker
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py pose_landmarker_lite.task
python p09_activity/movement_tracker.py
```

Tests: `pip install pytest && pytest -q`

## About

    python p09_activity/movement_tracker.py
    python p09_activity/movement_tracker.py --sit-minutes 20 --no-sound

It beeps after 30 minutes without moving. When you quit, a chart of the session
opens by itself. The chart and its CSV stay in p09_activity/data/ on your
computer. To chart an older session:

    python p09_activity/report.py

Keys:  q / ESC quit  |  r reset session  |  s sound  |  d debug

## The interface

<img src="p09_activity/output/ui.png" width="640" alt="Project 9 — Movement / Activity Tracker on screen">

Captured with `--shot`, which renders the real display over a
synthetic backdrop — no camera, and nobody's room in the frame.
Point it at a live session with `--camera 0 --shot mine.png`.

## Run

```
python p09_activity/movement_tracker.py
```

<details><summary>Options</summary>

```
usage: movement_tracker.py [-h] [--camera CAMERA] [--width WIDTH]
                           [--height HEIGHT] [--sit-minutes SIT_MINUTES]
                           [--interval INTERVAL] [--no-log]
                           [--sound | --no-sound] [--debug] [--selftest N]
                           [--shot PATH]

Track movement and activity over time

options:
  -h, --help            show this help message and exit
  --camera CAMERA
  --width WIDTH
  --height HEIGHT
  --sit-minutes SIT_MINUTES
                        minutes of stillness before a nudge
  --interval INTERVAL   seconds between logged samples
  --no-log              do not write a CSV
  --sound, --no-sound   beep when it is time to move
  --debug
  --selftest N
  --shot PATH           save one composed frame, overlay included, to PATH and
                        exit
```

</details>

```
python p09_activity/report.py
```

<details><summary>Options</summary>

```
usage: report.py [-h] [--out OUT] [log]

Chart an activity session

positional arguments:
  log         CSV file (default: the most recent)

options:
  -h, --help  show this help message and exit
  --out OUT   where to write the PNG
```

</details>

## Files

| File | Role |
| --- | --- |
| `activity.py` | Activity classification and session logging |
| `movement_tracker.py` | Project 9 — Movement / Activity Tracker |
| `report.py` | Project 9, part 2 — turn a session log into a chart |

## License

MIT — see [LICENSE](LICENSE).

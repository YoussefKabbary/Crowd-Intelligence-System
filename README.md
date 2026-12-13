<h1 align="center">Crowd Master</h1>

<p align="center">
  <b>Real-time crowd analytics for CCTV</b><br>
  Detection · tracking · doorway counting · zone occupancy · anomaly clips · forecasting
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/YOLOv8-ultralytics-7B4AE2?style=flat-square" alt="YOLOv8">
  <img src="https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/OpenCV-realtime-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/license-all%20rights%20reserved-8B0000?style=flat-square" alt="All rights reserved">
  <img src="https://img.shields.io/badge/version-2.2.0-0969DA?style=flat-square" alt="v2.2.0">
</p>

<p align="center">
  <img src="docs/demo.gif" alt="Crowd Master: detection, gate counting, zones, heatmap, zoom, enhancement, fast forward and screenshots" width="720">
</p>

<p align="center">
  <sub>Eight short cuts from real footage, one per capability. Every box and number on screen is produced live by the pipeline.</sub>
</p>

---

<table>
<tr>
<td width="25%" align="center"><h3>2×</h3><sub>faster detection than v2.0 / v2.1 with TensorRT<br>same or more people found</sub></td>
<td width="25%" align="center"><h3>+56 %</h3><sub>people detected at a distance<br>with crowd mode (960 px)</sub></td>
<td width="25%" align="center"><h3>6 / 6</h3><sub>gate-counting<br>regression cases pass</sub></td>
<td width="25%" align="center"><h3>28</h3><sub>issues audited<br>and fixed</sub></td>
</tr>
</table>

Every figure above was measured on the hardware named beside it, not estimated.
`AUDIT.md` records how each one was reproduced.

---

## What it does

| | |
|---|---|
| **Counts people** | Body detection fused with pose-derived head positions, so partly occluded people still register. |
| **Counts through doorways** | Draw a line on the video; crossings are tallied by direction and saved between runs. |
| **Tracks named zones** | Peak, average and busiest moment per area — written to CSV and the session report, so "how full was the hall at 18:30" is answerable afterwards. |
| **Flags anomalies** | Density surges, rapid evacuation and unusual motion from optical flow, **with the surrounding video clip saved automatically**. |
| **Forecasts occupancy** | 5 s to 5 min ahead from a robust trend fit over a 1 Hz history. |
| **Serves it live** | Small REST API, plus a TXT/PDF session report and a CSV time series. |
| **Runs anywhere** | Video file, webcam or RTSP camera. Windowed or fully headless for batch jobs. |

<details>
<summary><b>Architecture</b></summary>

```
             ┌──────────────────┐
  camera ───▶│ VideoPlayer      │  exact-FPS playback, independent of detection
  or file    └────────┬─────────┘
                      │
             ┌────────▼─────────┐
             │ DetectionWorker  │  YOLOv8 body + pose, ByteTrack, fusion,
             │                  │  gate crossings, optional sliced inference
             └────────┬─────────┘
                      │  shared snapshot
       ┌──────────────┼──────────────┐
       │              │              │
┌──────▼──────┐ ┌─────▼──────┐ ┌─────▼──────┐
│ Analytics   │ │ Event      │ │ Main thread│
│ zones,      │ │ Recorder   │ │ HUD only,  │
│ forecast,   │ │ pre/post   │ │ never
│ anomaly,CSV │ │ roll clips │ │ blocks     │
└─────────────┘ └────────────┘ └────────────┘
```

The display thread only draws. Detection running slowly makes the overlay lag
behind the video; it never freezes the window.
</details>

---

## Testing

Three recordings of real runs, each a single unbroken pass over the same
promenade footage. Nothing is staged and no figure is edited in afterwards —
every number on screen is produced live by the pipeline as the clip plays,
including the ones that are unflattering.

<table>
<tr>
<td width="50%">
  <a href="docs/testing/01-full-walkthrough.mp4"><img src="docs/testing/poster-01.jpg" alt="Full walkthrough: detection, gate counting, zones, heatmap, anomaly clips"></a>
  <p><b>Full walkthrough</b> · 40 s<br>
  <sub>Every capability in turn, captioned as it appears: detection and tracking,
  gate counting, per-zone occupancy, the density heatmap, and an anomaly with its
  clip saved. Closes on the actual report and CSV rows the run wrote out.</sub></p>
</td>
<td width="50%">
  <a href="docs/testing/02-short-overview.mp4"><img src="docs/testing/poster-02.jpg" alt="Short overview of the running system"></a>
  <p><b>Short overview</b> · 20 s<br>
  <sub>The same run, condensed. Useful if you only want to see that the thing
  runs and what the readout looks like while it does.</sub></p>
</td>
</tr>
<tr>
<td colspan="2">
  <a href="docs/testing/03-v1-vs-v2.mp4"><img src="docs/testing/poster-03.jpg" alt="v1 and v2 actually running side by side on the same video"></a>
  <p><b>v1 vs v2, both actually running</b> · 47 s<br>
  <sub>The v1 code as first published on GitHub on the left, v2 on the right, fed
  the same video and the same key presses (zones, heatmap, zoom, enhancement,
  speed, screenshot), recorded from each version's own window with
  <code>tools/record_window.py</code>. The published v1 file needed one stray line
  removed to start at all; nothing else was changed. The closing card shows the
  detection times measured in that run.</sub></p>
  <img src="docs/testing/start-screen-v1-v2.png" alt="Start screens of v1 and v2 side by side: v2 adds webcam and IP/RTSP sources" width="100%">
</td>
</tr>
</table>

The first two were recorded with `tools/make_demo.py`, which drives the same code
path as a normal run. To reproduce them:

```bash
venv\Scripts\python.exe tools\make_demo.py --showcase --video your_clip.mp4
```

## Honest limits

This project keeps its measurements in the open, including the unflattering ones.

> **Gate counting depends on tracker identity.** The count is only as good as
> the tracker's ability to keep one ID on one person. On the synthetic test
> clips it is exact both for people crossing one at a time and for several
> crossing together. Dense two-way flow through a wide opening on real footage
> has not been measured. [Details below](#what-gate-counting-can-and-cannot-do).

> **Detection accuracy on real footage is unmeasured.** Every published figure
> here is a speed measurement. There is a harness for measuring accuracy
> ([below](#measuring-accuracy)); it needs frames counted by hand, and those do
> not exist yet. That includes the "+56 % people detected" in crowd mode: those
> are more detections, and whether every one is a real person is not yet
> checked.

## Version

**v2** — the system audited, measured and fixed. `AUDIT.md` records what was
broken, how each finding was reproduced, and what remains open. A few of those
findings came from writing the tests rather than from reading the code.

**v2.2** (this version) — measured speed-ups: TensorRT engines, the two
networks run in parallel, and the input size and precision the config states.
The detection loop now reports a failure on screen and in the API instead of
dying quietly. Unit tests and CI run on every push.

**v3, in progress** — watchlist identity matching (face / appearance
re-identification / gait), gated on whether a camera's pixels actually support
the method. Held back deliberately: it is written but not yet verified against a
measured false-accept rate, and it does not ship until it is. Developed in
its own repository, [Crowd-Master-v3](https://github.com/YoussefKabbary/Crowd-Master-v3),
marked work in progress.

---

## Quick start

```bash
python -m venv venv
venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then either double-click `run_crowd_master.cmd`, or:

```bash
venv\Scripts\python.exe -m crowd_master
```

With no `CROWD_MASTER_VIDEO` set, a launcher window opens so you can browse for
a video or pick a camera.

**Where the code is.** The app runs from the `crowd_master` package; that is the
code to read and change (see [Project layout](#project-layout)).
`crowd_master_v2.py` is the same program in one long file, kept **for trying new
features only**; once a feature works there it is moved into the package.

## Keys

| Key | Action | Key | Action |
|-----|--------|-----|--------|
| `Q` | quit | `G` | gate draw mode (click + drag) |
| `P` | pause | `TAB` | select next gate |
| `N` | stats panel | `R` | reverse selected gate / reset view |
| `B` | boxes | `X` | delete selected gate / clear all |
| `H` | heads | `ESC` | deselect gate |
| `M` | heatmap | `S` | save snapshot |
| `Z` | zones | `V` / `C` | volume up / down |
| `F` | fullscreen | `+` / `-` | playback speed |
| `I` | image enhance | `]` / `[` | zoom |
| `T` | test-time augmentation | `W A D` + arrows | pan |
| `O` | detection on/off | `.` / `,` | seek ±5 s |
| `K` | controls overlay | `E` | export CNN to ONNX |
| `Ctrl+R` | trigger retrain | | |

Gates are saved to `DATA/gates.json` and reloaded automatically.

## Configuration

Everything is overridable by environment variable — no code edits needed.

| Variable | Default | Meaning |
|---|---|---|
| `CROWD_MASTER_VIDEO` | `test_video.mp4` | video file; skips the launcher |
| `CROWD_MASTER_INPUT_MODE` | `file` | `file` \| `webcam` \| `rtsp` |
| `CROWD_MASTER_CAMERA_INDEX` | `0` | webcam index |
| `CROWD_MASTER_CAMERA_URL` | — | RTSP URL |
| `CROWD_MASTER_DATA_DIR` | `./DATA` | all outputs, logs and reports |
| `CROWD_MASTER_DEVICE` | auto | `cuda` \| `cpu` |
| `CROWD_MASTER_FP16` | `0` | `1` = half precision on GPU (measured no faster on an RTX 3050, see below) |
| `CROWD_MASTER_IMGSZ` | `640` | network input size; `960` = crowd mode, finds more small, distant people at a cost (see below) |
| `CROWD_MASTER_TARGET_FPS` | `25` | the input size steps down when detection runs below 80 % of this (`0` = fixed size) |
| `CROWD_MASTER_BODY_MODEL` | `yolov8s.pt` | body detector weights |
| `CROWD_MASTER_HEAD_MODEL` | `yolov8s-pose.pt` | pose model used for heads |
| `CROWD_MASTER_TRACKER` | `bytetrack.yaml` | or `botsort.yaml` |
| `CROWD_MASTER_ONLINE_LEARNING` | `0` | see "Online learning" below |
| `CROWD_MASTER_LOG_EVERY_SEC` | `2` | CSV sampling interval |
| `CROWD_MASTER_CUDNN_BENCHMARK` | `0` | cuDNN autotune — see "Startup time" |
| `CROWD_MASTER_CONTROLS_SEC` | `12` | seconds before the controls panel auto-hides (0 = never) |
| `CROWD_MASTER_HUD_MIN_WIDTH` | `1280` | draw overlays at this width minimum (0 = off) |
| `CROWD_MASTER_SPEED_THRESH` | `30` | optical-flow magnitude that counts as running |
| `CROWD_MASTER_DENSITY_JUMP` | `8` | count jump that counts as a surge |
| `CROWD_MASTER_EVENT_CLIPS` | `1` | save a video clip around each anomaly |
| `CROWD_MASTER_EVENT_PRE` | `5` | seconds of footage kept *before* the trigger |
| `CROWD_MASTER_EVENT_POST` | `5` | seconds kept after |
| `CROWD_MASTER_EVENT_COOLDOWN` | `30` | minimum seconds between clips |
| `CROWD_MASTER_EVENT_WIDTH` | `960` | clips are downscaled to this width |
| `CROWD_MASTER_EVENT_BUFFER_MB` | `192` | cap on the pre-roll buffer |
| `CROWD_MASTER_HEADLESS` | `0` | no window, no key waits |
| `CROWD_MASTER_MAX_FRAMES` | `0` | stop after N frames (0 = unlimited) |
| `CROWD_MASTER_LOOP` | `1` (`0` headless) | loop the video at end |
| `CROWD_MASTER_API_HOST` | `127.0.0.1` | see "API" below |
| `CROWD_MASTER_API_PORT` | `5055` | |
| `CROWD_MASTER_API_KEY` | — | required to bind off-loopback |
| `CROWD_MASTER_API_ORIGINS` | — | comma-separated CORS origins |

### Model choice

Measured with `tools/bench_speed.py` on the Glasgow crowd clip (about 22 people
in view), 500 frames, 960 px input, PyTorch FP32 (`CROWD_MASTER_TRT=0`), RTX 3050
laptop, two rounds with the models alternating:

| Models | body + head per frame | people found per frame |
|---|---|---|
| `yolov8s` + `yolov8s-pose` (default) | 49.0–50.5 ms | 22.5 |
| `yolov8n` + `yolov8n-pose` | 40.6–46.3 ms | 21.3 |

`s` costs 4–8 ms more and finds about 6 % more people, so it stays the
default. An earlier version of this README said `s` was the faster of the two;
that was measured while the input size and precision were not what the README
claimed (next section), and it no longer holds.

### Input size and precision, measured

Earlier versions said inference ran at 960×540 in FP16. It ran at **640 in FP32**:
no `imgsz` was passed, so ultralytics used its default of 640, and the
`model.half()` call was undone because the precision never reached the predict
call. Both are now explicit settings (`CROWD_MASTER_IMGSZ`, `CROWD_MASTER_FP16`)
and `tools/bench_speed.py` prints what actually ran.

### The whole detection pass, measured

`tools/profile_worker.py` runs the real detection thread (tracking, pose,
fusion, gates, density) on a clip and times each stage. 300 frames per run,
RTX 3050 laptop, with the input size held fixed (`CROWD_MASTER_TARGET_FPS=0`)
so each column runs at the size in its header. The four set-ups ran one after
another, three rounds in a row; the table is the quietest round. Absolute times
on this laptop move by 30 % or more with background load, so compare within
the table only.

| Clip | v2.0 / v2.1, 640 px | v2.2, PyTorch, 640 px | v2.2, TensorRT, 640 px | v2.2, TensorRT, 960 px (crowd mode) |
|---|---|---|---|---|
| Hallway, 1–2 people close up | 25.5 ms · 0.6 people | 22.1 ms · 0.6 | **12.0 ms** · 0.6 | 18.0 ms · 0.6 |
| Glasgow, dense crowd | 35.1 ms · 18.6 | 32.3 ms · 19.7 | **16.9 ms** · 19.8 | 23.3 ms · **22.2** |
| Shibuya, distant people | 30.7 ms · 3.6 | 24.2 ms · 3.6 | **14.7 ms** · 3.6 | 21.0 ms · **5.6** |

v2.0 and v2.1 run the same detection code (v2.1 changed only where the heatmap
is drawn), so one column stands for both; it was measured on v2.1.

Across all three rounds:

- **TensorRT** was the fastest set-up on every clip in every round: 30–58 %
  less time than PyTorch at the same size, with practically the same
  detections (19.8 vs 19.7 people on Glasgow), and 1.7–3.0× faster than v2.1.
- **v2.2 on PyTorch** beat v2.1 in 8 of the 9 pairs. The exception was Glasgow
  in the first round, while the machine was still busy.
- **Crowd mode** (`CROWD_MASTER_IMGSZ=960`) on TensorRT was faster than PyTorch
  at 640 in all 9 pairs. Compared with 640 px it found 12 % more people in the
  dense crowd, 56 % more at a distance, and nothing extra in the close-up
  hallway, where it only costs time. Use it for wide shots of crowds.
- v2.1 shrank the frame under load, which is why its Glasgow count moved
  between rounds (15.8–18.6). v2.2 keeps the size you set.

These are detections at conf 0.25, not verified matches; precision needs
labelled frames (`tests/measure_accuracy.py`).

What changed:

- **Networks in parallel.** The pose model runs on its own thread while the
  body model tracks. They are independent, and each one's CPU-side pre- and
  post-processing overlaps the other's GPU work. Same boxes, less time, and a
  much steadier worst case.
- **Adaptive size that saves time.** Under load the app used to shrink the
  *frame* while the network scaled it back up to its fixed input: the same
  compute, less detail. Measured, the frame fell to 320×180 and was enlarged to
  960. Now the frame keeps its size (so the tracker's coordinates never change
  scale) and the *network input* steps down in 32 px steps, judged on the time
  detection takes rather than on how fast frames arrive, which a 15 fps camera
  used to read as "too slow".
- **A gate counts only its own segment.** Crossings were tested against the
  infinite line through a gate's end points, so two gates drawn on the same row
  (say, the left and right halves of a street) counted the same people. Found
  while recording the demo; a unit test now covers it.
- **Session report figures cover the session.** "Frames" was the clip's frame
  number at exit (it restarts every time a looping file starts over), "Avg
  infer ms" was the last 60 passes, and "Forecast MAE 5s" was one sample of a
  forecast made about 0.4 s earlier. All three now cover the whole session, and
  each 5-second forecast is scored when it is actually 5 seconds old.
- **Aspect ratio kept.** Frames were forced to 960×540, squashing 4:3 video by a
  quarter and portrait video to a third of its height. They are now scaled so
  the long side is 960.

### TensorRT (optional, NVIDIA GPUs)

```
pip install "tensorrt-cu13==10.16.1.11"      # tensorrt-cu12 for CUDA 12 builds of torch
python tools/export_trt.py                    # ~4 min per model, once per machine
```

This builds FP16 engines with a dynamic input shape next to the `.pt` files.
The app then picks them up on its own (`CROWD_MASTER_TRT=0` turns that off).
An engine runs only on the GPU and TensorRT version it was built with, so
each one is tried on a blank image at load and the `.pt` is used if it fails.
TensorRT 11 builds FP16 only through `nvidia-modelopt`, so use 10.x.

With the engines built, the table above shows what they do: the same
detections as PyTorch at the same input size (within FP16 rounding) in
30–58 % less time, and crowd mode at 960 px running faster than PyTorch at 640.

One idea measured and rejected: using the pose model alone for bodies too.
It halves the GPU work, but found 29 % fewer people on Glasgow and 75 % fewer
on Shibuya.

FP16 in PyTorch is off by default because it did not help here: body inference
took 8.9–11.3 ms in FP32 and 11.2–12.3 ms in FP16 (two alternating rounds of
1000 frames). At batch size 1 a model this small is limited by kernel launches
rather than arithmetic. Turn it on with `CROWD_MASTER_FP16=1` and re-measure on
a different GPU. The TensorRT engines are FP16 too, and they are the fast path:
TensorRT fuses the layers, which removes most of those launches.

```
venv\Scripts\python.exe tools\bench_speed.py clip.mp4 500      # the two networks alone
venv\Scripts\python.exe tools\profile_worker.py clip.mp4 400   # the whole detection pass
```

### Startup time

Roughly 11 seconds from launch to the first detection, most of which is
importing torch/ultralytics and initialising the CUDA context — largely fixed
costs. Two things that used to make it far worse:

`torch.backends.cudnn.benchmark` is **off**. It autotunes convolution algorithms
per input shape, which only pays off when the shape never changes; ultralytics
letterboxes frames to varying sizes, so the search is repeated rather than
amortised. Measured over four alternating runs it cost about 20 seconds of
startup and made steady state no faster:

| | benchmark=False | benchmark=True |
|---|---|---|
| first inference | 9.0 / 18.4 s | 26.9 / 32.6 s |
| startup total | 31.6 / 41.7 s | 51.8 / 52.6 s |
| steady state | 79 / 134 ms | 82 / 149 ms |

The second detector used by sliced inference and TTA is loaded on first use
rather than at launch, since slicing only engages once a scene is dense.

Note the spread in those steady-state figures: the same binary measures 43 ms on
an idle machine and over 130 ms with a couple of busy background processes. Take
any single timing here as indicative, not exact.

### Zones

`Config.ZONES` maps a name to a rectangle in frame fractions `(x1, y1, x2, y2)`.
Occupancy per zone is written to `crowd_log.csv` as a `zone_*` column, summarised
in the session report (peak, average, busiest moment), and exposed on
`/api/status`. That is what turns "how many people are in frame" into "how full
was the hall at 18:30", which is usually the question worth asking.

Two zone names that differ only by case are counted as separate areas and are
indistinguishable in a report, so the tracker warns if it sees a pair.

### Event clips

When an anomaly fires, the seconds either side of it are written to
`DATA/events/` with an `events.csv` index. Frames are buffered in memory ahead of
the trigger, downscaled to `EVENT_WIDTH` and capped by `EVENT_BUFFER_MB`, so a
5-second pre-roll costs a bounded amount however large the camera's frames are —
at 1080p an uncapped buffer would be roughly 780 MB.

### Online learning

The CNN crowd regressor and its online trainer are **off by default**. Measured
on this hardware they cost 40–60% of the frame rate (20.0 FPS → 7.7–12.8 FPS)
while contributing a count of 0 in every logged session, because they train on
the detector's own output rather than on ground truth. Enable with
`CROWD_MASTER_ONLINE_LEARNING=1` if you want to work on them.

### API

`GET /api/status` returns live counts, gate totals, forecasts and anomalies;
`GET /api/health` is a liveness probe.

The server binds **loopback only** by default. To expose it on the network you
must set both `CROWD_MASTER_API_HOST` and `CROWD_MASTER_API_KEY` — it refuses to
start off-loopback without a key, and clients then send `X-API-Key`.

## Headless / batch

```bash
CROWD_MASTER_HEADLESS=1 CROWD_MASTER_MAX_FRAMES=400 \
CROWD_MASTER_VIDEO=clip.mp4 CROWD_MASTER_DATA_DIR=out \
venv/Scripts/python.exe -m crowd_master
```

Runs with no window, stops on its own, and writes the CSV, TXT and PDF reports.

## Tests

```bash
venv/Scripts/python.exe -m pip install -r requirements-dev.txt
venv/Scripts/python.exe -m ruff check .
venv/Scripts/python.exe -m pytest                       # unit tests, < 1 s, no GPU
venv/Scripts/python.exe tests/test_gate_counting.py     # end to end, real models
```

The tests and tools run the `crowd_master` package. Set `CROWD_MASTER_IMPL=single`
to run them on the single-file copy instead (`tools/compare_single_file.py` lists
what differs between the two).

**Unit tests** (`tests/unit/`) cover the logic between the networks and the
numbers on screen, without loading a model: gate crossings (entry, exit,
jitter on the line, a tracker ID handed to someone on the other side), NMS
(including the two bugs it once had), body/head fusion, the density fallback,
adaptive confidence and input size, and the head tracker.

**CI** (`.github/workflows/checks.yml`) runs lint and the unit tests (on the
package and on the single-file copy) on every push, then the gate-counting test
on CPU.

**Gate counting:**

Generates clips with a known number of people crossing a known line. This is the
regression test for the v5.2 bug where enabling sliced inference silently zeroed
every gate count.

It runs two groups:

**Sequential crossings — asserted.** People cross one at a time, so identity is
unambiguous and the count must match exactly.

**Simultaneous crossings — asserted.** Three people cross together at the same
speed and must be counted exactly. This case used to be reported only, because
its total was unreliable: runs credited one ID with two crossings while missing
another walker, and switching cuDNN autotuning off was enough to flip the
result. That was blamed on the tracker swapping IDs. It was a bug. The
detection worker's warm-up called `track(persist=False)`, and ultralytics fixes
`persist` on a model's first `track()` call, so every later frame started a
fresh tracker and IDs were reassigned each frame. A lone walker kept ID 1 by
accident, which is why the sequential case always passed. With the warm-up
fixed, the case gives entry=3 exit=0 in both plain and sliced mode.

### What gate counting can and cannot do

Counting is identity-based: a crossing is a tracker ID changing sides of the
line, so the count is only as good as the tracker's ability to keep one ID on
one person. On the synthetic test clips that holds both for people crossing one
at a time and for several crossing together. Dense two-way flow through a wide
opening on real footage, where people occlude each other, merge and separate,
has not been measured. Measure it before trusting a count there.

## Measuring accuracy

Every other benchmark here measures speed. To find out whether the counts are
*right*, label some frames by hand and compare:

```bash
venv\Scripts\python.exe tools\extract_frames.py clip.mp4 --count 200
# fill in the count column of clip_labels/labels.csv
venv\Scripts\python.exe tests\measure_accuracy.py clip.mp4 clip_labels/labels.csv
```

It reports MAE, RMSE and bias for each figure the system produces (`bodies`,
`fused`, `smooth`, `accurate`), so you can see which to trust. Bias matters as
much as MAE: a system consistently 2 low is easy to correct, one scattering ±4 is
not. `--no-heads`, `--model` and `--infer-width` let you measure a change without
editing code — for instance whether the pose model earns its 17-34 ms.

Counting 200 frames takes about an hour, once. Until it exists, no change can be
judged on accuracy — only on speed.

## Outputs

Everything lands in `DATA/` (or `CROWD_MASTER_DATA_DIR`):

| File | Contents |
|---|---|
| `crowd_log.csv` | time series: counts, forecasts, anomaly and drift scores |
| `crowd_report.txt` | session report — peaks, crowded periods, gate totals |
| `crowd_report.pdf` | the same report, formatted |
| `crowd_master.log` | run log |
| `gates.json` | gate geometry, reloaded on next run |
| `drift_events.csv` | scene-drift events |
| `events/*.mp4` | clips saved around anomalies |
| `events/events.csv` | index of those clips |

## Project layout

| Path | What it is |
|---|---|
| `crowd_master/` | the application, as a package: `python -m crowd_master` (modules below) |
| `crowd_master_v2.py` | the same program in one file, kept for trying new features; changes that work move to the package |
| `tests/test_gate_counting.py` | gate-counting regression test |
| `tests/unit/` | unit tests (pytest), no models needed |
| `tests/measure_accuracy.py` | accuracy against hand-counted frames |
| `tools/extract_frames.py` | pulls frames out for hand-counting |
| `tools/bench_speed.py` | times the two networks and prints what actually ran |
| `tools/profile_worker.py` | times each stage of the real detection thread |
| `pyproject.toml`, `requirements-dev.txt` | ruff and pytest settings, dev tools |
| `.github/workflows/checks.yml` | CI: lint, unit tests, gate test |
| `tools/make_demo.py` | records the clips in [Testing](#testing) |
| `docs/testing/` | those recordings, and their poster frames |
| `tools/record_window.py` | runs any version unmodified and records exactly what its window shows |
| `AUDIT.md` | code review: defects, measurements, what is outstanding |
| `tools/compare_single_file.py` | lists what differs between the single file and the package |
| `tools/cm_loader.py` | loads the package (or the single file) for the tests and tools |

Inside `crowd_master/`:

| Module | What it does |
|---|---|
| `app.py` | main loop: frames, display, keys, end-of-session reports; `main()` entry point |
| `config.py` | all settings (`Config`, environment variables) and the video source |
| `runtime.py` | dependency check, torch / OpenCV settings, log file; imported first |
| `display.py` | OpenCV window checks and the window title |
| `gates.py` | counting lines: crossing logic, drawing, saving, totals |
| `video.py`, `audio.py` | playback at the source frame rate; audio through ffplay |
| `detection/` | YOLO loading (TensorRT when present), tiled inference, head detection, body/head fusion, tracker, and the detection thread (`worker.py`) |
| `learning/` | crowd CNN, forecaster, anomaly autoencoder, online fine-tuning, scheduled retraining |
| `analytics/` | drift and thresholds, zones, peaks and the text report, heatmap, event clips, CSV log, the analytics thread |
| `ui/` | HUD, boxes and zones, key reference, pan and zoom, loading screen, source launcher |
| `api.py`, `report.py`, `util.py` | local HTTP API, PDF report, number formatting |

## Notes

`AUDIT.md` records the 2026-09-04 review — what was broken, how each finding was
measured, and what is still open. Several fixes in it came from writing the
tests rather than from reading the code.

## License

© 2026 Youssef Kabbary. All rights reserved — see `LICENSE`.

# Traffic system violation detection

[![tests](https://github.com/araf-2919/Traffic-system-violation-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/araf-2919/Traffic-system-violation-detection/actions/workflows/tests.yml)

Finds vehicles that run a red light in video from a fixed traffic camera. You mark the stop line and
the traffic light once. The program reads the light's colour on every frame, tracks each vehicle, and
flags any vehicle that crosses the line while the light is red. For each violation it saves a
timestamped snapshot, and it writes everything to a CSV and an annotated copy of the video.

![Annotated output on the demo scene: two cars run the red light and are flagged](docs/demo.gif)

## Try it

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
python -m tvd demo
```

`demo` draws a synthetic intersection video in which six cars drive through: one on green, one on
yellow, two through the red light, one that waits for green, and one more on green. It then runs the
detector on that video:

```
Analysed 390 frames (13.0 s at 30 fps)
Vehicles that crossed the stop line: 6
Red-light violations: 2
  vehicle #3 at 00:05.83 (frame 175)
  vehicle #4 at 00:08.70 (frame 261)
Results in demo_output: annotated.mp4, violations.csv, snapshots/
```

## Use it on your own video

**Desktop app.** Run `python -m tvd gui`. Open a video, then use **Setup > Mark stop line** (click both
ends) and **Setup > Mark traffic light** (drag a box around it). **Run > Start** plays the video with
detections drawn on it as they happen. Violations collect in the side panel: select one to see its
snapshot. **File > Load demo video** opens the demo scene with everything already marked.

![The desktop app part-way through the demo](docs/app.png)

**Command line.** Coordinates are pixels in the video frame:

```bash
python -m tvd analyse intersection.mp4 --line 200,200,440,200 --light 490,30,36,96 --out results
```

If the light isn't in view, use `--always-red` instead of `--light`, and every crossing is flagged.
`--min-area` sets the smallest moving blob, in pixels, that counts as a vehicle (default 800). Raise it
for high-resolution footage and lower it for distant cameras. `--no-video` skips the annotated video.

Output folder:

| File | Contents |
| --- | --- |
| `violations.csv` | One row per violation: vehicle ID, frame, time, bounding box, snapshot path |
| `snapshots/` | The annotated frame at the moment of each violation |
| `annotated.mp4` | The full video with the line, light state, tracked vehicles and violations drawn on |

## How it works

| Step | Module | Method |
| --- | --- | --- |
| Find vehicles | [`detector.py`](tvd/detector.py) | MOG2 background subtraction learns the empty road. Pixels that differ from it are cleaned with morphological opening and closing, then grouped into blobs. Shadows and the light's own box are masked out. |
| Follow them | [`tracker.py`](tvd/tracker.py) | Each blob's centre is matched to the nearest existing track (greedy, closest pairs first), so each vehicle keeps one ID across frames and short gaps. |
| Read the light | [`light.py`](tvd/light.py) | The marked box is converted to HSV, and lit red, yellow and green pixels are counted. Red is checked at both ends of the hue circle. A five-frame majority vote stops a single bad frame from flipping the state. |
| Decide | [`pipeline.py`](tvd/pipeline.py), [`geometry.py`](tvd/geometry.py) | Between consecutive frames, a vehicle's centre moves along a short segment. If that segment intersects the stop line (an orientation test) while the light reads red, it's a violation. Each vehicle is judged once, when it crosses. |

## Tests

```bash
pip install pytest
pytest
```

The suite has 45 tests:
- unit tests for the geometry, light classifier, smoother, tracker and detector
- end-to-end tests on the demo video, which has a known answer: exactly two violations, by cars 3 and 4, both inside the red phase, and six crossings in total
- command-line tests

They run on every push through GitHub Actions.

## Limitations

- The camera must be fixed. Background subtraction treats camera shake or panning as motion.
- A vehicle that stays still for more than a few seconds fades into the background model. It is
  picked up again once it moves, but its crossing can be missed if it was standing exactly on the line.
- Vehicles that overlap in the frame merge into one blob, so heavy, bunched-up traffic gets undercounted.
- The light classifier expects a lit lamp to be bright and saturated. Glare, night footage or LED
  flicker may need the HSV ranges in `light.py` adjusted.

## Project layout

```
tvd/
  detector.py   background subtraction and blob extraction
  tracker.py    centroid tracking
  light.py      traffic light colour classification
  geometry.py   segment intersection
  pipeline.py   per-frame logic, annotation, CSV and snapshot output
  demo.py       synthetic intersection video with a known answer
  cli.py        command line
  gui.py        Tkinter desktop app
tests/          pytest suite
```

## History

I started this as a 2024 coursework prototype: a Tkinter window for picking a region of interest, with
the detector itself never finished. This version is a rewrite of the whole program, with detection,
tracking, light reading, output files, the desktop app and the tests.

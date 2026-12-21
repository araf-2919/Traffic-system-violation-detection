# Traffic system violation detection

An early computer-vision project: a Tkinter desktop app for spotting traffic violations in video. You
open a video, the app shows its first frame, and you mark a region of interest on that frame (a stop
line, for example) for the detector to watch.

## What's in this repository

This repository holds the GUI module of the project, `Traffic system violation detection system.py`.
It's a partial upload: the object-detection module it imports (`object_detection`), the app's entry
point and the sample images were never added, so the file shows how the app is structured but doesn't
run on its own.

## How the app works

- **File > Open** picks a video with a file dialog, reads its frame rate with imageio and grabs the
  first frame with OpenCV.
- The frame is shown on a 1366×768 Tkinter canvas.
- **Analyze > Region of Interest** switches to a crosshair cursor, so you can click on the frame to mark
  the area the detector should watch.

## Built with

Python, OpenCV, Pillow, imageio, Tkinter

More recent work: [araf-2919.github.io/Personal-portfolio](https://araf-2919.github.io/Personal-portfolio/)

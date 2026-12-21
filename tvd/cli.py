"""Command line: ``python -m tvd demo``, ``python -m tvd analyse VIDEO ...``, ``python -m tvd gui``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .pipeline import Setup, analyse_video


def parse_line(text: str) -> tuple[tuple[int, int], tuple[int, int]]:
    numbers = _ints(text, 4, "X1,Y1,X2,Y2")
    start, end = (numbers[0], numbers[1]), (numbers[2], numbers[3])
    if start == end:
        raise argparse.ArgumentTypeError("the stop line needs two different points")
    return start, end


def parse_box(text: str) -> tuple[int, int, int, int]:
    x, y, w, h = _ints(text, 4, "X,Y,WIDTH,HEIGHT")
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("the light box needs a positive width and height")
    return x, y, w, h


def _ints(text: str, count: int, shape: str) -> list[int]:
    try:
        numbers = [int(part) for part in text.split(",")]
    except ValueError:
        numbers = []
    if len(numbers) != count:
        raise argparse.ArgumentTypeError(f"expected {shape} as {count} whole numbers, got {text!r}")
    return numbers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tvd",
        description="Detect vehicles that cross a stop line while the traffic light is red.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    analyse = commands.add_parser("analyse", aliases=["analyze"], help="analyse a video file")
    analyse.add_argument("video", type=Path, help="video from a fixed camera")
    analyse.add_argument("--line", type=parse_line, required=True, metavar="X1,Y1,X2,Y2", help="stop line, in pixels")
    light = analyse.add_mutually_exclusive_group(required=True)
    light.add_argument("--light", type=parse_box, metavar="X,Y,W,H", help="box around the traffic light, in pixels")
    light.add_argument("--always-red", action="store_true", help="no light in view: flag every crossing")
    analyse.add_argument("--out", type=Path, default=Path("output"), help="folder for results (default: output)")
    analyse.add_argument("--min-area", type=int, default=800, metavar="PIXELS", help="smallest vehicle size (default: 800)")
    analyse.add_argument("--no-video", action="store_true", help="skip writing annotated.mp4")

    demo = commands.add_parser("demo", help="make a synthetic intersection video and analyse it")
    demo.add_argument("--out", type=Path, default=Path("demo_output"), help="folder for results (default: demo_output)")
    demo.add_argument("--video-only", action="store_true", help="only write the demo video")

    commands.add_parser("gui", help="open the desktop app")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "gui":
        from .gui import main as gui_main  # Tkinter is only needed here

        gui_main()
        return 0

    if args.command == "demo":
        from . import demo

        video = demo.generate(args.out / "demo.mp4")
        print(f"Wrote {video}")
        if args.video_only:
            return 0
        (x1, y1), (x2, y2) = demo.STOP_LINE
        print(f"Analysing with --line {x1},{y1},{x2},{y2} --light {','.join(map(str, demo.LIGHT_BOX))}\n")
        report = analyse_video(video, demo.DEMO_SETUP, args.out)
        print(report.summary())
        return 0

    setup = Setup(stop_line=args.line, light_box=args.light, always_red=args.always_red, min_area=args.min_area)
    try:
        report = analyse_video(args.video, setup, args.out, write_video=not args.no_video)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(report.summary())
    return 0

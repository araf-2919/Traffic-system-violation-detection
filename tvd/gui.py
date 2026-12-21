"""Desktop app: open a video, mark the stop line and the light, and watch detection run.

Run with ``python -m tvd gui``.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .pipeline import Report, Setup, Violation, analyse_video

CANVAS_BG = "#15191e"
MARK_COLOUR = "#f0a060"
VIDEO_TYPES = [("Video", "*.mp4 *.avi *.mov *.mkv *.m4v *.wmv"), ("All files", "*.*")]


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Traffic violation detection")
        root.geometry("1120x660")
        root.minsize(820, 480)

        self.video: Path | None = None
        self.out_dir: Path | None = None
        self.first_frame: np.ndarray | None = None
        self.shown: np.ndarray | None = None   # frame on the canvas
        self.shown_is_result = False           # annotated output, which already has the marks drawn
        self.stop_line: tuple[tuple[int, int], tuple[int, int]] | None = None
        self.light_box: tuple[int, int, int, int] | None = None
        self.always_red = tk.BooleanVar(value=False)

        self.mode: str | None = None           # "line" or "light" while the user is marking
        self.line_start: tuple[int, int] | None = None
        self.drag_start: tuple[int, int] | None = None
        self.scale = 1.0
        self.offset = (0, 0)
        self.photo: ImageTk.PhotoImage | None = None

        self.worker: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.events: queue.Queue = queue.Queue()
        self.latest: np.ndarray | None = None  # newest annotated frame from the worker
        self.violations: list[Violation] = []
        self.report: Report | None = None

        self._build_menu()
        self._build_layout()
        self._status("Open a video with File > Open video, or try File > Load demo video.")
        root.protocol("WM_DELETE_WINDOW", self.quit)
        root.after(30, self._poll)

    # ---------- layout ----------

    def _build_menu(self) -> None:
        bar = tk.Menu(self.root)
        file = tk.Menu(bar, tearoff=False)
        file.add_command(label="Open video...", accelerator="Ctrl+O", command=self.open_video)
        file.add_command(label="Load demo video", command=self.load_demo)
        file.add_separator()
        file.add_command(label="Open results folder", command=self.open_results)
        file.add_separator()
        file.add_command(label="Quit", command=self.quit)
        bar.add_cascade(label="File", menu=file)

        setup = tk.Menu(bar, tearoff=False)
        setup.add_command(label="Mark stop line", accelerator="L", command=self.mark_line)
        setup.add_command(label="Mark traffic light", accelerator="T", command=self.mark_light)
        setup.add_checkbutton(label="No light in view: treat it as always red", variable=self.always_red)
        setup.add_separator()
        setup.add_command(label="Clear marks", command=self.clear_marks)
        bar.add_cascade(label="Setup", menu=setup)

        run = tk.Menu(bar, tearoff=False)
        run.add_command(label="Start", accelerator="F5", command=self.start)
        run.add_command(label="Stop", accelerator="Esc", command=self.stop)
        bar.add_cascade(label="Run", menu=run)
        self.root.config(menu=bar)

        self.root.bind("<Control-o>", lambda _e: self.open_video())
        self.root.bind("<F5>", lambda _e: self.start())
        self.root.bind("<Escape>", lambda _e: self.stop() if self.running else self._cancel_mode())
        self.root.bind("l", lambda _e: self.mark_line())
        self.root.bind("t", lambda _e: self.mark_light())

    def _build_layout(self) -> None:
        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(body, bg=CANVAS_BG, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._redraw())
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Motion>", self._on_move)

        side = ttk.Frame(body, padding=(12, 10), width=270)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)
        ttk.Label(side, text="Violations", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.listbox = tk.Listbox(side, activestyle="none", font=("Consolas", 10), borderwidth=1)
        self.listbox.pack(fill="both", expand=True, pady=(6, 8))
        self.listbox.bind("<<ListboxSelect>>", self._on_select)
        ttk.Label(
            side,
            justify="left",
            wraplength=245,
            foreground="#555",
            text=(
                "1. Open a video from a fixed camera.\n"
                "2. Setup > Mark stop line: click both ends.\n"
                "3. Setup > Mark traffic light: drag a box around it.\n"
                "4. Run > Start.\n\n"
                "Select a violation to see its snapshot."
            ),
        ).pack(anchor="w")

        self.status_var = tk.StringVar()
        ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=(10, 4), relief="sunken").pack(
            side="bottom", fill="x"
        )

    def _status(self, text: str) -> None:
        self.status_var.set(text)

    # ---------- loading ----------

    def open_video(self, path: str | Path | None = None) -> None:
        if self.running:
            return
        path = path or filedialog.askopenfilename(title="Open video", filetypes=VIDEO_TYPES)
        if not path:
            return
        capture = cv2.VideoCapture(str(path))
        ok, frame = capture.read()
        capture.release()
        if not ok:
            messagebox.showerror("Could not open video", f"OpenCV could not read a frame from:\n{path}")
            return
        self.video = Path(path)
        self.first_frame = frame
        self.clear_marks()
        self._show(frame, is_result=False)
        self._status(f"{self.video.name}: {frame.shape[1]}x{frame.shape[0]}. Now mark the stop line (L).")

    def load_demo(self) -> None:
        if self.running:
            return
        from . import demo

        self._status("Generating the demo video...")
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            video = demo.generate(Path(tempfile.gettempdir()) / "tvd_demo" / "demo.mp4")
        finally:
            self.root.config(cursor="")
        self.open_video(video)
        self.stop_line = demo.STOP_LINE
        self.light_box = demo.LIGHT_BOX
        self._redraw()
        self._status("Demo loaded with the stop line and light already marked. Press F5 to start.")

    # ---------- marking ----------

    def mark_line(self) -> None:
        if self._ready_to_mark():
            self.mode, self.line_start = "line", None
            self._status("Click one end of the stop line, then the other. Esc cancels.")

    def mark_light(self) -> None:
        if self._ready_to_mark():
            self.mode, self.drag_start = "light", None
            self._status("Drag a box around the traffic light. Esc cancels.")

    def clear_marks(self) -> None:
        self.stop_line = self.light_box = None
        self._cancel_mode()
        self._redraw()

    def _ready_to_mark(self) -> bool:
        if self.running or self.first_frame is None:
            if self.first_frame is None:
                self._status("Open a video first.")
            return False
        if self.shown_is_result:
            self._show(self.first_frame, is_result=False)
        return True

    def _cancel_mode(self) -> None:
        self.mode = self.line_start = self.drag_start = None
        self.canvas.delete("preview")

    def _to_frame(self, cx: int, cy: int) -> tuple[int, int]:
        h, w = self.first_frame.shape[:2]
        x = int((cx - self.offset[0]) / self.scale)
        y = int((cy - self.offset[1]) / self.scale)
        return min(max(x, 0), w - 1), min(max(y, 0), h - 1)

    def _to_canvas(self, x: float, y: float) -> tuple[float, float]:
        return x * self.scale + self.offset[0], y * self.scale + self.offset[1]

    def _on_press(self, event: tk.Event) -> None:
        if self.mode == "line":
            point = self._to_frame(event.x, event.y)
            if self.line_start is None:
                self.line_start = point
            elif point != self.line_start:
                self.stop_line = (self.line_start, point)
                self._cancel_mode()
                self._redraw()
                self._status("Stop line set. Now mark the traffic light (T), or tick 'always red' in Setup.")
        elif self.mode == "light":
            self.drag_start = self._to_frame(event.x, event.y)

    def _on_move(self, event: tk.Event) -> None:
        if self.mode == "line" and self.line_start is not None:
            self.canvas.delete("preview")
            self.canvas.create_line(
                *self._to_canvas(*self.line_start), event.x, event.y, fill=MARK_COLOUR, width=2, dash=(6, 4), tags="preview"
            )

    def _on_drag(self, event: tk.Event) -> None:
        if self.mode == "light" and self.drag_start is not None:
            self.canvas.delete("preview")
            self.canvas.create_rectangle(
                *self._to_canvas(*self.drag_start), event.x, event.y, outline=MARK_COLOUR, width=2, dash=(6, 4), tags="preview"
            )

    def _on_release(self, event: tk.Event) -> None:
        if self.mode != "light" or self.drag_start is None:
            return
        (x0, y0), (x1, y1) = self.drag_start, self._to_frame(event.x, event.y)
        box = (min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
        self._cancel_mode()
        if box[2] < 4 or box[3] < 4:
            self._status("That box is too small. Drag a box around the whole traffic light (T).")
            return
        self.light_box = box
        self.always_red.set(False)
        self._redraw()
        self._status("Traffic light set. Press F5 to start.")

    # ---------- drawing ----------

    def _show(self, frame: np.ndarray, is_result: bool) -> None:
        self.shown, self.shown_is_result = frame, is_result
        self._redraw()

    def _redraw(self) -> None:
        if self.shown is None:
            return
        cw, ch = max(self.canvas.winfo_width(), 2), max(self.canvas.winfo_height(), 2)
        h, w = self.shown.shape[:2]
        self.scale = min(cw / w, ch / h)
        size = (max(1, int(w * self.scale)), max(1, int(h * self.scale)))
        self.offset = ((cw - size[0]) // 2, (ch - size[1]) // 2)
        image = Image.fromarray(cv2.cvtColor(self.shown, cv2.COLOR_BGR2RGB)).resize(size, Image.BILINEAR)
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.delete("all")
        self.canvas.create_image(*self.offset, anchor="nw", image=self.photo)
        if not self.shown_is_result:
            self._draw_marks()

    def _draw_marks(self) -> None:
        if self.stop_line:
            start, end = self.stop_line
            self.canvas.create_line(*self._to_canvas(*start), *self._to_canvas(*end), fill=MARK_COLOUR, width=3)
            sx, sy = self._to_canvas(*start)
            self.canvas.create_text(sx, sy - 10, text="stop line", fill=MARK_COLOUR, anchor="sw")
        if self.light_box:
            x, y, w, h = self.light_box
            self.canvas.create_rectangle(*self._to_canvas(x, y), *self._to_canvas(x + w, y + h), outline=MARK_COLOUR, width=2)
            lx, ly = self._to_canvas(x, y)
            self.canvas.create_text(lx, ly - 4, text="light", fill=MARK_COLOUR, anchor="sw")

    # ---------- running ----------

    @property
    def running(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def start(self) -> None:
        if self.running:
            return
        if self.video is None:
            self._status("Open a video first (Ctrl+O).")
            return
        if self.stop_line is None:
            self._status("Mark the stop line first (Setup > Mark stop line).")
            return
        setup = Setup(stop_line=self.stop_line, light_box=self.light_box, always_red=self.always_red.get())
        try:
            setup.validate()
        except ValueError as error:
            self._status(str(error))
            return

        self._cancel_mode()
        self.out_dir = self.video.parent / f"{self.video.stem}_violations"
        self.violations.clear()
        self.listbox.delete(0, "end")
        self.report = None
        self.stop_event.clear()
        self.worker = threading.Thread(target=self._work, args=(setup,), daemon=True)
        self.worker.start()
        self._status(f"Running on {self.video.name}...")

    def stop(self) -> None:
        if self.running:
            self.stop_event.set()

    def _work(self, setup: Setup) -> None:
        """Runs on a background thread; talks to the window only through self.latest and self.events."""
        started = time.perf_counter()

        def on_frame(result, annotated) -> None:
            self.latest = annotated
            for violation in result.new_violations:
                self.events.put(("violation", violation))
            # Play at the video's own speed so it can be watched.
            delay = started + result.time_s - time.perf_counter()
            if delay > 0:
                time.sleep(delay)

        try:
            report = analyse_video(self.video, setup, self.out_dir, on_frame=on_frame, should_stop=self.stop_event.is_set)
            self.events.put(("done", report))
        except Exception as error:  # shown to the user instead of dying silently on the thread
            self.events.put(("error", str(error)))

    def _poll(self) -> None:
        frame, self.latest = self.latest, None
        if frame is not None:
            self._show(frame, is_result=True)
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "violation":
                self.violations.append(payload)
                self.listbox.insert("end", f"{payload.number:>2}  vehicle #{payload.vehicle_id:<3} {payload.timestamp}")
            elif kind == "done":
                self.report = payload
                stopped = " (stopped early)" if self.stop_event.is_set() else ""
                self._status(
                    f"Done{stopped}: {payload.crossings} vehicles crossed, {len(payload.violations)} ran the red light. "
                    f"Results saved in {payload.out_dir}"
                )
            elif kind == "error":
                self._status("Analysis failed.")
                messagebox.showerror("Analysis failed", payload)
        self.root.after(30, self._poll)

    def _on_select(self, _event: tk.Event) -> None:
        selection = self.listbox.curselection()
        if self.running or not selection or self.out_dir is None:
            return
        violation = self.violations[selection[0]]
        path = self.out_dir / violation.snapshot
        if path.exists():
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            self._show(image, is_result=True)
            self._status(f"Violation {violation.number}: vehicle #{violation.vehicle_id} at {violation.timestamp}. {path}")

    def open_results(self) -> None:
        if self.out_dir is None or not self.out_dir.exists():
            self._status("No results yet. Run an analysis first.")
            return
        if sys.platform == "win32":
            os.startfile(self.out_dir)  # noqa: S606 - opening a folder we created
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(self.out_dir)])

    def quit(self) -> None:
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=2)
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    App(root)
    root.mainloop()

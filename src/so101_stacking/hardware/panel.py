"""A window with buttons for the arm: stack once or again and again, rest, record.

    uv run python -m so101_stacking.hardware.panel            # the real arm, with someone beside it
    uv run python -m so101_stacking.hardware.panel --sim      # the same window with a simulated arm; opens no device

There is no time limit. When a tower of three stands, the arm folds back to its rest pose, where torque can go off without a hand on it.
STOP, Space or Esc end any motion at once; the arm then holds itself where it is. With "Keep going" it waits in the rest pose until you
have spread the cubes again and nothing has moved for three seconds. "Record" writes every round to outputs/videos/.
"""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import cv2
import numpy as np
import torch

from ..twin.cameras import CALIBRATION
from ..twin.views import VIEWS
from .session import BUSY, CLOSED, HOLDING, LOADING, OFF, STACKING, Session
from .stack import RealEyes
from .video import fit, make_gif

VIEW, SMALL = (800, 450), (400, 225)
DARK, PLATE, TEXT, QUIET = "#1d1f23", "#2a2d33", "#f0f0f0", "#9aa0a8"
GREEN, RED, BLUE, ORANGE, IDLE = "#2e9e5b", "#d8392f", "#2f6fd0", "#e0912f", "#3a3e46"
DEMO = Path("docs/demo.gif")
HOVERING = 45                                          # seconds without a tower until the window suggests moving a cube


def policies(folder: Path = Path("runs")) -> dict[str, Path]:
    """Camera students that know their top-down camera, by the name shown in the window."""
    found = {}
    for path in sorted(folder.glob("*/best.pt")):
        saved = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
        if "student" in saved and saved.get("T_base_topdown") is not None:
            found[path.parent.name + (" (memory)" if saved["config"]["student"].get("memory") else "")] = path
    return found


def camera_views():
    """Where a point in the robot frame (metres) appears in the top-down view, for marks on the simulated or the real picture."""
    pose = np.array(json.loads((CALIBRATION / "twin_geometry.json").read_text())["T_base_topdown"])
    view = VIEWS["topdown"]

    def place(points: np.ndarray, full: bool) -> np.ndarray:
        local = (points - pose[:3, 3]) @ pose[:3, :3]
        return view.lens.project(local) / [1920, 1080] if full else view.project(local) / [256, 160]
    return place


class Button(tk.Label):
    """A coloured button. The native ones ignore colours on macOS."""

    def __init__(self, parent, text: str, colour: str, command, size: int = 15):
        super().__init__(parent, text=text, font=("Helvetica", size, "bold"), fg=TEXT, bg=colour, pady=10, padx=12, cursor="hand2")
        self.colour, self.command, self.enabled = colour, command, True
        self.bind("<Button-1>", lambda _: self.enabled and self.command())

    def set(self, enabled: bool, text: str | None = None, colour: str | None = None) -> None:
        self.enabled, self.colour = enabled, colour or self.colour
        new = {"bg": self.colour if enabled else IDLE, "fg": TEXT if enabled else QUIET, "text": text or self["text"]}
        if any(str(self[key]) != value for key, value in new.items()):
            self.configure(**new)


class Panel:
    def __init__(self, root: tk.Tk, session: Session, choices: dict[str, Path]):
        self.root, self.session, self.choices, self.place = root, session, choices, camera_views()
        root.title("SO-101 stacking" + ("   (simulated arm)" if session.rehearsal else ""))
        root.configure(bg=DARK, padx=16, pady=16)
        root.resizable(False, False)
        self.pictures = [tk.Label(root, bg="black", bd=0) for _ in range(2)]
        self.pictures[0].grid(row=0, column=0, columnspan=2)
        self.pictures[1].grid(row=1, column=0, sticky="nw", pady=(12, 0))

        status = tk.Frame(root, bg=PLATE, width=388, height=225, padx=16, pady=12)
        status.grid(row=1, column=1, sticky="nsew", padx=(12, 0), pady=(12, 0))
        status.grid_propagate(False), status.pack_propagate(False)
        self.title = self._text(status, 22, bold=True)
        self.message = self._text(status, 14)
        self.numbers = self._text(status, 13, QUIET, side="bottom")

        side = tk.Frame(root, bg=DARK, width=290)
        side.grid(row=0, column=2, rowspan=2, sticky="ns", padx=(16, 0))
        self._text(side, 13, QUIET).configure(text="Policy")
        self.choice = tk.StringVar(value=next(name for name, path in choices.items() if path == session.checkpoint))
        self.menu = tk.OptionMenu(side, self.choice, *choices, command=lambda name: session.ask("policy", choices[name]))
        self.menu.configure(bg=DARK, width=26)
        self.menu.pack(fill="x", pady=(2, 14))
        self.main = Button(side, "Start", GREEN, self.press, 20)
        self.main.configure(pady=26)
        self.main.pack(fill="x", pady=(0, 14))
        self.again = self._switch(side, "Keep going", "after each tower: rest, wait for you to\nspread the cubes, then start again")
        self.record = self._switch(side, "Record", "one video per round, from the next round on")
        self.flow = self._switch(side, "Smooth motion", "off: every decision is one jump, as before.\nCounts from the next round on", True)
        self.rest = Button(side, "Go to rest pose", BLUE, lambda: session.ask("rest"))
        self.rest.pack(fill="x", pady=(10, 8))
        self.power = Button(side, "Switch torque off", BLUE, self.switch_off)
        self.power.pack(fill="x", pady=(0, 8))
        self.gif = Button(side, "Make README GIF of last tower", BLUE, self.make_gif, 13)
        self.gif.pack(fill="x", pady=(16, 8))
        self.videos = Button(side, "Show videos", BLUE, self.show_videos, 13)
        self.videos.pack(fill="x")
        self.note = self._text(side, 12, QUIET)
        self.note.configure(wraplength=280)
        self._text(side, 12, QUIET, side="bottom").configure(text="Space or Esc: stop at once")

        for key in ("<space>", "<Escape>"):
            root.bind(key, lambda _: session.stop())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.rang = self.making = None
        self.refresh()

    @staticmethod
    def _text(parent, size: int, colour: str = TEXT, bold: bool = False, side: str = "top") -> tk.Label:
        label = tk.Label(parent, font=("Helvetica", size, "bold" if bold else "normal"), fg=colour, bg=parent["bg"], justify="left", anchor="w", wraplength=350)
        label.pack(fill="x", side=side, pady=(0, 6))
        return label

    def _switch(self, parent, text: str, hint: str, on: bool = False) -> tk.BooleanVar:
        value = tk.BooleanVar(value=on)
        tk.Checkbutton(parent, text=text, variable=value, font=("Helvetica", 16, "bold"), fg=TEXT, bg=DARK, selectcolor=PLATE, activebackground=DARK,
                       activeforeground=TEXT, anchor="w", highlightthickness=0).pack(fill="x")
        self._text(parent, 12, QUIET).configure(text=hint, padx=24)
        return value

    # --- buttons

    def press(self) -> None:
        """The big button does what comes next."""
        state = self.session.state
        if state in BUSY:
            self.session.stop()
        elif state == OFF:
            self.session.ask("on")
        elif state == HOLDING:
            self.session.ask("start")

    def switch_off(self) -> None:
        if self.session.folded or messagebox.askokcancel("Switch torque off", "The arm is not in its rest pose and will fall.\n\nSUPPORT IT WITH ONE HAND, then press OK.",
                                                         icon="warning", default="cancel"):
            self.session.ask("off")

    def make_gif(self) -> None:
        video = self.session.last_tower

        def work() -> None:
            try:
                size = make_gif(video, DEMO)
                self.making = f"{DEMO} is ready ({size:.1f} MB)"
            except Exception as error:  # noqa: BLE001 - shown in the window
                self.making = f"No GIF: {error}"
        self.making = "Making the GIF ..."
        threading.Thread(target=work, daemon=True).start()

    def show_videos(self) -> None:
        folder = self.session.output / "videos"
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(["/usr/bin/open", str(folder)], check=False)

    def close(self) -> None:
        if self.session.powered:
            self.session.stop()
            messagebox.showwarning("Torque is still on", "Send the arm to its rest pose and switch torque off first. Then close the window.")
            return
        self.session.ask("quit")
        self.root.after(100, self.leave)

    def leave(self) -> None:
        if self.session.is_alive():
            self.root.after(100, self.leave)
        else:
            self.root.destroy()

    # --- what is shown

    def refresh(self) -> None:
        session = self.session
        session.alive, session.again, session.record, session.flow = time.perf_counter(), self.again.get(), self.record.get(), self.flow.get()
        state, busy = session.state, session.state in BUSY
        names = {LOADING: "Loading", OFF: "Off", HOLDING: "Holding", CLOSED: "Closed", STACKING: "Stacking", "moving": "Moving", "waiting": "Waiting for cubes"}
        message, colour = session.message, RED if session.problem else TEXT
        if state == OFF and not session.problem:
            message = ("The arm lies folded, so nobody has to hold it. Keep hands, people and objects 40 cm away." if session.folded else
                       "Fold the arm back by hand, or HOLD IT with the gripper 10 cm above the table. Then switch torque on.")
        since = session.since
        if state == STACKING and since is not None:
            seconds = time.perf_counter() - since
            message = f"{seconds:.0f} s" + ("\nIf the arm hovers, move one cube a little" if seconds > HOVERING else "")
        self.title.configure(text=names[state], fg=RED if session.problem else ORANGE if busy else TEXT)
        self.message.configure(text=message, fg=colour)
        heat = "" if session.temperature is None else f"\nwarmest servo {session.temperature} °C"
        self.numbers.configure(text=f"{session.towers} of {session.rounds} rounds ended with a tower{heat}")
        if state == "waiting" and message.startswith("Hands away") and message != self.rang:
            self.root.bell()
        self.rang = message

        recording = session.recorder is not None and session.recorder.thread is not None
        self.main.set(busy or state in (OFF, HOLDING), "STOP" if busy else "Switch torque on" if state == OFF else "Start stacking", RED if busy else GREEN)
        self.rest.set(state == HOLDING and not session.folded)
        self.power.set(state == HOLDING)
        self.gif.set(session.last_tower is not None and not busy and self.making != "Making the GIF ...")
        self.videos.set(not busy)
        self.menu.configure(state="normal" if state in (OFF, HOLDING) else "disabled")
        if state in (OFF, HOLDING):
            self.choice.set(next(name for name, path in self.choices.items() if path == session.checkpoint))
        self.note.configure(text="● Recording" if recording else self.making or "", fg=RED if recording else QUIET)

        pictures = session.film() if state != CLOSED else None
        if pictures is not None:
            self._draw(*pictures)
        self.root.after(80, self.refresh)

    def _draw(self, topdown: np.ndarray, wrist: np.ndarray) -> None:
        full, cubes = topdown.shape[1] == 1920, self.session.cubes
        big = cv2.resize(topdown, VIEW, interpolation=cv2.INTER_AREA) if full else fit(topdown, *VIEW).copy()
        if cubes is not None:                                        # where the policy believes the cubes are
            spots = self.place(cubes / 1000, full)
            stretch = np.array(VIEW, float) if full else np.array([VIEW[0], VIEW[0] * 160 / 256])
            for x, y in spots * stretch - [0, 0 if full else (stretch[1] - VIEW[1]) / 2]:
                cv2.circle(big, (int(x), int(y)), 7, (60, 220, 255), 2, cv2.LINE_AA)
        for label, picture in zip(self.pictures, (big, fit(wrist, *SMALL)), strict=True):
            height, width = picture.shape[:2]
            image = tk.PhotoImage(data=b"P6 %d %d 255 " % (width, height) + picture[..., ::-1].tobytes(), format="ppm")
            label.configure(image=image)
            label.image = image                                      # Tk does not keep it alive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=Path("runs/careful-both-s0/best.pt"))
    parser.add_argument("--sim", action="store_true", help="simulated arm and cameras")
    parser.add_argument("--topdown", type=int, default=1, help="camera index")
    parser.add_argument("--wrist", type=int, default=0, help="camera index")
    parser.add_argument("--seed", type=int, default=0, help="first scene of the simulated arm")
    args = parser.parse_args()
    choices = policies()
    if args.checkpoint not in choices.values():
        parser.error(f"{args.checkpoint} is not a camera student for the present camera position. There are: {', '.join(map(str, choices.values())) or 'none'}")
    session = Session(args.checkpoint, None if args.sim else RealEyes(args.topdown, args.wrist), args.seed)
    root = tk.Tk()
    panel = Panel(root, session, choices)
    signal.signal(signal.SIGINT, lambda *_: panel.close())           # Ctrl+C in the terminal stops the arm too
    session.start()
    root.mainloop()


if __name__ == "__main__":
    main()

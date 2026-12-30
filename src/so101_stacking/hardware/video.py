"""Videos of what the cameras see, and small GIFs of them for the README."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

FILM = (1280, 720)


class Recorder:
    """Writes what the cameras see to a video: the top-down picture with the wrist picture in a corner."""

    def __init__(self, film, fps: int = 30):
        self.film, self.fps, self.thread, self.running, self.path = film, fps, None, threading.Event(), None

    def start(self, path: Path) -> None:
        self.stop()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.running.set()
        self.thread = threading.Thread(target=self._write, args=(path,), daemon=True)
        self.thread.start()

    def _write(self, path: Path) -> None:
        video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), self.fps, FILM)
        due = time.perf_counter()
        while self.running.is_set():
            pictures = self.film()
            if pictures is not None:
                video.write(compose(*pictures))
            due += 1 / self.fps
            time.sleep(max(0.0, due - time.perf_counter()))
        video.release()

    def stop(self, name: str | None = None) -> Path | None:
        """Ends the video, and renames it when its outcome is known by then."""
        if self.thread is None:
            return None
        self.running.clear()
        self.thread.join(5)
        self.thread, path = None, self.path
        if name and path.exists():
            self.path = path = path.rename(path.with_name(f"{path.stem}-{name}{path.suffix}"))
        return path


def fit(picture: np.ndarray, width: int, height: int) -> np.ndarray:
    """Fills the given size and cuts off what is left over."""
    scale = max(width / picture.shape[1], height / picture.shape[0])
    big = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    top, left = (big.shape[0] - height) // 2, (big.shape[1] - width) // 2
    return big[max(top, 0):max(top, 0) + height, max(left, 0):max(left, 0) + width]


def compose(topdown: np.ndarray, wrist: np.ndarray) -> np.ndarray:
    frame, small = fit(topdown, *FILM).copy(), fit(wrist, 368, 207)
    y, x = FILM[1] - 207 - 24, FILM[0] - 368 - 24
    frame[y - 3:y + 210, x - 3:x + 371] = 255
    frame[y:y + 207, x:x + 368] = small
    return frame


def make_gif(video: Path, target: Path, speed: float = 2.0, fps: int = 12, megabytes: float = 9.0) -> float:
    """A small looping picture for the README. Shrinks until it fits; returns its size in MB. GitHub shows at most 10 MB."""
    from PIL import Image

    source = cv2.VideoCapture(str(video))
    step, frames, number = (source.get(cv2.CAP_PROP_FPS) or 30) * speed / fps, [], 0
    while source.grab():
        if number >= len(frames) * step:
            frames.append(source.retrieve()[1][..., ::-1])
        number += 1
    source.release()
    if not frames:
        raise ValueError(f"{video.name} has no pictures")
    target.parent.mkdir(parents=True, exist_ok=True)
    for width in (720, 600, 480, 400, 320):
        small = [Image.fromarray(cv2.resize(f, (width, width * f.shape[0] // f.shape[1]), interpolation=cv2.INTER_AREA)) for f in frames]
        palette = small[len(small) // 2].quantize(128)               # one palette for all frames keeps the background still
        small = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in small]
        small[0].save(target, save_all=True, append_images=small[1:], duration=round(1000 / fps), loop=0, optimize=True)
        size = target.stat().st_size / 1e6
        if size < megabytes:
            break
    return size

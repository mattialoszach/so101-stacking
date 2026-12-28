"""The two pictures a policy sees, cut the same way from real frames and from the simulator.

Each view is an ideal pinhole image: a crop of the calibrated camera, scaled down, without lens distortion.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from .cameras import CALIBRATION, Lens

WIDTH, HEIGHT = 256, 160


@dataclass(frozen=True)
class View:
    name: str
    corner: tuple[float, float]           # top left of the crop, in pixels of the 1920 x 1080 frame
    scale: float                          # frame pixels per view pixel

    @property
    def lens(self) -> Lens:
        return Lens.load(CALIBRATION / f"{self.name}_intrinsics.json")

    @property
    def K(self) -> np.ndarray:
        """Camera matrix of the view. Pixel centres are whole numbers, as in OpenCV."""
        K = self.lens.K.copy()
        K[:2] /= self.scale
        K[0, 2] = (self.lens.K[0, 2] - self.corner[0] + 0.5) / self.scale - 0.5
        K[1, 2] = (self.lens.K[1, 2] - self.corner[1] + 0.5) / self.scale - 0.5
        return K

    def project(self, points_cam: np.ndarray) -> np.ndarray:
        pixels = points_cam @ self.K.T
        return pixels[..., :2] / pixels[..., 2:]

    def rectify(self, frame: np.ndarray) -> np.ndarray:
        """A real camera frame of any 16:9 size as this view."""
        import cv2

        return cv2.resize(cv2.remap(frame, *self._maps(frame.shape[1]), cv2.INTER_LINEAR), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)

    @cache  # noqa: B019 - there are only two views, and they live as long as the program
    def _maps(self, width: int):
        import cv2

        lens, over = self.lens, 4             # sampled finer than needed and averaged, against aliasing
        K = self.K
        K[:2] *= over
        K[:2, 2] += (over - 1) / 2
        real = lens.K.copy()
        size = width / lens.size[0]
        real[:2] *= size
        real[:2, 2] += (size - 1) / 2
        return cv2.initUndistortRectifyMap(real, lens.dist, None, K, (WIDTH * over, HEIGHT * over), cv2.CV_32FC1)


# The top-down crop holds everything within reach, the wrist crop loses only the outer edges.
VIEWS = {"topdown": View("topdown", (260, 100), 5.0), "wristcam": View("wristcam", (96, 0), 6.75)}

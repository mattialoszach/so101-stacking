"""Restore the saved exposure, gain and white balance of both USB cameras and check the top-down camera's position.

    uv run python scripts/set_cameras.py                 # restore the values saved in configs/cameras.yaml
    uv run python scripts/set_cameras.py --tune          # new light: find the values for it and save them
    uv run python scripts/set_cameras.py --show          # change nothing, say whether the saved values are active
    uv run python scripts/set_cameras.py --top 100 120 3450       # try values without saving: exposure in 0.1 ms, gain, kelvin

Cameras forget their settings when unplugged, so run this after connecting them. For --tune, light the table as for a run and keep
hands and their shadows away; it takes about 30 s. The aim is a neutral table at about 160 of 255 with nothing clipped.
macOS hides these controls from OpenCV, so they go over USB with libusb (`brew install libusb`). Opens no serial port.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

SAVED = Path("configs/cameras.yaml")
CAMERAS = {"topdown": (1133, 2380), "wristcam": (3141, 25446)}   # USB ids
# For --tune: brightness to aim for, the highest gain (noise) and the range of kelvin to search. Exposure goes in steps of 10 ms,
# because other values flicker under lamps.
BRIGHTNESS, MOST_GAIN, KELVIN, STEP = 160, {"topdown": 200, "wristcam": 40}, (2800, 6500), 100
# UVC control: unit (1 camera, 2 processing), selector, bytes. Both cameras use these unit numbers.
AUTO_EXPOSURE, AUTO_WHITE = (1, 2, 1), (2, 11, 1)
CONTROLS = {"exposure": (1, 4, 4), "gain": (2, 4, 2), "white balance": (2, 10, 2)}


class Controls:
    def __init__(self, ids: tuple[int, int]):
        path = ctypes.util.find_library("usb-1.0") or "/opt/homebrew/lib/libusb-1.0.0.dylib"
        self.usb = ctypes.CDLL(path)
        self.usb.libusb_open_device_with_vid_pid.restype = ctypes.c_void_p
        self.usb.libusb_open_device_with_vid_pid.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16]
        self.usb.libusb_control_transfer.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16,
                                                     ctypes.c_uint16, ctypes.c_char_p, ctypes.c_uint16, ctypes.c_uint]
        self.usb.libusb_init(None)
        self.handle = self.usb.libusb_open_device_with_vid_pid(None, *ids)
        if not self.handle:
            raise SystemExit(f"camera {ids[0]:04x}:{ids[1]:04x} not found; check its USB cable")

    def _ask(self, kind: int, request: int, control: tuple[int, int, int], data: bytes) -> bytes:
        unit, selector, size = control
        buffer = ctypes.create_string_buffer(data, size)
        if self.usb.libusb_control_transfer(self.handle, kind, request, selector << 8, unit << 8, buffer, size, 1000) != size:
            raise SystemExit("the camera refused a setting")
        return buffer.raw

    def get(self, control) -> int:
        return int.from_bytes(self._ask(0xA1, 0x81, control, b""), "little")

    def set(self, control, value: int) -> None:
        self._ask(0x21, 0x01, control, value.to_bytes(control[2], "little"))
        if (actual := self.get(control)) != value:
            raise SystemExit(f"wrote {value}, the camera reads {actual}")


def table_colour(picture: np.ndarray) -> np.ndarray:
    """Median colour of the brighter half of a picture, which is the lit table."""
    light = picture.mean(-1)
    return np.median(picture[light > np.percentile(light, 45)], 0)


def tune(controls: dict[str, Controls], eyes, values: dict[str, list[int]]) -> dict[str, list[int]]:
    """Find white balance and gain by bisection, both cameras at once. The exposure changes only if the gain alone cannot do it."""
    def measure() -> dict[str, np.ndarray]:
        for name, camera in controls.items():
            for control, value in zip(CONTROLS.values(), values[name], strict=True):
                camera.set(control, value)
        time.sleep(0.8)                                          # the picture follows a few frames later
        return {name: table_colour(eyes.latest[i][1][::6, ::6, ::-1].astype(float)) for i, name in enumerate(CAMERAS)}

    def bisect(index: int, low: dict[str, int], high: dict[str, int], steps: int, too_high) -> None:
        for _ in range(steps):
            for name, value in values.items():
                value[index] = (low[name] + high[name]) // 2
            for name, colour in measure().items():
                (high if too_high(colour) else low)[name] = values[name][index]

    def white() -> None:                                         # a higher setting gives more red and less blue
        bisect(2, dict.fromkeys(values, KELVIN[0]), dict.fromkeys(values, KELVIN[1]), 7, lambda colour: colour[0] > colour[2])

    white()
    for _ in range(4):
        for value in values.values():
            value[1] = 0
        dark = measure()
        for name, value in values.items():
            value[1] = MOST_GAIN[name]
        bright = measure()
        wrong = {name: int(bright[name].mean() < BRIGHTNESS) - int(dark[name].mean() > 1.15 * BRIGHTNESS) for name in values}
        if not any(wrong.values()):
            break
        for name, direction in wrong.items():
            values[name][0] = max(STEP, values[name][0] + STEP * direction)
    bisect(1, dict.fromkeys(values, 0), dict(MOST_GAIN), 6, lambda colour: colour.mean() > BRIGHTNESS)
    white()
    for value in values.values():
        value[2] = round(value[2], -1)
    measure()
    return values


def main() -> None:
    import cv2

    from so101_stacking.hardware.arm import Stop
    from so101_stacking.hardware.stack import RealEyes

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--tune", action="store_true", help="find the values for the present light and save them")
    what.add_argument("--show", action="store_true", help="only read the settings")
    parser.add_argument("--top", type=int, nargs=3, metavar=("EXPOSURE", "GAIN", "KELVIN"))
    parser.add_argument("--wrist", type=int, nargs=3, metavar=("EXPOSURE", "GAIN", "KELVIN"))
    parser.add_argument("--picture", type=Path, default=Path("outputs/cameras.png"))
    args = parser.parse_args()
    saved = yaml.safe_load(SAVED.read_text())
    values = {name: list(given or [saved[name][label] for label in CONTROLS])
              for name, given in zip(CAMERAS, (args.top, args.wrist), strict=True)}
    controls = {name: Controls(ids) for name, ids in CAMERAS.items()}
    if not args.show:
        for name, camera in controls.items():
            camera.set(AUTO_EXPOSURE, 1)                         # 1 is manual
            camera.set(AUTO_WHITE, 0)
            for control, value in zip(CONTROLS.values(), values[name], strict=True):
                camera.set(control, value)
    eyes = RealEyes(1, 0)
    try:
        time.sleep(3)
        if args.tune:
            values = tune(controls, eyes, values)
        pictures, _ = eyes.look(time.perf_counter())
        try:
            position = eyes.check()
        except Stop as problem:
            position = f"PROBLEM: {problem}"
    finally:
        eyes.close()
    for (name, camera), picture in zip(controls.items(), pictures, strict=True):
        now = {label: camera.get(control) for label, control in CONTROLS.items()}
        automatic = camera.get(AUTO_EXPOSURE) != 1 or camera.get(AUTO_WHITE) != 0
        note = "" if args.tune or (now == saved[name] and not automatic) else "  <- NOT the saved values"
        print(f"{name:9}", ", ".join(f"{label} {value}" for label, value in now.items()) + note)
        colour, clipped = table_colour(picture), 100 * (picture >= 250).any(-1).mean()
        print(f"{'':9} table RGB {colour.astype(int).tolist()}, clipped {clipped:.0f}%")
        if abs(np.log(colour[0] / colour[2])) > 0.15 or not 130 < colour.mean() < 200 or clipped > 2:
            print(f"{'':9} the picture does not fit this light: run with --tune")
    print(f"position  {position}")
    if args.tune:
        text = yaml.safe_dump({name: dict(zip(CONTROLS, values[name], strict=True)) for name in values}, sort_keys=False)
        SAVED.write_text(f"# Written by scripts/set_cameras.py --tune on {datetime.now():%d %B %Y, %H:%M}. Exposure in 0.1 ms, white balance in kelvin.\n"
                         + text)
        print(f"saved in {SAVED}")
    args.picture.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.picture), cv2.resize(np.hstack(pictures), None, fx=3, fy=3)[..., ::-1])
    print(f"picture in {args.picture}")


if __name__ == "__main__":
    main()

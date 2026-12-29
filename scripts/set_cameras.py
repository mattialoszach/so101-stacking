"""Fix exposure, gain and white balance of both USB cameras, and show the result. Opens no serial port.

    uv run python scripts/set_cameras.py                 # the values below
    uv run python scripts/set_cameras.py --top 100 120 3450       # exposure in 0.1 ms, gain, kelvin
    uv run python scripts/set_cameras.py --show          # change nothing

macOS hides these controls from OpenCV, so they go over USB with libusb (`brew install libusb`).
Cameras forget them when unplugged. Aim for a neutral table at 150-200 of 255 and nothing clipped.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import time
from pathlib import Path

import numpy as np

# USB ids, then exposure (0.1 ms; whole multiples of 10 ms avoid lamp flicker), gain, white balance. Tuned 29 December 2026.
CAMERAS = {"topdown": ((1133, 2380), (100, 150, 3450)), "wristcam": ((3141, 25446), (200, 0, 3700))}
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


def main() -> None:
    import cv2

    from so101_stacking.hardware.stack import RealEyes

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top", type=int, nargs=3, metavar=("EXPOSURE", "GAIN", "KELVIN"), default=CAMERAS["topdown"][1])
    parser.add_argument("--wrist", type=int, nargs=3, metavar=("EXPOSURE", "GAIN", "KELVIN"), default=CAMERAS["wristcam"][1])
    parser.add_argument("--show", action="store_true", help="only read the settings")
    parser.add_argument("--picture", type=Path, default=Path("outputs/cameras.png"))
    args = parser.parse_args()
    for (name, (ids, _)), values in zip(CAMERAS.items(), (args.top, args.wrist), strict=True):
        controls = Controls(ids)
        if not args.show:
            controls.set(AUTO_EXPOSURE, 1)                       # 1 is manual
            controls.set(AUTO_WHITE, 0)
            for control, value in zip(CONTROLS.values(), values, strict=True):
                controls.set(control, value)
        print(f"{name:9}", ", ".join(f"{label} {controls.get(control)}" for label, control in CONTROLS.items()))
    eyes = RealEyes(1, 0)
    try:
        time.sleep(3)
        pictures, _ = eyes.look(time.perf_counter())
    finally:
        eyes.close()
    for name, picture in zip(CAMERAS, pictures, strict=True):
        light = picture.mean(2)
        table = np.median(picture[light > np.percentile(light, 45)], 0)
        print(f"{name:9} table RGB {table.astype(int).tolist()}, clipped {100 * (picture >= 250).any(-1).mean():.0f}%")
    args.picture.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.picture), cv2.resize(np.hstack(pictures), None, fx=3, fy=3)[..., ::-1])
    print(f"picture in {args.picture}")


if __name__ == "__main__":
    main()

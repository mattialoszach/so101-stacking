"""How much the real arm trembled in recorded runs, by joint, and how much of that was in its goals.

    uv run python scripts/trembling.py                         # the last ten runs on the arm
    uv run python scripts/trembling.py outputs/stack/<run> ...

"Buzz" is motion at 13-17 Hz, around the 15 decisions a second. "Sway" is motion at 4-9 Hz, where the pan joint has a resonance that
does not follow the goals. Both in hundredths of a degree (RMS); one encoder tick is 8.8.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from so101_stacking.hardware.arm import JOINTS

RATE, TICK = 200, 36000 / 4096
BANDS = {"buzz": (13, 17), "sway": (4, 9)}


def shares(folder: Path) -> dict[str, np.ndarray]:
    """RMS in each band, for the encoders and for the goals of the five arm joints."""
    trace = np.load(folder / "trace.npz")["trace"]
    even = np.arange(trace[0, 0], trace[-1, 0], 1 / RATE)
    real = np.array([np.interp(even, trace[:, 0], column) for column in trace[:, 1:6].T]) * TICK
    goal = trace[np.searchsorted(trace[:, 0], even, side="right") - 1, 7:12].T * TICK
    out = {}
    for name, band in BANDS.items():
        keep = butter(3, band, "band", fs=RATE, output="sos")
        out[name], out[f"{name} in the goals"] = sosfiltfilt(keep, real).std(1), sosfiltfilt(keep, goal).std(1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="*")
    args = parser.parse_args()
    runs = args.runs or sorted(p.parent for p in Path("outputs/stack").glob("*-arm/trace.npz"))[-10:]
    groups: dict[str, list] = {}
    print(f"{'':44}" + "".join(f"{joint[:12]:>14}" for joint in JOINTS[:5]))
    for run in runs:
        summary = json.loads((run / "summary.json").read_text())
        if summary["decisions"] < 45:
            print(f"{run.name}: shorter than 3 s, left out")
            continue
        kind, found = "smooth motion" if summary.get("flow") else "jumps", shares(run)
        groups.setdefault(kind, []).append(found)
        for name in BANDS:
            print(f"{run.name:22} {kind:14}{name:7}" + "".join(f"{value:14.1f}" for value in found[name]))
    for kind, found in groups.items():
        print(f"\n{kind}, {len(found)} runs, median")
        for name in found[0]:
            print(f"  {name:42}" + "".join(f"{value:14.1f}" for value in np.median([f[name] for f in found], 0)))


if __name__ == "__main__":
    main()

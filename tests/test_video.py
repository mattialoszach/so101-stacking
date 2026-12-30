import time

import cv2
import numpy as np

from so101_stacking.hardware.video import Recorder, make_gif


def test_a_video_becomes_a_small_gif(tmp_path):
    recorder = Recorder(lambda: (np.full((1080, 1920, 3), 90, np.uint8),) * 2)
    recorder.start(tmp_path / "round.mp4")
    time.sleep(1.0)
    video = recorder.stop("tower")
    assert video.name == "round-tower.mp4" and recorder.stop() is None
    clip = cv2.VideoCapture(str(video))
    assert 20 <= clip.get(cv2.CAP_PROP_FRAME_COUNT) <= 32 and clip.read()[1].shape == (720, 1280, 3)
    assert 0 < make_gif(video, tmp_path / "demo.gif") < 9 and (tmp_path / "demo.gif").read_bytes()[:3] == b"GIF"

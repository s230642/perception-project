"""Render the detection output of 4 sequences into one video, with a title card before each.

Every detection method in main.py draws its result with cv2.imshow. This script swaps
cv2.imshow for a function that writes the frame to a cv2.VideoWriter instead, so any method
from main.TASKS can be recorded without changing it. Before each sequence a black card shows
the dataset name and the method for TITLE_SECONDS.

Set the variables below and run this file (python3 produce_final_video.py, or Run in the editor).
"""
import os

import cv2
import numpy as np

import main

# ---------------------------------------------------------------- settings
DATASETS = [                       # the 4 sequences, in the order they play
    "data/1_no_obstacle",
    "data/2_obstacle",
    "data/3_curved_bend",
    "data/4_circle",
]
# task from main.py for each dataset above. Options: detect2D, detect2D_WithKalman, detect3D,
# detect3D_roi, detect3D_roi_WithKalman, detect3D_roi_WithKalman_signed,
# detect3D_roi_WithKalman_flowSparse, detect3D_roi_WithKalman_flowDense
METHOD_FOR_1 = "detect2D"
METHOD_FOR_2 = "detect2D_WithKalman"
METHOD_FOR_3 = "detect3D_roi_WithKalman"
METHOD_FOR_4 = "detect3D_roi_WithKalman"

FPS = 15                           # frames per second of the output video
TITLE_SECONDS = 4.5                # how long each title card is shown
OUT = "output/final_video.mp4"     # output video path
CODEC = "mp4v"                     # FourCC codec
RECTIFIED = False                  # True if the dataset images are already rectified
BACKGROUND = "median"              # "median" over the sequence, or "first" frame
CALIB = "stereo_calibration.json"  # calibration JSON path
# --------------------------------------------------------------------------

# tasks that show frames; produce_rectified / produce_RGBD only write files
VIDEO_TASKS = [name for name in main.TASKS if not name.startswith("produce_")]

METHOD_NAMES = {   # what is tracked and whether a Kalman filter is used
    "detect2D": "2D tracking, no Kalman filter",
    "detect2D_WithKalman": "2D tracking + 2D Kalman filter",
    "detect3D": "3D tracking (full-image depth), no Kalman filter",
    "detect3D_roi": "3D tracking (depth in ROI only), no Kalman filter",
    "detect3D_roi_WithKalman": "3D tracking (depth in ROI) + Kalman filter",
    "detect3D_roi_WithKalman_signed": "3D tracking (depth in ROI) + Kalman filter",
    "detect3D_roi_WithKalman_flowSparse": "3D tracking (depth in ROI) + Kalman filter",
    "detect3D_roi_WithKalman_flowDense": "3D tracking (depth in ROI) + Kalman filter",
}

def detection_name(method):
    """The detector the task uses to find the robot in each frame."""
    if method.endswith("_signed"):
        return "signed background difference"
    if method.endswith("_flowSparse"):
        return "sparse optical flow"
    if method.endswith("_flowDense"):
        return "dense optical flow"
    return "unsigned background subtraction"

BACKGROUND_NAMES = {"median": "median of the sequence", "first": "first frame (no median)"}


class VideoRecorder:
    """Stands in for cv2.imshow: writes every shown frame to one video file.
    The writer opens on the first real frame, so its size is the size the methods draw at."""

    def __init__(self, path, fps, codec="mp4v"):
        self.path, self.fps, self.codec = path, fps, codec
        self.writer = None
        self.size = None              # (width, height)
        self.pending_title = None     # title waiting for the first frame to know the size
        self.frames_written = 0

    def _open(self, width, height):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self.size = (width, height)
        self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*self.codec), self.fps, self.size)
        if not self.writer.isOpened():
            raise RuntimeError(f"could not open video writer for {self.path} (codec {self.codec})")

    def _write(self, frame):
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self.writer.write(frame)
        self.frames_written += 1

    def title(self, lines, seconds):
        """Queue a black title card; it is written just before the next real frame."""
        self.pending_title = (lines, seconds)

    def _write_title(self):
        lines, seconds = self.pending_title
        self.pending_title = None
        w, h = self.size
        card = np.zeros((h, w, 3), np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thickness, gap = max(w / 1000, 0.6), max(int(w / 500), 1), int(h * 0.04)

        sizes = [cv2.getTextSize(text, font, scale * s, thickness) for text, s in lines]
        total_h = sum(th for (_, th), _ in sizes) + gap * (len(lines) - 1)
        y = (h - total_h) // 2
        for (text, s), ((tw, th), _) in zip(lines, sizes):
            y += th
            cv2.putText(card, text, ((w - tw) // 2, y), font, scale * s, (255, 255, 255), thickness, cv2.LINE_AA)
            y += gap
        for _ in range(int(round(seconds * self.fps))):
            self._write(card)

    def imshow(self, _window, frame):
        if self.writer is None:
            self._open(frame.shape[1], frame.shape[0])
        if self.pending_title is not None:
            self._write_title()
        self._write(frame)

    def release(self):
        if self.writer is not None:
            self.writer.release()


def produce_video():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))  # so the relative paths above work from anywhere
    methods = [METHOD_FOR_1, METHOD_FOR_2, METHOD_FOR_3, METHOD_FOR_4]
    assert len(DATASETS) == 4, "DATASETS must hold 4 paths"
    for m in methods:
        assert m in VIDEO_TASKS, f"unknown method {m!r}, choose from {VIDEO_TASKS}"

    main.BACKGROUND_MODE = BACKGROUND
    recorder = VideoRecorder(OUT, FPS, CODEC)

    # every method shows its frames through cv2.imshow / cv2.waitKey: record instead of showing
    cv2.imshow = recorder.imshow
    cv2.waitKey = lambda *_: -1
    cv2.destroyAllWindows = lambda: None

    try:
        for dataset, method in zip(DATASETS, methods):
            name = os.path.basename(os.path.normpath(dataset))
            print(f"=== {name}: {method} ===")
            lines = [(name, 1.6),
                     (METHOD_NAMES.get(method, method), 1.0),
                     (f"Detection method: {detection_name(method)}", 1.0)]
            background = "not used (optical flow)" if "flow" in method else BACKGROUND_NAMES[BACKGROUND]
            lines.append((f"Background: {background}", 1.0))
            lines.append((f"({method})", 0.7))
            recorder.title(lines, TITLE_SECONDS)
            before = recorder.frames_written
            main.TASKS[method](dataset, imagesAreRaw=not RECTIFIED, calib_path=CALIB)
            if recorder.frames_written == before:
                print(f"warning: {method} produced no frames for {dataset}")
    finally:
        recorder.release()

    print(f"Wrote {recorder.frames_written} frames ({recorder.frames_written / FPS:.1f} s) to {OUT}")


if __name__ == "__main__":
    produce_video()

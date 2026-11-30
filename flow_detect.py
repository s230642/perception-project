"""Optical-flow detectors for the Husky, as an alternative to background subtraction (detect()).

detect_flow and detect_flow_sparse are Wojciech's, ported unchanged from the optical-flow branch.
The *Detector classes wrap them in detect()'s call signature, so they can be passed as
detector= to detect_sequence3D_roi_WithKalman and run through exactly the same tracking logic.
"""
import cv2
import imutils
import numpy as np


#detects motion between two consecutive frames via dense optical flow, instead of diffing against
#a fixed background, a genuinely static object never produces flow, regardless of lighting
#drift, so it can't get mistaken for the tracked target the way background subtraction can
def detect_flow(prev_frame, frame, mag_threshold=0.5, min_area=100, return_mask=False):
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    mask = (mag > mag_threshold).astype(np.uint8) * 255

    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    # the inflatable dome's fabric visibly flexes, producing real sub-pixel motion up here
    # that's comparable in magnitude to the robot's own slow motion so the robot never
    # appears above y=383 in this dataset, so cut well below that instead of detect()'s y=200
    mask[:350, :] = 0

    cnts = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    cnts = [c for c in cnts if cv2.contourArea(c) > min_area]

    if len(cnts) < 1:
        return (None, mask) if return_mask else None

    biggest = max(cnts, key=cv2.contourArea)
    box = cv2.boundingRect(biggest)
    return (box, mask) if return_mask else box


#sparse Lucas-Kanade flow restricted to a padded window around the previous detection, instead of
#dense flow over the whole frame which is much cheaper once a target is locked on. Falls back to
#searching the whole frame when prev_box is None (no lock yet or the previous frame lost track)
def detect_flow_sparse(prev_frame, frame, prev_box, pad=60, mag_threshold=0.5, min_points=5, return_mask=False):
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    img_h, img_w = prev_gray.shape

    if prev_box is not None:
        px, py, pw, ph = prev_box
        x0, y0 = max(0, px - pad), max(0, py - pad)
        x1, y1 = min(img_w, px + pw + pad), min(img_h, py + ph + pad)
    else:
        x0, y0, x1, y1 = 0, 0, img_w, img_h

    roi = prev_gray[y0:y1, x0:x1]
    corners = cv2.goodFeaturesToTrack(roi, maxCorners=200, qualityLevel=0.01, minDistance=7)
    if corners is None:
        return (None, None) if return_mask else None

    corners[:, 0, 0] += x0
    corners[:, 0, 1] += y0

    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, corners, None)
    status = status.reshape(-1).astype(bool)
    prev_pts = corners.reshape(-1, 2)[status]
    next_pts = next_pts.reshape(-1, 2)[status]

    disp = np.linalg.norm(next_pts - prev_pts, axis=1)
    moving = next_pts[disp > mag_threshold]

    if len(moving) < min_points:
        return (None, None) if return_mask else None

    xs, ys = moving[:, 0], moving[:, 1]
    box = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1)

    if not return_mask:
        return box

    mask = np.zeros(prev_gray.shape, np.uint8)
    for mx, my in moving.astype(int):
        cv2.circle(mask, (mx, my), 5, 255, -1)
    return box, mask


def _box_mask(shape, box):
    """Filled mask of the box. The tracker erodes the mask to choose which pixels to take depth
    from; sparse flow's point mask (5 px dots) would vanish under that erosion."""
    mask = np.zeros(shape[:2], np.uint8)
    if box is not None:
        x, y, w, h = box
        mask[y:y + h, x:x + w] = 255
    return mask


class DenseFlowDetector:
    """detect_flow between consecutive frames, called like detect() and ignores the background."""

    def __init__(self, **flow_kwargs):
        self.flow_kwargs = flow_kwargs
        self.prev = None

    def __call__(self, frame, background=None, diff_threshold=None, min_area=300, return_mask=True):
        prev, self.prev = self.prev, frame
        if prev is None:
            return (None, None) if return_mask else None
        return detect_flow(prev, frame, min_area=min_area, return_mask=return_mask, **self.flow_kwargs)


class SparseFlowDetector:
    """detect_flow_sparse between consecutive frames searching around the last box, called like detect()."""

    def __init__(self, **flow_kwargs):
        self.flow_kwargs = flow_kwargs
        self.prev = None
        self.prev_box = None

    def __call__(self, frame, background=None, diff_threshold=None, min_area=300, return_mask=True):
        prev, self.prev = self.prev, frame
        box = None if prev is None else detect_flow_sparse(prev, frame, self.prev_box, **self.flow_kwargs)
        self.prev_box = box
        return (box, _box_mask(frame.shape, box)) if return_mask else box

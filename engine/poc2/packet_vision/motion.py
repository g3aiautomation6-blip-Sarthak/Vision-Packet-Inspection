"""Global camera-motion estimation between consecutive frames.

Sparse Lucas-Kanade flow on a downscaled grey frame + RANSAC similarity fit. The static scene
(box, tray, desk) dominates the inliers; moving hands and packets are rejected as outliers.
A fixed camera (procedure A) yields ~identity; a pan (procedure B) yields the true shift.
When the estimate is unreliable (fast pan, heavy blur, featureless view) it returns valid=False
and the tracker treats positions of unseen objects as uncertain instead of guessing.
"""
from dataclasses import dataclass

import cv2
import numpy as np

IDENTITY = np.array([[1, 0, 0], [0, 1, 0]], np.float32)


@dataclass
class Motion:
    M: np.ndarray        # 2x3, maps previous-frame pixel coords -> current-frame pixel coords (full resolution)
    valid: bool
    inliers: int
    shift_px: float      # magnitude of translation, full-res pixels


class CameraMotionEstimator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.prev_gray = None
        self.prev_pts = None
        self.scale = 1.0

    def reset(self):
        self.prev_gray = None
        self.prev_pts = None

    def _prep(self, frame):
        h, w = frame.shape[:2]
        self.scale = self.cfg.work_width / float(w)
        small = cv2.resize(frame, (self.cfg.work_width, max(1, int(round(h * self.scale)))), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def _features(self, gray):
        return cv2.goodFeaturesToTrack(gray, maxCorners=self.cfg.max_features, qualityLevel=0.01, minDistance=7, blockSize=7)

    def update(self, frame):
        gray = self._prep(frame)
        prev_gray, prev_pts = self.prev_gray, self.prev_pts
        self.prev_gray, self.prev_pts = gray, self._features(gray)
        if prev_gray is None or prev_pts is None or len(prev_pts) < self.cfg.min_inliers or prev_gray.shape != gray.shape:
            return Motion(IDENTITY.copy(), prev_gray is None, 0, 0.0)  # first frame: identity is exact
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None, winSize=(21, 21), maxLevel=3)
        ok = st.reshape(-1) == 1
        p0, p1 = prev_pts.reshape(-1, 2)[ok], nxt.reshape(-1, 2)[ok]
        if len(p0) < self.cfg.min_inliers:
            return Motion(IDENTITY.copy(), False, int(len(p0)), 0.0)
        M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=self.cfg.ransac_px,
                                             maxIters=500, confidence=0.99)
        n_inl = int(inl.sum()) if inl is not None else 0
        if M is None or n_inl < self.cfg.min_inliers:
            return Motion(IDENTITY.copy(), False, n_inl, 0.0)
        s = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
        if not 0.8 < s < 1.25:                       # implausible zoom between consecutive frames
            return Motion(IDENTITY.copy(), False, n_inl, 0.0)
        full = M.astype(np.float32).copy()
        full[:, 2] /= self.scale                      # translation back to full-resolution pixels
        return Motion(full, True, n_inl, float(np.hypot(full[0, 2], full[1, 2])))


def warp_box(M, box):
    """Apply a 2x3 similarity to an xyxy box; returns the axis-aligned box of the warped corners."""
    x1, y1, x2, y2 = box
    pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    w = pts @ M[:, :2].T + M[:, 2]
    return np.array([w[:, 0].min(), w[:, 1].min(), w[:, 0].max(), w[:, 1].max()], np.float32)

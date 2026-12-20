"""Lightweight rigid alignment for candidate motion, using anchors outside mouth/eyelids."""
from __future__ import annotations

import cv2 as cv
import numpy as np

ANCHORS = (1, 4, 6, 10, 33, 133, 168, 263, 291, 362)
# 291 is a mouth corner and is not a rigid anchor.
ANCHORS = tuple(i for i in ANCHORS if i != 291)


def estimate_similarity(before, after, *, max_error_px=2.5):
    """Return before→after similarity and anchor inliers, or abstain."""
    a, b = np.asarray(before, np.float32), np.asarray(after, np.float32)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2:
        return None, None
    valid = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    a, b = a[valid], b[valid]
    if len(a) < 6 or np.linalg.matrix_rank(a-a.mean(axis=0)) < 2:
        return None, None
    mat, keep = cv.estimateAffinePartial2D(a, b, method=cv.RANSAC,
                                          ransacReprojThreshold=max_error_px, maxIters=1000,
                                          confidence=.99, refineIters=10)
    if mat is None or keep is None or keep.sum() < max(5, .65*len(a)):
        return None, None
    scale = np.linalg.norm(mat[:,0])
    if not .78 <= scale <= 1.28:
        return None, None
    return mat, keep.ravel().astype(bool)


def align_landmark_pair(previous_gray, current_gray, lm0, lm1):
    """Align current face crop into previous coordinates. Source measurements remain untouched."""
    if previous_gray.shape != current_gray.shape or previous_gray.ndim != 2:
        return None
    if min(len(lm0), len(lm1)) <= max(ANCHORS):
        return None
    mat, _ = estimate_similarity(np.asarray(lm0)[list(ANCHORS), :2],
                                 np.asarray(lm1)[list(ANCHORS), :2])
    if mat is None:
        return None
    h, w = previous_gray.shape
    aligned = cv.warpAffine(current_gray, mat, (w,h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                            borderMode=cv.BORDER_CONSTANT)
    support = cv.warpAffine(np.full((h,w), 255, np.uint8), mat, (w,h),
                            flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP)
    return aligned, support == 255

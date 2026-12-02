"""Stage 1: clean up a phone photo of a prescription before word detection (Phase 9)."""

from __future__ import annotations

import cv2
import numpy as np

MAX_SIDE = 2000


def to_gray(image) -> np.ndarray:
    a = np.asarray(image)
    if a.ndim == 3:
        a = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY)
    return a.astype(np.uint8)


def estimate_skew(gray: np.ndarray, max_angle: float = 15.0) -> float:
    """Angle (degrees) of the dominant text lines, from the minimum-area box around the ink."""
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    pts = cv2.findNonZero(ink)
    if pts is None or len(pts) < 50:
        return 0.0
    angle = cv2.minAreaRect(pts)[-1]
    if angle > 45:
        angle -= 90
    return float(angle) if abs(angle) <= max_angle else 0.0


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.3:
        return gray
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)


def preprocess(image) -> np.ndarray:
    """Grayscale, downscale very large photos, even out lighting, boost contrast, deskew."""
    g = to_gray(image)
    h, w = g.shape
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        g = cv2.resize(g, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    # remove uneven lighting / shadows: divide by a heavily blurred background estimate
    bg = cv2.medianBlur(g, 41) if min(g.shape) > 41 else g
    g = cv2.divide(g, bg, scale=255)
    g = cv2.fastNlMeansDenoising(g, h=10)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    return rotate(g, estimate_skew(g))

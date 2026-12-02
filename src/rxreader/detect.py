"""Stage 2: find handwritten words on a prescription page (Phase 9).

A light OpenCV detector that runs anywhere: binarise, erase long printed/ruled lines, smear
letters sideways into word blobs, and keep blobs of a plausible word size. Boxes come back in
reading order (top to bottom, then left to right within a line).

PaddleOCR's learned text detector is the planned upgrade; it will be compared against this one
on the bilingual full-page dataset.
"""

from __future__ import annotations

import cv2
import numpy as np

from .types import WordBox


def binarize(gray: np.ndarray) -> np.ndarray:
    """Ink = 255 on black."""
    block = max(15, (min(gray.shape) // 30) | 1)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, 15)


def remove_lines(ink: np.ndarray) -> np.ndarray:
    """Erase long horizontal and vertical lines (form rules, table borders)."""
    h, w = ink.shape
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 6), 1)))
    vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 6))))
    return cv2.subtract(ink, cv2.bitwise_or(horiz, vert))


def reading_order(boxes: list[WordBox]) -> list[WordBox]:
    if not boxes:
        return boxes
    boxes = sorted(boxes, key=lambda b: b.y + b.h / 2)
    median_h = float(np.median([b.h for b in boxes]))
    lines: list[list[WordBox]] = []
    for b in boxes:
        cy = b.y + b.h / 2
        if lines and abs(cy - np.mean([x.y + x.h / 2 for x in lines[-1]])) < 0.6 * median_h:
            lines[-1].append(b)
        else:
            lines.append([b])
    return [b for line in lines for b in sorted(line, key=lambda b: b.x)]


def detect_words(gray: np.ndarray, min_h: int = 10, gap: float = 0.6) -> list[WordBox]:
    """Bounding boxes of word-sized ink blobs, in reading order.

    `gap` is the horizontal smear as a fraction of typical letter height: larger values merge
    more letters (and short words) together.
    """
    ink = remove_lines(binarize(gray))
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # drop speckles
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    heights = heights[heights >= 4]
    letter_h = float(np.median(heights)) if len(heights) else 20.0
    kx = max(3, int(letter_h * gap))
    ky = max(1, int(letter_h * 0.25))
    blobs = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
    contours, _ = cv2.findContours(blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = gray.shape
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h < min_h or w < min_h or h > 0.5 * H or w > 0.95 * W:
            continue
        if cv2.countNonZero(ink[y:y + h, x:x + w]) < 0.02 * w * h:
            continue
        pad = max(2, h // 8)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        boxes.append(WordBox(x0, y0, min(W, x + w + pad) - x0, min(H, y + h + pad) - y0))
    if len(boxes) >= 3:  # drop specks much smaller than a typical word on this page
        median_area = float(np.median([b.w * b.h for b in boxes]))
        boxes = [b for b in boxes if b.w * b.h >= 0.15 * median_area]
    return reading_order(boxes)


def crop(gray: np.ndarray, box: WordBox) -> np.ndarray:
    return gray[box.y:box.y + box.h, box.x:box.x + box.w]

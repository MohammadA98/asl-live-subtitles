"""Draws subtitles (and small status hints) onto video frames with OpenCV."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class OverlayStyle:
    font_scale: float = 1.0
    thickness: int = 2
    max_line_chars: int = 42
    max_lines: int = 2
    margin: int = 24
    bg_alpha: float = 0.55
    text_color: tuple = (255, 255, 255)
    bg_color: tuple = (0, 0, 0)
    position: str = "bottom"  # "bottom" | "top"


_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_subtitles(frame: np.ndarray, text: str, style: OverlayStyle,
                   pending: Optional[str] = None,
                   pending_progress: float = 0.0) -> np.ndarray:
    """Render caption text onto the frame (returns the same frame)."""
    h, w = frame.shape[:2]
    scale = style.font_scale * (w / 1280.0)  # scale with resolution
    thickness = max(1, int(round(style.thickness * scale)))

    lines = []
    if text:
        wrapped = textwrap.wrap(text, style.max_line_chars)
        lines = wrapped[-style.max_lines:]

    (_, line_h), baseline = cv2.getTextSize("Ag", _FONT, scale, thickness)
    line_h += baseline + 10

    if lines:
        block_h = line_h * len(lines) + 16
        y0 = h - style.margin - block_h if style.position == "bottom" else style.margin

        overlay = frame.copy()
        widths = [cv2.getTextSize(ln, _FONT, scale, thickness)[0][0] for ln in lines]
        box_w = max(widths) + 32
        x0 = (w - box_w) // 2
        cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + block_h),
                      style.bg_color, -1)
        cv2.addWeighted(overlay, style.bg_alpha, frame, 1 - style.bg_alpha, 0, frame)

        y = y0 + line_h
        for ln, lw in zip(lines, widths):
            x = (w - lw) // 2
            cv2.putText(frame, ln, (x, y - baseline), _FONT, scale,
                        style.text_color, thickness, cv2.LINE_AA)
            y += line_h

    # Pending-letter hint: small chip top-right with a progress arc feel.
    if pending:
        chip = pending
        (cw, ch), cb = cv2.getTextSize(chip, _FONT, scale * 1.2, thickness + 1)
        pad = 14
        x1, y1 = w - style.margin - cw - pad * 2, style.margin
        x2, y2 = w - style.margin, y1 + ch + cb + pad * 2
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        # progress bar under the chip
        bar_w = int((x2 - x1) * min(max(pending_progress, 0.0), 1.0))
        cv2.rectangle(frame, (x1, y2 - 5), (x1 + bar_w, y2), (80, 200, 120), -1)
        cv2.putText(frame, chip, (x1 + pad, y2 - cb - pad + 2), _FONT, scale * 1.2,
                    (255, 255, 255), thickness + 1, cv2.LINE_AA)
    return frame


def draw_status(frame: np.ndarray, text: str) -> np.ndarray:
    """Small status line, top-left (e.g. 'virtual camera off')."""
    cv2.putText(frame, text, (16, 28), _FONT, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    return frame

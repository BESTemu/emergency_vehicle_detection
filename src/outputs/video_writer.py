from __future__ import annotations

from pathlib import Path
from typing import Optional
import cv2
import numpy as np

from src.contracts.schemas import FramePacket


def _pill(img: np.ndarray, text: str, x: int, y: int, bg: tuple[int, int, int], fg: tuple[int, int, int], scale: float) -> None:
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pad_x, pad_y = 7, 5
    x2, y2 = min(img.shape[1] - 1, x + tw + pad_x * 2), min(img.shape[0] - 1, y + th + pad_y * 2)
    roi = img[y:y2, x:x2]
    if roi.size > 0:
        roi[:] = (roi.astype(np.float32) * 0.25 + np.array(bg, dtype=np.float32) * 0.75).astype(np.uint8)
    cv2.putText(img, text, (x + pad_x, y + th + pad_y - bl // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)


def draw_frame_overlay(frame_bgr: np.ndarray, pkt: FramePacket) -> np.ndarray:
    """Clean, minimal frame annotations: active emergency vehicles only + FPS & status readout."""
    img = frame_bgr.copy()
    h, w = img.shape[:2]
    compact = w < 900
    sc = 0.44 if compact else 0.54

    # Draw ONLY active emergency vehicles (box_2d + stretch-goal lightbar_box_2d)
    for v in pkt.vehicles:
        if not v.is_emergency:
            continue
        x1, y1, x2, y2 = map(int, v.box_2d)
        cv2.rectangle(img, (x1, y1), (x2, y2), (55, 45, 225), 2)
        tag = f"#{v.track_id} {v.confidence:.2f}" if v.track_id is not None else f"{v.confidence:.2f}"
        _pill(img, tag, max(2, x1), max(2, y1 - (20 if compact else 24)), (24, 24, 24), (240, 240, 240), sc * 0.9)

        if v.lightbar_box_2d is not None:
            lx1, ly1, lx2, ly2 = map(int, v.lightbar_box_2d)
            cv2.rectangle(img, (lx1, ly1), (lx2, ly2), (40, 200, 245), 2)

    # Minimal corner telemetry (required FPS + clear emergency status for visual inspection)
    hud = f"{pkt.fps:4.1f} FPS | #{pkt.frame_id} | {pkt.device}"
    _pill(img, hud, 8, 8, (18, 18, 18), (235, 235, 235), sc)

    st_txt = "EMERGENCY" if pkt.emergency_active else "CLEAR"
    st_bg = (45, 30, 205) if pkt.emergency_active else (24, 24, 24)
    st_fg = (255, 255, 255) if pkt.emergency_active else (180, 180, 180)
    (tw, _), _ = cv2.getTextSize(st_txt, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)
    _pill(img, st_txt, max(8, w - tw - 22), 8, st_bg, st_fg, sc)
    return img


class AnnotatedVideoWriter:
    def __init__(self, output_path: str | Path, fps: float = 30.0) -> None:
        self.path = Path(output_path)
        self.fps = fps
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer: Optional[cv2.VideoWriter] = None

    def write_frame(self, pkt: FramePacket) -> Optional[np.ndarray]:
        if pkt.frame is None:
            return None
        annotated = draw_frame_overlay(pkt.frame, pkt)
        if self._writer is None:
            h, w = annotated.shape[:2]
            self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self._writer.write(annotated)
        return annotated

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

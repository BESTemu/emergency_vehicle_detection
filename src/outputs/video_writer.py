from collections import deque
from pathlib import Path
from typing import Deque, Optional, Tuple
import cv2
import numpy as np

from src.contracts.schemas import FramePacket


class AnnotatedVideoWriter:
    """
    Renders vehicle bounding boxes, lightbar ROIs, emergency status banners,
    a real-time 1D signal oscilloscope x(t), and pipeline FPS onto output MP4 frames.
    """

    def __init__(
        self,
        output_path: str,
        fps: float = 30.0,
        frame_size: Optional[Tuple[int, int]] = None,
        codec: str = "mp4v",
        signal_history_len: int = 90,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps if fps > 0 else 30.0
        self.frame_size = frame_size
        self.fourcc = cv2.VideoWriter_fourcc(*codec)
        self._writer: Optional[cv2.VideoWriter] = None
        self._signal_history: Deque[float] = deque(maxlen=signal_history_len)

    def _ensure_writer(self, width: int, height: int) -> None:
        """Lazily initializes the OpenCV VideoWriter upon receiving the first frame."""
        if self._writer is None:
            target_size = self.frame_size or (width, height)
            self._writer = cv2.VideoWriter(
                str(self.output_path),
                self.fourcc,
                self.fps,
                target_size,
            )

    def _draw_oscilloscope(self, canvas: np.ndarray, active_track_id: Optional[int]) -> None:
        """Draws a live 1D signal waveform x(t) overlay in the bottom-left corner."""
        if len(self._signal_history) < 2:
            return

        h, w = canvas.shape[:2]
        plot_w = min(280, w // 3)
        plot_h = 90
        margin = 16
        x0 = margin
        y0 = h - plot_h - margin

        overlay = canvas.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + plot_w, y0 + plot_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0, canvas)
        cv2.rectangle(canvas, (x0, y0), (x0 + plot_w, y0 + plot_h), (120, 120, 120), 1)

        title = f"Signal x(t) | Track ID: {active_track_id}" if active_track_id is not None else "Signal x(t)"
        cv2.putText(
            canvas,
            title,
            (x0 + 8, y0 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        pts = []
        n = len(self._signal_history)
        for idx, val in enumerate(self._signal_history):
            px = x0 + 8 + int((idx / max(1, n - 1)) * (plot_w - 16))
            clamped = max(0.0, min(255.0, val))
            py = y0 + plot_h - 8 - int((clamped / 255.0) * (plot_h - 30))
            pts.append((px, py))

        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, (0, 220, 255), 2, cv2.LINE_AA)

    def write_frame(self, packet: FramePacket, pipeline_fps: Optional[float] = None) -> np.ndarray:
        """
        Annotates a FramePacket image, writes it to the MP4 file, and returns the rendered frame.
        """
        if packet.frame is None:
            raise ValueError("FramePacket.frame cannot be None when writing video output.")

        canvas = packet.frame.copy()
        h, w = canvas.shape[:2]
        self._ensure_writer(w, h)

        tracked_signal = 0.0
        tracked_id: Optional[int] = None

        for vehicle in packet.vehicles:
            has_lightbar = (
                vehicle.lightbar_box_2d is not None
                and (vehicle.lightbar_confidence or 0.0) > 0.0
            )
            if not vehicle.is_emergency and not has_lightbar:
                continue

            vx1, vy1, vx2, vy2 = map(int, vehicle.box_2d)
            color = (0, 0, 255) if vehicle.is_emergency else (0, 210, 255)
            thickness = 3 if vehicle.is_emergency else 2

            cv2.rectangle(canvas, (vx1, vy1), (vx2, vy2), color, thickness)

            id_str = f"ID:{vehicle.track_id}" if vehicle.track_id is not None else "ID:-"
            status_str = "EMERGENCY" if vehicle.is_emergency else vehicle.class_name
            label = f"{id_str} | {status_str} ({vehicle.confidence:.2f})"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_y1 = max(0, vy1 - th - 8)
            cv2.rectangle(canvas, (vx1, label_y1), (vx1 + tw + 8, vy1), color, -1)
            cv2.putText(
                canvas,
                label,
                (vx1 + 4, max(th + 2, vy1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if has_lightbar and vehicle.lightbar_box_2d is not None:
                lx1, ly1, lx2, ly2 = map(int, vehicle.lightbar_box_2d)
                cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), (0, 255, 255), 2)

            if vehicle.is_emergency or tracked_id is None:
                tracked_signal = vehicle.signal_value
                tracked_id = vehicle.track_id

        self._signal_history.append(tracked_signal)
        self._draw_oscilloscope(canvas, tracked_id)

        fps_val = pipeline_fps if pipeline_fps is not None else packet.fps
        hud_text = f"Frame: {packet.frame_id} | PTS: {packet.timestamp_ms:.0f} ms | FPS: {fps_val:.1f}"
        cv2.putText(
            canvas,
            hud_text,
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if self._writer is not None:
            if self.frame_size is not None and (w, h) != self.frame_size:
                resized = cv2.resize(canvas, self.frame_size)
                self._writer.write(resized)
            else:
                self._writer.write(canvas)

        return canvas

    def close(self) -> None:
        """Releases the underlying OpenCV VideoWriter resource."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "AnnotatedVideoWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
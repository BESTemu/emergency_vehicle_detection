from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
import time

from src.contracts.schemas import FramePacket

GST_CLOCK_TIME_NONE_NS = 18_446_744_073_709_551_615
NS_PER_MS = 1_000_000.0
MS_PER_SEC = 1_000.0


@dataclass
class TimingConfig:
    """Konfiguracja przeliczania PTS i wygładzania FPS."""

    fallback_fps: float = 30.0
    fps_smoothing_window: int = 15

    def __post_init__(self) -> None:
        if self.fallback_fps <= 0:
            raise ValueError("fallback_fps musi być większe od 0.")
        if self.fps_smoothing_window < 1:
            raise ValueError("fps_smoothing_window musi być co najmniej równe 1.")


class IngestTimingTracker:
    """Przelicza PTS (ns) na timestamp_ms, liczy wygładzone FPS i buduje FramePacket."""

    def __init__(self, config: Optional[TimingConfig] = None) -> None:
        self.config = config or TimingConfig()
        self._frame_count: int = 0
        self._last_timestamp_ms: Optional[float] = None
        self._fps_history: deque[float] = deque(maxlen=self.config.fps_smoothing_window)
        self._last_wall_time_sec: Optional[float] = None
            
    def reset(self) -> None:
        """Resetuje liczniki przed nowym plikiem lub strumieniem."""
        self._frame_count = 0
        self._last_timestamp_ms = None
        self._fps_history.clear()
        self._last_wall_time_sec = None

    def _resolve_timestamp_ms(self, pts_ns: Optional[int]) -> float:
        step_ms = MS_PER_SEC / self.config.fallback_fps
        if pts_ns is not None and 0 <= pts_ns < GST_CLOCK_TIME_NONE_NS:
            resolved_ms = pts_ns / NS_PER_MS
            if self._last_timestamp_ms is not None and resolved_ms <= self._last_timestamp_ms:
                return self._last_timestamp_ms + step_ms
            return resolved_ms
        if self._last_timestamp_ms is None:
            return 0.0
        return self._last_timestamp_ms + step_ms

    def _resolve_fps(self, now_sec: float) -> float:
        """Liczy realny, wygładzony FPS potoku (wall-clock)."""
        if self._last_wall_time_sec is None:
            return 0.0
        dt_sec = now_sec - self._last_wall_time_sec
        if dt_sec > 0.0:
            self._fps_history.append(1.0 / dt_sec)
            fps = sum(self._fps_history) / len(self._fps_history)
        else:
            fps = self._fps_history[-1] if self._fps_history else 0.0
        return round(float(fps), 4)

    
    def _resolve_dimensions(
        self,
        frame: Optional[np.ndarray],
        width: Optional[int],
        height: Optional[int],
    ) -> tuple[int, int]:
        """Pobiera szerokość i wysokość z argumentów lub z kształtu tablicy `frame`."""
        shape_h = int(frame.shape[0]) if frame is not None and frame.ndim >= 2 else 0
        shape_w = int(frame.shape[1]) if frame is not None and frame.ndim >= 2 else 0
        resolved_width = int(width) if width is not None else shape_w
        resolved_height = int(height) if height is not None else shape_h
        return resolved_width, resolved_height

    def build_packet(
        self,
        frame: Optional[np.ndarray],
        pts_ns: Optional[int],
        width: Optional[int] = None,
        height: Optional[int] = None,
        frame_id: Optional[int] = None,
    ) -> FramePacket:
        """Buduje `FramePacket` dla pojedynczej klatki."""
        resolved_frame_id = self._frame_count if frame_id is None else frame_id
        resolved_width, resolved_height = self._resolve_dimensions(frame, width, height)

        now_sec = time.perf_counter()
        timestamp_ms = self._resolve_timestamp_ms(pts_ns)
        fps = self._resolve_fps(now_sec)

        self._last_timestamp_ms = timestamp_ms
        self._last_wall_time_sec = now_sec
        self._frame_count += 1

        return FramePacket(
            frame_id=resolved_frame_id,
            timestamp_ms=float(timestamp_ms),
            fps=float(fps),
            width=resolved_width,
            height=resolved_height,
            frame=frame,
        )
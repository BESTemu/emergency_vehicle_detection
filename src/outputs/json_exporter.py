from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from src.contracts.schemas import FramePacket


class JsonExporter:
    """Exports per-frame JSON strictly matching the Edge AI Challenge specification."""

    def __init__(self, output_path: str | Path, source_name: str = "") -> None:
        self.path = Path(output_path)
        self.source = source_name
        self.frames: List[Dict[str, Any]] = []
        self._fps: List[float] = []
        self._em_frames = 0
        self._ttal_ms: Optional[float] = None
        self._device = "CPU"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add_frame(self, pkt: FramePacket) -> Dict[str, Any]:
        spec = pkt.to_spec_dict()
        rec = {
            "frame_id": int(pkt.frame_id),
            "timestamp_ms": round(float(pkt.timestamp_ms), 2),
            "fps": round(float(pkt.fps), 2),
            "emergency_active": spec["emergency_active"],
            "vehicles": spec["vehicles"],
        }
        self.frames.append(rec)
        self._device = pkt.device
        if pkt.fps > 0:
            self._fps.append(pkt.fps)
        if spec["emergency_active"]:
            self._em_frames += 1
            if self._ttal_ms is None and pkt.ttal_ms is not None:
                self._ttal_ms = pkt.ttal_ms
        return rec

    def save(self) -> Path:
        doc = {
            "source": self.source,
            "device": self._device,
            "summary": {
                "total_frames": len(self.frames),
                "average_fps": round(float(np.mean(self._fps)), 2) if self._fps else 0.0,
                "emergency_frames": self._em_frames,
                "ttal_ms": round(self._ttal_ms, 1) if self._ttal_ms is not None else None,
            },
            "frames": self.frames,
        }
        self.path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        return self.path

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from src.contracts.schemas import FramePacket


class NumpySafeEncoder(json.JSONEncoder):
    """Security check for Numpy to not return Type Error"""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class JsonExporter:
    """
    
    """
    def __init__(self, output_path: str | Path, source_name: str = "unknown") -> None:
        self.output_path = Path(output_path)
        self.source_name = source_name
        self.frames_data: List[Dict[str, Any]] = []
        self._fps_samples: List[float] = []
        self._first_emergency_ms: Optional[float] = None

        # check if output exists
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def add_frame(self, packet: FramePacket) -> Dict[str, Any]:
        """
        Convert single frame packet to data than can be exported
        """
        payload = packet.to_json_payload()
        self.frames_data.append(payload)

        if packet.fps > 0:
            self._fps_samples.append(packet.fps)

        # first alarm timestamp
        if payload["emergency_active"] and self._first_emergency_ms is None:
            self._first_emergency_ms = packet.timestamp_ms

        return payload

    def save(self) -> Path:
        """
        Writes summary of whole video on one .json file 
        Used after the video end or closing the stream
        """
        avg_fps = float(np.mean(self._fps_samples)) if self._fps_samples else 0.0

        final_document = {
            "source": self.source_name,
            "summary": {
                "total_frames": len(self.frames_data),
                "average_fps": round(avg_fps, 2),
                "any_emergency_detected": self._first_emergency_ms is not None,
                "first_emergency_timestamp_ms": (
                    round(self._first_emergency_ms, 2)
                    if self._first_emergency_ms is not None
                    else None
                ),
            },
            "frames": self.frames_data,
        }

        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(final_document, f, cls=NumpySafeEncoder, indent=2, ensure_ascii=False)

        return self.output_path
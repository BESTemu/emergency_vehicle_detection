from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

BBox2D = Tuple[int, int, int, int]


@dataclass
class VehicleState:
    box_2d: BBox2D
    confidence: float
    class_id: int
    class_name: str
    track_id: Optional[int] = None

    lightbar_box_2d: Optional[BBox2D] = None
    lightbar_confidence: float = 0.0
    has_lightbar: bool = False
    analysis_roi: Optional[BBox2D] = None

    signal_value: float = 0.0
    is_emergency: bool = False
    ttal_ms: Optional[float] = None

    def to_spec_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "confidence": round(float(self.confidence), 4),
            "box_2d": [int(c) for c in self.box_2d],
        }
        if self.lightbar_box_2d is not None:
            out["lightbar_box_2d"] = [int(c) for c in self.lightbar_box_2d]
        return out


@dataclass
class FramePacket:
    frame_id: int
    timestamp_ms: float
    fps: float
    width: int
    height: int
    frame: Optional[np.ndarray] = None
    vehicles: List[VehicleState] = field(default_factory=list)
    emergency_active: bool = False
    device: str = "CPU"
    ttal_ms: Optional[float] = None

    def update_emergency_status(self) -> None:
        active = [v for v in self.vehicles if v.is_emergency]
        self.emergency_active = len(active) > 0
        ttals = [v.ttal_ms for v in active if v.ttal_ms is not None]
        if ttals:
            self.ttal_ms = min(ttals)

    def to_spec_dict(self) -> Dict[str, Any]:
        active = [v.to_spec_dict() for v in self.vehicles if v.is_emergency]
        return {"emergency_active": bool(active), "vehicles": active}

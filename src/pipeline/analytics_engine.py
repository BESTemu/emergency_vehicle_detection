from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional
import yaml

from src.contracts.schemas import FramePacket
from src.signal_processing.strobe_detector import StrobeDetector
from src.tracking.rfdetr_lightbar import RfdetrLightbar, roof_band_box


def load_config(path: str | Path = "configs/thresholds.yaml") -> dict:
    p = Path(path)
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.is_file() else {}


class EmergencyAnalyticsEngine:
    """Runs Stage 3 (OpenVINO RF-DETR lightbar) + Stage 4 (Simple StrobeDetector)."""

    def __init__(self, config_path: str | Path = "configs/thresholds.yaml", device: Optional[str] = None, enable_rfdetr: bool = True) -> None:
        cfg = load_config(config_path)
        self.rfdetr = RfdetrLightbar(cfg.get("rfdetr", {}), device=device) if enable_rfdetr else None
        self.strobe = StrobeDetector(cfg.get("strobe", {}))
        self._hints: Dict[int, float] = {}

    def close(self) -> None:
        if self.rfdetr is not None:
            self.rfdetr.close()

    def process_packet(self, packet: FramePacket) -> FramePacket:
        if self.rfdetr is not None:
            self.rfdetr.process_packet(packet, self._hints)
        elif packet.frame is not None:
            fh, fw = packet.frame.shape[:2]
            for v in packet.vehicles:
                if not v.has_lightbar and v.analysis_roi is None:
                    v.analysis_roi = roof_band_box(v.box_2d, fw, fh)

        self.strobe.process_packet(packet)
        self._hints = {v.track_id: v.signal_value for v in packet.vehicles if v.track_id is not None}
        return packet

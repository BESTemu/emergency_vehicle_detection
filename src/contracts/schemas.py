from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple
import numpy as np

BBox2D = tuple[int, int, int, int]


@dataclass
class VehicleState:
    '''
    Represents single spotted and followed vehicle on a single frame
    YOLO26 -> ByteTrack -> RF-DETR -> DSP

    Yolo:
    [
        bbox -> bounding box tuple of 4 ints (x_min, y_min, x_max, y_min)
        confidence -> what percentage are we sure 
        class_id -> id of the class in int
        class_name -> name of the class in string
    ]

    ByteTrack:
    [
        track_id -> id of the tracked vehicle (calculated using Kalman move prediction)
    ]

    RF-DETR:
    [
        lightbar_box_2d -> bounding box of the lightbar (same as bbox) (only if spotted)
        lightbar_confidence -> percantage of ceratinity (only if above exists)
    ]

    Signal Processing:
    [
        signal_value -> x(t) - 95. color saturation
        dominant_freq_hz -> hz_frequency (if needed)
        is_emergency -> true is yes, false if not
    ]
    '''

    #Yolo26
    box_2d: BBox2D
    confidence: float
    class_id: int
    class_name: str

    #ByteTrack
    track_id: Optional[int] = None

    #RF-DETR
    lightbar_box_2d: Optional[BBox2D] = None
    lightbar_confidence: Optional[float] = None

    #Signal
    signal_value: float = 0.0
    dominant_freq_hz: float = 0.0
    is_emergency: bool = False
    peak_luminance: float = 0.0
    lr_asymmetry: float = 0.0
    temporal_flicker: float = 0.0

    @property
    def bbox(self) -> BBox2D:
        return self.box_2d

    def to_export_dict(self) -> dict:
        """Vehicle format compatible with task assumptions"""

        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "box_2d": list(self.box_2d),
            "lightbar_box_2d": list(self.lightbar_box_2d) if self.lightbar_box_2d else None,
            "lightbar_confidence": (
                round(self.lightbar_confidence, 4)
                if self.lightbar_confidence is not None
                else None
            ),
            "is_emergency": self.is_emergency,
            "signal_value": round(self.signal_value, 2),
        }

@dataclass
class FramePacket:
    """
    Main data block for one frame

    Ingest&Timing:
    [
        frame_id -> id of current frame
        timestamp_ms -> timepstamp needed after PTS    
        fps -> current fps measured during stream
        width -> width in px
        height -> height in px
        frame: Optional[np.ndarray] = field(default=None, repr=False) -> image in BGR/RGB
    ]

    vehicles -> list of all spotted vahicles during current frame

    emergency_active -> if atleast one of the vehicle is recognised as an emergency vehicle

    """
    #Ingest and Timing
    frame_id: int
    timestamp_ms: float                
    fps: float
    width: int
    height: int
    frame: Optional[np.ndarray] = field(default=None, repr=False)

    #Lists of vehicles
    vehicles: List[VehicleState] = field(default_factory=list)

    #emergency flag
    emergency_active: bool = False

    def update_emergency_status(self) -> None:
        """method to change emergency_active for current frame"""
        self.emergency_active = any(v.is_emergency for v in self.vehicles)

    def to_json_payload(self) -> dict:
        """
        Generate final dictionary ready for json_exporter.py or WEB Socket Live
        """
        self.update_emergency_status()
        return {
            "frame_id": self.frame_id,
            "timestamp_ms": round(self.timestamp_ms, 2),
            "fps": round(self.fps, 2),
            "emergency_active": self.emergency_active,
            "vehicles": [v.to_export_dict() for v in self.vehicles],
        }

    
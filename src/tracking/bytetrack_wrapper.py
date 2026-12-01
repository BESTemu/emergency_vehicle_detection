from types import SimpleNamespace
from typing import List
import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

from contracts.schemas import FramePacket, VehicleState

class ByteTrackWrapper:
    """
    ByteTrack wrapper optimised for FramePacket dataclass
    keeps record of track_id for all vehicles and calculates buffer (in seconds) dynamically to fps

    track_buffer_sec -> how long track_id lasts after losing sight of specific vehicle
    track_high_thresh -> min value of good matchs from yolo
    track_low_thresh ->  min value when ByteTrack will ,,save" bad match from yolo
    new_track_thresh -> value telling how much yolo must be certain for a detection to get new track_id
    default_fps -> default fps in a video

    
    """

    def __init__(self, 
                track_buffer_sec: float = 0.75, 
                track_high_thresh: float = 0.5, 
                track_low_thresh: float = 0.1,
                new_track_thresh: float = 0.6,
                match_thresh: float = 0.80,
                default_fps: float = 30.0
                ) -> None:

        self.track_buffer_sec = track_buffer_sec
        self.current_fps = default_fps

        self.args = SimpleNamespace(
            track_high_thresh = track_high_thresh,
            track_low_thresh = track_low_thresh,
            new_track_thresh = new_track_thresh,
            match_thresh = match_thresh,
            track_buffer=max(1, int(round(self.track_buffer_sec * self.current_fps))),
            fuse_score=True,
        )
        self.tracker = BYTETracker(self.args, frame_rate=int(round(self.current_fps)))

    def _sync_fps(self, fps: float) -> None:
        """
        method that ByteTrack checks everytime in update to check if fps did not change during video
        for example -> from 30->15->30
        """
        if fps <= 0:
            return
        if abs(fps - self.current_fps) > 1.0:
            self.current_fps = fps
            new_buffer = max(1, int(round(self.track_buffer_sec * self.current_fps)))
            self.tracker.max_frames_lost = new_buffer

    def update(self, packet: FramePacket) -> FramePacket:
        """
        method that returns detections after using Kalman filter in the same format that yolo gives it back
        """
        self._sync_fps(packet.fps)

        if not packet.vehicles:
            empty_dets = SimpleNamespace(
                conf=np.empty((0,), dtype=np.float32),
                xyxy=np.empty((0, 4), dtype=np.float32),
                cls=np.empty((0,), dtype=np.float32),
            )
            self.tracker.update(empty_dets, img=packet.frame)
            return packet

        xyxy = np.array([v.box_2d for v in packet.vehicles], dtype=np.float32)
        conf = np.array([v.confidence for v in packet.vehicles], dtype=np.float32)
        cls = np.array([v.class_id for v in packet.vehicles], dtype=np.float32)

        detections = SimpleNamespace(xyxy = xyxy, conf = conf, cls = cls)
        tracks = self.tracker.update(detections, img=packet.frame)

        tracked_vehicles: list[VehicleState] = []

        for track in tracks:
            x1, y1, x2, y2 = int(track[0]), int(track[1]), int(track[2]), int(track[3])
            track_id = int(track[4])
            score = float(track[5])
            class_id = int(track[6])
            orig_idx = int(track[7]) if len(track) > 7 else -1

            class_name = (
                packet.vehicles[orig_idx].class_name
                if 0 <= orig_idx < len(packet.vehicles)
                else "vehicle"
            )

            tracked_vehicles.append(
                VehicleState(
                    box_2d=(x1, y1, x2, y2),
                    confidence=score,
                    class_id=class_id,
                    class_name=class_name,
                    track_id=track_id,
                )
            )

        packet.vehicles = tracked_vehicles
        return packet
        

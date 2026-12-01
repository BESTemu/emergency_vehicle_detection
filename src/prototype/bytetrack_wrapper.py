
from types import SimpleNamespace
from ultralytics.trackers.byte_tracker import BYTETracker


class VehicleTracker:
    """
    Track detected vehicles across consecutive frames
    using ByteTrack and Kalman filter predictions.
    """

    def __init__(self, fps=30):

        # ByteTrack configuration.
        config = SimpleNamespace(
            track_high_thresh=0.25,
            track_low_thresh=0.1,
            new_track_thresh=0.25,
            track_buffer=round(fps * 0.75),
            match_thresh=0.8,
            fuse_score=True
        )

        # Keep a single tracker instance to preserve
        # vehicle identities between frames.
        self.tracker = BYTETracker(args=config)

    def update(self, detections):
        """
        Associate new detections with existing tracks.

        Returns a list of tracked vehicles with their
        IDs, bounding boxes, classes and confidence.
        """

        # Predict positions and associate detections
        # with previously tracked vehicles.
        tracks = self.tracker.update(detections)

        vehicles = []

        for track in tracks:
            # ByteTrack output format:
            # x1, y1, x2, y2, ID, score, class, index
            x1, y1, x2, y2, track_id, score, cls, _ = track

            vehicles.append({
                "track_id": int(track_id),
                "vehicle_class": int(cls),
                "confidence": float(score),
                "box_2d": (
                    int(x1), int(y1),
                    int(x2), int(y2)
                )
            })

        return vehicles

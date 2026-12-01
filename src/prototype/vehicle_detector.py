
from ultralytics import YOLO


class VehicleDetector:
    """
    Detect vehicles in a single video frame.

    This module is responsible only for object
    detection, not tracking or image processing.
    """

    def __init__(self, model_path="yolo26n.pt"):
        # Load the model once to avoid repeated initialization.
        self.model = YOLO(model_path)

    def detect(self, frame):
        """
        Return vehicle detections for the given frame.

        COCO classes:
            2 - car
            3 - motorcycle
            5 - bus
            7 - truck
        """

        result = self.model.predict(
            source=frame,
            classes=[2, 3, 5, 7],
            conf=0.1,
            verbose=False
        )[0]

        # Transfer detections to CPU for the tracking module.
        return result.boxes.cpu().numpy()

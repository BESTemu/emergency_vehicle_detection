
import cv2

from video_reader import read_frames
from vehicle_detector import VehicleDetector
from bytetrack_wrapper import VehicleTracker
from upper_half_cropper import crop_upper_half


def main():
    # Initialize the detector and tracker only once.
    detector = VehicleDetector()
    tracker = VehicleTracker(fps=30)

    try:
        for frame_id, timestamp, frame in read_frames("data/test.mp4"):

            # Phase 2a: Detect vehicles using YOLO.
            detections = detector.detect(frame)

            # Phase 2b: Assign persistent tracking IDs.
            vehicles = tracker.update(detections)

            # Keep the original frame free of annotations.
            annotated_frame = frame.copy()

            for vehicle in vehicles:

                bbox = vehicle["box_2d"]
                track_id = vehicle["track_id"]

                # Phase 3: Extract the upper vehicle ROI.
                try:
                    roi, roi_bbox = crop_upper_half(frame, bbox)
                except ValueError:
                    continue

                vehicle["roof_image"] = roi
                vehicle["roof_bbox"] = roi_bbox

                # TODO: Run RF-DETR on the extracted ROI.
                # TODO: Analyze emergency light signals.

                x1, y1, x2, y2 = bbox
                rx1, ry1, rx2, ry2 = roi_bbox

                # Green: vehicle bounding box.
                cv2.rectangle(
                    annotated_frame,
                    (x1, y1), (x2, y2),
                    (0, 255, 0), 2
                )

                # Blue: upper-half ROI.
                cv2.rectangle(
                    annotated_frame,
                    (rx1, ry1), (rx2, ry2),
                    (255, 0, 0), 2
                )

                # Display the persistent vehicle ID.
                cv2.putText(
                    annotated_frame,
                    f"ID: {track_id}",
                    (x1, max(0, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2
                )

            # TODO: Forward frame data to the dashboard
            # and JSON exporter.

            cv2.imshow("Detection", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

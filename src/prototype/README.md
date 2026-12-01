# Vehicle Detection & Tracking Prototype

A modular prototype covering video ingestion, vehicle detection (YOLO26), tracking (ByteTrack), and upper-half ROI extraction for further emergency light detection.

## Pipeline

```text
Video Reader
    ↓
YOLO26 — Vehicle Detection
    ↓
ByteTrack — Vehicle Tracking
    ↓
Upper-Half ROI Extraction
    ↓
RF-DETR / Signal Processing (TODO)
```

## Modules

| File | Responsibility |
|---|---|
| `video_reader.py` | Reads video frames and extracts timestamps. |
| `vehicle_detector.py` | Detects and classifies vehicles using YOLO26. |
| `bytetrack_wrapper.py` | Tracks vehicles across frames and assigns persistent IDs using ByteTrack. |
| `upper_half_cropper.py` | Extracts the upper 50% of a vehicle with an additional 15% margin above its bounding box. |
| `main.py` | Connects all modules and provides a visual preview. |

## Module Interfaces

### Video Reader

`read_frames(source)`

Yields:

- `frame_id`: Sequential frame number.
- `timestamp`: Video timestamp in seconds.
- `frame`: Original BGR image as a NumPy array.

### Vehicle Detector

`VehicleDetector.detect(frame)`

Returns vehicle detections as a NumPy-backed Ultralytics Boxes object containing bounding boxes, class IDs and confidence scores.

YOLO performs detection only. Tracking is handled independently.

Supported COCO classes: car, motorcycle, bus and truck.

### Vehicle Tracker

`VehicleTracker.update(detections)`

Returns a list of dictionaries representing tracked vehicles:

```python
{
    "track_id": 7,
    "vehicle_class": 2,
    "confidence": 0.94,
    "box_2d": (120, 80, 340, 250)
}
```

Bounding boxes use
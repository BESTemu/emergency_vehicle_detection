"""
Backend server for the emergency vehicle detection dashboard.

Provides:
    - Dashboard HTML and static assets
    - MJPEG video streaming from MP4 or RTSP
    - WebSocket pipeline status updates
    - Vehicle and lightbar bounding box visualization
    - Shared simulated pipeline state for development
"""

import asyncio
import os
import random
import sys
import time

from collections import deque
from contextlib import asynccontextmanager, suppress
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2

from fastapi import (
    FastAPI,
    WebSocket,
    WebSocketDisconnect,
    HTTPException
)

from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.contracts.schemas import FramePacket
from threading import Lock


# ---------------------------------------------------------
# Shared pipeline state
# ---------------------------------------------------------

latest_status = {
    "frame_id": 0,
    "timestamp_ms": 0.0,
    "fps": 0.0,
    "emergency_active": False,
    "vehicles": []
}

# Enable simulated data for independent dashboard testing
MOCK_MODE = os.getenv("MOCK_MODE", "true").lower() == "true"


def enable_pipeline_mode() -> None:
    """Switch the dashboard server from mock mode to live pipeline mode."""
    global MOCK_MODE
    MOCK_MODE = False

# Store the latest processed frame together with its metadata
latest_snapshot = None

# Protect access to the shared snapshot
snapshot_lock = Lock()
processed_frames = 0
publication_times = deque()

# Override these paths through environment variables when running elsewhere.
MP4_SOURCE = os.getenv("MP4_SOURCE", "C:/test.mp4" if os.name == "nt" else "data/test.mp4")
RTSP_SOURCE = os.getenv("RTSP_SOURCE", "rtsp://127.0.0.1:8554/live")

def publish_frame(packet: FramePacket) -> None:
    """Publish a processed frame and its metadata to the dashboard."""

    global latest_snapshot, processed_frames

    # Convert the packet into dashboard-compatible metadata
    payload = packet.to_json_payload()

    # Copy the image to protect it from further pipeline modifications
    frame = packet.frame.copy() if packet.frame is not None else None

    # Publish the image and metadata together
    with snapshot_lock:
        now = time.monotonic()
        processed_frames += 1
        publication_times.append(now)
        while publication_times and publication_times[0] <= now - 1.0:
            publication_times.popleft()
        latest_snapshot = (frame, payload)


def get_latest_snapshot():
    """Return the latest published frame and its metadata."""

    with snapshot_lock:
        return latest_snapshot


def get_current_status():
    """Return metadata from the currently selected mode."""

    if MOCK_MODE:
        status = latest_status.copy()
        status.update(mode="mock", processed_frames=None, processing_fps=None)
    else:
        # Read metadata and counters under the same lock.
        with snapshot_lock:
            now = time.monotonic()
            while publication_times and publication_times[0] <= now - 1.0:
                publication_times.popleft()
            status = (latest_snapshot[1] if latest_snapshot is not None else {
                "frame_id": 0,
                "timestamp_ms": 0.0,
                "fps": 0.0,
                "emergency_active": False,
                "vehicles": []
            }).copy()
            status.update(mode="pipeline", processed_frames=processed_frames,
                          processing_fps=len(publication_times))

    status["emergency_vehicle_count"] = sum(
        bool(vehicle["is_emergency"]) for vehicle in status["vehicles"]
    )
    return status


def generate_mock_status() -> dict:
    """Generate simulated pipeline data for dashboard development."""

    fps = round(random.uniform(25, 30), 2)

    # Simulate a variable number of detected vehicles
    vehicle_count = random.randint(0, 3)

    vehicles = []

    for i in range(vehicle_count):

        emergency = random.choice([True, False])

        # Simulated vehicle bounding box
        x1 = 100 + i * 300
        y1 = 200
        x2 = 300 + i * 300
        y2 = 400

        vehicle = {
            "track_id": i + 1,
            "class_name": random.choice(["car", "truck", "bus"]),
            "confidence": round(random.uniform(0.8, 0.99), 2),

            "box_2d": [x1, y1, x2, y2],

            # Simulate a lightbar detection on emergency vehicles
            "lightbar_box_2d": (
                [x1 + 50, y1, x1 + 120, y1 + 15]
                if emergency else None
            ),

            "signal_value": round(random.uniform(0, 1), 2),
            "is_emergency": emergency
        }

        vehicles.append(vehicle)

    return {
        "frame_id": latest_status["frame_id"] + 1,
        "timestamp_ms": round(time.monotonic() * 1000, 2),
        "fps": fps,

        # Activate the global alarm if any vehicle is an emergency vehicle
        "emergency_active": any(
            v["is_emergency"] for v in vehicles
        ),

        "vehicles": vehicles
    }


async def update_mock_status() -> None:
    """Continuously update the shared simulated pipeline state."""

    global latest_status

    while True:

        # Replace the previous state with a new snapshot
        latest_status = generate_mock_status()

        # Generate new simulated data every second
        await asyncio.sleep(1)


# ---------------------------------------------------------
# Application lifecycle
# ---------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage the dashboard application lifecycle."""

    task = None

    # Start simulated data generation only in mock mode
    if MOCK_MODE:
        print("Dashboard running in MOCK mode.")
        task = asyncio.create_task(update_mock_status())
    else:
        print("Dashboard running in PIPELINE mode.")

    try:
        yield

    finally:
        # Stop the simulation task if it was started
        if task is not None:
            task.cancel()

            with suppress(asyncio.CancelledError):
                await task


app = FastAPI(lifespan=lifespan)


# ---------------------------------------------------------
# Static frontend assets
# ---------------------------------------------------------

STATIC_DIR = Path(__file__).resolve().parent / "static"

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)


@app.get("/")
def root() -> FileResponse:
    """Serve the dashboard HTML page."""

    return FileResponse(STATIC_DIR / "index.html")


@app.get("/status")
def get_status():
    return get_current_status()


# ---------------------------------------------------------
# WebSocket communication
# ---------------------------------------------------------

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Stream the shared pipeline status to the connected client."""

    # Accept the incoming WebSocket connection
    await websocket.accept()

    try:
        while True:

            # Read the latest shared pipeline state
            data = get_status()

            # Send the status as JSON
            await websocket.send_json(data)

            # Wait before sending the next update
            await asyncio.sleep(1.0 if MOCK_MODE else 0.05)

    except WebSocketDisconnect:
        print("WebSocket client disconnected.")


# ---------------------------------------------------------
# Vehicle visualization
# ---------------------------------------------------------

def draw_detections(frame, vehicles):
    """Draw vehicle bounding boxes, labels and lightbar detections."""

    # Avoid modifying the original frame
    frame = frame.copy()

    for vehicle in vehicles:
        has_lightbar = (
            vehicle.get("lightbar_box_2d") is not None
            and (vehicle.get("lightbar_confidence") or 0.0) > 0.0
        )
        if not vehicle["is_emergency"] and not has_lightbar:
            continue

        # Unpack vehicle bounding box coordinates
        x1, y1, x2, y2 = map(int, vehicle["box_2d"])

        # Red for emergency vehicles, yellow-cyan for detected lightbar before confirmation
        color = (
            (0, 0, 255)
            if vehicle["is_emergency"]
            else (0, 210, 255)
        )

        # Draw vehicle bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        # Create vehicle label
        label = (
            f"ID: {vehicle['track_id']} | "
            f"{vehicle['class_name']}"
        )

        # Draw vehicle label
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        # Draw the lightbar bounding box if RF-DETR actually detected one
        if has_lightbar or (vehicle["is_emergency"] and vehicle.get("lightbar_box_2d") is not None and "lightbar_confidence" not in vehicle):

            lx1, ly1, lx2, ly2 = map(int, vehicle["lightbar_box_2d"])

            cv2.rectangle(
                frame,
                (lx1, ly1),
                (lx2, ly2),
                (255, 0, 0),
                2
            )

    return frame


# ---------------------------------------------------------
# MJPEG video streaming
# ---------------------------------------------------------

def generate_frames(source: str):
    """Generate an MJPEG stream with annotated vehicle detections."""

    # Determine whether the source is a live RTSP stream
    is_rtsp = source.startswith("rtsp://")

    cap = cv2.VideoCapture(source)

    try:
        # Check whether the source was opened successfully
        if not cap.isOpened():
            print(f"Unable to open source: {source}")
            return

        # Read the source frame rate
        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 30.0

        while True:

            # Read the next frame
            success, frame = cap.read()

            if not success:

                # Live streams cannot be rewound
                if is_rtsp:
                    break

                # Restart local video files
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                success, frame = cap.read()

                if not success:
                    break

            # Read detections from the shared pipeline state
            status = latest_status
            vehicles = status["vehicles"]

            # Draw vehicle and lightbar bounding boxes
            frame = draw_detections(frame, vehicles)

            # Encode the annotated frame as JPEG
            success, buffer = cv2.imencode(".jpg", frame)

            if not success:
                continue

            # Send the frame in MJPEG multipart format
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

            # Local files require playback pacing
            if not is_rtsp:
                time.sleep(1 / fps)

    finally:
        # Release video resources
        cap.release()


async def generate_pipeline_frames():
    """Stream processed frames received from the AI pipeline."""

    last_frame_id = None

    while True:
        snapshot = get_latest_snapshot()

        # Wait until the pipeline publishes its first frame
        if snapshot is None:
            await asyncio.sleep(0.01)
            continue

        frame, status = snapshot

        # Skip missing or already displayed frames
        if frame is None or status["frame_id"] == last_frame_id:
            await asyncio.sleep(0.01)
            continue

        # Draw detections on the received frame
        annotated_frame = draw_detections(
            frame,
            status["vehicles"]
        )

        # Encode the frame as JPEG
        success, buffer = cv2.imencode(".jpg", annotated_frame)

        if not success:
            await asyncio.sleep(0.01)
            continue

        last_frame_id = status["frame_id"]

        # Send the encoded frame to the browser
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )


@app.get("/video")
def video_feed(source: str = "mp4"):
    """Stream video from the currently selected mode."""

    if MOCK_MODE:
        sources = {"mp4": MP4_SOURCE, "rtsp": RTSP_SOURCE}
        if source not in sources:
            raise HTTPException(status_code=400, detail="Unknown video source")
        generator = generate_frames(sources[source])
    else:
        generator = generate_pipeline_frames()

    return StreamingResponse(
        generator,
        media_type="multipart/x-mixed-replace; boundary=frame"
    )
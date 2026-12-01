
import cv2


def read_frames(source):
    """
    Read video frames sequentially without loading
    the entire video into memory.

    Yields:
        frame_id: Sequential frame number.
        timestamp: Video timestamp in seconds.
        frame: Original BGR image as a NumPy array.
    """
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise ValueError(f"Cannot open {source}")

    frame_id = 0

    try:
        while True:
            # Read and decode the next video frame.
            success, frame = cap.read()

            if not success:
                break

            # Convert milliseconds to seconds.
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000

            yield frame_id, timestamp, frame

            frame_id += 1
    finally:
        # Release video resources when finished.
        cap.release()

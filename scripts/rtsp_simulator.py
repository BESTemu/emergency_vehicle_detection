"""
RTSP camera simulator.

Streams a local MP4 video through MediaMTX,
simulating a real-time IP camera.

Features:
    - Automatic MediaMTX container startup
    - TCP connection readiness check
    - Continuous video streaming using FFmpeg
    - Configurable input video and stream URL

Requirements:
    - Python 3.10+
    - FFmpeg installed and available in PATH
    - Docker Engine running (for local MediaMTX)
    - Input video with an RTSP-compatible codec

MediaMTX remains running after the stream stops.
"""
import argparse
import socket
import subprocess
import time
from pathlib import Path


def is_server_running() -> bool:
    """Check whether the MediaMTX Docker container is running."""

    result = subprocess.run(
        [
            "docker",
            "ps",
            "--filter", "name=^/mediamtx$",
            "--format", "{{.Names}}"
        ],
        capture_output=True,
        text=True,
        check=True
    )

    return "mediamtx" in result.stdout.splitlines()


def container_exists() -> bool:
    """Check whether the MediaMTX container exists."""

    result = subprocess.run(
        [
            "docker",
            "ps", "-a",
            "--filter", "name=^/mediamtx$",
            "--format", "{{.Names}}"
        ],
        capture_output=True,
        text=True,
        check=True
    )

    return "mediamtx" in result.stdout.splitlines()


def start_server() -> None:
    """Start MediaMTX if it is not already running."""

    # Reuse an already running server
    if is_server_running():
        print("MediaMTX is already running.")
        return

    # Restart an existing but stopped container
    if container_exists():
        print("Starting existing MediaMTX container...")

        subprocess.run(
            ["docker", "start", "mediamtx"],
            check=True
        )

    # Create a new container if it does not exist
    else:
        print("Creating MediaMTX container...")

        command = [
            "docker", "run",
            "-d",
            "--name", "mediamtx",
            "-e", "MTX_RTSPTRANSPORTS=tcp",
            "-p", "127.0.0.1:8554:8554",
            "bluenviron/mediamtx:1"
        ]

        subprocess.run(command, check=True)


def wait_for_server(
    host: str = "127.0.0.1",
    port: int = 8554,
    timeout: float = 10.0
) -> None:
    """Wait until the RTSP server accepts TCP connections."""

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        try:
            # Try to establish a TCP connection
            with socket.create_connection(
                (host, port), timeout=0.5
            ):
                print("RTSP server is reachable.")
                return

        except OSError:
            # Server is not reachable yet
            time.sleep(0.5)

    raise SystemExit("RTSP server did not become reachable.")


def start_stream(source: str, url: str) -> None:
    """
    Publish a local video file as a continuous RTSP stream.

    FFmpeg reads the video at its original playback speed
    and sends it to the MediaMTX server.

    This function blocks until FFmpeg stops.
    """

    command = [
        "ffmpeg",

        # Read the video at its original playback speed
        "-re",

        # Repeat the video indefinitely
        "-stream_loop", "-1",

        # Input video file
        "-i", source,

        # Disable audio streaming
        "-an",

        # Copy the existing video codec without re-encoding
        "-c:v", "copy",

        # Use RTSP as the output format
        "-f", "rtsp",

        # Use TCP for video transmission
        "-rtsp_transport", "tcp",

        # Destination RTSP server and stream path
        url
    ]

    # Start FFmpeg and wait until the process terminates
   # Start FFmpeg and handle execution errors
    try:
        subprocess.run(command, check=True)

    except FileNotFoundError:
        raise SystemExit(
            "FFmpeg not found. Make sure it is installed and in PATH."
        )

    except subprocess.CalledProcessError as error:
        raise SystemExit(
            f"FFmpeg failed with exit code {error.returncode}."
        )

    except KeyboardInterrupt:
        print("\nStream stopped by user.")


def main() -> None:
    """Parse command-line arguments and start the RTSP stream."""

    parser = argparse.ArgumentParser(
        description="Simulate an RTSP IP camera using a video file."
    )

    # Required input video path
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to the input video file."
    )

    # Optional destination RTSP URL
    parser.add_argument(
        "--url",
        type=str,
        default="rtsp://127.0.0.1:8554/live",
        help="Destination RTSP URL."
    )

    parser.add_argument(
        "--external-server",
        action="store_true",
        help="Use an existing RTSP server without starting local MediaMTX."
    )

    args = parser.parse_args()

    # Validate the input video path
    if not Path(args.source).is_file():
        parser.error(f"Input file not found: {args.source}")

    # Prepare the local RTSP server if needed
    if not args.external_server:
        try:
            start_server()
            wait_for_server()

        except FileNotFoundError:
            raise SystemExit(
                "Docker not found. Make sure Docker is installed."
            )

        except subprocess.CalledProcessError:
            raise SystemExit(
                "Docker command failed. Check Docker Engine and container configuration."
            )

    # Publish the video stream
    start_stream(args.source, args.url)


if __name__ == "__main__":
    main()

# Emergency Vehicle Detector

Detects active emergency vehicles (flashing lights) in video files. Runs locally in Docker with **Intel DL Streamer** and **OpenVINO** (uses Intel GPU via `/dev/dri` when available, otherwise falls back to CPU) and serves a small web UI on port `8000`.

## How it works

1. **Vehicle detection & tracking** — Intel DL Streamer (`gvadetect` with `YOLO26n` + `gvatrack`) detects vehicles and keeps a steady `track_id` per vehicle.
2. **Lightbar detection** — an async `RF-DETR Small` worker (OpenVINO) checks the upper half of tracked vehicles in the background to find lightbars (`lightbar_box_2d`).
3. **Flashing verification** — `StrobeDetector` checks if blue/red lights inside the lightbar are actually pulsing or flickering, then latches the alarm for `1.8 s` so it doesn't flicker off during brief occlusions.

## Quick start

```bash
cd docker
docker compose up -d --build
```

Open `http://localhost:8000` in your browser.

> **Linux Intel GPU note:** If the container falls back to CPU, pass your host's `render` group ID:
> ```bash
> RENDER_GID=$(getent group render | cut -d: -f3) docker compose up -d
> ```

Useful commands:
- Logs: `docker logs -f emergency_edge_container`
- Stop: `cd docker && docker compose down`

## Using the app

1. Click **`upload`** and pick a video (`.mp4`, `.mkv`, `.avi`, or `.mov`).
2. Click **`run`** to start processing (use **`stop`** anytime to abort).
3. When the run finishes, click **`json`** or **`mp4`** in the bottom-right pane to download the results. Files are also saved on disk under `outputs/` (`*_results.json` and `*_annotated.mp4`).

## What's on the page

- **Top bar** — status dot (green = running, red = emergency active), runtime info (`LIVE · GPU/CPU · DL Streamer`), loaded filename, and `upload` / `run` / `stop` buttons.
- **Video preview** — live MJPEG stream drawing only confirmed emergency vehicles:
  - red box around the vehicle (`#track_id` + confidence),
  - yellow box around the lightbar,
  - top-left: `FPS | #frame_id | device`, top-right: `CLEAR` or `EMERGENCY`.
- **Metrics strip (below video)**:
  - `emergency_active` — whether an emergency vehicle is active on the current frame,
  - `throughput` — current and average FPS,
  - `ttal` — Time-to-Alert in ms (first flash to confirmed alarm),
  - `emergency frames` — count and % of frames with an active alarm,
  - `timestamp` — current video timestamp in ms.
- **Right side**:
  - `active emergency vehicles` — table of currently active vehicles (`id`, `conf`, `box_2d`, `lightbar`),
  - `per-frame json (spec)` — live JSON payload for the current frame, plus `json` and `mp4` download links.

## Configuration & layout

- `configs/thresholds.yaml` — detection thresholds, model paths, and strobe timing (no rebuild needed after edits).
- `models/` — OpenVINO IR models (`yolo26_ir/` and `rfdetr_ir/`).
- `main.py` — entry point starting the FastAPI/Uvicorn server.
- `src/` — pipeline (`pipeline/`), lightbar worker (`tracking/`), strobe logic (`signal_processing/`), exporters (`outputs/`), and web UI (`gui/`).
- `data/uploads/` & `outputs/` — uploaded videos and exported JSON/MP4 results.

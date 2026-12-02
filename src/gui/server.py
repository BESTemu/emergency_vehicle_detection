from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
import logging
from pathlib import Path
import shutil
from threading import Lock, Thread
from typing import Any, Dict, Optional
import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.contracts.schemas import FramePacket
from src.outputs.json_exporter import JsonExporter
from src.outputs.video_writer import AnnotatedVideoWriter, draw_frame_overlay

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
UPLOADS_DIR, OUTPUTS_DIR = ROOT / "data" / "uploads", ROOT / "outputs"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _latest_upload() -> Optional[Path]:
    if not UPLOADS_DIR.exists():
        return None
    vids = [p for ext in ("*.mp4", "*.mkv", "*.avi", "*.mov") for p in UPLOADS_DIR.glob(ext)]
    return max(vids, key=lambda p: p.stat().st_mtime) if vids else None


class _Controller:
    def __init__(self) -> None:
        self.lock = Lock()
        self.pipe = None
        self.thread: Optional[Thread] = None
        self.running = False
        self.current_file: Optional[Path] = _latest_upload()
        self.device = "CPU"
        self.error: Optional[str] = None
        self.out_json: Optional[Path] = None
        self.out_video: Optional[Path] = None

        self.latest_bgr = None
        self.frame_id = 0
        self.total_frames = 0
        self.em_frames = 0
        self.fps_sum = 0.0
        self.fps_cnt = 0
        self.ttal_ms: Optional[float] = None
        self.latest_state: Dict[str, Any] = self._empty_state()

    def _empty_state(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "filename": self.current_file.name if self.current_file else "",
            "device": self.device,
            "error": self.error,
            "frame_id": 0,
            "timestamp_ms": 0.0,
            "fps": 0.0,
            "avg_fps": 0.0,
            "total_frames": 0,
            "emergency_frames": 0,
            "ttal_ms": None,
            "emergency_active": False,
            "active_vehicles": [],
            "spec_output": {"emergency_active": False, "vehicles": []},
            "has_json": bool(self.out_json and self.out_json.is_file()),
            "has_video": bool(self.out_video and self.out_video.is_file()),
        }

    def set_uploaded_file(self, path: Path) -> None:
        with self.lock:
            self.current_file = path
            self.latest_state["filename"] = path.name

    def publish(self, pkt: FramePacket, annotated=None) -> None:
        img = annotated if annotated is not None else (draw_frame_overlay(pkt.frame, pkt) if pkt.frame is not None else None)
        spec = pkt.to_spec_dict()
        active_rows = [
            {
                "track_id": v.track_id,
                "confidence": round(float(v.confidence), 3),
                "box_2d": list(v.box_2d),
                "lightbar_box_2d": list(v.lightbar_box_2d) if v.lightbar_box_2d else None,
            }
            for v in pkt.vehicles
            if v.is_emergency
        ]
        with self.lock:
            self.total_frames += 1
            if pkt.fps > 0:
                self.fps_sum += pkt.fps
                self.fps_cnt += 1
            if spec["emergency_active"]:
                self.em_frames += 1
                if self.ttal_ms is None and pkt.ttal_ms is not None:
                    self.ttal_ms = round(float(pkt.ttal_ms), 1)
            self.frame_id = pkt.frame_id
            if img is not None:
                self.latest_bgr = img
            self.latest_state = {
                "running": self.running,
                "filename": self.current_file.name if self.current_file else "",
                "device": pkt.device,
                "error": self.error,
                "frame_id": pkt.frame_id,
                "timestamp_ms": round(float(pkt.timestamp_ms), 1),
                "fps": round(float(pkt.fps), 1),
                "avg_fps": round(self.fps_sum / self.fps_cnt, 1) if self.fps_cnt else 0.0,
                "total_frames": self.total_frames,
                "emergency_frames": self.em_frames,
                "ttal_ms": self.ttal_ms,
                "emergency_active": spec["emergency_active"],
                "active_vehicles": active_rows,
                "spec_output": spec,
                "has_json": bool(self.out_json and self.out_json.is_file()),
                "has_video": bool(self.out_video and self.out_video.is_file()),
            }

    def start(self) -> None:
        self.stop()
        if not self.current_file or not self.current_file.is_file():
            raise FileNotFoundError("Upload a video file first.")
        src = str(self.current_file)

        from src.pipeline.builder import DLStreamerPipeline

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        stem = self.current_file.stem
        out_json, out_video = OUTPUTS_DIR / f"{stem}_results.json", OUTPUTS_DIR / f"{stem}_annotated.mp4"
        exporter = JsonExporter(out_json, source_name=src)
        writer = AnnotatedVideoWriter(out_video, fps=30.0)

        def _on_pkt(pkt: FramePacket) -> None:
            ann = writer.write_frame(pkt)
            exporter.add_frame(pkt)
            self.publish(pkt, ann)

        pipe = DLStreamerPipeline(src, on_packet=_on_pkt)

        def _run() -> None:
            try:
                pipe.run()
            except Exception as exc:
                logger.exception("Pipeline failed")
                with self.lock:
                    self.error = str(exc)
            finally:
                writer.close()
                exporter.save()
                with self.lock:
                    self.running = False
                    self.out_json = out_json if out_json.is_file() else None
                    self.out_video = out_video if out_video.is_file() else None
                    self.latest_state["running"] = False
                    self.latest_state["error"] = self.error
                    self.latest_state["has_json"] = bool(self.out_json)
                    self.latest_state["has_video"] = bool(self.out_video)

        with self.lock:
            self.pipe, self.running, self.device, self.error = pipe, True, pipe.device, None
            self.latest_bgr, self.total_frames, self.em_frames, self.fps_sum, self.fps_cnt, self.ttal_ms = None, 0, 0, 0.0, 0, None
            self.out_json, self.out_video = None, None
            self.latest_state = self._empty_state()
            self.thread = Thread(target=_run, daemon=True)
            self.thread.start()

    def stop(self) -> None:
        with self.lock:
            pipe, th = self.pipe, self.thread
        if pipe:
            pipe.stop()
        if th and th.is_alive():
            th.join(timeout=5.0)
        with self.lock:
            self.pipe, self.thread, self.running = None, None, False
            self.latest_state["running"] = False

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return dict(self.latest_state)


ctrl = _Controller()


def _encode_jpg(bgr) -> Optional[bytes]:
    h, w = bgr.shape[:2]
    view = cv2.resize(bgr, (1280, int(round(h * 1280.0 / w))), interpolation=cv2.INTER_AREA) if w > 1280 else bgr
    ok, buf = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return buf.tobytes() if ok else None


@asynccontextmanager
async def _lifespan(_: FastAPI):
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        yield
    finally:
        ctrl.stop()


app = FastAPI(title="Emergency Vehicle Detector", lifespan=_lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def root() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/start")
def api_start() -> JSONResponse:
    try:
        ctrl.start()
        return JSONResponse({"ok": True})
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/stop")
def api_stop() -> JSONResponse:
    ctrl.stop()
    return JSONResponse({"ok": True})


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)) -> JSONResponse:
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in {".mp4", ".mkv", ".avi", ".mov"}:
        raise HTTPException(400, "Unsupported file format")
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOADS_DIR / name

    def _save() -> None:
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)

    await asyncio.to_thread(_save)
    ctrl.set_uploaded_file(dest)
    return JSONResponse({"filename": dest.name})


@app.get("/api/outputs/json")
def api_json() -> FileResponse:
    if not ctrl.out_json or not ctrl.out_json.is_file():
        raise HTTPException(404, "No JSON saved yet")
    return FileResponse(ctrl.out_json, media_type="application/json", filename=ctrl.out_json.name)


@app.get("/api/outputs/video")
def api_video() -> FileResponse:
    if not ctrl.out_video or not ctrl.out_video.is_file():
        raise HTTPException(404, "No annotated MP4 saved yet")
    return FileResponse(ctrl.out_video, media_type="video/mp4", filename=ctrl.out_video.name)


@app.websocket("/ws")
async def ws_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            await ws.send_json(ctrl.snapshot())
            await asyncio.sleep(0.066)
    except (WebSocketDisconnect, Exception):
        with suppress(Exception):
            await ws.close()


async def _mjpeg(request: Request):
    last_id = None
    idle = 0
    while not await request.is_disconnected():
        with ctrl.lock:
            frame, fid, running = ctrl.latest_bgr, ctrl.frame_id, ctrl.running
        if frame is None:
            if not running or idle > 400:
                break
            idle += 1
            await asyncio.sleep(0.025)
            continue
        idle = 0
        if fid == last_id:
            if not running:
                break
            await asyncio.sleep(0.02)
            continue
        jpg = await asyncio.to_thread(_encode_jpg, frame)
        if jpg:
            last_id = fid
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        await asyncio.sleep(0.025)


@app.get("/video")
def video_feed(request: Request) -> StreamingResponse:
    return StreamingResponse(_mjpeg(request), media_type="multipart/x-mixed-replace; boundary=frame")

from __future__ import annotations

from collections import deque
import logging
from pathlib import Path
import sys
from threading import Event
import time
from typing import Callable, Deque, List, Optional
import numpy as np

for _p in ("/opt/intel/dlstreamer/gstreamer/lib/python3/dist-packages", "/opt/intel/dlstreamer/python"):
    if _p not in sys.path and Path(_p).is_dir():
        sys.path.insert(0, _p)

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402
from gstgva import VideoFrame  # noqa: E402

from src.contracts.schemas import BBox2D, FramePacket, VehicleState
from src.pipeline.analytics_engine import EmergencyAnalyticsEngine, load_config
from src.tracking.rfdetr_lightbar import resolve_device

logger = logging.getLogger(__name__)
_GST_READY = False
_VEHICLES = {"car": 0, "motorcycle": 1, "bus": 2, "truck": 3}


def _init_gst() -> None:
    global _GST_READY
    if not _GST_READY:
        Gst.init([])
        _GST_READY = True


def _iou(a: BBox2D, b: BBox2D) -> float:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    if inter <= 0:
        return 0.0
    return inter / float(max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def _containment(inner: BBox2D, outer: BBox2D) -> float:
    inter = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0])) * max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return inter / float(max(1, (inner[2] - inner[0]) * (inner[3] - inner[1])))


def _deduplicate(vehicles: List[VehicleState], iou_th: float) -> List[VehicleState]:
    kept: List[VehicleState] = []
    for c in sorted(vehicles, key=lambda v: v.confidence, reverse=True):
        if any(_iou(c.box_2d, p.box_2d) >= iou_th for p in kept):
            continue
        ca = max(1, (c.box_2d[2] - c.box_2d[0]) * (c.box_2d[3] - c.box_2d[1]))
        if any(
            p.class_name in {"truck", "bus"}
            and (
                (c.class_name == "motorcycle" and _containment(c.box_2d, p.box_2d) >= 0.55)
                or (c.class_name == "car" and _containment(c.box_2d, p.box_2d) >= 0.72 and ca < 0.25 * max(1, (p.box_2d[2] - p.box_2d[0]) * (p.box_2d[3] - p.box_2d[1])))
            )
            for p in kept
        ):
            continue
        kept.append(c)
    return kept


class DLStreamerPipeline:
    """Native Intel DL Streamer pipeline: gvadetect (YOLO26n) -> gvatrack -> gvafpscounter -> appsink."""

    def __init__(self, source: str, on_packet: Callable[[FramePacket], None]) -> None:
        self.source = str(Path(source.strip()).resolve())
        self.on_packet = on_packet

        cfg = load_config().get("detection", {})
        self.yolo_model = str(Path(cfg.get("yolo_model", "models/yolo26_ir/yolo26n.xml")).resolve())
        self.model_proc = str(Path(cfg.get("model_proc", "configs/yolo26_vehicles_proc.json")).resolve())
        self.yolo_th = float(cfg.get("yolo_threshold", 0.22))
        self.min_w, self.min_h = 18, 15
        self.nms_iou = float(cfg.get("nms_iou", 0.60))

        self.yolo_device = resolve_device(("NPU", "GPU", "CPU"))
        self.rfdetr_device = resolve_device(("GPU", "CPU"))
        self.device = (
            self.yolo_device
            if self.yolo_device == self.rfdetr_device
            else f"YOLO:{self.yolo_device} / RF-DETR:{self.rfdetr_device}"
        )
        self.engine = EmergencyAnalyticsEngine(device=self.rfdetr_device)

        self._gst: Optional[Gst.Pipeline] = None
        self._stop = Event()

    def stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        self._stop.set()
        if self._gst is not None:
            self._gst.set_state(Gst.State.NULL)
            self._gst = None
        self.engine.close()

    def _build_gst_str(self) -> str:
        _init_gst()
        use_va = self.yolo_device == "GPU" and bool(Gst.ElementFactory.find("vapostproc")) and any(Path("/dev/dri").glob("renderD*"))
        src = f'filesrc location="{self.source}" ! decodebin3 ! queue max-size-buffers=4'
        pre = "vapostproc ! video/x-raw(memory:VAMemory)" if use_va else "videoconvert"
        detect = (
            f'gvadetect model="{self.yolo_model}" model-proc="{self.model_proc}" device={self.yolo_device} '
            f'threshold={self.yolo_th:.2f} inference-interval=1 batch-size=1 nireq=2'
            + ("" if use_va else " pre-process-backend=opencv")
        )
        post = "vapostproc ! videoconvert" if use_va else "videoconvert"
        return (
            f"{src} ! {pre} ! {detect} ! queue max-size-buffers=4 ! "
            f"gvatrack tracking-type=short-term-imageless ! queue max-size-buffers=4 ! "
            f"{post} ! video/x-raw,format=BGR ! gvafpscounter ! "
            f"appsink name=sink emit-signals=false sync=false max-buffers=4 drop=false"
        )

    def _parse_sample(self, sample: Gst.Sample) -> tuple[np.ndarray, int, int, int, List[VehicleState]]:
        buf, caps = sample.get_buffer(), sample.get_caps()
        st = caps.get_structure(0)
        w, h, pts = int(st.get_value("width")), int(st.get_value("height")), int(buf.pts)
        ok, m = buf.map(Gst.MapFlags.READ)
        if not ok:
            raise RuntimeError("Failed to map Gst.Buffer")
        try:
            raw = np.frombuffer(m.data, dtype=np.uint8)
            stride = raw.size // max(1, h)
            frame = raw[: h * stride].reshape(h, stride)[:, : w * 3].reshape(h, w, 3).copy()
        finally:
            buf.unmap(m)

        vehicles: List[VehicleState] = []
        for r in VideoFrame(buf, caps=caps).regions():
            lbl = (r.label() or "").strip().lower()
            if lbl not in _VEHICLES:
                continue
            rc = r.rect()
            x1, y1 = max(0, min(w, int(round(rc.x)))), max(0, min(h, int(round(rc.y))))
            x2, y2 = max(0, min(w, int(round(rc.x + rc.w)))), max(0, min(h, int(round(rc.y + rc.h))))
            if (x2 - x1) < self.min_w or (y2 - y1) < self.min_h:
                continue
            tid = r.object_id()
            vehicles.append(VehicleState((x1, y1, x2, y2), float(r.confidence()), _VEHICLES[lbl], lbl, int(tid) if tid is not None else None))
        return frame, pts, w, h, _deduplicate(vehicles, self.nms_iou)

    def _run_once(self) -> str:
        _init_gst()
        pipe_str = self._build_gst_str()
        self._gst = Gst.parse_launch(pipe_str)
        sink = self._gst.get_by_name("sink")
        bus = self._gst.get_bus()
        self._gst.set_state(Gst.State.PLAYING)

        fid, last_ms, last_t = 0, -33.33, None
        fps_q: Deque[float] = deque(maxlen=20)
        try:
            while not self._stop.is_set():
                msg = bus.pop_filtered(Gst.MessageType.EOS | Gst.MessageType.ERROR)
                if msg is not None:
                    if msg.type == Gst.MessageType.EOS:
                        return "eos"
                    err, dbg = msg.parse_error()
                    logger.error("GStreamer error: %s (%s)", err, dbg)
                    return "error"
                sample = sink.emit("try-pull-sample", 100_000_000)
                if sample is None:
                    continue
                frame, pts_ns, w, h, vehicles = self._parse_sample(sample)
                now = time.perf_counter()
                if last_t is not None and (now - last_t) > 0:
                    fps_q.append(1.0 / (now - last_t))
                last_t = now
                ts_ms = (pts_ns / 1e6) if 0 <= pts_ns < 18_446_744_073_709_551_615 else (last_ms + 33.33)
                if ts_ms <= last_ms:
                    ts_ms = last_ms + 33.33
                last_ms = ts_ms

                pkt = FramePacket(fid, ts_ms, (sum(fps_q) / len(fps_q)) if fps_q else 0.0, w, h, frame, vehicles, device=self.device)
                fid += 1
                self.engine.process_packet(pkt)
                self.on_packet(pkt)
            return "stopped"
        finally:
            self._gst.set_state(Gst.State.NULL)
            self._gst = None

    def run(self) -> None:
        try:
            self._run_once()
        finally:
            self.close()

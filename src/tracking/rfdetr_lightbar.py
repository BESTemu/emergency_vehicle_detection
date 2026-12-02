from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Dict, Optional, Tuple
import cv2
import numpy as np
import openvino as ov

from src.contracts.schemas import BBox2D, FramePacket

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def resolve_device(preferred: tuple[str, ...] = ("GPU", "CPU")) -> str:
    avail = set(ov.Core().available_devices)
    return next((d for d in preferred if d in avail), "CPU")


def upper_crop_box(box: BBox2D, fw: int, fh: int) -> BBox2D:
    x1, y1, x2, y2 = box
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    return (
        max(0, int(round(x1 - 0.05 * w))),
        max(0, int(round(y1 - 0.125 * h))),
        min(fw, int(round(x2 + 0.05 * w))),
        min(fh, int(round(y1 + 0.50 * h))),
    )


def roof_band_box(box: BBox2D, fw: int, fh: int) -> BBox2D:
    x1, y1, x2, y2 = box
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    rx1, rx2 = max(0, int(round(x1 + 0.14 * w))), min(fw, int(round(x2 - 0.14 * w)))
    if rx2 - rx1 < 6:
        rx1, rx2 = max(0, x1), min(fw, x2)
    ry1 = max(0, int(round(y1 - 0.03 * h)))
    ry2 = min(fh, max(ry1 + 4, int(round(y1 + 0.24 * h))))
    return (rx1, ry1, rx2, ry2)


@dataclass
class _Cache:
    has_lb: bool = False
    rel_box: Optional[Tuple[float, float, float, float]] = None
    conf: float = 0.0
    last_frame: int = -10_000
    last_ms: float = 0.0
    misses: int = 0
    hits: int = 0


@dataclass
class _Job:
    prio: int
    area: float
    tid: int
    frame_id: int
    ts_ms: float
    vbox: BBox2D
    cbox: BBox2D
    crop: np.ndarray


class RfdetrLightbar:
    """Async OpenVINO IR FP16 RF-DETR Small lightbar detector with per-track relative-box cache."""

    def __init__(self, cfg: dict, device: Optional[str] = None) -> None:
        self.thresh = float(cfg.get("conf_threshold", 0.36))
        self.imm_confirm = float(cfg.get("immediate_confirm", 0.45))
        self.min_w = int(cfg.get("min_vehicle_w", 42))
        self.min_h = int(cfg.get("min_vehicle_h", 32))
        self.refresh = int(cfg.get("refresh_frames", 10))
        self.max_misses = int(cfg.get("max_misses", 5))
        self.device = device or resolve_device()

        xml = Path(cfg.get("model_xml", "models/rfdetr_ir/rfdetr_small.xml"))
        core = ov.Core()
        compiled = core.compile_model(core.read_model(str(xml)), self.device, {"PERFORMANCE_HINT": "LATENCY"})
        self._req = compiled.create_infer_request()
        self._in_name = compiled.inputs[0].get_any_name()
        outs = {next(iter(o.get_names()), str(i)): o for i, o in enumerate(compiled.outputs)}
        self._dets = outs.get("dets", compiled.outputs[0])
        self._labels = outs.get("labels", compiled.outputs[1])

        self._lock = Lock()
        self._cache: Dict[int, _Cache] = {}
        self._jobs: Dict[int, _Job] = {}
        self._evt = Event()
        self._stop = Event()
        self._worker = Thread(target=self._loop, daemon=True)
        self._worker.start()

    def close(self) -> None:
        self._stop.set()
        self._evt.set()
        self._worker.join(timeout=2.0)

    def _infer(self, crop: np.ndarray, cbox: BBox2D, fw: int, fh: int) -> Optional[Tuple[BBox2D, float]]:
        img = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        inp = (np.transpose(img.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None] - _MEAN) / _STD
        out = self._req.infer({self._in_name: inp})
        dets, logits = out[self._dets][0], out[self._labels][0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits[:, 0], -20.0, 20.0)))

        cx1, cy1, cx2, cy2 = cbox
        cw, ch = max(1, cx2 - cx1), max(1, cy2 - cy1)
        best_box, best_s = None, 0.0
        for idx in np.where(probs >= self.thresh)[0]:
            s = float(probs[idx])
            if s <= best_s:
                continue
            bx, by, bw, bh = map(float, dets[idx])
            if bw <= 0.015 or bh <= 0.015 or (bw * bh) > 0.45 or bh > 0.50 or by > 0.72:
                continue
            gx1 = max(0, min(fw, int(round(cx1 + (bx - bw * 0.5) * cw))))
            gy1 = max(0, min(fh, int(round(cy1 + (by - bh * 0.5) * ch))))
            gx2 = max(0, min(fw, int(round(cx1 + (bx + bw * 0.5) * cw))))
            gy2 = max(0, min(fh, int(round(cy1 + (by + bh * 0.5) * ch))))
            if (gx2 - gx1) >= 3 and (gy2 - gy1) >= 2:
                best_s, best_box = s, (gx1, gy1, gx2, gy2)
        return (best_box, best_s) if best_box else None

    def _update(self, job: _Job, res: Optional[Tuple[BBox2D, float]]) -> None:
        with self._lock:
            e = self._cache.setdefault(job.tid, _Cache())
            e.last_frame, e.last_ms = job.frame_id, job.ts_ms
            if res is not None:
                (lx1, ly1, lx2, ly2), score = res
                vx1, vy1, vx2, vy2 = job.vbox
                vw, vh = float(max(1, vx2 - vx1)), float(max(1, vy2 - vy1))
                rel = ((lx1 - vx1) / vw, (ly1 - vy1) / vh, (lx2 - vx1) / vw, (ly2 - vy1) / vh)
                e.rel_box = tuple(0.65 * n + 0.35 * o for n, o in zip(rel, e.rel_box)) if (e.has_lb and e.rel_box) else rel  # type: ignore
                e.hits += 1
                if score >= self.imm_confirm or e.hits >= 2:
                    e.has_lb = True
                e.conf = max(score, e.conf * 0.85)
                e.misses = 0
            else:
                e.misses += 1
                if e.misses >= (self.max_misses if e.has_lb else 2):
                    e.has_lb, e.rel_box, e.conf, e.hits = False, None, 0.0, 0

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._evt.wait(timeout=0.05)
            while not self._stop.is_set():
                with self._lock:
                    if not self._jobs:
                        self._evt.clear()
                        break
                    tid = min(self._jobs, key=lambda k: (self._jobs[k].prio, -self._jobs[k].area))
                    job = self._jobs.pop(tid)
                res = self._infer(job.crop, job.cbox, max(job.cbox[2], job.vbox[2]), max(job.cbox[3], job.vbox[3]))
                self._update(job, res)

    def _priority(self, e: Optional[_Cache], fid: int, is_big_cls: bool, flashing: bool) -> Optional[int]:
        if e is None:
            return 0 if (flashing or is_big_cls) else 1
        age = fid - e.last_frame
        if e.hits > 0 and not e.has_lb and age >= 2:
            return 0
        if e.has_lb:
            return 2 if age >= self.refresh else None
        if flashing and age >= 5:
            return 1
        return 3 if age >= 20 else None

    def process_packet(self, packet: FramePacket, flash_hints: Dict[int, float]) -> None:
        if packet.frame is None or not packet.vehicles:
            return
        fh, fw = packet.frame.shape[:2]
        with self._lock:
            for tid in [k for k, v in self._cache.items() if packet.timestamp_ms - v.last_ms > 5000.0]:
                self._cache.pop(tid, None)
                self._jobs.pop(tid, None)

        for i, v in enumerate(packet.vehicles):
            tid = v.track_id if v.track_id is not None else -(i + 1)
            vx1, vy1, vx2, vy2 = v.box_2d
            vw, vh = vx2 - vx1, vy2 - vy1
            with self._lock:
                e = self._cache.get(tid)
                if e is not None:
                    e.last_ms = packet.timestamp_ms

            if vw >= self.min_w and vh >= self.min_h:
                prio = self._priority(e, packet.frame_id, v.class_name in {"truck", "bus"}, flash_hints.get(tid, 0.0) >= 0.20)
                if prio is not None:
                    cb = upper_crop_box(v.box_2d, fw, fh)
                    if (cb[2] - cb[0]) >= 20 and (cb[3] - cb[1]) >= 20:
                        job = _Job(prio, float(vw * vh), tid, packet.frame_id, packet.timestamp_ms, v.box_2d, cb, packet.frame[cb[1]:cb[3], cb[0]:cb[2]].copy())
                        with self._lock:
                            self._jobs[tid] = job
                            self._evt.set()

        with self._lock:
            for i, v in enumerate(packet.vehicles):
                tid = v.track_id if v.track_id is not None else -(i + 1)
                e = self._cache.get(tid)
                if e and e.has_lb and e.rel_box:
                    vx1, vy1, vx2, vy2 = v.box_2d
                    vw, vh = max(1, vx2 - vx1), max(1, vy2 - vy1)
                    rx1, ry1, rx2, ry2 = e.rel_box
                    box = (max(0, min(fw, int(round(vx1 + rx1 * vw)))), max(0, min(fh, int(round(vy1 + ry1 * vh)))), max(0, min(fw, int(round(vx1 + rx2 * vw)))), max(0, min(fh, int(round(vy1 + ry2 * vh)))))
                    if (box[2] - box[0]) >= 3 and (box[3] - box[1]) >= 2:
                        v.lightbar_box_2d, v.lightbar_confidence, v.has_lightbar, v.analysis_roi = box, e.conf, True, box
                        continue
                v.lightbar_box_2d, v.lightbar_confidence, v.has_lightbar = None, 0.0, False
                v.analysis_roi = roof_band_box(v.box_2d, fw, fh)

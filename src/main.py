from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Ensure repository root is on sys.path when running `python src/main.py` directly
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import openvino as ov
import yaml

from src.contracts.schemas import BBox2D, FramePacket, VehicleState
from src.outputs.json_exporter import JsonExporter
from src.outputs.video_writer import AnnotatedVideoWriter
from src.pipeline.builder import VideoIngestPipeline
from src.signal_processing.frequency_analyzer import FrequencyAnalyzer
from src.signal_processing.roof_roi_extractor import RoofRoiExtractor
from src.signal_processing.state_latch import StateLatch
from src.tracking.bytetrack_wrapper import ByteTrackWrapper
from src.tracking.upper_half_cropper import UpperHalfCropper

logger = logging.getLogger("emergency_edge_ai")

DEFAULT_VEHICLE_NAMES: Dict[int, str] = {
    0: "car",
    1: "motorcycle",
    2: "bus",
    3: "truck",
}


def _resolve_repo_path(path_str: str | Path) -> Path:
    path = Path(path_str).expanduser()
    if path.exists() or path.is_absolute():
        return path
    candidate = REPO_ROOT / path
    return candidate if candidate.exists() else path


def _compile_with_fallback(
    core: ov.Core,
    model: ov.Model,
    requested_device: str,
    preferred_order: Sequence[str],
    cpu_threads: Optional[int] = None,
) -> Tuple[ov.CompiledModel, str]:
    def _compile_on(dev: str) -> ov.CompiledModel:
        cfg: Dict[str, object] = {"PERFORMANCE_HINT": "LATENCY"}
        if dev == "CPU" and cpu_threads is not None:
            cfg["INFERENCE_NUM_THREADS"] = int(cpu_threads)
        try:
            return core.compile_model(model, dev, cfg)
        except Exception:  # noqa: BLE001
            return core.compile_model(model, dev)

    available = set(core.available_devices)
    if requested_device.lower() != "auto":
        dev = requested_device.upper()
        return _compile_on(dev), dev

    candidates = [d for d in preferred_order if d in available]
    if "CPU" not in candidates:
        candidates.append("CPU")

    last_err: Optional[Exception] = None
    for dev in candidates:
        try:
            return _compile_on(dev), dev
        except Exception as exc:  # noqa: BLE001
            logger.warning("Nie udało się skompilować modelu na %s (%s), próbuję kolejne urządzenie...", dev, exc)
            last_err = exc

    raise RuntimeError(f"Nie udało się skompilować modelu OpenVINO: {last_err}")


class YOLO26OpenVINO:
    """Faza 2a: Detekcja pojazdów z modelu YOLO26 wyeksportowanego do OpenVINO IR."""

    def __init__(
        self,
        core: ov.Core,
        xml_path: Path,
        device: str = "auto",
        conf_thresh: float = 0.20,
        iou_thresh: float = 0.50,
    ) -> None:
        if not xml_path.is_file():
            raise FileNotFoundError(f"Nie znaleziono modelu YOLO26 IR: {xml_path}")

        model = core.read_model(str(xml_path))
        self.compiled, self.active_device = _compile_with_fallback(
            core, model, device, preferred_order=("NPU", "GPU", "CPU")
        )
        self.infer_request = self.compiled.create_infer_request()
        self.input_port = self.compiled.inputs[0]
        self.output_port = self.compiled.outputs[0]

        in_shape = list(self.input_port.shape)
        self.in_h = int(in_shape[2])
        self.in_w = int(in_shape[3])
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.class_names = self._load_class_names(xml_path.parent / "metadata.yaml")

        logger.info(
            "YOLO26 IR gotowy (%s) na urządzeniu: %s [%dx%d]",
            xml_path.name,
            self.active_device,
            self.in_w,
            self.in_h,
        )

    @staticmethod
    def _load_class_names(meta_path: Path) -> Dict[int, str]:
        if not meta_path.is_file():
            return dict(DEFAULT_VEHICLE_NAMES)
        try:
            meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
            raw_names = meta.get("names", {})
            if isinstance(raw_names, dict) and raw_names:
                return {int(k): str(v) for k, v in raw_names.items()}
        except Exception as exc:  # noqa: BLE001
            logger.warning("Błąd odczytu %s (%s) — używam domyślnych nazw klas.", meta_path, exc)
        return dict(DEFAULT_VEHICLE_NAMES)

    def detect(self, frame_bgr: np.ndarray) -> List[VehicleState]:
        h, w = frame_bgr.shape[:2]
        scale = min(self.in_w / max(1, w), self.in_h / max(1, h))
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        dw = (self.in_w - new_w) / 2.0
        dh = (self.in_h - new_h) / 2.0
        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))

        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) * (1.0 / 255.0)

        raw = self.infer_request.infer({self.input_port: blob})[self.output_port]
        vehicles: List[VehicleState] = []

        # End-to-end [1, N, 6] format: [x1, y1, x2, y2, conf, cls]
        if raw.ndim == 3 and raw.shape[2] == 6:
            preds = raw[0]
            preds = preds[preds[:, 4] >= self.conf_thresh]
            for row in preds:
                x1 = int(round(np.clip((row[0] - left) / scale, 0, w)))
                y1 = int(round(np.clip((row[1] - top) / scale, 0, h)))
                x2 = int(round(np.clip((row[2] - left) / scale, 0, w)))
                y2 = int(round(np.clip((row[3] - top) / scale, 0, h)))
                if x2 <= x1 or y2 <= y1:
                    continue
                cid = int(row[5])
                vehicles.append(
                    VehicleState(
                        box_2d=(x1, y1, x2, y2),
                        confidence=float(row[4]),
                        class_id=cid,
                        class_name=self.class_names.get(cid, "vehicle"),
                    )
                )
            return vehicles

        # Standard YOLOv8/YOLO26 Detect head [1, 4 + num_classes, 8400]
        preds = raw[0].T if (raw.ndim == 3 and raw.shape[1] < raw.shape[2]) else raw[0]
        boxes_cxcywh = preds[:, :4]
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(preds)), cls_ids]

        mask = confs >= self.conf_thresh
        if not np.any(mask):
            return vehicles

        boxes_cxcywh = boxes_cxcywh[mask]
        confs = confs[mask]
        cls_ids = cls_ids[mask]

        x1_arr = np.clip((boxes_cxcywh[:, 0] - 0.5 * boxes_cxcywh[:, 2] - left) / scale, 0.0, float(w))
        y1_arr = np.clip((boxes_cxcywh[:, 1] - 0.5 * boxes_cxcywh[:, 3] - top) / scale, 0.0, float(h))
        x2_arr = np.clip((boxes_cxcywh[:, 0] + 0.5 * boxes_cxcywh[:, 2] - left) / scale, 0.0, float(w))
        y2_arr = np.clip((boxes_cxcywh[:, 1] + 0.5 * boxes_cxcywh[:, 3] - top) / scale, 0.0, float(h))

        nms_boxes = np.stack([x1_arr, y1_arr, x2_arr - x1_arr, y2_arr - y1_arr], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), self.conf_thresh, self.iou_thresh)
        if len(indices) == 0:
            return vehicles

        for idx in np.asarray(indices).reshape(-1):
            x1 = int(round(x1_arr[idx]))
            y1 = int(round(y1_arr[idx]))
            x2 = int(round(x2_arr[idx]))
            y2 = int(round(y2_arr[idx]))
            if x2 <= x1 or y2 <= y1:
                continue
            cid = int(cls_ids[idx])
            vehicles.append(
                VehicleState(
                    box_2d=(x1, y1, x2, y2),
                    confidence=float(confs[idx]),
                    class_id=cid,
                    class_name=self.class_names.get(cid, "vehicle"),
                )
            )
        return vehicles


class RFDETROpenVINO:
    """Faza 3: Lokalizacja belki świetlnej (lightbar_box_2d) na wycinku górnej połowy pojazdu."""

    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        core: ov.Core,
        xml_path: Path,
        device: str = "auto",
        conf_thresh: float = 0.35,
        cpu_threads: Optional[int] = None,
    ) -> None:
        if not xml_path.is_file():
            raise FileNotFoundError(f"Nie znaleziono modelu RF-DETR IR: {xml_path}")

        model = core.read_model(str(xml_path))
        self.compiled, self.active_device = _compile_with_fallback(
            core, model, device, preferred_order=("GPU", "CPU"), cpu_threads=cpu_threads
        )
        self.infer_request = self.compiled.create_infer_request()
        self.input_port = self.compiled.inputs[0]

        in_shape = list(self.input_port.shape)
        self.in_h = int(in_shape[2])
        self.in_w = int(in_shape[3])
        self.conf_thresh = conf_thresh

        self.dets_port = None
        self.labels_port = None
        for out_port in self.compiled.outputs:
            names = out_port.get_names()
            if "dets" in names or "pred_boxes" in names:
                self.dets_port = out_port
            elif "labels" in names or "pred_logits" in names:
                self.labels_port = out_port

        if self.dets_port is None or self.labels_port is None:
            self.dets_port = self.compiled.outputs[0]
            self.labels_port = self.compiled.outputs[1]

        logger.info(
            "RF-DETR IR gotowy (%s) na urządzeniu: %s [%dx%d]",
            xml_path.name,
            self.active_device,
            self.in_w,
            self.in_h,
        )

    def detect_crop(self, crop_bgr: np.ndarray) -> Optional[Tuple[BBox2D, float]]:
        crop_h, crop_w = crop_bgr.shape[:2]
        if crop_h < 2 or crop_w < 2:
            return None

        resized = cv2.resize(crop_bgr, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        norm = (rgb - self._MEAN) / self._STD
        blob = np.ascontiguousarray(norm.transpose(2, 0, 1)[None], dtype=np.float32)

        outputs = self.infer_request.infer({self.input_port: blob})
        raw_dets = outputs[self.dets_port][0]
        raw_labels = outputs[self.labels_port][0]

        # Ostatnia kolumna w RF-DETR to klasa tła (no-object)
        fg_logits = raw_labels[:, :-1] if raw_labels.shape[-1] > 1 else raw_labels
        probs = 1.0 / (1.0 + np.exp(-np.clip(fg_logits, -50.0, 50.0)))
        scores = probs.max(axis=-1)

        best_idx = int(np.argmax(scores))
        best_conf = float(scores[best_idx])
        if best_conf < self.conf_thresh:
            return None

        cx, cy, bw, bh = map(float, raw_dets[best_idx])
        lx1 = int(round((cx - 0.5 * bw) * crop_w))
        ly1 = int(round((cy - 0.5 * bh) * crop_h))
        lx2 = int(round((cx + 0.5 * bw) * crop_w))
        ly2 = int(round((cy + 0.5 * bh) * crop_h))
        return (lx1, ly1, lx2, ly2), best_conf


class AsyncRFDETRWorker:
    """
    Nieblokujący worker RF-DETR w osobnym wątku w tle.
    Główny wątek (YOLO + tracking + DSP + podgląd) nigdy nie czeka na RF-DETR:
      - natychmiast dostaje ostatnią znaną pozycję belki (przeliczoną na aktualny wycinek auta),
      - w tle odświeża wycinki wg priorytetu (nowe auta -> potwierdzone belki -> najstarsze),
      - utrzymuje belkę przez `miss_grace` cykli, żeby pojedyncza ciemna klatka jej nie skasowała.
    """

    def __init__(
        self,
        detector: "RFDETROpenVINO",
        interval_frames: int = 12,
        stale_frames: int = 90,
        min_eval_crop_px: int = 24,
        miss_grace: int = 2,
        sync_mode: bool = False,
    ) -> None:
        self.detector = detector
        self.interval_frames = max(1, int(interval_frames))
        self.stale_frames = stale_frames
        self.min_eval_crop_px = min_eval_crop_px
        self.miss_grace = max(1, int(miss_grace))
        self.sync_mode = sync_mode

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        # track_id -> (eval_frame, norm_box_or_None, conf, consecutive_misses)
        self._cache: Dict[
            int, Tuple[int, Optional[Tuple[float, float, float, float]], float, int]
        ] = {}
        self._last_seen: Dict[int, int] = {}
        # Pending jobs replaced on each frame (no backlog): list of (priority, tid, frame_idx, crop_copy)
        self._pending: List[Tuple[int, int, int, np.ndarray]] = []
        self._in_flight_tid: Optional[int] = None
        self._worker_thread: Optional[threading.Thread] = None

        if not self.sync_mode:
            self._worker_thread = threading.Thread(
                target=self._run_loop, name="rfdetr-async-worker", daemon=True
            )
            self._worker_thread.start()

    def _update_cache_locked(
        self,
        tid: int,
        eval_frame: int,
        det: Optional[Tuple[BBox2D, float]],
        crop_w: int,
        crop_h: int,
    ) -> None:
        if det is not None:
            (lx1, ly1, lx2, ly2), conf = det
            cw, ch = max(1, crop_w), max(1, crop_h)
            self._cache[tid] = (eval_frame, (lx1 / cw, ly1 / ch, lx2 / cw, ly2 / ch), conf, 0)
            return

        prev = self._cache.get(tid)
        if prev is not None and prev[1] is not None and (prev[3] + 1) < self.miss_grace:
            # Keep previous lightbar ROI across brief dark inter-flash frames
            self._cache[tid] = (eval_frame, prev[1], prev[2], prev[3] + 1)
        else:
            self._cache[tid] = (eval_frame, None, 0.0, 0)

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            job: Optional[Tuple[int, int, int, np.ndarray]] = None
            with self._lock:
                if self._pending:
                    job = self._pending.pop(0)
                    self._in_flight_tid = job[1]
                else:
                    self._wake.clear()

            if job is None:
                self._wake.wait(timeout=0.05)
                continue

            _, tid, eval_frame, crop_copy = job
            crop_h, crop_w = crop_copy.shape[:2]
            try:
                det = self.detector.detect_crop(crop_copy)
                with self._lock:
                    self._update_cache_locked(tid, eval_frame, det, crop_w, crop_h)
            finally:
                with self._lock:
                    self._in_flight_tid = None

    @staticmethod
    def _project_norm_box(
        norm_box: Optional[Tuple[float, float, float, float]],
        conf: float,
        crop_w: int,
        crop_h: int,
    ) -> Optional[Tuple[BBox2D, float]]:
        if norm_box is None:
            return None
        nx1, ny1, nx2, ny2 = norm_box
        return (
            (
                int(round(nx1 * crop_w)),
                int(round(ny1 * crop_h)),
                int(round(nx2 * crop_w)),
                int(round(ny2 * crop_h)),
            ),
            conf,
        )

    def predict(self, tasks, frame_idx: int) -> List[Optional[Tuple[BBox2D, float]]]:
        results: List[Optional[Tuple[BBox2D, float]]] = []
        new_jobs: List[Tuple[int, int, int, np.ndarray]] = []

        with self._lock:
            for task in tasks:
                crop_h, crop_w = task.crop_image.shape[:2]
                tid = task.track_id
                if tid is not None:
                    self._last_seen[tid] = frame_idx

                cached = self._cache.get(tid) if tid is not None else None
                needs_eval = (
                    tid is not None
                    and tid != self._in_flight_tid
                    and crop_w >= self.min_eval_crop_px
                    and crop_h >= self.min_eval_crop_px
                    and (cached is None or (frame_idx - cached[0]) >= self.interval_frames)
                )

                if self.sync_mode and needs_eval:
                    det = self.detector.detect_crop(task.crop_image)
                    self._update_cache_locked(tid, frame_idx, det, crop_w, crop_h)
                    cached = self._cache.get(tid)
                elif needs_eval and tid is not None:
                    # Priority: 0 = brand new track, 1 = active lightbar refresh, 2 = negative re-check
                    if cached is None:
                        prio = 0
                    elif cached[1] is not None:
                        prio = 1
                    else:
                        prio = 2
                    new_jobs.append((prio, tid, frame_idx, task.crop_image.copy()))

                if cached is not None:
                    results.append(self._project_norm_box(cached[1], cached[2], crop_w, crop_h))
                else:
                    results.append(None)

            if new_jobs and not self.sync_mode:
                new_jobs.sort(key=lambda item: item[0])
                self._pending = new_jobs
                self._wake.set()

            stale = [t for t, seen in self._last_seen.items() if frame_idx - seen > self.stale_frames]
            for t in stale:
                self._last_seen.pop(t, None)
                self._cache.pop(t, None)

        return results

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)


def _start_gui_background(host: str, port: int) -> None:
    os.environ["MOCK_MODE"] = "false"
    import uvicorn
    from src.gui import server as gui_server

    gui_server.enable_pipeline_mode()
    config = uvicorn.Config(gui_server.app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="dashboard-uvicorn", daemon=True)
    thread.start()
    logger.info("Live Preview Dashboard aktywny pod adresem: http://%s:%d", host, port)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-Time Emergency Vehicle Detection (YOLO26 + ByteTrack + Upper-Half RF-DETR + DSP)"
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Ścieżka do pliku MP4, adres RTSP (rtsp://...) lub indeks kamery (np. 0).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Opcjonalna ścieżka do konfiguracji potoku JSON (domyślnie auto: pipeline_mp4 / pipeline_rtsp).",
    )
    parser.add_argument(
        "--yolo-model",
        default="models/yolo26_ir/yolo26n.xml",
        help="Ścieżka do pliku .xml modelu YOLO26 OpenVINO IR.",
    )
    parser.add_argument(
        "--rfdetr-model",
        default="models/rfdetr_ir/rfdetr_small.xml",
        help="Ścieżka do pliku .xml modelu RF-DETR OpenVINO IR.",
    )
    parser.add_argument(
        "--yolo-device",
        default="auto",
        help="Urządzenie OpenVINO dla YOLO26: auto (NPU->GPU->CPU), NPU, GPU, CPU.",
    )
    parser.add_argument(
        "--rfdetr-device",
        default="auto",
        help="Urządzenie OpenVINO dla RF-DETR: auto (GPU->CPU), GPU, CPU, NPU.",
    )
    parser.add_argument("--yolo-conf", type=float, default=0.20, help="Próg detekcji pojazdów YOLO26.")
    parser.add_argument("--rfdetr-conf", type=float, default=0.35, help="Próg detekcji belki RF-DETR.")
    parser.add_argument(
        "--rfdetr-interval",
        type=int,
        default=12,
        help="Co ile klatek odświeżać RF-DETR dla tego samego track_id w tle.",
    )
    parser.add_argument(
        "--rfdetr-sync",
        action="store_true",
        help="Wymuś synchroniczne uruchamianie RF-DETR w głównym wątku (wolniejsze, ale deterministyczne).",
    )
    parser.add_argument(
        "--output-video",
        default="outputs/annotated.mp4",
        help="Ścieżka wyjściowego pliku MP4 z ramkami i wykresem x(t).",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Wyłącz zapis wideo wyjściowego MP4.",
    )
    parser.add_argument(
        "--output-json",
        default="outputs/results.json",
        help="Ścieżka wyjściowego pliku JSON z wynikami per-frame.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Wyświetlaj podgląd na żywo w oknie OpenCV (naciśnij 'q' lub ESC, aby zakończyć).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Uruchom webowy Live Preview Dashboard (FastAPI) w tle.",
    )
    parser.add_argument("--gui-host", default="127.0.0.1", help="Host serwera GUI FastAPI.")
    parser.add_argument("--gui-port", type=int, default=8000, help="Port serwera GUI FastAPI.")
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Synchronizuj odczyt pliku MP4 z rzeczywistym FPS nagrania (przydatne z --gui lub --show).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Limit klatek do przetworzenia (0 = bez limitu).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    core = ov.Core()
    logger.info("Dostępne urządzenia OpenVINO: %s", core.available_devices)

    yolo_detector = YOLO26OpenVINO(
        core=core,
        xml_path=_resolve_repo_path(args.yolo_model),
        device=args.yolo_device,
        conf_thresh=args.yolo_conf,
    )
    rfdetr_cpu_threads = (
        max(2, (os.cpu_count() or 4) // 2) if yolo_detector.active_device == "CPU" else None
    )
    rfdetr_detector = RFDETROpenVINO(
        core=core,
        xml_path=_resolve_repo_path(args.rfdetr_model),
        device=args.rfdetr_device,
        conf_thresh=args.rfdetr_conf,
        cpu_threads=rfdetr_cpu_threads,
    )

    cfg_path = _resolve_repo_path(args.config) if args.config else None

    publish_fn = None
    if args.gui:
        _start_gui_background(args.gui_host, args.gui_port)
        from src.gui.server import publish_frame

        publish_fn = publish_frame

    json_exporter = JsonExporter(output_path=args.output_json, source_name=str(args.source))
    video_writer: Optional[AnnotatedVideoWriter] = None
    rfdetr_worker = AsyncRFDETRWorker(
        detector=rfdetr_detector,
        interval_frames=args.rfdetr_interval,
        sync_mode=args.rfdetr_sync,
    )

    processed_count = 0
    wall_start = time.perf_counter()

    try:
        ingest = VideoIngestPipeline(source=args.source, config_path=cfg_path)
        if args.sync:
            ingest.config.sync = True

        with ingest as pipe:

            tracker = ByteTrackWrapper(default_fps=pipe.source_fps)
            cropper = UpperHalfCropper()
            roi_extractor = RoofRoiExtractor()
            freq_analyzer = FrequencyAnalyzer()
            state_latch = StateLatch()

            if not args.no_video and args.output_video:
                video_writer = AnnotatedVideoWriter(
                    output_path=args.output_video,
                    fps=pipe.source_fps,
                )

            for packet in pipe:
                if packet.frame is None:
                    continue

                # Faza 2: YOLO26 detekcja pojazdów + ByteTrack (ciągłe track_id)
                t0 = time.perf_counter()
                packet.vehicles = yolo_detector.detect(packet.frame)
                t1 = time.perf_counter()
                packet = tracker.update(packet)

                # Faza 3: Wycięcie górnej połowy pojazdu + nieblokujący RF-DETR w tle
                crop_tasks = cropper.extract_crops(packet)
                t2 = time.perf_counter()
                rfdetr_preds = rfdetr_worker.predict(crop_tasks, processed_count)
                t3 = time.perf_counter()
                packet = cropper.map_predictions_to_frame(packet, crop_tasks, rfdetr_preds)

                # Faza 4: Bezkolorowa analiza jasności/migotania (V + lewa/prawa + frame-diff)
                packet = roi_extractor.process_packet(packet)
                packet = freq_analyzer.process_packet(packet)

                # Faza 5: Zatrzaskiwanie stanu (State Latching) + eksport wyjść
                packet = state_latch.process_packet(packet)
                json_exporter.add_frame(packet)

                if publish_fn is not None:
                    publish_fn(packet)

                annotated_frame: Optional[np.ndarray] = None
                if video_writer is not None:
                    annotated_frame = video_writer.write_frame(packet)

                if args.show:
                    if annotated_frame is None:
                        from src.gui.server import draw_detections

                        annotated_frame = draw_detections(
                            packet.frame, packet.to_json_payload()["vehicles"]
                        )
                    cv2.imshow("Emergency Vehicle Detection", annotated_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        logger.info("Zatrzymano na żądanie użytkownika.")
                        break

                processed_count += 1
                if processed_count % 30 == 0:
                    logger.info(
                        "Klatka %4d | PTS=%8.1f ms | FPS=%5.1f | Pojazdy=%d | ALARM=%s | "
                        "YOLO=%.0f ms, RF-DETR=%.0f ms, reszta=%.0f ms",
                        packet.frame_id,
                        packet.timestamp_ms,
                        packet.fps,
                        len(packet.vehicles),
                        "TAK" if packet.emergency_active else "NIE",
                        (t1 - t0) * 1000.0,
                        (t3 - t2) * 1000.0,
                        (time.perf_counter() - t0 - (t1 - t0) - (t3 - t2)) * 1000.0,
                    )

                if args.max_frames > 0 and processed_count >= args.max_frames:
                    break

    except KeyboardInterrupt:
        logger.info("Przerwano działanie potoku (Ctrl+C) — zapisywanie wyników...")
    finally:
        rfdetr_worker.stop()
        if video_writer is not None:
            video_writer.close()
        if args.show:
            cv2.destroyAllWindows()
        saved_json = json_exporter.save()

    elapsed = max(1e-6, time.perf_counter() - wall_start)
    avg_wall_fps = processed_count / elapsed
    logger.info(
        "Zakończono! Klatki: %d | Średni FPS: %.2f | JSON: %s%s",
        processed_count,
        avg_wall_fps,
        saved_json,
        f" | Wideo: {args.output_video}" if (not args.no_video and args.output_video) else "",
    )


if __name__ == "__main__":
    main()

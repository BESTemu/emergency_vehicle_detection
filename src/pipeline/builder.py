from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import time
from typing import Iterator, Optional, Sequence

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402
import numpy as np  # noqa: E402

from src.contracts.schemas import FramePacket  # noqa: E402
from src.pipeline.ingest_timing import IngestTimingTracker, TimingConfig  # noqa: E402

logger = logging.getLogger(__name__)

NS_PER_MS = 1_000_000


def _ensure_gst_initialized() -> None:
    """Inicjalizuje GStreamer dokładnie raz w procesie."""
    if not Gst.is_initialized():
        Gst.init(None)


def _escape_gst_value(value: str) -> str:
    """Bezpiecznie formatuje ścieżkę/URL do stringa dla Gst.parse_launch."""
    normalized = value.replace("\\", "/").replace('"', '\\"')
    return f'"{normalized}"'


def is_vaapi_available() -> bool:
    """Sprawdza, czy kontener ma zarówno plugin `vapostproc`, jak i urządzenie `/dev/dri/renderD*`."""
    _ensure_gst_initialized()
    has_plugin = Gst.ElementFactory.find("vapostproc") is not None
    dri_path = Path("/dev/dri")
    has_render_node = dri_path.exists() and any(dri_path.glob("renderD*"))
    return has_plugin and has_render_node


@dataclass
class AppSinkConfig:
    """Parametry elementu `appsink` na końcu potoku GStreamer."""

    max_buffers: int = 4
    drop: bool = False
    pull_timeout_ms: int = 100
    stall_timeout_sec: float = 10.0


@dataclass
class RtspConfig:
    """Parametry specyficzne dla strumienia RTSP (używane przez pipeline_rtsp.json)."""

    latency_ms: int = 100
    protocols: str = "tcp"
    reconnect_delay_sec: float = 2.0
    max_reconnects: int = 5


@dataclass
class PipelineConfig:
    """Struktura konfiguracji potoku ładowana z JSON."""

    source_type: str = "mp4"
    decoder: str = "auto"  # "auto" | "va" | "cpu"
    pixel_format: str = "BGR"
    sync: bool = False
    appsink: AppSinkConfig = field(default_factory=AppSinkConfig)
    rtsp: RtspConfig = field(default_factory=RtspConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)

    def __post_init__(self) -> None:
        self.source_type = self.source_type.lower()
        self.decoder = self.decoder.lower()
        if self.source_type not in {"mp4", "rtsp"}:
            raise ValueError(f"Nieobsługiwany source_type: {self.source_type}")
        if self.decoder not in {"auto", "va", "cpu"}:
            raise ValueError(f"Nieobsługiwany tryb decoder: {self.decoder}")
        if self.pixel_format not in {"BGR", "RGB"}:
            raise ValueError(f"Nieobsługiwany pixel_format: {self.pixel_format}")


def load_pipeline_config(config_path: str | Path) -> PipelineConfig:
    """Wczytuje konfigurację potoku z pliku JSON."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku konfiguracyjnego: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    appsink_raw = raw.get("appsink", {})
    rtsp_raw = raw.get("rtsp", {})
    timing_raw = raw.get("timing", {})

    return PipelineConfig(
        source_type=raw.get("source_type", "mp4"),
        decoder=raw.get("decoder", "auto"),
        pixel_format=raw.get("pixel_format", "BGR"),
        sync=bool(raw.get("sync", False)),
        appsink=AppSinkConfig(
            max_buffers=int(appsink_raw.get("max_buffers", 4)),
            drop=bool(appsink_raw.get("drop", False)),
            pull_timeout_ms=int(appsink_raw.get("pull_timeout_ms", 100)),
            stall_timeout_sec=float(appsink_raw.get("stall_timeout_sec", 10.0)),
        ),
        rtsp=RtspConfig(
            latency_ms=int(rtsp_raw.get("latency_ms", 100)),
            protocols=str(rtsp_raw.get("protocols", "tcp")),
            reconnect_delay_sec=float(rtsp_raw.get("reconnect_delay_sec", 2.0)),
            max_reconnects=int(rtsp_raw.get("max_reconnects", 5)),
        ),
        timing=TimingConfig(
            fallback_fps=float(timing_raw.get("fallback_fps", 30.0)),
            fps_smoothing_window=int(timing_raw.get("fps_smoothing_window", 15)),
        ),
    )


def build_pipeline_string(
    source: str | Path,
    config: PipelineConfig,
    extra_elements: Optional[Sequence[str]] = None,
) -> tuple[str, bool]:
    """
    Składa łańcuch GStreamer dla MP4 lub RTSP.
    Zwraca krotkę: (pipeline_str, uses_vaapi).
    """
    _ensure_gst_initialized()

    if config.source_type == "mp4":
        source_path = Path(source).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Nie znaleziono pliku wideo: {source_path}")
        src_element = f"filesrc location={_escape_gst_value(str(source_path))}"
    else:
        src_element = (
            f"rtspsrc location={_escape_gst_value(str(source))} "
            f"latency={config.rtsp.latency_ms} "
            f"protocols={config.rtsp.protocols}"
        )

    va_available = is_vaapi_available()
    if config.decoder == "va" and not va_available:
        raise RuntimeError(
            "Wymuszono decoder='va', ale brak pluginu `vapostproc` lub `/dev/dri/renderD*`."
        )
    use_vaapi = (config.decoder == "va") or (config.decoder == "auto" and va_available)

    elements: list[str] = [
        src_element,
        "decodebin3",
        "queue",
    ]

    # Slot przygotowany pod Etap 3 (np. gvadetect, gvatrack)
    if extra_elements:
        elements.extend(extra_elements)

    if use_vaapi:
        # vapostproc robi sprzętowe pobranie/konwersję na iGPU;
        # videoconvert za nim jest w trybie passthrough albo dopina format do BGR bez błędu not-negotiated.
        elements.append("vapostproc")
    elements.append("videoconvert")

    elements.append(f"video/x-raw,format={config.pixel_format}")
    elements.append(
        "appsink name=frame_sink "
        "emit-signals=false "
        f"max-buffers={config.appsink.max_buffers} "
        f"drop={'true' if config.appsink.drop else 'false'} "
        f"sync={'true' if config.sync else 'false'}"
    )

    return " ! ".join(elements), use_vaapi


class VideoIngestPipeline:
    """
    Zarządza cyklem życia potoku GStreamer i oddaje klatki jako obiekty `FramePacket`.
    Użycie:
        with VideoIngestPipeline("data/test.mp4", "configs/pipeline_mp4.json") as pipe:
            for packet in pipe:
                ...
    """

    def __init__(
        self,
        source: str | Path,
        config_path: Optional[str | Path] = None,
        config: Optional[PipelineConfig] = None,
        extra_elements: Optional[Sequence[str]] = None,
    ) -> None:
        if config is not None:
            self.config = config
        elif config_path is not None:
            self.config = load_pipeline_config(config_path)
        else:
            default_cfg = "configs/pipeline_rtsp.json" if str(source).startswith("rtsp://") else "configs/pipeline_mp4.json"
            self.config = load_pipeline_config(default_cfg)

        self.source = source
        self.extra_elements = list(extra_elements) if extra_elements else None
        self.timing_tracker = IngestTimingTracker(self.config.timing)

        self.pipeline_description: str = ""
        self.uses_vaapi: bool = False

        self._pipeline: Optional[Gst.Pipeline] = None
        self._appsink: Optional[Gst.Element] = None
        self._bus: Optional[Gst.Bus] = None

    def open(self) -> None:
        """Buduje i uruchamia potok GStreamer w stanie PLAYING."""
        _ensure_gst_initialized()
        self.close()
        self.timing_tracker.reset()

        self.pipeline_description, self.uses_vaapi = build_pipeline_string(
            source=self.source,
            config=self.config,
            extra_elements=self.extra_elements,
        )
        logger.info("Uruchamianie potoku (VA-API=%s): %s", self.uses_vaapi, self.pipeline_description)

        pipeline = Gst.parse_launch(self.pipeline_description)
        appsink = pipeline.get_by_name("frame_sink")
        if appsink is None:
            pipeline.set_state(Gst.State.NULL)
            raise RuntimeError("Nie znaleziono elementu `frame_sink` w potoku GStreamer.")

        bus = pipeline.get_bus()
        ret = pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            err_msg = self._pop_bus_error(bus) or "Nieznany błąd podczas startu potoku."
            pipeline.set_state(Gst.State.NULL)
            raise RuntimeError(f"Nie udało się uruchomić potoku GStreamer: {err_msg}")

        self._pipeline = pipeline
        self._appsink = appsink
        self._bus = bus

    def close(self) -> None:
        """Bezpiecznie zatrzymuje potok i zwalnia zasoby GStreamera/iGPU."""
        if self._pipeline is not None:
            self._pipeline.set_state(Gst.State.NULL)
        self._pipeline = None
        self._appsink = None
        self._bus = None

    def __enter__(self) -> "VideoIngestPipeline":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @staticmethod
    def _pop_bus_error(bus: Optional[Gst.Bus]) -> Optional[str]:
        if bus is None:
            return None
        msg = bus.pop_filtered(Gst.MessageType.ERROR)
        if msg is None:
            return None
        err, debug = msg.parse_error()
        return f"{err} | debug={debug}"

    def _check_bus_status(self) -> str:
        """
        Sprawdza komunikaty magistrali GStreamer.
        Zwraca 'EOS' dla końca strumienia lub 'OK'. Dla błędów rzuca RuntimeError.
        """
        if self._bus is None:
            return "OK"

        while True:
            msg = self._bus.pop_filtered(
                Gst.MessageType.ERROR | Gst.MessageType.EOS | Gst.MessageType.WARNING
            )
            if msg is None:
                return "OK"

            if msg.type == Gst.MessageType.ERROR:
                err, debug = msg.parse_error()
                raise RuntimeError(f"Błąd potoku GStreamer: {err} | debug={debug}")

            if msg.type == Gst.MessageType.WARNING:
                warn, debug = msg.parse_warning()
                logger.warning("GStreamer warning: %s (%s)", warn, debug)
                continue

            if msg.type == Gst.MessageType.EOS:
                return "EOS"

    @staticmethod
    def _sample_to_frame(sample: Gst.Sample) -> tuple[np.ndarray, int, int, int]:
        """Wyciąga (frame_bgr, pts_ns, width, height) z obiektu Gst.Sample."""
        gst_buffer = sample.get_buffer()
        caps = sample.get_caps()
        if gst_buffer is None or caps is None or caps.get_size() == 0:
            raise RuntimeError("Otrzymano pusty bufor lub brak caps z appsink.")

        structure = caps.get_structure(0)
        width = int(structure.get_value("width"))
        height = int(structure.get_value("height"))
        pts_ns = int(gst_buffer.pts)

        ok, map_info = gst_buffer.map(Gst.MapFlags.READ)
        if not ok:
            raise RuntimeError("Nie udało się zmapować bufora GStreamer do odczytu.")

        try:
            row_bytes = width * 3
            raw = np.frombuffer(map_info.data, dtype=np.uint8)
            row_stride = raw.size // height
            if row_stride < row_bytes:
                raise RuntimeError(
                    f"Za mały bufor klatki ({raw.size} B) dla rozdzielczości {width}x{height} (3 kanały)."
                )
            # Bezpieczne usunięcie ewentualnego paddingu wiersza (stride z iGPU/VA-API) + kopia przed unmap()
            frame_view = raw[: height * row_stride].reshape(height, row_stride)[:, :row_bytes]
            frame = frame_view.reshape(height, width, 3).copy()
        finally:
            gst_buffer.unmap(map_info)

        return frame, pts_ns, width, height

    def __iter__(self) -> Iterator[FramePacket]:
        """Iteruje po kolejnych klatkach i zwraca gotowe obiekty FramePacket."""
        if self._pipeline is None or self._appsink is None:
            self.open()

        assert self._appsink is not None
        pull_timeout_ns = self.config.appsink.pull_timeout_ms * NS_PER_MS
        stall_timeout_sec = self.config.appsink.stall_timeout_sec
        last_sample_time = time.monotonic()

        while True:
            sample = self._appsink.emit("try-pull-sample", pull_timeout_ns)
            if sample is not None:
                last_sample_time = time.monotonic()
                frame, pts_ns, width, height = self._sample_to_frame(sample)
                yield self.timing_tracker.build_packet(
                    frame=frame,
                    pts_ns=pts_ns,
                    width=width,
                    height=height,
                )
                continue

            # Brak nowej klatki w oknie timeout -> sprawdź błędy i koniec strumienia
            if self._check_bus_status() == "EOS" or bool(self._appsink.get_property("eos")):
                break

            if (time.monotonic() - last_sample_time) > stall_timeout_sec:
                raise TimeoutError(
                    f"Brak nowych klatek przez {stall_timeout_sec:.1f}s (źródło: {self.source})."
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test potoku Ingest (Etap 2).")
    parser.add_argument("--source", required=True, help="Ścieżka do pliku MP4 lub URL RTSP.")
    parser.add_argument(
        "--config",
        default="configs/pipeline_mp4.json",
        help="Ścieżka do pliku konfiguracyjnego JSON.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Opcjonalny limit klatek do testu (0 = cały plik).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    total_frames = 0
    fps_samples: list[float] = []
    first_ts: Optional[float] = None
    last_ts: Optional[float] = None
    resolution = (0, 0)

    with VideoIngestPipeline(source=args.source, config_path=args.config) as pipe:
        print(f"VA-API aktywne: {pipe.uses_vaapi}")
        print(f"Potok GStreamer: {pipe.pipeline_description}")

        for packet in pipe:
            total_frames += 1
            resolution = (packet.width, packet.height)
            if first_ts is None:
                first_ts = packet.timestamp_ms
            last_ts = packet.timestamp_ms
            if packet.fps > 0:
                fps_samples.append(packet.fps)

            if total_frames % 30 == 0:
                print(
                    f"frame_id={packet.frame_id:4d} | ts={packet.timestamp_ms:8.2f} ms | "
                    f"fps={packet.fps:6.2f} | shape={packet.frame.shape}"
                )

            if args.max_frames > 0 and total_frames >= args.max_frames:
                break

    avg_fps = sum(fps_samples) / len(fps_samples) if fps_samples else 0.0
    print(
        f"\n[DONE] Klatki: {total_frames} | Rozdzielczość: {resolution[0]}x{resolution[1]} | "
        f"PTS: {first_ts} -> {last_ts} ms | Średni FPS: {avg_fps:.2f}"
    )


if __name__ == "__main__":
    main()
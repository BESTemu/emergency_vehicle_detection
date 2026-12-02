from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple
import cv2
import numpy as np

from src.contracts.schemas import BBox2D, FramePacket, VehicleState

_DILATE = np.ones((5, 5), dtype=np.uint8)


@dataclass
class _TrackMem:
    samples: Deque[Tuple[float, float, float, float]] = field(default_factory=deque)  # (ts_ms, blue, red, flicker)
    prev_grid: Optional[np.ndarray] = None
    hits: Deque[bool] = field(default_factory=lambda: deque(maxlen=4))
    latched: bool = False
    last_trig_ms: float = -1.0
    last_seen_ms: float = 0.0
    first_flash_ms: Optional[float] = None
    ttal_ms: Optional[float] = None
    last_vehicle: Optional[VehicleState] = None
    missing_frames: int = 0


def _top_mean(arr: np.ndarray, frac: float = 0.08, k_min: int = 4, k_max: int = 24) -> float:
    flat = arr.ravel()
    n = flat.size
    if n == 0:
        return 0.0
    k = min(n, max(k_min, min(k_max, int(round(n * frac)))))
    return float(np.mean(flat if k == n else np.partition(flat, n - k)[n - k :]))


def _blue_red_maps(roi: np.ndarray, strict: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Simple emissive blue/red intensity maps in [0..1], rejecting amber, dark paint, and sky."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    b, g, r = roi[:, :, 0].astype(np.float32), roi[:, :, 1].astype(np.float32), roi[:, :, 2].astype(np.float32)
    vf, sf = v.astype(np.float32), s.astype(np.float32)

    b_exc = np.clip(b - np.maximum(r, g), 0.0, 255.0)
    b_hue = (h >= 95) & (h <= 138)
    if strict:
        # Without RF-DETR lightbar: require genuine bright saturated electric-blue LED
        b_map = np.where(b_hue & (v >= 215) & (s >= 115) & (b_exc >= 65.0), np.clip((vf - 205.0) / 50.0, 0.0, 1.0) * np.clip((b_exc - 55.0) / 80.0, 0.0, 1.0), 0.0)
    else:
        # Inside RF-DETR confirmed lightbar: catches daylight LEDs & overcast beacons, rejects painted blue signs (<190)
        b_map = np.where(b_hue & (v >= 190) & (s >= 35) & (b_exc >= 22.0), np.clip((vf - 185.0) / 65.0, 0.0, 1.0) * np.clip((sf - 28.0) / 60.0, 0.0, 1.0) * np.clip((b_exc - 18.0) / 45.0, 0.0, 1.0), 0.0)

    r_exc = np.clip(r - np.maximum(g, b), 0.0, 255.0)
    if strict:
        r_hue = (h <= 8) | (h >= 172)
        r_map = np.where(r_hue & (v >= 200) & (s >= 130) & (r_exc >= 70.0), np.clip((vf - 190.0) / 60.0, 0.0, 1.0) * np.clip((r_exc - 60.0) / 90.0, 0.0, 1.0), 0.0)
    else:
        # Inside RF-DETR confirmed lightbar: catches daylight red/white LEDs (e.g. ambulances), rejects amber & dark paint
        r_hue = (h <= 10) | (h >= 170)
        r_map = np.where(
            r_hue & (v >= 195) & (s >= 75) & (r_exc >= 42.0),
            np.clip((vf - 185.0) / 65.0, 0.0, 1.0)
            * np.clip((sf - 65.0) / 70.0, 0.0, 1.0)
            * np.clip((r_exc - 35.0) / 65.0, 0.0, 1.0),
            0.0,
        )

    # Boost clipped white-hot LED cores only when touching bright blue/red LED pixels
    white = (v >= 235) & (s <= 70)
    if np.any(white):
        bs = (b_map > 0.25) & (b >= 225.0) & (b_exc >= 32.0)
        if int(np.count_nonzero(bs)) >= 2:
            b_map = np.where(white & (cv2.dilate(bs.astype(np.uint8), _DILATE) > 0), np.maximum(b_map, 0.95), b_map)
        rs = (r_map > 0.25) & (r >= 225.0) & (r_exc >= (90.0 if strict else 55.0))
        if int(np.count_nonzero(rs)) >= 2:
            r_map = np.where(white & (cv2.dilate(rs.astype(np.uint8), _DILATE) > 0), np.maximum(r_map, 0.95), r_map)

    return b_map.astype(np.float32), r_map.astype(np.float32)


def _is_pulsing(vals: np.ndarray, min_peak: float, min_span: float, min_flips: int) -> bool:
    hi, lo = float(np.percentile(vals, 95.0)), float(np.percentile(vals, 10.0))
    span = hi - lo
    if hi < min_peak or span < min_span or (span / (hi + 0.05)) < 0.28:
        return False
    mid = lo + 0.50 * span
    duty = float(np.mean(vals >= mid))
    if duty > 0.82 or duty < 0.05:
        return False
    hi_th, lo_th = lo + 0.65 * span, lo + 0.35 * span
    high, rises, falls = bool(vals[0] >= hi_th), 0, 0
    for x in vals[1:]:
        if not high and x >= hi_th:
            high, rises = True, rises + 1
        elif high and x <= lo_th:
            high, falls = False, falls + 1
    return (rises + falls) >= min_flips and rises >= 1 and falls >= 1


class StrobeDetector:
    """
    Simple, transparent emergency-light verifier:
      1. Extracts sky-compensated blue/red light intensity + spatial flicker inside lightbar_box_2d.
      2. Classifies emergency if the lightbar pulses ON/OFF OR exhibits multi-LED chasing flicker.
      3. Applies 2-frame debounce, 1.8 s hold latch, TTAL tracking, and 5-frame anti-blink coasting.
    """

    def __init__(self, cfg: dict) -> None:
        self.win_ms = float(cfg.get("window_sec", 1.2)) * 1000.0
        self.confirm = int(cfg.get("confirm_frames", 2))
        self.hold_ms = float(cfg.get("hold_sec", 1.8)) * 1000.0
        self.coast_frames = int(cfg.get("coast_frames", 5))
        self._mem: Dict[int, _TrackMem] = {}

    def reset(self) -> None:
        self._mem.clear()

    def _measure(self, frame: np.ndarray, box: BBox2D, in_lb: bool, mem: _TrackMem) -> Tuple[float, float, float, Optional[BBox2D]]:
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = map(int, box)
        if in_lb:
            px, py = max(1, (x2 - x1) // 8), max(1, (y2 - y1) // 8)
            x1, y1, x2, y2 = x1 - px, y1 - py, x2 + px, y2 + py
        x1, y1, x2, y2 = max(0, min(fw, x1)), max(0, min(fh, y1)), max(0, min(fw, x2)), max(0, min(fh, y2))
        if (x2 - x1) < 4 or (y2 - y1) < 3:
            return 0.0, 0.0, 0.0, None

        b_map, r_map = _blue_red_maps(frame[y1:y2, x1:x2], strict=not in_lb)

        # Subtract sky strip directly above the ROI so blue sky + tree shadows never trigger
        bg_y1 = max(0, y1 - max(6, y2 - y1))
        if (y1 - bg_y1) >= 3 and np.max(b_map) > 0.05:
            sky_b, _ = _blue_red_maps(frame[bg_y1:y1, x1:x2], strict=not in_lb)
            sky_ref = float(np.percentile(sky_b, 80.0))
            if sky_ref > 0.02:
                b_map = np.clip(b_map - (0.35 if in_lb else 0.70) * sky_ref, 0.0, 1.0)

        # Reject uniform painted car roofs / billboards (>45% solid blue/red fill)
        tot = float(max(1, b_map.size))
        if float(np.count_nonzero(b_map >= 0.25)) / tot > (0.45 if in_lb else 0.30):
            b_map.fill(0.0)
        if float(np.count_nonzero(r_map >= 0.25)) / tot > (0.45 if in_lb else 0.30):
            r_map.fill(0.0)

        blue, red = _top_mean(b_map), _top_mean(r_map)
        comb = np.maximum(b_map, r_map)

        flicker = 0.0
        if in_lb:
            grid = cv2.resize(comb, (16, 8), interpolation=cv2.INTER_AREA)
            if mem.prev_grid is not None:
                flicker = float(np.percentile(np.abs(grid - mem.prev_grid), 95.0))
            mem.prev_grid = grid

        hotspot: Optional[BBox2D] = None
        if not in_lb and blue >= 0.35:
            ys, xs = np.where(b_map >= max(0.25, float(np.max(b_map)) * 0.55))
            if xs.size >= 3:
                hotspot = (max(x1, x1 + int(xs.min()) - 2), max(y1, y1 + int(ys.min()) - 2), min(x2, x1 + int(xs.max()) + 3), min(y2, y1 + int(ys.max()) + 3))
        return blue, red, flicker, hotspot

    def _is_active_strobe(self, mem: _TrackMem, in_lb: bool, vw: int, vh: int) -> bool:
        if len(mem.samples) < 6 or (mem.samples[-1][0] - mem.samples[0][0]) < 300.0:
            return False
        b = np.fromiter((s[1] for s in mem.samples), dtype=np.float32)
        r = np.fromiter((s[2] for s in mem.samples), dtype=np.float32)
        fl = np.fromiter((s[3] for s in mem.samples), dtype=np.float32)

        if not in_lb:
            # Trust RF-DETR on large close-up vehicles; fallback ONLY on small distant vehicles (<100x80 px)
            if vw >= 100 and vh >= 80:
                return False
            return _is_pulsing(b, min_peak=0.45, min_span=0.30, min_flips=3)

        # Inside RF-DETR confirmed lightbar:
        # 1) Blue or blue/red ON-OFF pulsing (handles ambulances, wig-wags, slow overcast rotating beacons)
        if _is_pulsing(b, min_peak=0.22, min_span=0.14, min_flips=2):
            return True
        if float(np.max(b)) >= 0.22 and _is_pulsing(r, min_peak=0.25, min_span=0.18, min_flips=2):
            return True
        # 2) Multi-LED chasing lightbar (stays bright blue while different LED modules flash in sequence)
        if float(np.max(b)) >= 0.45 and int(np.count_nonzero(fl >= 0.08)) >= 4 and float(np.mean(fl)) >= 0.045:
            return True
        # 3) Pure red / red-white strobe inside confirmed lightbar (e.g. ambulances)
        return _is_pulsing(r, min_peak=0.35, min_span=0.22, min_flips=2)

    def process_packet(self, packet: FramePacket) -> None:
        if packet.frame is None:
            return
        ts = packet.timestamp_ms
        seen_tids = set()

        for v in packet.vehicles:
            if v.track_id is None:
                v.is_emergency = False
                continue
            seen_tids.add(v.track_id)
            mem = self._mem.setdefault(v.track_id, _TrackMem(last_seen_ms=ts))
            mem.last_seen_ms, mem.missing_frames = ts, 0

            in_lb = bool(v.has_lightbar and v.lightbar_box_2d)
            roi = v.lightbar_box_2d if in_lb else (v.analysis_roi or v.box_2d)
            blue, red, flicker, hotspot = self._measure(packet.frame, roi, in_lb, mem)
            v.signal_value = max(blue, red)
            if hotspot is not None:
                v.analysis_roi = hotspot

            if mem.samples and ts <= mem.samples[-1][0]:
                ts_s = mem.samples[-1][0] + 1.0
            else:
                ts_s = ts
            mem.samples.append((ts_s, blue, red, flicker))
            while mem.samples and mem.samples[0][0] < (ts_s - self.win_ms):
                mem.samples.popleft()

            if mem.first_flash_ms is None and v.signal_value >= 0.22:
                mem.first_flash_ms = ts

            vx1, vy1, vx2, vy2 = v.box_2d
            raw_em = self._is_active_strobe(mem, in_lb, vx2 - vx1, vy2 - vy1)
            mem.hits.append(raw_em)
            if mem.latched:
                if raw_em:
                    mem.last_trig_ms = ts
                elif (ts - mem.last_trig_ms) > self.hold_ms:
                    mem.latched = False
                    mem.hits.clear()
            elif sum(mem.hits) >= self.confirm:
                mem.latched = True
                mem.last_trig_ms = ts
                if mem.ttal_ms is None:
                    mem.ttal_ms = max(0.0, ts - (mem.first_flash_ms if mem.first_flash_ms is not None else ts))

            v.is_emergency = mem.latched
            v.ttal_ms = mem.ttal_ms if mem.latched else None
            if mem.latched and v.lightbar_box_2d is None and v.analysis_roi is not None:
                v.lightbar_box_2d = v.analysis_roi
            if mem.latched:
                mem.last_vehicle = v

        # Anti-blink coasting: keep confirmed emergency vehicle across 1-5 frame YOLO misses (e.g. poles)
        for tid in list(self._mem.keys()):
            mem = self._mem[tid]
            if (ts - mem.last_seen_ms) > 5000.0:
                del self._mem[tid]
                continue
            if tid not in seen_tids and mem.latched and mem.last_vehicle is not None:
                mem.missing_frames += 1
                if mem.missing_frames <= self.coast_frames and (ts - mem.last_trig_ms) <= self.hold_ms:
                    packet.vehicles.append(mem.last_vehicle)

        packet.update_emergency_status()

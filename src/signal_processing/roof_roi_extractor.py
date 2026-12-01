from typing import Dict, Tuple

import cv2
import numpy as np

from src.contracts.schemas import BBox2D, FramePacket


class RoofRoiExtractor:
    """
    Color-agnostic lightbar strobe feature extractor operating inside RF-DETR's `lightbar_box_2d`.
    Uses max-channel luminance V = max(B, G, R) (equally sensitive to blue, red, amber, and
    white-clipped/bloomed LEDs) to compute:
      - peak_luminance: 95th percentile brightness in the lightbar ROI
      - lr_asymmetry: signed difference between left and right halves (catches alternating LEDs)
      - temporal_flicker: 95th percentile of frame-to-frame |V_t - V_{t-1}| (catches all flashes)
    """

    def __init__(
        self,
        patch_size: Tuple[int, int] = (32, 16),
        percentile: float = 95.0,
        max_prev_gap_ms: float = 500.0,
        stale_track_sec: float = 5.0,
        require_lightbar_detection: bool = True,
    ) -> None:
        self.patch_w, self.patch_h = patch_size
        self.percentile = percentile
        self.max_prev_gap_ms = max_prev_gap_ms
        self.stale_track_ms = stale_track_sec * 1000.0
        self.require_lightbar_detection = require_lightbar_detection
        # track_id -> (timestamp_ms, smoothed V patch float32 [H, W])
        self._prev_patches: Dict[int, Tuple[float, np.ndarray]] = {}

    def _prune_stale_tracks(self, current_ts_ms: float) -> None:
        expired = [
            tid
            for tid, (ts_ms, _) in self._prev_patches.items()
            if (current_ts_ms - ts_ms) > self.stale_track_ms or current_ts_ms < ts_ms
        ]
        for tid in expired:
            del self._prev_patches[tid]

    def _extract_v_patch(self, frame_bgr: np.ndarray, roi_box: BBox2D) -> np.ndarray | None:
        if frame_bgr is None or roi_box is None:
            return None

        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w, int(roi_box[0])))
        y1 = max(0, min(h, int(roi_box[1])))
        x2 = max(0, min(w, int(roi_box[2])))
        y2 = max(0, min(h, int(roi_box[3])))

        if (x2 - x1) < 2 or (y2 - y1) < 2:
            return None

        roi_bgr = frame_bgr[y1:y2, x1:x2]
        # V = max(B, G, R): full sensitivity for blue, red, amber, and overexposed white blooming
        roi_v = np.max(roi_bgr, axis=2)
        patch = cv2.resize(roi_v, (self.patch_w, self.patch_h), interpolation=cv2.INTER_LINEAR)
        patch_f = patch.astype(np.float32)
        # Mild blur suppresses 1-px bbox edge jitter while keeping LED flash blobs intact
        return cv2.GaussianBlur(patch_f, (3, 3), 0)

    def extract_features(
        self,
        frame_bgr: np.ndarray,
        roi_box: BBox2D,
        track_id: int | None = None,
        timestamp_ms: float = 0.0,
    ) -> Tuple[float, float, float, float]:
        """
        Returns (signal_value, peak_luminance, lr_asymmetry, temporal_flicker).
        """
        patch_v = self._extract_v_patch(frame_bgr, roi_box)
        if patch_v is None:
            return 0.0, 0.0, 0.0, 0.0

        peak_v = float(np.percentile(patch_v, self.percentile))

        mid = self.patch_w // 2
        left_p90 = float(np.percentile(patch_v[:, :mid], 90.0))
        right_p90 = float(np.percentile(patch_v[:, mid:], 90.0))
        lr_asym = left_p90 - right_p90

        flicker_v = 0.0
        if track_id is not None:
            prev = self._prev_patches.get(track_id)
            if prev is not None:
                prev_ts, prev_patch = prev
                if 0.0 < (timestamp_ms - prev_ts) <= self.max_prev_gap_ms:
                    diff = np.abs(patch_v - prev_patch)
                    flicker_v = float(np.percentile(diff, self.percentile))
            self._prev_patches[track_id] = (timestamp_ms, patch_v)

        signal_val = float(np.clip(max(flicker_v, abs(lr_asym)), 0.0, 255.0))
        return signal_val, peak_v, lr_asym, flicker_v

    def extract_signal(self, frame_bgr: np.ndarray, roi_box: BBox2D) -> float:
        """Backwards-compatible scalar helper returning signal value in [0.0, 255.0]."""
        sig, _, _, _ = self.extract_features(frame_bgr, roi_box)
        return sig

    def process_packet(self, packet: FramePacket) -> FramePacket:
        """
        Updates color-agnostic strobe features for vehicles with detected lightbars.
        """
        if packet.frame is None:
            return packet

        self._prune_stale_tracks(packet.timestamp_ms)

        for vehicle in packet.vehicles:
            has_lightbar = (
                vehicle.lightbar_box_2d is not None
                and (vehicle.lightbar_confidence or 0.0) > 0.0
            )
            if self.require_lightbar_detection and not has_lightbar:
                vehicle.signal_value = 0.0
                vehicle.peak_luminance = 0.0
                vehicle.lr_asymmetry = 0.0
                vehicle.temporal_flicker = 0.0
                continue

            target_box = vehicle.lightbar_box_2d or vehicle.box_2d
            sig, peak_v, lr_asym, flicker_v = self.extract_features(
                frame_bgr=packet.frame,
                roi_box=target_box,
                track_id=vehicle.track_id,
                timestamp_ms=packet.timestamp_ms,
            )
            vehicle.signal_value = sig
            vehicle.peak_luminance = peak_v
            vehicle.lr_asymmetry = lr_asym
            vehicle.temporal_flicker = flicker_v

        return packet

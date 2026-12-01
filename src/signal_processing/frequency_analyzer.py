from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Tuple

import numpy as np

from src.contracts.schemas import FramePacket


@dataclass
class TrackSignalBuffer:
    """Stores per-track time-series samples (timestamp_ms, peak_v, lr_asym, flicker_v)."""

    samples: Deque[Tuple[float, float, float, float]]
    last_seen_ms: float


class FrequencyAnalyzer:
    """
    Color-agnostic strobe detector operating on per-track lightbar time-series:
      1. Peak luminance oscillation (simultaneous flash / single beacon)
      2. Left-vs-right half luminance asymmetry (alternating LED lightbars)
      3. Frame-to-frame temporal flicker spikes (rapid / double-flash LED strobes)

    Requires bright active peaks (`min_peak_luminance`) so unlit/inactive lightbars stay False.
    """

    def __init__(
        self,
        window_sec: float = 1.6,
        min_window_sec: float = 0.50,
        resample_hz: float = 50.0,
        freq_min_hz: float = 1.5,
        freq_max_hz: float = 7.5,
        min_peak_luminance: float = 145.0,
        min_oscillation_span: float = 35.0,
        min_lr_span: float = 45.0,
        min_spectral_ratio: float = 0.25,
        schmitt_high_ratio: float = 0.70,
        schmitt_low_ratio: float = 0.30,
        min_schmitt_cycles: int = 2,
        flicker_spike_thresh: float = 38.0,
        flicker_margin_over_median: float = 22.0,
        min_flicker_pulses: int = 3,
        stale_track_sec: float = 5.0,
    ) -> None:
        self.window_ms = window_sec * 1000.0
        self.min_window_ms = min_window_sec * 1000.0
        self.resample_hz = resample_hz
        self.freq_min_hz = freq_min_hz
        self.freq_max_hz = freq_max_hz
        self.min_peak_luminance = min_peak_luminance
        self.min_oscillation_span = min_oscillation_span
        self.min_lr_span = min_lr_span
        self.min_spectral_ratio = min_spectral_ratio
        self.schmitt_high_ratio = schmitt_high_ratio
        self.schmitt_low_ratio = schmitt_low_ratio
        self.min_schmitt_cycles = min_schmitt_cycles
        self.flicker_spike_thresh = flicker_spike_thresh
        self.flicker_margin_over_median = flicker_margin_over_median
        self.min_flicker_pulses = min_flicker_pulses
        self.stale_track_ms = stale_track_sec * 1000.0

        self._buffers: Dict[int, TrackSignalBuffer] = {}

    def _prune_stale_tracks(self, current_ts_ms: float) -> None:
        expired_ids = [
            tid
            for tid, buf in self._buffers.items()
            if (current_ts_ms - buf.last_seen_ms) > self.stale_track_ms
            or current_ts_ms < buf.last_seen_ms
        ]
        for tid in expired_ids:
            del self._buffers[tid]

    def _check_fft_periodicity(self, t_sec: np.ndarray, values: np.ndarray) -> Tuple[bool, float]:
        duration_sec = float(t_sec[-1] - t_sec[0])
        num_uniform = int(np.floor(duration_sec * self.resample_hz)) + 1
        if num_uniform < 16:
            return False, 0.0

        uniform_t = np.linspace(t_sec[0], t_sec[-1], num_uniform)
        uniform_x = np.interp(uniform_t, t_sec, values)

        ac_signal = uniform_x - np.mean(uniform_x)
        if float(np.std(ac_signal)) < 6.0:
            return False, 0.0

        windowed = ac_signal * np.hanning(num_uniform)
        fft_mag = np.abs(np.fft.rfft(windowed)) ** 2
        freqs = np.fft.rfftfreq(num_uniform, d=1.0 / self.resample_hz)

        total_ac_power = float(np.sum(fft_mag[1:]))
        if total_ac_power <= 1e-6:
            return False, 0.0

        band_mask = (freqs >= self.freq_min_hz) & (freqs <= self.freq_max_hz)
        if not np.any(band_mask):
            return False, 0.0

        band_power = float(np.sum(fft_mag[band_mask]))
        spectral_ratio = band_power / total_ac_power

        band_freqs = freqs[band_mask]
        band_mags = fft_mag[band_mask]
        dominant_freq = float(band_freqs[int(np.argmax(band_mags))])

        return (spectral_ratio >= self.min_spectral_ratio), dominant_freq

    def _check_schmitt_trigger(
        self, t_sec: np.ndarray, values: np.ndarray, min_span: float
    ) -> Tuple[bool, float]:
        v_min = float(np.min(values))
        v_max = float(np.max(values))
        span = v_max - v_min
        if span < min_span:
            return False, 0.0

        norm = (values - v_min) / span
        state_high = False
        rising_edges = 0

        for val in norm:
            if not state_high and val >= self.schmitt_high_ratio:
                state_high = True
                rising_edges += 1
            elif state_high and val <= self.schmitt_low_ratio:
                state_high = False

        if rising_edges < self.min_schmitt_cycles:
            return False, 0.0

        duration_sec = max(1e-3, float(t_sec[-1] - t_sec[0]))
        est_freq_hz = rising_edges / duration_sec
        return (self.freq_min_hz * 0.8 <= est_freq_hz <= self.freq_max_hz * 1.2), est_freq_hz

    def _check_flicker_pulses(self, t_sec: np.ndarray, flicker_arr: np.ndarray) -> Tuple[bool, float]:
        """Detects repeated sharp frame-to-frame flash transitions (robust to double-flash LEDs)."""
        baseline = float(np.median(flicker_arr))
        high_thr = max(self.flicker_spike_thresh, baseline + self.flicker_margin_over_median)
        low_thr = max(15.0, baseline + self.flicker_margin_over_median * 0.35)

        if float(np.max(flicker_arr)) < high_thr:
            return False, 0.0

        in_pulse = False
        pulses = 0
        for val in flicker_arr:
            if not in_pulse and val >= high_thr:
                in_pulse = True
                pulses += 1
            elif in_pulse and val <= low_thr:
                in_pulse = False

        if pulses < self.min_flicker_pulses:
            return False, 0.0

        duration_sec = max(1e-3, float(t_sec[-1] - t_sec[0]))
        # Each full flash produces ~2 transitions (ON edge + OFF edge)
        est_freq_hz = (pulses / 2.0) / duration_sec
        return (1.0 <= est_freq_hz <= 9.0), est_freq_hz

    def evaluate_track(
        self,
        track_id: int,
        timestamp_ms: float,
        peak_luminance: float,
        lr_asymmetry: float = 0.0,
        temporal_flicker: float = 0.0,
    ) -> Tuple[bool, float]:
        if track_id not in self._buffers:
            self._buffers[track_id] = TrackSignalBuffer(samples=deque(), last_seen_ms=timestamp_ms)

        buf = self._buffers[track_id]
        buf.last_seen_ms = timestamp_ms

        if buf.samples and timestamp_ms <= buf.samples[-1][0]:
            timestamp_ms = buf.samples[-1][0] + 1.0

        buf.samples.append(
            (timestamp_ms, float(peak_luminance), float(lr_asymmetry), float(temporal_flicker))
        )

        cutoff_ms = timestamp_ms - self.window_ms
        while buf.samples and buf.samples[0][0] < cutoff_ms:
            buf.samples.popleft()

        if len(buf.samples) < 6:
            return False, 0.0

        duration_ms = buf.samples[-1][0] - buf.samples[0][0]
        if duration_ms < self.min_window_ms:
            return False, 0.0

        arr = np.array(buf.samples, dtype=np.float64)
        t_arr = arr[:, 0] / 1000.0
        peak_arr = arr[:, 1].astype(np.float32)
        lr_arr = arr[:, 2].astype(np.float32)
        flicker_arr = arr[:, 3].astype(np.float32)

        # Reject dark / unlit lightbars
        if float(np.max(peak_arr)) < self.min_peak_luminance:
            return False, 0.0

        # 1. Simultaneous / single-beacon luminance oscillation
        peak_fft_ok, peak_freq = self._check_fft_periodicity(t_arr, peak_arr)
        peak_schmitt_ok, peak_s_freq = self._check_schmitt_trigger(
            t_arr, peak_arr, self.min_oscillation_span
        )
        if peak_fft_ok and peak_schmitt_ok:
            return True, peak_freq or peak_s_freq

        # 2. Alternating left/right LED lightbar asymmetry
        lr_fft_ok, lr_freq = self._check_fft_periodicity(t_arr, lr_arr)
        lr_schmitt_ok, lr_s_freq = self._check_schmitt_trigger(t_arr, lr_arr, self.min_lr_span)
        if lr_fft_ok and lr_schmitt_ok:
            return True, lr_freq or lr_s_freq

        # 3. Sharp temporal frame-to-frame flicker transitions (double-flash / fast LED strobes)
        flicker_ok, flicker_freq = self._check_flicker_pulses(t_arr, flicker_arr)
        if flicker_ok:
            return True, flicker_freq

        return False, peak_freq or lr_freq

    def process_packet(self, packet: FramePacket) -> FramePacket:
        self._prune_stale_tracks(packet.timestamp_ms)

        for vehicle in packet.vehicles:
            if vehicle.track_id is None:
                continue

            # Only analyze vehicles where RF-DETR detected a lightbar
            if (vehicle.lightbar_confidence or 0.0) <= 0.0:
                vehicle.is_emergency = False
                vehicle.dominant_freq_hz = 0.0
                continue

            is_strobing, dom_freq = self.evaluate_track(
                track_id=vehicle.track_id,
                timestamp_ms=packet.timestamp_ms,
                peak_luminance=vehicle.peak_luminance,
                lr_asymmetry=vehicle.lr_asymmetry,
                temporal_flicker=vehicle.temporal_flicker,
            )
            vehicle.is_emergency = is_strobing
            vehicle.dominant_freq_hz = dom_freq

        return packet

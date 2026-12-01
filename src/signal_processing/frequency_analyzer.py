from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Tuple
import numpy as np

from contracts.schemas import FramePacket


@dataclass
class TrackSignalBuffer:
    """Stores time-series samples (timestamp_ms, signal_value) for a single track_id."""
    samples: Deque[Tuple[float, float]]
    last_seen_ms: float


class FrequencyAnalyzer:
    """
    Analyzes per-track 1D light intensity time-series x(t) to detect emergency strobe
    periodicity in the 2-4 Hz band (with margin 1.8-5.5 Hz).
    Combines uniform resampling + Hann-windowed FFT with a Schmitt Trigger cycle counter
    for robustness against Variable Frame Rate (VFR) streams.

    window_sec -> Sliding analysis window in seconds (1.5 - 2.0s)
    min_window_sec -> Minimum accumulated history before evaluating
    resample_hz -> Uniform resampling grid frequency for FFT
    freq_min_hz -> Lower bound of emergency strobe band
    freq_max_hz -> Upper bound of emergency strobe band
    min_signal_peak -> Minimum raw intensity [0..255] to reject background noise
    min_spectral_ratio -> Minimum band power ratio vs total AC spectral energy
    schmitt_high_ratio -> Upper hysteresis threshold (normalized [0..1])
    schmitt_low_ratio -> Lower hysteresis threshold (normalized [0..1])
    min_schmitt_cycles -> Minimum full flash cycles required in window
    stale_track_sec -> Purge inactive track buffers after this timeout
    """

    def __init__(
        self,
        window_sec: float = 1.75,            # Sliding analysis window in seconds (1.5 - 2.0s)
        min_window_sec: float = 0.85,        # Minimum accumulated history before evaluating
        resample_hz: float = 50.0,           # Uniform resampling grid frequency for FFT
        freq_min_hz: float = 1.8,            # Lower bound of emergency strobe band
        freq_max_hz: float = 5.5,            # Upper bound of emergency strobe band
        min_signal_peak: float = 35.0,       # Minimum raw intensity [0..255] to reject background noise
        min_spectral_ratio: float = 0.28,    # Minimum band power ratio vs total AC spectral energy
        schmitt_high_ratio: float = 0.70,    # Upper hysteresis threshold (normalized [0..1])
        schmitt_low_ratio: float = 0.30,     # Lower hysteresis threshold (normalized [0..1])
        min_schmitt_cycles: int = 3,         # Minimum full flash cycles required in window
        stale_track_sec: float = 5.0,        # Purge inactive track buffers after this timeout
    ) -> None:
        self.window_ms = window_sec * 1000.0
        self.min_window_ms = min_window_sec * 1000.0
        self.resample_hz = resample_hz
        self.freq_min_hz = freq_min_hz
        self.freq_max_hz = freq_max_hz
        self.min_signal_peak = min_signal_peak
        self.min_spectral_ratio = min_spectral_ratio
        self.schmitt_high_ratio = schmitt_high_ratio
        self.schmitt_low_ratio = schmitt_low_ratio
        self.min_schmitt_cycles = min_schmitt_cycles
        self.stale_track_ms = stale_track_sec * 1000.0

        self._buffers: Dict[int, TrackSignalBuffer] = {}

    def _prune_stale_tracks(self, current_ts_ms: float) -> None:
        """Removes buffers for tracks that have not been seen for `stale_track_ms`."""
        expired_ids = [
            tid
            for tid, buf in self._buffers.items()
            if (current_ts_ms - buf.last_seen_ms) > self.stale_track_ms
        ]
        for tid in expired_ids:
            del self._buffers[tid]

    def _check_fft_periodicity(self, t_sec: np.ndarray, values: np.ndarray) -> Tuple[bool, float]:
        """
        Resamples irregular VFR timestamps onto a uniform grid, applies a Hann window,
        and checks whether spectral power concentrates in [freq_min_hz, freq_max_hz].
        """
        duration_sec = t_sec[-1] - t_sec[0]
        num_uniform = int(np.floor(duration_sec * self.resample_hz)) + 1
        if num_uniform < 16:
            return False, 0.0

        uniform_t = np.linspace(t_sec[0], t_sec[-1], num_uniform)
        uniform_x = np.interp(uniform_t, t_sec, values)

        # Remove DC offset (static sunlight, streetlights, or constant reflections)
        ac_signal = uniform_x - np.mean(uniform_x)
        if np.std(ac_signal) < 5.0:
            return False, 0.0

        # Apply Hann window to suppress spectral leakage at window edges
        windowed = ac_signal * np.hanning(num_uniform)
        fft_mag = np.abs(np.fft.rfft(windowed)) ** 2
        freqs = np.fft.rfftfreq(num_uniform, d=1.0 / self.resample_hz)

        # Ignore DC bin (0 Hz)
        total_ac_power = float(np.sum(fft_mag[1:]))
        if total_ac_power <= 1e-6:
            return False, 0.0

        band_mask = (freqs >= self.freq_min_hz) & (freqs <= self.freq_max_hz)
        if not np.any(band_mask):
            return False, 0.0

        band_power = float(np.sum(fft_mag[band_mask]))
        spectral_ratio = band_power / total_ac_power

        # Find dominant frequency inside the emergency band
        band_freqs = freqs[band_mask]
        band_mags = fft_mag[band_mask]
        dominant_freq = float(band_freqs[int(np.argmax(band_mags))])

        is_periodic = spectral_ratio >= self.min_spectral_ratio
        return is_periodic, dominant_freq

    def _check_schmitt_trigger(self, t_sec: np.ndarray, values: np.ndarray) -> bool:
        """
        Counts full rising-and-falling flash cycles using hysteresis thresholds
        and verifies that the effective flash rate falls within [freq_min_hz, freq_max_hz].
        """
        v_min = float(np.min(values))
        v_max = float(np.max(values))
        span = v_max - v_min
        if span < (self.min_signal_peak * 0.5):
            return False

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
            return False

        duration_sec = max(1e-3, t_sec[-1] - t_sec[0])
        est_freq_hz = rising_edges / duration_sec
        return self.freq_min_hz <= est_freq_hz <= self.freq_max_hz

    def evaluate_track(self, track_id: int, timestamp_ms: float, signal_value: float) -> Tuple[bool, float]:
        """
        Appends a new sample for `track_id` and evaluates whether emergency strobing is active.

        Returns:
            (is_strobing_now, dominant_frequency_hz)
        """
        if track_id not in self._buffers:
            self._buffers[track_id] = TrackSignalBuffer(samples=deque(), last_seen_ms=timestamp_ms)

        buf = self._buffers[track_id]
        buf.last_seen_ms = timestamp_ms

        # Guard against non-monotonic timestamps on corrupted streams
        if buf.samples and timestamp_ms <= buf.samples[-1][0]:
            timestamp_ms = buf.samples[-1][0] + 1.0

        buf.samples.append((timestamp_ms, float(signal_value)))

        # Evict samples older than the sliding window
        cutoff_ms = timestamp_ms - self.window_ms
        while buf.samples and buf.samples[0][0] < cutoff_ms:
            buf.samples.popleft()

        if len(buf.samples) < 8:
            return False, 0.0

        duration_ms = buf.samples[-1][0] - buf.samples[0][0]
        if duration_ms < self.min_window_ms:
            return False, 0.0

        t_arr = np.array([s[0] for s in buf.samples], dtype=np.float64) / 1000.0
        v_arr = np.array([s[1] for s in buf.samples], dtype=np.float32)

        # Reject flat/dark tracks before running spectral math
        if float(np.max(v_arr)) < self.min_signal_peak:
            return False, 0.0

        fft_ok, dom_freq = self._check_fft_periodicity(t_arr, v_arr)
        schmitt_ok = self._check_schmitt_trigger(t_arr, v_arr)

        return (fft_ok or schmitt_ok), dom_freq

    def process_packet(self, packet: FramePacket) -> FramePacket:
        """
        Evaluates strobe periodicity for all tracked vehicles in the FramePacket.
        Sets instantaneous `is_emergency` and `dominant_freq_hz` before StateLatch smoothing.
        """
        self._prune_stale_tracks(packet.timestamp_ms)

        for vehicle in packet.vehicles:
            if vehicle.track_id is None:
                continue
            is_strobing, dom_freq = self.evaluate_track(
                track_id=vehicle.track_id,
                timestamp_ms=packet.timestamp_ms,
                signal_value=vehicle.signal_value,
            )
            vehicle.is_emergency = is_strobing
            if hasattr(vehicle, "dominant_freq_hz"):
                vehicle.dominant_freq_hz = dom_freq

        return packet
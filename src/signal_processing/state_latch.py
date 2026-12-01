from dataclasses import dataclass
from typing import Dict
from src.contracts.schemas import FramePacket


@dataclass
class LatchState:
    """Tracks the latched emergency status and last positive trigger timestamp for a vehicle."""
    is_latched: bool = False
    last_trigger_ms: float = -1.0
    last_seen_ms: float = -1.0


class StateLatch:
    """
    Holds `is_emergency = True` per `track_id` across dark inter-flash intervals
    and releases the latch only after `hold_duration_sec` of continuous inactivity.
    """

    def __init__(
        self,
        hold_duration_sec: float = 2.75,
        stale_track_sec: float = 5.0,
    ) -> None:
        self.hold_duration_ms = hold_duration_sec * 1000.0
        self.stale_track_ms = stale_track_sec * 1000.0
        self._states: Dict[int, LatchState] = {}

    def _prune_stale_tracks(self, current_ts_ms: float) -> None:
        """Removes latch state entries for tracks absent longer than `stale_track_ms`."""
        expired_ids = [
            tid
            for tid, st in self._states.items()
            if (current_ts_ms - st.last_seen_ms) > self.stale_track_ms
        ]
        for tid in expired_ids:
            del self._states[tid]

    def update_track(self, track_id: int, timestamp_ms: float, raw_is_emergency: bool) -> bool:
        """
        Updates the latched state for a single `track_id` using presentation timestamps (PTS).
        """
        if track_id not in self._states:
            self._states[track_id] = LatchState(last_seen_ms=timestamp_ms)

        state = self._states[track_id]
        state.last_seen_ms = timestamp_ms

        if raw_is_emergency:
            state.is_latched = True
            state.last_trigger_ms = timestamp_ms
        elif state.is_latched:
            elapsed_since_trigger = timestamp_ms - state.last_trigger_ms
            if elapsed_since_trigger > self.hold_duration_ms:
                state.is_latched = False

        return state.is_latched

    def process_packet(self, packet: FramePacket) -> FramePacket:
        """
        Applies temporal state latching to all vehicles in the FramePacket and updates
        the frame-level emergency flag.
        """
        self._prune_stale_tracks(packet.timestamp_ms)

        for vehicle in packet.vehicles:
            if vehicle.track_id is None:
                continue
            vehicle.is_emergency = self.update_track(
                track_id=vehicle.track_id,
                timestamp_ms=packet.timestamp_ms,
                raw_is_emergency=vehicle.is_emergency,
            )

        if hasattr(packet, "update_emergency_status"):
            packet.update_emergency_status()
        else:
            packet.emergency_active = any(v.is_emergency for v in packet.vehicles)

        return packet
import cv2
import numpy as np

from contracts.schemas import BBox2D, FramePacket


class RoofRoiExtractor:
    """
    Extracts a scalar emergency-light intensity signal x(t) from lightbar_box_2d
    using HSV and CIELAB (b* axis) color spaces and the 95th percentile
    (robust against single-pixel noise and nighttime blooming).
    """

    def __init__(
        self,
        percentile: float = 95.0,
        min_saturation: int = 80,
        min_value: int = 100,
        detect_red: bool = True,
    ) -> None:
        self.percentile = percentile
        self.min_saturation = min_saturation
        self.min_value = min_value
        self.detect_red = detect_red

    def extract_signal(self, frame_bgr: np.ndarray, roi_box: BBox2D) -> float:
        """
        Computes a single scalar signal value x(t) in range [0.0, 255.0] for the given ROI.
        """
        if frame_bgr is None or roi_box is None:
            return 0.0

        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w, int(roi_box[0])))
        y1 = max(0, min(h, int(roi_box[1])))
        x2 = max(0, min(w, int(roi_box[2])))
        y2 = max(0, min(h, int(roi_box[3])))

        if (x2 - x1) < 2 or (y2 - y1) < 2:
            return 0.0

        roi_bgr = frame_bgr[y1:y2, x1:x2]

        # 1. Convert to HSV (separates hue H and saturation S from brightness V)
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(roi_hsv)

        # Blue hue mask in OpenCV scale (Hue: 95..135)
        blue_mask = (
            (h_ch >= 95)
            & (h_ch <= 135)
            & (s_ch >= self.min_saturation)
            & (v_ch >= self.min_value)
        )

        # Optional red hue mask (Hue: 0..10 or 170..180)
        if self.detect_red:
            red_mask = (
                ((h_ch <= 10) | (h_ch >= 170))
                & (s_ch >= self.min_saturation)
                & (v_ch >= self.min_value)
            )
            color_mask = blue_mask | red_mask
        else:
            color_mask = blue_mask

        # 2. Convert to CIELAB — OpenCV b* axis: 128 is neutral gray, <128 shifts toward blue
        # Invert scale (128 - b*) so deeper blue yields higher positive values
        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
        b_star = roi_lab[:, :, 2].astype(np.float32)
        blue_chrominance = np.clip(128.0 - b_star, 0.0, 128.0) * 2.0  # Scaled to [0..255]

        # 3. Fuse HSV energy (geometric mean of S and V) with CIELAB b* chrominance
        hsv_energy = np.sqrt(s_ch.astype(np.float32) * v_ch.astype(np.float32))
        combined_map = np.maximum(hsv_energy, blue_chrominance)

        # Zero out pixels failing the hue/saturation gate (rejects white streetlights and sun glare)
        filtered_map = np.where(color_mask, combined_map, 0.0)

        # 4. Compute the 95th percentile across the lightbar crop
        signal_val = float(np.percentile(filtered_map, self.percentile))
        return signal_val

    def process_packet(self, packet: FramePacket) -> FramePacket:
        """
        Updates `signal_value` for all tracked vehicles in the FramePacket.
        """
        if packet.frame is None:
            return packet

        for vehicle in packet.vehicles:
            target_box = vehicle.lightbar_box_2d or vehicle.box_2d
            vehicle.signal_value = self.extract_signal(packet.frame, target_box)

        return packet
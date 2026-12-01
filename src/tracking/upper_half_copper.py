from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

from contracts.schemas import BBox2D, FramePacket


@dataclass
class RoofCropTask:
    """Represents a single upper-half vehicle crop prepared for RF-DETR inference."""
    vehicle_index: int
    track_id: Optional[int]
    crop_image: np.ndarray
    crop_box_global: BBox2D          # Crop coordinates in full-frame space [x1, y1, x2, y2]
    fallback_roof_box: BBox2D        # Fallback ROI (top 25-30% of roof + top margin)


class UpperHalfCropper:
    """
    Extracts the upper half of a vehicle bounding box (+10-15% top margin above the roof)
    for RF-DETR lightbar detection and maps the predicted lightbar_box_2d back to
    full-frame coordinates, with an automatic fallback to the upper roof band.
    """

    def __init__(
        self,
        top_margin_ratio: float = 0.15,      # +15% margin above the top edge of box_2d
        upper_half_ratio: float = 0.50,      # Top 50% of vehicle height for RF-DETR
        fallback_roof_ratio: float = 0.28,   # Fallback 28% roof height when RF-DETR finds nothing
        min_crop_size_px: int = 12,          # Minimum crop dimension in pixels
    ) -> None:
        self.top_margin_ratio = top_margin_ratio
        self.upper_half_ratio = upper_half_ratio
        self.fallback_roof_ratio = fallback_roof_ratio
        self.min_crop_size_px = min_crop_size_px

    def _compute_upper_box(self, box: BBox2D, frame_w: int, frame_h: int) -> BBox2D:
        """Computes clamped full-frame coordinates for the upper-half vehicle crop."""
        x1, y1, x2, y2 = box
        veh_h = max(1, y2 - y1)

        crop_x1 = max(0, int(x1))
        crop_x2 = min(frame_w, int(x2))
        crop_y1 = max(0, int(round(y1 - self.top_margin_ratio * veh_h)))
        crop_y2 = min(frame_h, int(round(y1 + self.upper_half_ratio * veh_h)))

        return (crop_x1, crop_y1, crop_x2, crop_y2)

    def _compute_fallback_box(self, box: BBox2D, frame_w: int, frame_h: int) -> BBox2D:
        """Computes fallback roof ROI (top 25-30% + margin) for HSV/FFT signal extraction."""
        x1, y1, x2, y2 = box
        veh_h = max(1, y2 - y1)

        fb_x1 = max(0, int(x1))
        fb_x2 = min(frame_w, int(x2))
        fb_y1 = max(0, int(round(y1 - self.top_margin_ratio * veh_h)))
        fb_y2 = min(frame_h, int(round(y1 + self.fallback_roof_ratio * veh_h)))

        return (fb_x1, fb_y1, fb_x2, fb_y2)

    def extract_crops(self, packet: FramePacket) -> List[RoofCropTask]:
        """
        Step 1 (pre-RF-DETR): Extracts upper-half crops for all vehicles in the current frame.
        """
        if packet.frame is None or not packet.vehicles:
            return []

        tasks: List[RoofCropTask] = []
        frame_h, frame_w = packet.frame.shape[:2]

        for idx, vehicle in enumerate(packet.vehicles):
            crop_box = self._compute_upper_box(vehicle.box_2d, frame_w, frame_h)
            fallback_box = self._compute_fallback_box(vehicle.box_2d, frame_w, frame_h)

            cx1, cy1, cx2, cy2 = crop_box
            if (cx2 - cx1) < self.min_crop_size_px or (cy2 - cy1) < self.min_crop_size_px:
                # Vehicle is too small for RF-DETR inference — assign fallback ROI directly
                vehicle.lightbar_box_2d = fallback_box
                vehicle.lightbar_confidence = 0.0
                continue

            # Zero-copy NumPy array slicing
            crop_img = packet.frame[cy1:cy2, cx1:cx2]
            tasks.append(
                RoofCropTask(
                    vehicle_index=idx,
                    track_id=vehicle.track_id,
                    crop_image=crop_img,
                    crop_box_global=crop_box,
                    fallback_roof_box=fallback_box,
                )
            )

        return tasks

    def map_predictions_to_frame(
        self,
        packet: FramePacket,
        tasks: List[RoofCropTask],
        rfdetr_results: List[Optional[Tuple[BBox2D, float]]],
        rfdetr_input_size: Optional[Tuple[int, int]] = None,
    ) -> FramePacket:
        """
        Step 2 (post-RF-DETR): Maps local lightbar_box_2d predictions back to full-frame
        coordinates. Falls back to the upper roof band when RF-DETR returns no detection.

        Args:
            rfdetr_results: List aligned 1:1 with `tasks`, containing ((lx1, ly1, lx2, ly2), conf) or None.
            rfdetr_input_size: Optional (model_w, model_h) if predictions are in model tensor scale.
        """
        for task, detection in zip(tasks, rfdetr_results):
            vehicle = packet.vehicles[task.vehicle_index]
            cx1, cy1, cx2, cy2 = task.crop_box_global
            crop_w = max(1, cx2 - cx1)
            crop_h = max(1, cy2 - cy1)

            if detection is None:
                # Fallback to upper 25-30% roof ROI to maintain DSP continuity
                vehicle.lightbar_box_2d = task.fallback_roof_box
                vehicle.lightbar_confidence = 0.0
                continue

            (lx1, ly1, lx2, ly2), conf = detection

            # Optional rescaling from RF-DETR tensor dimensions to crop dimensions
            if rfdetr_input_size is not None:
                model_w, model_h = rfdetr_input_size
                scale_x = crop_w / max(1, model_w)
                scale_y = crop_h / max(1, model_h)
                lx1 *= scale_x
                lx2 *= scale_x
                ly1 *= scale_y
                ly2 *= scale_y

            # Translate local crop coordinates into full-frame coordinate space
            gx1 = max(0, min(packet.width, int(round(cx1 + lx1))))
            gy1 = max(0, min(packet.height, int(round(cy1 + ly1))))
            gx2 = max(0, min(packet.width, int(round(cx1 + lx2))))
            gy2 = max(0, min(packet.height, int(round(cy1 + ly2))))

            # Guard against degenerate boxes after rounding
            if gx2 <= gx1 or gy2 <= gy1:
                vehicle.lightbar_box_2d = task.fallback_roof_box
                vehicle.lightbar_confidence = 0.0
            else:
                vehicle.lightbar_box_2d = (gx1, gy1, gx2, gy2)
                vehicle.lightbar_confidence = float(conf)

        return packet


class DLStreamerUpperHalfHook:
    """
    Lightweight `gvapython` callback inserted into a GStreamer pipeline between:
    gvadetect (YOLO26) -> gvatrack -> [THIS HOOK] -> gvadetect (RF-DETR, inference-region=roi-list).
    Adjusts each vehicle ROI in-place to the upper 50% + 15% top margin so DL Streamer
    handles cropping on iGPU and maps lightbar_box_2d back to full-frame coordinates natively.
    """

    def __init__(self, top_margin_ratio: float = 0.15, upper_half_ratio: float = 0.50) -> None:
        self.top_margin_ratio = top_margin_ratio
        self.upper_half_ratio = upper_half_ratio

    def process_frame(self, frame) -> bool:
        video_info = frame.video_info()
        frame_w, frame_h = video_info.width, video_info.height

        for region in frame.regions():
            x, y, w, h = region.rect()
            new_y = max(0, int(round(y - self.top_margin_ratio * h)))
            bottom_y = min(frame_h, int(round(y + self.upper_half_ratio * h)))
            new_h = max(1, bottom_y - new_y)

            # Override ROI in-place for downstream gvadetect
            region.set_rect(x, new_y, w, new_h)

        return True
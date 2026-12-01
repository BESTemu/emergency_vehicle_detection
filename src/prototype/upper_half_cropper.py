
def crop_upper_half(image, bbox, margin=0.15):
    """
    Extract the upper 50% of a vehicle's bounding box
    with an additional margin above the roof.

    The ROI is intended for lightbar detection
    and emergency light analysis.

    Returns:
        roi: Cropped BGR image.
        roi_bbox: ROI coordinates in the original frame.
    """
    x1, y1, x2, y2 = bbox

    height = y2 - y1
    image_height, image_width = image.shape[:2]

    # Calculate ROI coordinates and clip them
    # to the original image boundaries.
    roi_x1 = max(0, x1)
    roi_x2 = min(image_width, x2)

    roi_y1 = max(0, y1 - int(height * margin))
    roi_y2 = min(image_height, y1 + int(height * 0.5))

    if roi_x1 >= roi_x2 or roi_y1 >= roi_y2:
        raise ValueError("Invalid ROI")

    roi_bbox = (roi_x1, roi_y1, roi_x2, roi_y2)

    # Create an independent copy of the cropped image.
    roi = image[roi_y1:roi_y2, roi_x1:roi_x2].copy()

    return roi, roi_bbox


def local_to_global(local_bbox, roi_bbox):
    """
    Convert bounding box coordinates from the cropped
    ROI coordinate system to the original frame.

    Intended for mapping RF-DETR lightbar detections
    back to the full video frame.
    """
    x1, y1, x2, y2 = local_bbox
    offset_x, offset_y = roi_bbox[:2]

    return (
        x1 + offset_x,
        y1 + offset_y,
        x2 + offset_x,
        y2 + offset_y
    )

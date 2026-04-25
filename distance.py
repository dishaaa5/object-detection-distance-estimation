from config import FOCAL_LENGTH_PX, REAL_HEIGHTS_M


def estimate_distance(label, bbox_height_px, focal_length_px=FOCAL_LENGTH_PX):
    """
    Estimate distance to object using pinhole camera model.

    Formula: Distance = (real_height_m x focal_length_px) / bbox_height_px

    Args:
        label          : object class name e.g. "cone", "stop sign"
        bbox_height_px : height of bounding box in pixels
        focal_length_px: camera focal length in pixels

    Returns:
        distance in metres, or None if object height is unknown
    """
    key = label.lower().strip()
    real_height = REAL_HEIGHTS_M.get(key)


    if real_height is None or bbox_height_px <= 0:
        return None

    distance = (real_height * focal_length_px) / bbox_height_px
    return round(distance, 2)


def format_label(label, distance_m):
    """
    Format the annotation text for drawing on image.

    Examples:
        "Cone, 1.5m"
        "Stop Sign, 3.2m"
        "Barrier"   ← if distance unknown
    """
    if distance_m is None:
        return label.title()
    return f"{label.title()}, {distance_m}m"
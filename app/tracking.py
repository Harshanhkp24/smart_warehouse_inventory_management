"""Geometry helpers for zone-aware object tracking."""

import cv2
import numpy as np


def parse_polygon(value, width, height):
    points = []
    for item in str(value or "").split(";"):
        x_text, y_text = item.split(",")
        x, y = float(x_text), float(y_text)
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("Normalized polygon coordinates must be between 0 and 1")
        points.append((round(x * width), round(y * height)))
    if len(points) < 3:
        raise ValueError("A zone needs at least three polygon points")
    return points


def zone_at_point(point, polygons):
    """Return the first configured zone containing an image-space point."""
    x, y = point
    for name, polygon in polygons:
        if cv2.pointPolygonTest(np.asarray(polygon, dtype="int32"), (x, y), False) >= 0:
            return name
    return None

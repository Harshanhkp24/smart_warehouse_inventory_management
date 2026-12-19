"""Video tracking and zone entry observations. These are not inventory adjustments."""

from datetime import datetime, timezone

import cv2
import numpy as np

from app.video_sources import inspect_video_source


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


def track_video(model, video_path, zones, camera_name, confidence=0.45, min_hits=3, quality_report=None):
    """Yield buffered zone-entry events after a track is observed repeatedly."""
    quality = quality_report or inspect_video_source(video_path)
    if quality["quality"] == "uncertain":
        raise ValueError(
            "Video quality is too uncertain for tracking. Improve focus, lighting, or resolution "
            f"and review manually. Sample flags: {', '.join(quality['flags']) or 'insufficient usable frames'}."
        )
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("Video could not be opened")
    fps = capture.get(cv2.CAP_PROP_FPS) or 0
    capture.release()

    tracks = {}
    active_zone = {}
    frame_index = 0
    for result in model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker="bytetrack.yaml",
        conf=confidence,
        verbose=False,
    ):
        frame_index += 1
        if result.boxes is None or result.boxes.id is None:
            continue
        boxes = result.boxes.xyxy.cpu().tolist()
        ids = result.boxes.id.int().cpu().tolist()
        confidences = result.boxes.conf.cpu().tolist()
        class_ids = result.boxes.cls.int().cpu().tolist()
        height, width = result.orig_shape
        zone_polygons = []
        for zone in zones:
            try:
                polygon = parse_polygon(zone.get("polygon_normalized"), width, height)
                zone_polygons.append((zone["zone_name"], polygon))
            except (ValueError, KeyError):
                continue
        for box, track_id, score, class_id in zip(boxes, ids, confidences, class_ids):
            if score < confidence:
                continue
            hits = tracks.get(track_id, 0) + 1
            tracks[track_id] = hits
            if hits < min_hits:
                continue
            center_x = round((box[0] + box[2]) / 2)
            center_y = round((box[1] + box[3]) / 2)
            observed_zone = next(
                (name for name, polygon in zone_polygons if cv2.pointPolygonTest(
                    np.array(polygon, dtype="int32"), (center_x, center_y), False
                ) >= 0),
                None,
            )
            previous_zone = active_zone.get(track_id)
            if observed_zone != previous_zone and observed_zone is not None:
                yield {
                    "observed_at": datetime.now(timezone.utc).isoformat(),
                    "video_frame": frame_index,
                    "video_seconds": round(frame_index / fps, 2) if fps else None,
                    "camera_name": camera_name,
                    "video_name": str(video_path),
                    "track_id": int(track_id),
                    "zone_name": observed_zone,
                    "previous_zone": previous_zone,
                    "class_name": result.names.get(int(class_id), str(class_id)),
                    "confidence": round(float(score), 3),
                    "source_quality": quality["quality"],
                    "quality_sampled_frames": quality["sampled_frames"],
                    "review_status": "needs_review",
                    "inventory_adjusted": False,
                }
            if observed_zone is None:
                active_zone.pop(track_id, None)
            else:
                active_zone[track_id] = observed_zone

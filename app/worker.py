"""Sequential video worker for quality-gated detection and zone-event review."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import os
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import cv2
import numpy as np

from app.tracking import parse_polygon, zone_at_point
from app.barcodes import read_inventory_barcodes
from app.video_sources import OpenCVVideoSource, assess_frame_quality


@dataclass
class ProcessingReport:
    events: list[dict] = field(default_factory=list)
    frames_processed: int = 0
    frames_skipped: int = 0
    quality_flags: dict[str, int] = field(default_factory=dict)
    uncertain_segments: list[dict] = field(default_factory=list)
    inventory_counts: list[dict] = field(default_factory=list)
    unknown_barcodes: list[dict] = field(default_factory=list)


def _frame_evidence(image, box, polygons, label, evidence_dir, identity):
    canvas = image.copy()
    for zone_name, polygon in polygons:
        cv2.polylines(canvas, [np.asarray(polygon, dtype="int32")], True, (255, 180, 0), 2)
        cv2.putText(canvas, zone_name, polygon[0], cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 180, 0), 2)
    x1, y1, x2, y2 = (round(float(value)) for value in box)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 220, 40), 3)
    cv2.putText(canvas, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 220, 40), 2)
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
    directory = Path(evidence_dir or os.getenv(
        "WAREHOUSE_EVIDENCE_DIR", Path(__file__).resolve().parents[1] / "data" / "evidence"
    ))
    directory.mkdir(parents=True, exist_ok=True)
    evidence_path = directory / f"{digest}.jpg"
    if not cv2.imwrite(str(evidence_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise OSError("Could not save the review evidence frame")
    return str(evidence_path)


def _display_source_name(source):
    parsed = urlparse(str(source))
    if parsed.scheme.lower() == "webcam":
        return f"Computer webcam {parsed.path or parsed.netloc}"
    if parsed.scheme.lower() in {"rtsp", "rtsps"}:
        return f"RTSP camera ({parsed.hostname or 'configured source'})"
    return Path(source).name


def process_video(model, source, zones, camera_name, confidence=0.45, min_hits=3,
                  evidence_dir=None, on_event: Callable[[dict], None] | None = None,
                  class_to_sku=None, max_seconds=None, barcode_to_sku=None,
                  barcode_frame_stride=5):
    """Process a video frame-by-frame; abstain on poor frames and retain event evidence."""
    if not 0 < confidence <= 1:
        raise ValueError("confidence must be greater than 0 and at most 1")
    if min_hits < 1:
        raise ValueError("min_hits must be at least one")

    report = ProcessingReport()
    class_to_sku = {str(key): str(value).strip() for key, value in (class_to_sku or {}).items() if str(value).strip()}
    barcode_to_sku = {str(key).strip(): str(value).strip() for key, value in (barcode_to_sku or {}).items() if str(key).strip() and str(value).strip()}
    if barcode_frame_stride < 1:
        raise ValueError("barcode_frame_stride must be at least one")
    barcode_frame_counts = {}
    unknown_barcodes = set()
    started_at = time.monotonic()
    consecutive_hits = {}
    active_zone = {}
    missed_frames = {}
    track_classes = {}
    in_uncertain_segment = False
    with OpenCVVideoSource(source) as video:
        for frame in video:
            if max_seconds is not None and time.monotonic() - started_at >= max_seconds:
                break
            report.frames_processed += 1
            quality = assess_frame_quality(frame.image)
            if not quality["usable"]:
                report.frames_skipped += 1
                for flag in quality["flags"]:
                    report.quality_flags[flag] = report.quality_flags.get(flag, 0) + 1
                if not in_uncertain_segment:
                    report.uncertain_segments.append({
                        "start_frame": frame.index,
                        "end_frame": frame.index,
                        "flags": list(quality["flags"]),
                    })
                    consecutive_hits.clear()
                    active_zone.clear()
                    missed_frames.clear()
                    # Do not let ByteTrack associate objects across untrusted footage.
                    if model is not None:
                        model.predictor = None
                    in_uncertain_segment = True
                else:
                    segment = report.uncertain_segments[-1]
                    segment["end_frame"] = frame.index
                    segment["flags"] = sorted(set(segment["flags"]) | set(quality["flags"]))
                continue

            in_uncertain_segment = False
            height, width = frame.image.shape[:2]
            polygons = []
            for zone in zones:
                try:
                    polygons.append((zone["zone_name"], parse_polygon(zone.get("polygon_normalized"), width, height)))
                except (ValueError, KeyError):
                    continue
            if barcode_to_sku and frame.index % barcode_frame_stride == 0:
                frame_counts, frame_unknown = read_inventory_barcodes(frame.image, polygons, barcode_to_sku)
                unknown_barcodes.update(frame_unknown)
                for key, count in frame_counts.items():
                    barcode_frame_counts[key] = max(barcode_frame_counts.get(key, 0), count)
            if model is None:
                continue
            results = model.track(
                source=frame.image,
                persist=True,
                tracker="bytetrack.yaml",
                conf=confidence,
                verbose=False,
            )
            result = results[0] if isinstance(results, (list, tuple)) else results
            if result.boxes is None or result.boxes.id is None:
                boxes, ids, scores, class_ids = [], [], [], []
            else:
                boxes = result.boxes.xyxy.cpu().tolist()
                ids = result.boxes.id.int().cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()
                class_ids = result.boxes.cls.int().cpu().tolist()
            seen_ids = set()
            for previous_id in missed_frames:
                missed_frames[previous_id] += 1
            for box, track_id, score, class_id in zip(boxes, ids, scores, class_ids):
                if score < confidence:
                    continue
                track_id = int(track_id)
                seen_ids.add(track_id)
                missed_frames[track_id] = 0
                track_classes[track_id] = str(result.names.get(int(class_id), str(class_id)))
                consecutive_hits[track_id] = consecutive_hits.get(track_id, 0) + 1
                if consecutive_hits[track_id] < min_hits:
                    continue

                center = (round((box[0] + box[2]) / 2), round((box[1] + box[3]) / 2))
                observed_zone = zone_at_point(center, polygons)
                previous_zone = active_zone.get(track_id)
                if observed_zone != previous_zone and observed_zone is not None:
                    class_name = result.names.get(int(class_id), str(class_id))
                    identity = f"{source}|{camera_name}|{frame.index}|{track_id}|{observed_zone}"
                    evidence_path = _frame_evidence(
                        frame.image, box, polygons,
                        f"{class_name} · track {track_id} · {score:.2f}", evidence_dir, identity,
                    )
                    event = {
                        "observed_at": datetime.now(timezone.utc).isoformat(),
                        "video_frame": frame.index,
                        "video_seconds": frame.seconds,
                        "camera_name": camera_name,
                        "video_name": _display_source_name(source),
                        "track_id": track_id,
                        "zone_name": observed_zone,
                        "previous_zone": previous_zone,
                        "class_name": class_name,
                        "confidence": round(float(score), 3),
                        "source_quality": "usable",
                        "frame_quality_flags": [],
                        "evidence_path": evidence_path,
                        "review_status": "needs_review",
                        "inventory_adjusted": False,
                    }
                    report.events.append(event)
                    if on_event is not None:
                        on_event(event)
                if observed_zone is None:
                    active_zone.pop(track_id, None)
                else:
                    active_zone[track_id] = observed_zone

            for stale_id in list(missed_frames):
                if missed_frames[stale_id] > 10:
                    missed_frames.pop(stale_id, None)
                    consecutive_hits.pop(stale_id, None)
                    active_zone.pop(stale_id, None)
                    track_classes.pop(stale_id, None)

    if class_to_sku:
        tallies = {}
        for track_id, zone_name in active_zone.items():
            if missed_frames.get(track_id, 0) > 0:
                continue
            class_name = track_classes.get(track_id, "")
            sku = class_to_sku.get(class_name)
            if sku:
                key = (sku, zone_name)
                tallies[key] = tallies.get(key, 0) + 1
        by_sku = {}
        for (sku, zone_name), quantity in tallies.items():
            if sku not in by_sku:
                by_sku[sku] = {"zone": zone_name, "quantity": 0, "largest_zone_count": 0}
            by_sku[sku]["quantity"] += quantity
            if quantity > by_sku[sku]["largest_zone_count"]:
                by_sku[sku]["zone"] = zone_name
                by_sku[sku]["largest_zone_count"] = quantity
        report.inventory_counts = []
        for sku, data in sorted(by_sku.items()):
            report.inventory_counts.append({
                "sku": sku,
                "observed_zone": data["zone"],
                "observed_quantity": data["quantity"],
                "source": f"Vision scan: {_display_source_name(source)}",
                "notes": "Manager-mapped object class; quality-gated tracked count.",
            })
    if barcode_frame_counts:
        barcode_skus = {sku for sku in barcode_to_sku.values()}
        class_rows = [row for row in report.inventory_counts if row["sku"] not in barcode_skus]
        barcode_rows = []
        by_sku = {}
        for (sku, zone_name), quantity in barcode_frame_counts.items():
            if sku not in by_sku:
                by_sku[sku] = {"zone": zone_name, "quantity": 0, "largest_zone_count": 0}
            by_sku[sku]["quantity"] += quantity
            if quantity > by_sku[sku]["largest_zone_count"]:
                by_sku[sku]["zone"] = zone_name
                by_sku[sku]["largest_zone_count"] = quantity
        for sku, data in sorted(by_sku.items()):
            barcode_rows.append({
                "sku": sku,
                "observed_zone": data["zone"],
                "observed_quantity": data["quantity"],
                "source": f"Barcode scan: {_display_source_name(source)}",
                "notes": "Distinct visible barcode labels counted within configured zones.",
            })
        report.inventory_counts = class_rows + barcode_rows
    report.unknown_barcodes = [
        {"barcode": value, "zone_name": zone}
        for value, zone in sorted(unknown_barcodes)
    ]

    return report

"""Video input adapters and conservative frame-quality checks.

The adapter owns decoding only. It does not store footage or change inventory.
"""

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoFrame:
    index: int
    seconds: float | None
    image: np.ndarray


class OpenCVVideoSource:
    """Read local video files or RTSP streams through one sequential interface."""

    def __init__(self, source: str | Path):
        self.source = str(source)
        parsed = urlparse(self.source)
        scheme = parsed.scheme.lower()
        if scheme == "webcam":
            camera_index = parsed.path or parsed.netloc
            if not camera_index.isdigit():
                raise ValueError("Webcam source must use the form webcam:0")
            self.capture = cv2.VideoCapture(int(camera_index))
        elif scheme in {"rtsp", "rtsps"}:
            self.capture = cv2.VideoCapture(self.source)
        elif scheme:
            raise ValueError("Video source must be a local file, webcam:N, or an RTSP(S) camera URL")
        else:
            if not Path(self.source).is_file():
                raise ValueError(f"Video file does not exist: {self.source}")
            self.capture = cv2.VideoCapture(self.source)
        if not self.capture.isOpened():
            self.capture.release()
            raise ValueError("Video source could not be opened; check the file or camera connection")
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0)

    def __iter__(self):
        index = 0
        while True:
            ok, image = self.capture.read()
            if not ok:
                break
            index += 1
            position_ms = self.capture.get(cv2.CAP_PROP_POS_MSEC)
            seconds = position_ms / 1000 if position_ms > 0 else (index / self.fps if self.fps > 0 else None)
            yield VideoFrame(index=index, seconds=round(seconds, 3) if seconds is not None else None, image=image)

    def close(self):
        self.capture.release()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def assess_frame_quality(image: np.ndarray) -> dict:
    """Return measurable quality flags; never infer object identity from quality."""
    if image is None or image.size == 0:
        return {"usable": False, "flags": ["empty_frame"], "width": 0, "height": 0}
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    flags = []
    if width < 320 or height < 240:
        flags.append("low_resolution")
    if blur_score < 35:
        flags.append("blur_or_motion")
    if mean_brightness < 25:
        flags.append("underexposed")
    elif mean_brightness > 235:
        flags.append("overexposed")
    return {
        "usable": not flags,
        "flags": flags,
        "width": width,
        "height": height,
        "sharpness_score": round(blur_score, 2),
        "mean_brightness": round(mean_brightness, 2),
    }


def inspect_video_source(source: str | Path, sample_frames: int = 12) -> dict:
    """Sample the beginning of a source and abstain if most frames are poor quality."""
    if sample_frames < 1:
        raise ValueError("sample_frames must be at least one")
    reports = []
    with OpenCVVideoSource(source) as video:
        for frame in video:
            reports.append(assess_frame_quality(frame.image))
            if len(reports) >= sample_frames:
                break
    if not reports:
        raise ValueError("Video source returned no decodable frames")
    usable = sum(report["usable"] for report in reports)
    return {
        "sampled_frames": len(reports),
        "usable_frames": usable,
        "usable_fraction": round(usable / len(reports), 3),
        "quality": "usable" if usable / len(reports) >= 0.5 else "uncertain",
        "flags": sorted({flag for report in reports for flag in report["flags"]}),
    }

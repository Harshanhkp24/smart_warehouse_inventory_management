import os
from pathlib import Path

import cv2
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "data" / "videos"
MODEL_PATH = os.getenv("WAREHOUSE_MODEL_PATH", "").strip()

st.set_page_config(page_title="Warehouse Vision | Review", page_icon="📦", layout="wide")
st.title("Warehouse Vision")
st.caption("Video review · observations are not inventory adjustments")

with st.sidebar:
    st.header("Video source")
    st.caption("Choose a local development video. Live camera sources will be configured per site in a later milestone.")
    candidates = sorted(p for p in VIDEO_DIR.glob("*") if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"})
    chosen = st.selectbox("Recorded video", candidates, format_func=lambda p: p.name if p else "") if candidates else None

if not candidates:
    st.info("Add an MP4, MOV, AVI, or MKV file to `data/videos/` to begin. Video files are excluded from Git.")
    st.stop()

if not MODEL_PATH or not Path(MODEL_PATH).is_file():
    st.warning("No usable detection model is configured. Video can be previewed, but detections and inventory conclusions are unavailable.")
    st.video(str(chosen))
    st.stop()

try:
    from ultralytics import YOLO
    model = YOLO(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load the configured model: {exc}")
    st.stop()

st.success("Model loaded. This preview samples frames for review; it does not update inventory.")
cap = cv2.VideoCapture(str(chosen))
if not cap.isOpened():
    st.error("The selected video could not be opened.")
    st.stop()

fps = cap.get(cv2.CAP_PROP_FPS) or 0
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
duration = frame_count / fps if fps > 0 else 0
st.caption(f"{chosen.name} · {frame_count} frames · {duration:.1f} seconds")
frame_no = st.slider("Frame to inspect", 0, max(frame_count - 1, 0), 0)
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
ok, frame = cap.read()
cap.release()
if not ok:
    st.error("Could not read this frame. Check the source video quality or encoding.")
    st.stop()

result = model.predict(frame, verbose=False)[0]
annotated = result.plot()
st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Frame {frame_no}", use_container_width=True)
if result.boxes is None or len(result.boxes) == 0:
    st.info("No objects detected in this frame. A single frame is not enough to conclude that inventory is missing.")
else:
    rows = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        rows.append({"Class": result.names.get(class_id, str(class_id)), "Confidence": round(float(box.conf.item()), 3)})
    st.subheader("Frame observations")
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.caption("Detections are model observations only. Zone transitions, inventory reconciliation, and manager review are not implemented yet.")

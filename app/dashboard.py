import json
import os
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from app.tracking import track_video

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "data" / "videos"
CONFIG_PATH = ROOT / "data" / "site_config.json"
EVENTS_PATH = ROOT / "data" / "movement_events.jsonl"
MODEL_PATH = os.getenv("WAREHOUSE_MODEL_PATH", "").strip()
INVENTORY_COLUMNS = ["sku", "product_name", "expected_zone", "expected_quantity"]
ZONE_COLUMNS = ["zone_name", "camera_name", "notes", "polygon_normalized"]


def load_config():
    if not CONFIG_PATH.exists():
        return {"site_name": "My warehouse", "inventory": [], "zones": []}
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"site_name": "My warehouse", "inventory": [], "zones": []}


def save_config(config):
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")


st.set_page_config(page_title="Warehouse Vision | Setup & Review", page_icon="📦", layout="wide")
st.title("Warehouse Vision")
st.caption("Site-specific inventory setup and cautious camera review")

config = load_config()
setup_tab, review_tab = st.tabs(["Warehouse setup", "Video review"])

with setup_tab:
    st.subheader("Configure this warehouse")
    st.caption("Inventory and zone configuration is saved locally in data/site_config.json.")
    site_name = st.text_input("Warehouse name", value=config.get("site_name", "My warehouse"))

    st.markdown("#### Inventory")
    st.write("Import a CSV with `sku`, `product_name`, `expected_zone`, and `expected_quantity` columns.")
    template = pd.DataFrame(
        [{"sku": "SKU-001", "product_name": "Sample carton", "expected_zone": "A-01", "expected_quantity": 24}]
    )
    st.download_button("Download CSV template", template.to_csv(index=False), "inventory_template.csv", "text/csv")
    uploaded = st.file_uploader("Inventory CSV", type=["csv"], help="The CSV is validated before replacing the saved inventory.")
    if uploaded:
        try:
            incoming = pd.read_csv(uploaded)
            missing = [column for column in INVENTORY_COLUMNS if column not in incoming.columns]
            if missing:
                st.error(f"CSV is missing required columns: {', '.join(missing)}")
            else:
                incoming = incoming[INVENTORY_COLUMNS].copy()
                incoming["sku"] = incoming["sku"].astype("string").str.strip()
                incoming["product_name"] = incoming["product_name"].astype("string").str.strip()
                incoming["expected_zone"] = incoming["expected_zone"].astype("string").str.strip()
                incoming["expected_quantity"] = pd.to_numeric(incoming["expected_quantity"], errors="coerce")
                invalid = incoming["sku"].isna() | incoming["sku"].eq("") | incoming["expected_quantity"].isna() | (incoming["expected_quantity"] < 0)
                duplicate_skus = incoming["sku"].duplicated(keep=False)
                if invalid.any() or duplicate_skus.any():
                    st.error("CSV has blank SKUs, duplicate SKUs, or invalid/negative quantities. Fix these rows before importing.")
                else:
                    st.dataframe(incoming, hide_index=True, width="stretch")
                    if st.button("Save imported inventory", type="primary"):
                        config["site_name"] = site_name.strip() or "My warehouse"
                        config["inventory"] = incoming.astype(object).where(pd.notna(incoming), None).to_dict("records")
                        save_config(config)
                        st.success(f"Saved {len(incoming)} inventory records.")
                        st.rerun()
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")

    saved_inventory = pd.DataFrame(config.get("inventory", []), columns=INVENTORY_COLUMNS)
    if not saved_inventory.empty:
        st.caption(f"Current saved inventory: {len(saved_inventory)} SKUs")
        st.dataframe(saved_inventory, hide_index=True, width="stretch")
    else:
        st.info("No inventory imported yet. Camera observations will not be compared against stock expectations.")

    st.markdown("#### Zones and camera mapping")
    st.write("List the warehouse zones and the camera that covers each one. These definitions are configuration, not vision detections.")
    zones = pd.DataFrame(config.get("zones", []), columns=ZONE_COLUMNS)
    if "polygon_normalized" not in zones:
        zones["polygon_normalized"] = ""
    edited_zones = st.data_editor(
        zones,
        key="zone_editor",
        num_rows="dynamic",
        column_config={
            "zone_name": st.column_config.TextColumn("Zone name", required=True),
            "camera_name": st.column_config.TextColumn("Camera name", required=True),
            "notes": st.column_config.TextColumn("Notes"),
            "polygon_normalized": st.column_config.TextColumn(
                "Polygon (normalized x,y points)",
                help="Enter at least 3 x,y points between 0 and 1, separated by semicolons; e.g. 0.10,0.20;0.55,0.20;0.55,0.80;0.10,0.80",
            ),
        },
        hide_index=True,
        width="stretch",
    )
    if st.button("Save warehouse setup"):
        names = edited_zones["zone_name"].fillna("").astype(str).str.strip()
        cameras = edited_zones["camera_name"].fillna("").astype(str).str.strip()
        if ((names == "") | (cameras == "")).any():
            st.error("Every configured zone needs both a zone name and a camera name.")
        elif names.duplicated().any():
            st.error("Zone names must be unique within this warehouse.")
        else:
            invalid_polygons = []
            for row_index, value in edited_zones["polygon_normalized"].fillna("").items():
                value = str(value).strip()
                if not value:
                    continue
                try:
                    points = [tuple(float(axis.strip()) for axis in point.split(",")) for point in value.split(";")]
                    if len(points) < 3 or any(len(point) != 2 or any(axis < 0 or axis > 1 for axis in point) for point in points):
                        raise ValueError
                except ValueError:
                    invalid_polygons.append(str(names.iloc[row_index]))
            if invalid_polygons:
                st.error(f"Invalid normalized polygon for: {', '.join(invalid_polygons)}. Use 3+ x,y points between 0 and 1.")
                st.stop()
            config["site_name"] = site_name.strip() or "My warehouse"
            config["zones"] = edited_zones.fillna("").to_dict("records")
            save_config(config)
            st.success("Warehouse name and zones saved.")

with review_tab:
    st.subheader("Recorded video review")
    st.caption("Tracked movements are candidate observations. A manager reviews them before operational use.")
    candidates = sorted(p for p in VIDEO_DIR.glob("*") if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"})
    if not candidates:
        st.info("Add an MP4, MOV, AVI, or MKV file to `data/videos/`. Video files are excluded from Git.")
    else:
        chosen = st.selectbox("Recorded video", candidates, format_func=lambda p: p.name)
        camera_names = sorted({str(zone.get("camera_name", "")).strip() for zone in config.get("zones", []) if str(zone.get("camera_name", "")).strip()})
        selected_camera = st.selectbox("Warehouse camera represented by this video", camera_names) if camera_names else None
        camera_zones = [zone for zone in config.get("zones", []) if zone.get("camera_name") == selected_camera]
        if not camera_zones:
            st.warning("Configure zones and assign them to this camera before tracking zone crossings.")
        if not MODEL_PATH or not Path(MODEL_PATH).is_file():
            st.warning("No usable detection model is configured. Video can be previewed, but detections and inventory conclusions are unavailable.")
            st.video(str(chosen))
        else:
            try:
                from ultralytics import YOLO

                model = YOLO(MODEL_PATH)
                if camera_zones and st.button("Track video and review zone entries", type="primary"):
                    event_file = EVENTS_PATH
                    event_file.parent.mkdir(parents=True, exist_ok=True)
                    observed_events = []
                    with st.status("Processing video sequentially with ByteTrack…", expanded=True) as status:
                        try:
                            observed_events = list(track_video(model, chosen, camera_zones, selected_camera))
                            if observed_events:
                                existing = []
                                if event_file.exists():
                                    with event_file.open(encoding="utf-8") as stream:
                                        existing = [json.loads(line) for line in stream if line.strip()]
                                keys = {
                                    (event.get("video_name"), event.get("camera_name"), event.get("track_id"), event.get("video_frame"), event.get("zone_name"))
                                    for event in existing
                                }
                                observed_events = [
                                    event for event in observed_events
                                    if (event.get("video_name"), event.get("camera_name"), event.get("track_id"), event.get("video_frame"), event.get("zone_name")) not in keys
                                ]
                                with event_file.open("a", encoding="utf-8") as stream:
                                    for event in observed_events:
                                        stream.write(json.dumps(event) + "\n")
                            status.update(label=f"Review ready: {len(observed_events)} zone-entry observations", state="complete")
                        except Exception as exc:
                            status.update(label="Video tracking could not be completed", state="error")
                            st.error(str(exc))
                    if observed_events:
                        st.dataframe(pd.DataFrame(observed_events), hide_index=True, width="stretch", alt="Tracked objects entering configured warehouse zones; all events require review")
                        st.download_button("Download this review as CSV", pd.DataFrame(observed_events).to_csv(index=False), "zone_entry_review.csv", "text/csv")
                        st.warning("These are candidate movement observations. Track IDs can change after occlusion; all events require review and do not adjust inventory.")
                    else:
                        st.info("No sustained zone entries were observed. This does not prove inventory is missing.")
                cap = cv2.VideoCapture(str(chosen))
                if not cap.isOpened():
                    st.error("The selected video could not be opened.")
                else:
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
                    else:
                        result = model.predict(frame, verbose=False)[0]
                        canvas = result.plot()
                        applicable_zones = camera_zones
                        for zone in applicable_zones:
                            raw_points = str(zone.get("polygon_normalized", "")).strip()
                            if not raw_points:
                                continue
                            try:
                                points = [(round(float(x) * canvas.shape[1]), round(float(y) * canvas.shape[0])) for x, y in (point.split(",") for point in raw_points.split(";"))]
                                cv2.polylines(canvas, [__import__("numpy").array(points, dtype="int32")], True, (255, 180, 0), 2)
                                cv2.putText(canvas, str(zone["zone_name"]), points[0], cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 180, 0), 2)
                            except (ValueError, KeyError):
                                continue
                        st.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), caption=f"Frame {frame_no}", width="stretch", alt="Selected video frame with detections and configured zone overlays")
                        if result.boxes is None or len(result.boxes) == 0:
                            st.info("No objects detected in this frame. A single frame is not enough to conclude that inventory is missing.")
                        else:
                            rows = [{"Class": result.names.get(int(box.cls.item()), str(int(box.cls.item()))), "Confidence": round(float(box.conf.item()), 3)} for box in result.boxes]
                            st.subheader("Frame observations")
                            st.dataframe(rows, width="stretch", hide_index=True)
                            st.caption("Frame detections are model observations. Run sequential tracking to create candidate zone entries for review.")
            except Exception as exc:
                st.error(f"Could not load the configured model or analyze this frame: {exc}")

    st.divider()
    st.subheader("Manager review queue")
    st.caption("Review decisions and notes are stored with the local event log. They do not change inventory quantities.")
    if not EVENTS_PATH.exists():
        st.info("No tracked zone-entry observations yet. Process a video to create review items.")
    else:
        try:
            with EVENTS_PATH.open(encoding="utf-8") as stream:
                all_events = [json.loads(line) for line in stream if line.strip()]
            if not all_events:
                st.info("No tracked zone-entry observations yet.")
            else:
                review_frame = pd.DataFrame(all_events)
                if "review_status" not in review_frame:
                    review_frame["review_status"] = "needs_review"
                if "reviewer_note" not in review_frame:
                    review_frame["reviewer_note"] = ""
                statuses = ["needs_review", "confirmed", "dismissed"]
                review_frame["review_status"] = review_frame["review_status"].where(review_frame["review_status"].isin(statuses), "needs_review")
                preferred = ["observed_at", "video_name", "camera_name", "video_seconds", "track_id", "class_name", "zone_name", "previous_zone", "confidence", "review_status", "reviewer_note"]
                columns = [column for column in preferred if column in review_frame.columns]
                with st.form("manager_review_form"):
                    edited = st.data_editor(
                        review_frame[columns],
                        key="manager_review_editor",
                        hide_index=True,
                        width="stretch",
                        alt="Candidate tracked movements with editable manager decisions and notes",
                        column_config={
                            "review_status": st.column_config.SelectboxColumn("Review status", options=statuses, required=True),
                            "reviewer_note": st.column_config.TextColumn("Manager note"),
                            "confidence": st.column_config.NumberColumn("Detection confidence", format="%.3f", disabled=True),
                        },
                        disabled=[column for column in columns if column not in {"review_status", "reviewer_note"}],
                    )
                    save_reviews = st.form_submit_button("Save review decisions", type="primary")
                if save_reviews:
                    decisions = edited[["review_status", "reviewer_note"]].fillna("").to_dict("records")
                    for event, decision in zip(all_events, decisions):
                        event.update(decision)
                    with EVENTS_PATH.open("w", encoding="utf-8") as stream:
                        for event in all_events:
                            stream.write(json.dumps(event) + "\n")
                    st.success("Review decisions saved to the local event log.")
                    st.rerun()
        except (OSError, json.JSONDecodeError) as exc:
            st.error(f"Could not load the review queue: {exc}")

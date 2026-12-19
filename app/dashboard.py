import json
import os
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from app.services import events, inventory
from app.worker import process_video
from app.barcodes import ean13_svg, qr_code_png

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = Path(os.getenv("WAREHOUSE_VIDEO_DIR", ROOT / "data" / "videos"))
CONFIG_PATH = Path(os.getenv("WAREHOUSE_CONFIG_PATH", ROOT / "data" / "site_config.json"))
MODEL_PATH = os.getenv("WAREHOUSE_MODEL_PATH", "").strip()
INVENTORY_REQUIRED_COLUMNS = ["sku", "product_name", "expected_zone", "expected_quantity"]
INVENTORY_COLUMNS = [*INVENTORY_REQUIRED_COLUMNS, "barcode"]
ZONE_COLUMNS = ["zone_name", "camera_name", "notes", "polygon_normalized"]
MAPPING_COLUMNS = ["model_class", "sku"]
OBSERVATION_COLUMNS = ["sku", "observed_zone", "observed_quantity", "source", "notes"]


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
setup_tab, review_tab, comparison_tab = st.tabs(["Warehouse setup", "Video review", "Inventory comparison"])

with setup_tab:
    st.subheader("Configure this warehouse")
    st.caption("Inventory is stored in local SQLite; site name and camera zones are stored in data/site_config.json.")
    site_name = st.text_input("Warehouse name", value=config.get("site_name", "My warehouse"))

    st.markdown("#### Inventory")
    st.write("Import a CSV with `sku`, `product_name`, `expected_zone`, and `expected_quantity` columns. Add `barcode` (UPC/EAN/GTIN text) to enable camera SKU identification.")
    template = pd.DataFrame(
        [{"sku": "SKU-001", "product_name": "Sample carton", "expected_zone": "A-01", "expected_quantity": 24, "barcode": "0123456789012"}]
    )
    st.download_button("Download CSV template", template.to_csv(index=False), "inventory_template.csv", "text/csv")
    current_inventory = inventory.list_expected()
    demo_inventory = pd.read_csv(ROOT / "data" / "demo_inventory.csv", dtype={"sku": "string", "barcode": "string"})
    demo_skus = set(demo_inventory["sku"].astype(str))
    if current_inventory and {row["sku"] for row in current_inventory} == demo_skus and not any(row.get("barcode") for row in current_inventory):
        st.caption("This fictional demo inventory predates the camera test labels.")
        if st.button("Add sample camera barcodes to demo inventory"):
            inventory.replace_expected(demo_inventory.to_dict("records"))
            st.success("Added fictional test barcodes to the demo SKUs.")
            st.rerun()
    if not current_inventory and not config.get("zones"):
        st.caption("Want a populated screen? Load fictional demo data to explore setup. It will not create camera observations.")
        if st.button("Load demo warehouse setup"):
            demo_rows = pd.read_csv(ROOT / "data" / "demo_inventory.csv", dtype={"sku": "string", "barcode": "string"}).to_dict("records")
            inventory.replace_expected(demo_rows)
            config["site_name"] = "Demo Warehouse"
            config["zones"] = [
                {"zone_name": "Receiving", "camera_name": "Demo Camera", "notes": "Demo zone", "polygon_normalized": "0.02,0.08;0.30,0.08;0.30,0.92;0.02,0.92"},
                {"zone_name": "Storage A", "camera_name": "Demo Camera", "notes": "Demo zone", "polygon_normalized": "0.36,0.08;0.68,0.08;0.68,0.92;0.36,0.92"},
                {"zone_name": "Dispatch", "camera_name": "Demo Camera", "notes": "Demo zone", "polygon_normalized": "0.74,0.08;0.98,0.08;0.98,0.92;0.74,0.92"},
            ]
            save_config(config)
            st.rerun()
    uploaded = st.file_uploader("Inventory CSV", type=["csv"], help="The CSV is validated before replacing the saved inventory.")
    if uploaded:
        try:
            incoming = pd.read_csv(uploaded, dtype={"sku": "string", "barcode": "string"})
            missing = [column for column in INVENTORY_REQUIRED_COLUMNS if column not in incoming.columns]
            if missing:
                st.error(f"CSV is missing required columns: {', '.join(missing)}")
            else:
                if "barcode" not in incoming:
                    incoming["barcode"] = ""
                incoming = incoming[INVENTORY_COLUMNS].copy()
                incoming["sku"] = incoming["sku"].astype("string").str.strip()
                incoming["product_name"] = incoming["product_name"].astype("string").str.strip()
                incoming["expected_zone"] = incoming["expected_zone"].astype("string").str.strip()
                incoming["barcode"] = incoming["barcode"].fillna("").astype("string").str.strip()
                incoming["expected_quantity"] = pd.to_numeric(incoming["expected_quantity"], errors="coerce")
                invalid = incoming["sku"].isna() | incoming["sku"].eq("") | incoming["expected_quantity"].isna() | (incoming["expected_quantity"] < 0)
                duplicate_skus = incoming["sku"].duplicated(keep=False)
                duplicate_barcodes = incoming["barcode"].ne("") & incoming["barcode"].duplicated(keep=False)
                if invalid.any() or duplicate_skus.any() or duplicate_barcodes.any():
                    st.error("CSV has blank SKUs, duplicate SKUs/barcodes, or invalid/negative quantities. Fix these rows before importing.")
                else:
                    st.dataframe(incoming, hide_index=True, width="stretch")
                    if st.button("Save imported inventory", type="primary"):
                        config["site_name"] = site_name.strip() or "My warehouse"
                        try:
                            inventory.replace_expected(incoming.astype(object).where(pd.notna(incoming), None).to_dict("records"))
                        except ValueError as exc:
                            st.error(str(exc))
                            st.stop()
                        st.success(f"Saved {len(incoming)} inventory records.")
                        st.rerun()
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")

    saved_inventory = pd.DataFrame(inventory.list_expected(), columns=INVENTORY_COLUMNS)
    if not saved_inventory.empty:
        st.caption(f"Current saved inventory: {len(saved_inventory)} SKUs")
        st.dataframe(saved_inventory, hide_index=True, width="stretch")
        st.info("Expected stock comes from the manager's system. Camera scans can identify matching SKU barcodes when labels are visible; model-class mappings remain a fallback for site-trained models.")
        printable = [row for row in inventory.list_expected() if len(str(row.get("barcode", ""))) == 13 and str(row.get("barcode", "")).isdigit()]
        if printable:
            selected_label_sku = st.selectbox("Test barcode label", [row["sku"] for row in printable])
            selected_label = next(row for row in printable if row["sku"] == selected_label_sku)
            try:
                label_svg = ean13_svg(selected_label["barcode"])
                st.download_button(
                    "Download printable EAN-13 test label",
                    label_svg,
                    file_name=f"{selected_label_sku}_barcode.svg",
                    mime="image/svg+xml",
                )
            except ValueError as exc:
                st.caption(f"No printable EAN-13 label: {exc}")
            st.download_button(
                "Download printable QR camera-test label",
                qr_code_png(selected_label["barcode"]),
                file_name=f"{selected_label_sku}_qr_test.png",
                mime="image/png",
                help="This encodes the same imported code in a QR symbol so webcam testing also works when the Windows barcode DLL is blocked.",
            )
    else:
        st.info("No inventory imported yet. Load the demo warehouse setup or import the company's inventory before comparing counts.")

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
    st.markdown("#### Vision class to SKU mapping")
    st.caption("Optional fallback for site-trained models: map an exact class name only when it uniquely identifies a stock unit. The barcode column in inventory is preferred for SKU-level scans. Observed counts update the comparison; imported expected stock is preserved.")
    mapping_rows = [{"model_class": name, "sku": sku} for name, sku in config.get("class_sku_mapping", {}).items()]
    edited_mappings = st.data_editor(
        pd.DataFrame(mapping_rows, columns=MAPPING_COLUMNS),
        key="vision_sku_mapping",
        num_rows="dynamic",
        column_config={
            "model_class": st.column_config.TextColumn("Model class (exact name)", required=True),
            "sku": st.column_config.SelectboxColumn("Inventory SKU", options=[row["sku"] for row in current_inventory], required=True),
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
            mappings = edited_mappings.fillna("").to_dict("records")
            mapping_names = [str(row["model_class"]).strip() for row in mappings]
            mapping_skus = [str(row["sku"]).strip() for row in mappings]
            if any(not name or not sku for name, sku in zip(mapping_names, mapping_skus)) or len(set(mapping_names)) != len(mapping_names):
                st.error("Vision mappings need a unique model class and an inventory SKU in every row.")
                st.stop()
            valid_skus = {row["sku"] for row in current_inventory}
            if any(sku not in valid_skus for sku in mapping_skus):
                st.error("Every mapped SKU must exist in the imported inventory.")
                st.stop()
            config["class_sku_mapping"] = dict(zip(mapping_names, mapping_skus))
            save_config(config)
            st.success("Warehouse name and zones saved.")

with review_tab:
    st.subheader("Recorded video review")
    st.caption("Tracked movements are candidate observations. A manager reviews them before operational use.")
    st.markdown("#### Live camera scan")
    st.caption("Scan a camera view that covers configured zones. Visible SKU barcodes are the preferred identifier; quality-gated model tracks are a fallback. Scans update observed counts, while manager-imported expected quantities remain the baseline.")
    configured_cameras = sorted({str(zone.get("camera_name", "")).strip() for zone in config.get("zones", []) if str(zone.get("camera_name", "")).strip()})
    live_camera = st.selectbox("Camera", configured_cameras, key="live_camera") if configured_cameras else ""
    live_input_type = st.radio("Video input", ["Computer webcam", "RTSP camera"], horizontal=True, key="live_input_type")
    if live_input_type == "Computer webcam":
        webcam_index = st.number_input("Webcam index", min_value=0, max_value=8, value=0, step=1, help="Start with 0. If another camera is connected, try 1.")
        live_source = f"webcam:{int(webcam_index)}"
        st.caption("The webcam must be connected to the computer running Streamlit. Close other apps that may be using it.")
    else:
        live_source = st.text_input("RTSP camera URL", type="password", placeholder="rtsp://camera-address/stream", help="Used for this scan only; it is not saved in site configuration.")
    scan_seconds = st.slider("Scan duration (seconds)", 5, 60, 15)
    if st.button("Scan live camera and update observed counts", type="primary", disabled=not bool(live_camera and live_source)):
        camera_zones_live = [zone for zone in config.get("zones", []) if zone.get("camera_name") == live_camera]
        mapping = config.get("class_sku_mapping", {})
        barcode_to_sku = {str(row["barcode"]).strip(): row["sku"] for row in inventory.list_expected() if str(row.get("barcode", "")).strip()}
        model_ready = bool(MODEL_PATH and Path(MODEL_PATH).is_file())
        if not camera_zones_live:
            st.error("Add at least one configured zone for this camera.")
        elif not barcode_to_sku and not (mapping and model_ready):
            st.error("Add SKU barcodes to the manager's inventory CSV, or configure a model and map its classes to SKUs.")
        else:
            try:
                model = None
                if model_ready:
                    from ultralytics import YOLO
                    model = YOLO(MODEL_PATH)
                with st.spinner("Reading the live stream and counting mapped labels…"):
                    report = process_video(
                        model, live_source, camera_zones_live, live_camera,
                        class_to_sku=mapping if model_ready else {},
                        barcode_to_sku=barcode_to_sku,
                        max_seconds=scan_seconds,
                        on_event=lambda event: events.record_candidates([event]),
                    )
                if report.inventory_counts:
                    updated = inventory.save_vision_observations(report.inventory_counts)
                    st.success(f"Updated observed counts for {updated} mapped SKU(s). Open Inventory comparison to see the latest scan.")
                    st.dataframe(pd.DataFrame(report.inventory_counts), hide_index=True, width="stretch")
                else:
                    st.warning("No mapped barcode or track was confirmed in configured zones. Existing observations were left as they were.")
                if report.unknown_barcodes:
                    st.warning("Readable barcodes missing from the manager's inventory import:")
                    st.dataframe(pd.DataFrame(report.unknown_barcodes), hide_index=True, width="stretch")
                st.caption(f"Processed {report.frames_processed} frames; skipped {report.frames_skipped} low-quality frames across {len(report.uncertain_segments)} uncertain segment(s).")
            except Exception as exc:
                st.error(f"Live scan could not be completed: {exc}")
    candidates = sorted(p for p in VIDEO_DIR.glob("*") if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"})
    if not candidates:
        st.info("Add an MP4, MOV, AVI, or MKV file to `data/videos/`. Video files are excluded from Git.")
    else:
        chosen = st.selectbox("Recorded video", candidates, format_func=lambda p: p.name)
        camera_names = sorted({str(zone.get("camera_name", "")).strip() for zone in config.get("zones", []) if str(zone.get("camera_name", "")).strip()})
        selected_camera = st.selectbox("Warehouse camera represented by this video", camera_names) if camera_names else None
        camera_zones = [zone for zone in config.get("zones", []) if zone.get("camera_name") == selected_camera]
        barcode_to_sku = {str(row["barcode"]).strip(): row["sku"] for row in inventory.list_expected() if str(row.get("barcode", "")).strip()}
        if not camera_zones:
            st.warning("Configure zones and assign them to this camera before tracking zone crossings.")
        elif barcode_to_sku and st.button("Scan saved video barcodes and update observed counts"):
            try:
                report = process_video(
                    None, chosen, camera_zones, selected_camera,
                    barcode_to_sku=barcode_to_sku,
                )
                if report.inventory_counts:
                    inventory.save_vision_observations(report.inventory_counts)
                    st.success(f"Updated observed counts for {len(report.inventory_counts)} mapped SKU(s).")
                    st.dataframe(pd.DataFrame(report.inventory_counts), hide_index=True, width="stretch")
                else:
                    st.warning("No known barcode was read in the configured zones.")
                if report.unknown_barcodes:
                    st.dataframe(pd.DataFrame(report.unknown_barcodes), hide_index=True, width="stretch")
            except Exception as exc:
                st.error(f"Barcode scan could not be completed: {exc}")
        if not MODEL_PATH or not Path(MODEL_PATH).is_file():
            st.warning("No usable detection model is configured. Barcode-only inventory scans remain available when SKU barcodes are imported.")
            st.video(str(chosen))
        else:
            try:
                from ultralytics import YOLO

                model = YOLO(MODEL_PATH)
                if camera_zones and st.button("Track video and review zone entries", type="primary"):
                    observed_events = []
                    with st.status("Processing video sequentially with ByteTrack…", expanded=True) as status:
                        try:
                            report = process_video(
                                model,
                                chosen,
                                camera_zones,
                                selected_camera,
                                class_to_sku=config.get("class_sku_mapping", {}),
                                barcode_to_sku={str(row["barcode"]).strip(): row["sku"] for row in inventory.list_expected() if str(row.get("barcode", "")).strip()},
                                on_event=lambda event: observed_events.extend(
                                    events.record_candidates([event])
                                ),
                            )
                            st.write(
                                f"Decoded {report.frames_processed} frames; "
                                f"skipped {report.frames_skipped} for quality across "
                                f"{len(report.uncertain_segments)} uncertain segment(s)."
                            )
                            if report.inventory_counts:
                                updated = inventory.save_vision_observations(report.inventory_counts)
                                st.success(f"Updated observed counts for {updated} mapped SKU(s).")
                            if report.quality_flags:
                                st.caption("Quality flags: " + ", ".join(
                                    f"{flag} ({count})" for flag, count in sorted(report.quality_flags.items())
                                ))
                            if report.uncertain_segments:
                                st.warning(
                                    "Low-quality frames were excluded from detection. Track continuity was reset "
                                    "across those sections, so movement there remains unverified."
                                )
                            status.update(label=f"Review ready: {len(observed_events)} zone-entry observations", state="complete")
                        except Exception as exc:
                            status.update(label="Video tracking could not be completed", state="error")
                            st.error(str(exc))
                    if observed_events:
                        st.dataframe(pd.DataFrame(observed_events), hide_index=True, width="stretch", alt="Tracked objects entering configured warehouse zones; all events require review")
                        st.download_button("Download this review as CSV", pd.DataFrame(observed_events).to_csv(index=False), "zone_entry_review.csv", "text/csv")
                        st.warning("Movement events remain review candidates. Inventory comparison updates only from manager-configured SKU mappings and quality-gated tracked counts.")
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
    all_events = events.list_candidates()
    if not all_events:
        st.info("No tracked zone-entry observations yet. Process a video to create review items.")
    else:
        try:
            review_frame = pd.DataFrame(all_events)
            statuses = ["needs_review", "confirmed", "dismissed"]
            review_frame["review_status"] = review_frame["review_status"].where(review_frame["review_status"].isin(statuses), "needs_review")
            preferred = ["event_id", "observed_at", "video_name", "camera_name", "video_seconds", "track_id", "class_name", "zone_name", "previous_zone", "confidence", "review_status", "reviewer_note"]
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
                for _, event in edited.iterrows():
                    events.review_candidate(event["event_id"], event["review_status"], event["reviewer_note"] or "")
                st.success("Review decisions saved to SQLite.")
                st.rerun()

            evidence_events = [event for event in all_events if event.get("evidence_path")]
            if evidence_events:
                st.subheader("Event evidence")
                event_ids = [str(event.get("event_id", "")) for event in evidence_events]
                selected_event_id = st.selectbox("Candidate event", event_ids)
                evidence_event = next(event for event in evidence_events if event.get("event_id") == selected_event_id)
                metadata_col, evidence_col = st.columns([1, 2])
                with metadata_col:
                    st.write(f"**Camera:** {evidence_event.get('camera_name', 'Unknown')}")
                    st.write(f"**Zone:** {evidence_event.get('zone_name', 'Unknown')}")
                    st.write(f"**Class:** {evidence_event.get('class_name', 'Unknown')}")
                    st.write(f"**Track:** {evidence_event.get('track_id', 'Unknown')}")
                    st.write(f"**Frame:** {evidence_event.get('video_frame', 'Unknown')}")
                    st.write(f"**Confidence:** {evidence_event.get('confidence', 'Unknown')}")
                    st.write("Track IDs are temporary associations. This event is a review candidate, not SKU identity.")
                with evidence_col:
                    evidence_path = Path(evidence_event["evidence_path"])
                    if evidence_path.is_file():
                        st.image(str(evidence_path), caption="Saved candidate frame with tracked object and configured zones", width="stretch")
                    else:
                        st.info("Evidence image is unavailable at this location. Check the configured evidence volume.")
        except (OSError, json.JSONDecodeError) as exc:
            st.error(f"Could not load the review queue: {exc}")

with comparison_tab:
    st.subheader("Expected vs observed inventory")
    st.caption("The comparison uses SKU counts from an audited observation import. Generic camera detections do not identify SKUs, so they never populate this report automatically.")
    observation_template = pd.DataFrame([
        {"sku": "DEMO-BOX-001", "observed_zone": "Receiving", "observed_quantity": 10, "source": "Manual demo audit", "notes": "Example shortage"}
    ])
    st.download_button("Download observed-count CSV template", observation_template.to_csv(index=False), "observed_counts_template.csv", "text/csv")
    current_expected = inventory.list_expected()
    current_comparison = inventory.compare_expected_to_observed()
    demo_skus = {"DEMO-BOX-001", "DEMO-BOX-002", "DEMO-BOX-003"}
    if current_expected and {row["sku"] for row in current_expected} == demo_skus and all(row["observed_quantity"] is None for row in current_comparison["items"]):
        st.caption("Demo counts are fictional and exist only to show how discrepancies appear.")
        if st.button("Load fictional demo observations"):
            demo_counts = pd.read_csv(ROOT / "data" / "demo_observed_counts.csv").to_dict("records")
            inventory.replace_observed(demo_counts)
            st.rerun()
    uploaded_counts = st.file_uploader("Audited observed-count CSV", type=["csv"], key="observed_counts_csv", help="Required columns: sku, observed_zone, observed_quantity, source; optional: notes.")
    if uploaded_counts:
        try:
            observed = pd.read_csv(uploaded_counts)
            missing = [column for column in OBSERVATION_COLUMNS[:-1] if column not in observed.columns]
            if missing:
                st.error(f"CSV is missing required columns: {', '.join(missing)}")
            else:
                if "notes" not in observed:
                    observed["notes"] = ""
                observed = observed[OBSERVATION_COLUMNS].copy()
                for column in ["sku", "observed_zone", "source", "notes"]:
                    observed[column] = observed[column].fillna("").astype(str).str.strip()
                observed["observed_quantity"] = pd.to_numeric(observed["observed_quantity"], errors="coerce")
                invalid = (
                    observed["sku"].eq("") | observed["observed_zone"].eq("") | observed["source"].eq("")
                    | observed["observed_quantity"].isna() | (observed["observed_quantity"] < 0)
                    | (observed["observed_quantity"] % 1 != 0)
                )
                duplicates = observed["sku"].duplicated(keep=False)
                if invalid.any() or duplicates.any():
                    st.error("Fix blank required fields, duplicate SKUs, and invalid or negative quantities before importing.")
                else:
                    st.dataframe(observed, hide_index=True, width="stretch", alt="Audited observed quantities ready to compare with expected stock")
                    if st.button("Save observed-count snapshot", type="primary"):
                        count = inventory.replace_observed(observed.astype(object).where(pd.notna(observed), None).to_dict("records"))
                        st.success(f"Saved {count} observed SKU counts. This replaces the previous observation snapshot.")
                        st.rerun()
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")

    comparison = inventory.compare_expected_to_observed()
    if not comparison["items"]:
        st.info("Import expected inventory first; then import audited observed counts to see shortages, overages, and zone mismatches.")
    else:
        compared = pd.DataFrame(comparison["items"])
        not_observed = int((compared["status"] == "not observed").sum())
        findings = int((~compared["status"].isin(["matched", "not observed"])).sum())
        metric_cols = st.columns(3)
        metric_cols[0].metric("SKUs in inventory", len(compared))
        metric_cols[1].metric("Mismatches", findings)
        metric_cols[2].metric("Not observed", not_observed)
        display_columns = ["sku", "product_name", "expected_zone", "expected_quantity", "observed_zone", "observed_quantity", "variance", "status", "source", "notes"]
        st.dataframe(compared[display_columns], hide_index=True, width="stretch", alt="Expected inventory compared with the latest audited observations by SKU and zone")
        if comparison["unknown_skus"]:
            st.warning("The observation import contains SKUs that are absent from expected inventory.")
            st.dataframe(pd.DataFrame(comparison["unknown_skus"]), hide_index=True, width="stretch", alt="Observed SKU codes that were not found in expected inventory")
        if not_observed:
            st.caption("A missing observation means the SKU was not included in the submitted count; it is not automatically treated as zero stock.")

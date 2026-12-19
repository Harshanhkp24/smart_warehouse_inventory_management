# Smart Warehouse Inventory & Object Tracking

A warehouse-specific monitoring system that compares camera observations with site inventory and configurable zone rules. Uncertain vision results are surfaced for review and do not silently change inventory.

## First milestone

This branch lays the foundation for a video review application. Initial scope: load a local video, run package detection when a YOLO model is configured, and expose a review dashboard. Inventory imports, zone rules, event history, API, and deployment will be added in separate feature branches.

## Run locally

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/dashboard.py
```

Set `WAREHOUSE_MODEL_PATH` to a compatible Ultralytics model to enable detections. Without it, the dashboard clearly reports that detections are unavailable; it does not pretend to have analyzed the footage.

## Video handling

For development, put test videos in `data/videos/` (ignored by Git). The app processes the selected file locally. It stores neither recordings nor frames by default.

## Design principles

- Inventory and rules are site-specific configuration, not assumptions embedded in the detector.
- Camera detections are observations; verified inventory changes require explicit event logic.
- Poor quality, missing models, and weak detections are surfaced as uncertainty.
- Evidence and timestamps accompany reviewable findings.

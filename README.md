# Smart Warehouse Inventory & Object Tracking

A warehouse-specific monitoring system that compares camera observations with site inventory and configurable zone rules. Uncertain vision results are surfaced for review and do not silently change inventory.

## First milestone

The app supports importing a warehouse inventory CSV and configuring zones with camera names. A one-click fictional demo setup is available for exploring the UI. Inventory and reviewed movement events are stored in local SQLite (`data/warehouse.db`); zone configuration is saved to `data/site_config.json`. Both runtime files are excluded from Git. It also supports local video review and ByteTrack zone observations when a YOLO model is configured.

The inventory comparison view accepts audited observed counts by SKU and zone. It reports matched quantities, shortages, overages, wrong-zone counts, unobserved SKUs, and unknown SKUs. A fictional demo observation snapshot previews the report. Generic camera detections are not treated as SKU counts; camera-to-SKU identification remains future work.

## Run locally

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/dashboard.py
```

Set `WAREHOUSE_MODEL_PATH` to a compatible Ultralytics model to enable detections. Without it, the dashboard clearly reports that detections are unavailable; it does not pretend to have analyzed the footage. Use the dashboard's CSV template for inventory import.

For a live camera scan, configure camera zones, import the manager's SKU list, and map each model class to the SKU it represents in **Warehouse setup**. In **Video review**, provide an RTSP/RTSPS URL and run a bounded scan. The stream URL is used for that scan and is not saved in site configuration. Quality-gated tracks for mapped classes update observed counts and the inventory comparison. Expected quantities from the manager's inventory remain the baseline. A generic detector cannot distinguish two SKUs that look alike; use a site-trained model or barcode/label reader for that case.

Run the REST API separately with `py -m uvicorn app.api:app --reload`. Open `http://127.0.0.1:8000/docs` to explore the inventory, comparison, event, and review endpoints. Streamlit currently uses the same SQLite repository directly; production deployment should use a shared PostgreSQL database when the API and dashboard run as separate services.

## Video handling

For development, put test videos in `data/videos/` (ignored by Git). The app processes the selected file locally. It stores neither recordings nor frames by default.

## Design principles

- Inventory and rules are site-specific configuration, not assumptions embedded in the detector.
- Camera detections are observations; verified inventory changes require explicit event logic.
- Poor quality, missing models, and weak detections are surfaced as uncertainty.
- Evidence and timestamps accompany reviewable findings.

See [the system architecture](docs/architecture.md) for component boundaries and deployment direction.

## Run with Docker Compose

Install Docker Desktop, then run `docker compose up --build`. Open the dashboard at `http://localhost:8504` and the API docs at `http://localhost:8000/docs`. Compose runs separate API and dashboard containers and shares SQLite plus site configuration in a persistent named volume. Review clips and generated evidence images each use separate named volumes.

This Compose setup is a single-machine development or pilot deployment. For a multi-worker or multi-host deployment, move persistence to PostgreSQL and run the video worker near the camera network. Do not commit camera credentials, warehouse footage, or `.env` files.

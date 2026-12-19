# Smart Warehouse Inventory & Object Tracking

A warehouse-specific monitoring system that compares camera observations with site inventory and configurable zone rules. Uncertain vision results are surfaced for review and do not silently change inventory.

## First milestone

The app supports importing a warehouse inventory CSV and configuring zones with camera names. A one-click fictional demo setup is available for exploring the UI. Inventory and reviewed movement events are stored in local SQLite (`data/warehouse.db`); zone configuration is saved to `data/site_config.json`. Both runtime files are excluded from Git. It also supports local video review and ByteTrack zone observations when a YOLO model is configured.

The inventory comparison view accepts audited observed counts by SKU and zone. It reports matched quantities, shortages, overages, wrong-zone counts, unobserved SKUs, and unknown SKUs. A fictional demo observation snapshot previews the report. Camera scans can identify SKUs from UPC/EAN/GTIN barcodes in the imported inventory; generic object classes are not treated as SKU identity.

## Run locally

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/dashboard.py
```

## Run the automated checks

```powershell
pip install -r requirements-test.txt
python -m pytest -q
```

The barcode integration test generates and reads a sample EAN-13 label when the native ZXing module can load. The project CI runs this check on Linux.

Set `WAREHOUSE_MODEL_PATH` to a compatible Ultralytics model to enable object tracking. Barcode-only scans use the imported SKU barcode values and do not require a detection model. Use the dashboard's CSV template for inventory import.

For a live camera scan, configure camera zones and import the manager's SKU list. Add a `barcode` column (UPC/EAN/GTIN values kept as text) for direct SKU identification. If using a site-trained model, map its exact class names to SKUs as a fallback. In **Video review**, provide an RTSP/RTSPS URL and run a bounded scan. The stream URL is used for that scan and is not saved in site configuration. Barcode reads and quality-gated tracks update observed counts and the inventory comparison. Expected quantities from the manager's inventory remain the baseline. See [the pilot use case](docs/pilot-use-case.md) for camera placement, assumptions, and acceptance criteria.

### Quick test with a laptop webcam

1. Start Streamlit on the same computer as the webcam: `streamlit run app/dashboard.py`.
2. In **Warehouse setup**, click **Load demo warehouse setup**. This adds fictional SKUs, three camera zones, and sample EAN-13 codes. If you loaded the demo before, click **Add sample camera barcodes to demo inventory**.
3. Download and print the **DEMO-BOX-001** QR camera-test label shown under Inventory. Hold it in clear view in the left third of the webcam image (the demo Receiving zone). The EAN-13 label is also available where the native linear-barcode decoder can load.
4. Open **Video review**, choose **Demo Camera**, select **Computer webcam**, keep webcam index `0`, and scan for 15 seconds.
5. Open **Inventory comparison**. DEMO-BOX-001 should show an observed count of 1 and a shortage against the fictional expected count of 12.

The webcam is opened by the Python process running Streamlit, so it must be attached to that computer and not be busy in another app. If index `0` fails, try `1`. A remote browser cannot pass its webcam to a separately hosted Streamlit server through this option; use RTSP for a remote camera. On Windows, if Application Control blocks ZXing's native DLL, the scanner falls back to QR codes; run the app on Linux or an approved machine to scan linear UPC/EAN labels.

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

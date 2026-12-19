# System architecture

## Component map

```mermaid
flowchart LR
    CAM[Recorded video / IP camera] --> SRC[Video source adapter]
    SRC --> QA[Frame quality gate]
    QA -->|usable sample| PIPE[Frame processing pipeline]
    QA -->|uncertain| ABSTAIN[Stop and request manual review]
    PIPE --> DET[YOLO detector]
    DET --> TRACK[ByteTrack association]
    TRACK --> ZONE[Zone transition rules]
    ZONE --> EVENT[Candidate movement events]
    EVENT --> REVIEW[Manager review]
    REVIEW --> INV[Inventory reconciliation]
    INV --> DB[(SQLite for local demo)]
    API[FastAPI] --> SVC[Application services]
    UI[Streamlit dashboard] --> SVC
    SVC --> DB
```

## Responsibilities

- **Video sources** normalize local files and RTSP cameras into sequential frames. They do not own inventory logic.
- **Vision pipeline** detects and tracks visible objects. A track ID is temporary and does not identify a company SKU.
- **Zone rules** turn stable track transitions into candidate movement events. Low-confidence or poor-quality footage must remain unresolved.
- **Application services** own inventory import, event review, and reconciliation use cases. FastAPI and Streamlit are adapters over those services.
- **Persistence** stores expected inventory, observed count snapshots, and movement events. SQLite is for local development; a deployed multi-service system should use PostgreSQL.
- **Review dashboard** presents evidence and discrepancies. Candidate detections do not silently update inventory.

## Video ingestion and quality behavior

`app/video_sources.py` provides a sequential OpenCV source adapter for local video files and RTSP(S) URLs. It decodes frames and reports timestamps; it does not persist the original video. In the current local demo, operators place recorded clips in `data/videos/`. A production camera deployment would run the video worker on a machine with network access to the cameras, typically on the warehouse LAN or an edge computer. It should send metadata and limited evidence references to the API, not stream all footage through the dashboard.

Original footage should remain in an access-controlled video store or the site's recorder with a retention policy. The application database holds event metadata and evidence references rather than large video blobs. The worker saves an annotated evidence frame for each candidate zone event in its configured evidence store; managers see it beside the event details.

During sequential processing, every decoded frame is checked for minimum resolution, sharpness, and exposure. Poor-quality frames are excluded from detection. The worker resets its tracker association state at the start of an uncertain section, records the affected frame range and quality flags, then starts fresh when usable frames resume. This prevents it from associating objects across an untrusted video gap. Track continuity can still fail during normal occlusion, so a human reviews each candidate.

The dashboard can run a bounded RTSP(S) scan for a configured camera. UPC/EAN/GTIN barcode values imported with the manager's SKUs provide direct product identity when labels are visible. Exact model-class-to-SKU mappings remain available for site-trained models. Reads inside configured zones update observed counts; expected inventory remains unchanged. Codes missing from the SKU import are surfaced as unknown. A scan does not infer zero for SKUs it did not see, because the camera may not cover every location.

## Current verification boundary

The inventory CSV/API can carry a product barcode with each SKU. The barcode reader decodes visible labels from quality-gated frames and counts them by configured zone. Generic detector classes still do not recognize warehouse-specific SKUs; use barcodes or a validated site-specific model. See [the pilot use case](pilot-use-case.md) for the supported operating assumptions and next integration steps.

## Deployment shape

For a single-machine pilot, Docker Compose runs the API and dashboard separately with shared persistent SQLite storage; the video worker should run near the cameras. For a multi-worker or multi-host deployment, use one shared PostgreSQL database and separate the video worker from the web services. Keep original video outside the database and store evidence references with access controls.

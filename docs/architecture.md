# System architecture

## Component map

```mermaid
flowchart LR
    CAM[Recorded video / IP camera] --> SRC[Video source adapter]
    SRC --> PIPE[Frame processing pipeline]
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

## Current verification boundary

Inventory comparison currently consumes audited SKU counts. The generic detector does not recognize warehouse-specific SKUs, so the camera pipeline does not generate those counts yet. Camera-to-SKU identification requires a barcode/label reader or a validated site-specific model and labeled footage.

## Deployment shape

For a single-machine pilot, the video worker should run near the cameras, while the dashboard and API can run as separate services. Use one shared PostgreSQL database for concurrent services; keep original video outside the database and store evidence references with access controls.

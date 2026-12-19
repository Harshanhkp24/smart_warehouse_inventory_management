"""HTTP API for warehouse inventory and human-reviewed movement observations."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.services import events, inventory

app = FastAPI(title="Smart Warehouse Inventory API", version="0.1.0")


class InventoryItem(BaseModel):
    sku: str = Field(min_length=1)
    product_name: str = Field(min_length=1)
    expected_zone: str = Field(min_length=1)
    expected_quantity: int = Field(ge=0)
    barcode: str = ""


class InventoryImport(BaseModel):
    items: list[InventoryItem]


class InventoryObservation(BaseModel):
    sku: str = Field(min_length=1)
    observed_zone: str = Field(min_length=1)
    observed_quantity: int = Field(ge=0)
    source: str = Field(min_length=1)
    notes: str = ""


class ObservationImport(BaseModel):
    items: list[InventoryObservation]


class ReviewUpdate(BaseModel):
    status: str
    note: str = ""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/inventory")
def get_inventory():
    return inventory.list_expected()


@app.put("/inventory")
def put_inventory(request: InventoryImport):
    try:
        count = inventory.replace_expected([item.model_dump() for item in request.items])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"saved": count}


@app.get("/inventory/comparison")
def get_inventory_comparison():
    return inventory.compare_expected_to_observed()


@app.put("/inventory/observations")
def put_inventory_observations(request: ObservationImport):
    try:
        count = inventory.replace_observed([item.model_dump() for item in request.items])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"saved": count}


@app.get("/events")
def get_events(status: str | None = None):
    return events.list_candidates(status)


@app.patch("/events/{event_id}/review")
def review_event(event_id: str, request: ReviewUpdate):
    try:
        updated = events.review_candidate(event_id, request.status, request.note)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Movement event not found")
    return {"event_id": event_id, "review_status": request.status, "reviewer_note": request.note}

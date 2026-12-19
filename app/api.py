"""HTTP API for warehouse inventory and human-reviewed movement observations."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import database

app = FastAPI(title="Smart Warehouse Inventory API", version="0.1.0")


class InventoryItem(BaseModel):
    sku: str = Field(min_length=1)
    product_name: str = Field(min_length=1)
    expected_zone: str = Field(min_length=1)
    expected_quantity: int = Field(ge=0)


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
    return database.list_inventory()


@app.put("/inventory")
def put_inventory(request: InventoryImport):
    try:
        count = database.replace_inventory([item.model_dump() for item in request.items])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"saved": count}


@app.get("/inventory/comparison")
def get_inventory_comparison():
    return database.inventory_comparison()


@app.put("/inventory/observations")
def put_inventory_observations(request: ObservationImport):
    try:
        count = database.replace_observations([item.model_dump() for item in request.items])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"saved": count}


@app.get("/events")
def get_events(status: str | None = None):
    events = database.list_events()
    if status:
        events = [event for event in events if event.get("review_status") == status]
    return events


@app.patch("/events/{event_id}/review")
def review_event(event_id: str, request: ReviewUpdate):
    try:
        updated = database.update_event_review(event_id, request.status, request.note)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Movement event not found")
    return {"event_id": event_id, "review_status": request.status, "reviewer_note": request.note}

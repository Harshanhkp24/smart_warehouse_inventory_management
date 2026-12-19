"""SQLite persistence shared by the Streamlit UI and FastAPI."""

import hashlib
import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "warehouse.db"


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize():
    with connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS inventory (
            sku TEXT PRIMARY KEY,
            product_name TEXT NOT NULL,
            expected_zone TEXT NOT NULL,
            expected_quantity INTEGER NOT NULL CHECK(expected_quantity >= 0)
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS movement_events (
            event_id TEXT PRIMARY KEY,
            observed_at TEXT NOT NULL,
            camera_name TEXT NOT NULL,
            zone_name TEXT NOT NULL,
            review_status TEXT NOT NULL DEFAULT 'needs_review',
            reviewer_note TEXT NOT NULL DEFAULT '',
            payload TEXT NOT NULL
        )""")


def list_inventory():
    with connect() as db:
        return [dict(row) for row in db.execute("SELECT * FROM inventory ORDER BY sku")]


def replace_inventory(items):
    normalized = []
    seen = set()
    for item in items:
        sku = str(item.get("sku", "")).strip()
        name = str(item.get("product_name", "")).strip()
        zone = str(item.get("expected_zone", "")).strip()
        quantity = item.get("expected_quantity")
        if not sku or sku in seen or not name or not zone:
            raise ValueError("Each inventory row requires a unique SKU, product name, and expected zone")
        if isinstance(quantity, bool) or not isinstance(quantity, (int, float)) or int(quantity) != quantity or quantity < 0:
            raise ValueError(f"Expected quantity for {sku} must be a non-negative whole number")
        seen.add(sku)
        normalized.append((sku, name, zone, int(quantity)))
    with connect() as db:
        db.execute("BEGIN")
        db.execute("DELETE FROM inventory")
        db.executemany("INSERT INTO inventory VALUES (?, ?, ?, ?)", normalized)
    return len(normalized)


def insert_events(events):
    inserted = []
    with connect() as db:
        for event in events:
            identity = "|".join(str(event.get(key, "")) for key in ("video_name", "camera_name", "track_id", "video_frame", "zone_name"))
            event_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            payload = {**event, "event_id": event_id}
            cursor = db.execute(
                "INSERT OR IGNORE INTO movement_events(event_id, observed_at, camera_name, zone_name, review_status, reviewer_note, payload) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (event_id, str(event.get("observed_at", "")), str(event.get("camera_name", "")), str(event.get("zone_name", "")), "needs_review", "", json.dumps(payload)),
            )
            if cursor.rowcount:
                inserted.append(payload)
    return inserted


def list_events():
    with connect() as db:
        return [json.loads(row[0]) for row in db.execute("SELECT payload FROM movement_events ORDER BY observed_at DESC, event_id")]


def update_event_review(event_id, status, note=""):
    if status not in {"needs_review", "confirmed", "dismissed"}:
        raise ValueError("Unsupported review status")
    with connect() as db:
        row = db.execute("SELECT payload FROM movement_events WHERE event_id = ?", (event_id,)).fetchone()
        if row is None:
            return False
        payload = json.loads(row[0])
        payload.update(review_status=status, reviewer_note=note)
        db.execute("UPDATE movement_events SET review_status = ?, reviewer_note = ?, payload = ? WHERE event_id = ?", (status, note, json.dumps(payload), event_id))
    return True


initialize()

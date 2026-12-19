"""SQLite persistence shared by the Streamlit UI and FastAPI."""

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(os.getenv("WAREHOUSE_DB_PATH", Path(__file__).resolve().parents[1] / "data" / "warehouse.db"))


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
            expected_quantity INTEGER NOT NULL CHECK(expected_quantity >= 0),
            barcode TEXT NOT NULL DEFAULT ''
        )""")
        columns = {row[1] for row in db.execute("PRAGMA table_info(inventory)")}
        if "barcode" not in columns:
            db.execute("ALTER TABLE inventory ADD COLUMN barcode TEXT NOT NULL DEFAULT ''")
        db.execute("""CREATE TABLE IF NOT EXISTS movement_events (
            event_id TEXT PRIMARY KEY,
            observed_at TEXT NOT NULL,
            camera_name TEXT NOT NULL,
            zone_name TEXT NOT NULL,
            review_status TEXT NOT NULL DEFAULT 'needs_review',
            reviewer_note TEXT NOT NULL DEFAULT '',
            payload TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS inventory_observations (
            sku TEXT PRIMARY KEY,
            observed_zone TEXT NOT NULL,
            observed_quantity INTEGER NOT NULL CHECK(observed_quantity >= 0),
            source TEXT NOT NULL,
            notes TEXT NOT NULL DEFAULT '',
            observed_at TEXT NOT NULL
        )""")


def list_inventory():
    with connect() as db:
        return [dict(row) for row in db.execute("SELECT * FROM inventory ORDER BY sku")]


def replace_observations(items):
    normalized = []
    seen = set()
    timestamp = datetime.now(timezone.utc).isoformat()
    for item in items:
        sku = str(item.get("sku", "")).strip()
        zone = str(item.get("observed_zone", "")).strip()
        source = str(item.get("source", "")).strip()
        notes = str(item.get("notes", "")).strip()
        quantity = item.get("observed_quantity")
        if not sku or sku in seen or not zone or not source:
            raise ValueError("Each observation needs a unique SKU, observed zone, and source")
        if isinstance(quantity, bool) or not isinstance(quantity, (int, float)) or int(quantity) != quantity or quantity < 0:
            raise ValueError(f"Observed quantity for {sku} must be a non-negative whole number")
        seen.add(sku)
        normalized.append((sku, zone, int(quantity), source, notes, timestamp))
    with connect() as db:
        db.execute("BEGIN")
        db.execute("DELETE FROM inventory_observations")
        db.executemany("INSERT INTO inventory_observations VALUES (?, ?, ?, ?, ?, ?)", normalized)
    return len(normalized)


def upsert_vision_observations(items):
    """Update only SKUs visible to a quality-gated camera scan."""
    normalized = []
    timestamp = datetime.now(timezone.utc).isoformat()
    seen = set()
    for item in items:
        sku = str(item.get("sku", "")).strip()
        zone = str(item.get("observed_zone", "")).strip()
        quantity = item.get("observed_quantity")
        if not sku or sku in seen or not zone:
            raise ValueError("Each vision observation needs a unique SKU and observed zone")
        if isinstance(quantity, bool) or not isinstance(quantity, (int, float)) or int(quantity) != quantity or quantity < 0:
            raise ValueError(f"Observed quantity for {sku} must be a non-negative whole number")
        seen.add(sku)
        normalized.append((sku, zone, int(quantity), str(item.get("source", "Vision scan")), str(item.get("notes", "")), timestamp))
    with connect() as db:
        db.executemany("""
            INSERT INTO inventory_observations(sku, observed_zone, observed_quantity, source, notes, observed_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(sku) DO UPDATE SET observed_zone=excluded.observed_zone,
                observed_quantity=excluded.observed_quantity, source=excluded.source,
                notes=excluded.notes, observed_at=excluded.observed_at
        """, normalized)
    return len(normalized)


def inventory_comparison():
    with connect() as db:
        expected = [dict(row) for row in db.execute("""
            SELECT i.sku, i.product_name, i.expected_zone, i.expected_quantity,
                   o.observed_zone, o.observed_quantity, o.source, o.notes, o.observed_at
            FROM inventory i LEFT JOIN inventory_observations o ON i.sku = o.sku
            ORDER BY i.sku
        """)]
        unknown = [dict(row) for row in db.execute("""
            SELECT o.sku, o.observed_zone, o.observed_quantity, o.source, o.notes, o.observed_at
            FROM inventory_observations o LEFT JOIN inventory i ON o.sku = i.sku
            WHERE i.sku IS NULL ORDER BY o.sku
        """)]
    for row in expected:
        observed = row["observed_quantity"]
        if observed is None:
            row["variance"] = None
            row["status"] = "not observed"
        else:
            row["variance"] = observed - row["expected_quantity"]
            flags = []
            if row["observed_zone"] != row["expected_zone"]:
                flags.append("wrong zone")
            if row["variance"] < 0:
                flags.append("shortage")
            elif row["variance"] > 0:
                flags.append("overage")
            row["status"] = " + ".join(flags) if flags else "matched"
    return {"items": expected, "unknown_skus": unknown}


def replace_inventory(items):
    normalized = []
    seen = set()
    seen_barcodes = set()
    for item in items:
        sku = str(item.get("sku", "")).strip()
        name = str(item.get("product_name", "")).strip()
        zone = str(item.get("expected_zone", "")).strip()
        barcode = str(item.get("barcode", "")).strip()
        quantity = item.get("expected_quantity")
        if not sku or sku in seen or not name or not zone:
            raise ValueError("Each inventory row requires a unique SKU, product name, and expected zone")
        if isinstance(quantity, bool) or not isinstance(quantity, (int, float)) or int(quantity) != quantity or quantity < 0:
            raise ValueError(f"Expected quantity for {sku} must be a non-negative whole number")
        seen.add(sku)
        if barcode and barcode in seen_barcodes:
            raise ValueError(f"Barcode {barcode} is assigned to more than one SKU")
        if barcode:
            seen_barcodes.add(barcode)
        normalized.append((sku, name, zone, int(quantity), barcode))
    with connect() as db:
        db.execute("BEGIN")
        db.execute("DELETE FROM inventory")
        db.executemany("INSERT INTO inventory(sku, product_name, expected_zone, expected_quantity, barcode) VALUES (?, ?, ?, ?, ?)", normalized)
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

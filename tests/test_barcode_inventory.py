from collections import Counter
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
import cv2

from app import database
from app.barcodes import ean13_svg, qr_code_png, read_inventory_barcodes
from app import video_sources
from app.video_sources import VideoFrame
from app import worker


@pytest.fixture
def isolated_database(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "warehouse-test.db")
    database.initialize()
    return database


def test_inventory_import_preserves_barcode_and_rejects_ambiguous_codes(isolated_database):
    isolated_database.replace_inventory([
        {"sku": "SKU-1", "product_name": "Carton", "expected_zone": "A-01", "expected_quantity": 12, "barcode": "0012345678905"}
    ])

    assert isolated_database.list_inventory()[0]["barcode"] == "0012345678905"
    with pytest.raises(ValueError, match="assigned to more than one SKU"):
        isolated_database.replace_inventory([
            {"sku": "SKU-1", "product_name": "Carton A", "expected_zone": "A-01", "expected_quantity": 12, "barcode": "0012345678905"},
            {"sku": "SKU-2", "product_name": "Carton B", "expected_zone": "A-02", "expected_quantity": 4, "barcode": "0012345678905"},
        ])


def test_existing_inventory_database_gets_optional_barcode_column(tmp_path, monkeypatch):
    database_path = tmp_path / "legacy.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute("CREATE TABLE inventory (sku TEXT PRIMARY KEY, product_name TEXT NOT NULL, expected_zone TEXT NOT NULL, expected_quantity INTEGER NOT NULL)")
        connection.execute("INSERT INTO inventory VALUES ('SKU-1', 'Carton', 'A-01', 12)")
    monkeypatch.setattr(database, "DB_PATH", database_path)

    database.initialize()

    row = database.list_inventory()[0]
    assert row["sku"] == "SKU-1"
    assert row["barcode"] == ""


def test_computer_webcam_source_opens_selected_index(monkeypatch):
    opened = []

    class FakeCapture:
        def isOpened(self):
            return True

        def get(self, _property):
            return 30

        def release(self):
            pass

    monkeypatch.setattr(video_sources.cv2, "VideoCapture", lambda index: opened.append(index) or FakeCapture())

    source = video_sources.OpenCVVideoSource("webcam:1")
    source.close()

    assert opened == [1]


def test_test_label_generator_requires_valid_ean13():
    svg = ean13_svg("2000000000015")

    assert '<svg' in svg
    assert "2000000000015" in svg
    with pytest.raises(ValueError, match="check digit"):
        ean13_svg("2000000000016")


def test_opencv_qr_fallback_reads_downloadable_camera_test_label():
    label = np.frombuffer(qr_code_png("2000000000015"), dtype=np.uint8)
    image = cv2.imdecode(label, cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    counts, unknown = read_inventory_barcodes(
        image,
        [("Receiving", [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)])],
        {"2000000000015": "DEMO-BOX-001"},
    )

    assert counts == Counter({("DEMO-BOX-001", "Receiving"): 1})
    assert not unknown


def test_vision_observations_change_observed_count_not_manager_expected(isolated_database):
    isolated_database.replace_inventory([
        {"sku": "SKU-1", "product_name": "Carton", "expected_zone": "A-01", "expected_quantity": 12, "barcode": "0012345678905"}
    ])
    isolated_database.upsert_vision_observations([
        {"sku": "SKU-1", "observed_zone": "A-01", "observed_quantity": 9, "source": "Barcode scan"}
    ])

    row = isolated_database.inventory_comparison()["items"][0]
    assert row["expected_quantity"] == 12
    assert row["observed_quantity"] == 9
    assert row["status"] == "shortage"


def test_barcode_decoder_maps_known_codes_and_returns_unknowns():
    def barcode(value, center_x):
        return SimpleNamespace(
            text=value,
            position=SimpleNamespace(
                top_left=SimpleNamespace(x=center_x - 2, y=40),
                top_right=SimpleNamespace(x=center_x + 2, y=40),
                bottom_left=SimpleNamespace(x=center_x - 2, y=44),
                bottom_right=SimpleNamespace(x=center_x + 2, y=44),
            ),
        )

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    polygons = [("A-01", [(0, 0), (99, 0), (99, 99), (0, 99)])]
    counts, unknown = read_inventory_barcodes(
        image,
        polygons,
        {"0012345678905": "SKU-1"},
        decoder=lambda _image: [barcode("0012345678905", 20), barcode("UNKNOWN", 70)],
    )

    assert counts == Counter({("SKU-1", "A-01"): 1})
    assert unknown == {("UNKNOWN", "A-01")}


def test_barcode_decoder_matches_zero_prefixed_upc_gtin():
    code = SimpleNamespace(
        text="0012345678905",
        position=SimpleNamespace(
            top_left=SimpleNamespace(x=20, y=20),
            top_right=SimpleNamespace(x=30, y=20),
            bottom_left=SimpleNamespace(x=20, y=30),
            bottom_right=SimpleNamespace(x=30, y=30),
        ),
    )
    counts, unknown = read_inventory_barcodes(
        np.zeros((100, 100, 3), dtype=np.uint8),
        [("A-01", [(0, 0), (99, 0), (99, 99), (0, 99)])],
        {"012345678905": "SKU-1"},
        decoder=lambda _image: [code],
    )

    assert counts == Counter({("SKU-1", "A-01"): 1})
    assert not unknown


def test_zxing_decodes_a_generated_ean13_label():
    zxingcpp = pytest.importorskip("zxingcpp", exc_type=ImportError)
    label = zxingcpp.create_barcode("5901234123457", zxingcpp.BarcodeFormat.EAN13)
    image = label.to_image(scale=6)
    height, width = image.shape[:2]
    counts, unknown = read_inventory_barcodes(
        image,
        [("A-01", [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)])],
        {"5901234123457": "SKU-1"},
    )

    assert counts == Counter({("SKU-1", "A-01"): 1})
    assert not unknown


def test_worker_scans_barcodes_without_a_detection_model(monkeypatch, tmp_path):
    class FakeSource:
        def __init__(self, _source):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def __iter__(self):
            for index in range(1, 4):
                yield VideoFrame(index=index, seconds=float(index), image=np.zeros((480, 640, 3), dtype=np.uint8))

    monkeypatch.setattr(worker, "OpenCVVideoSource", FakeSource)
    monkeypatch.setattr(worker, "assess_frame_quality", lambda _image: {"usable": True, "flags": []})
    monkeypatch.setattr(
        worker,
        "read_inventory_barcodes",
        lambda *_args: (Counter({("SKU-1", "A-01"): 2}), {("UNKNOWN", "A-01")}),
    )

    report = worker.process_video(
        None,
        "rtsp://example.invalid/stream",
        [{"zone_name": "A-01", "polygon_normalized": "0,0;1,0;1,1;0,1"}],
        "Camera A",
        barcode_to_sku={"0012345678905": "SKU-1"},
        barcode_frame_stride=1,
        evidence_dir=tmp_path,
    )

    assert report.inventory_counts == [{
        "sku": "SKU-1",
        "observed_zone": "A-01",
        "observed_quantity": 2,
        "source": "Barcode scan: RTSP camera (example.invalid)",
        "notes": "Distinct visible barcode labels counted within configured zones.",
    }]
    assert report.unknown_barcodes == [{"barcode": "UNKNOWN", "zone_name": "A-01"}]

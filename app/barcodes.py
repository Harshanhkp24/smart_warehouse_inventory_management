"""Barcode-to-SKU recognition helpers for fixed-camera scans."""

from collections import Counter
import re

from app.tracking import zone_at_point


def _barcode_sku(value, barcode_to_sku):
    if value in barcode_to_sku:
        return barcode_to_sku[value]
    candidates = []
    gs1_match = re.search(r"\(01\)(\d{14})", value)
    if gs1_match:
        gtin = gs1_match.group(1)
        candidates.append(gtin)
        if gtin.startswith("0"):
            candidates.append(gtin[1:])
        if gtin.startswith("00"):
            candidates.append(gtin[2:])
    digits = re.sub(r"\D", "", value)
    if len(digits) == 13 and digits.startswith("0"):
        candidates.append(digits[1:])
    elif len(digits) == 12:
        candidates.append("0" + digits)
    matches = {barcode_to_sku[candidate] for candidate in candidates if candidate in barcode_to_sku}
    return next(iter(matches)) if len(matches) == 1 else None


def read_inventory_barcodes(image, polygons, barcode_to_sku, decoder=None):
    """Read visible codes and count known SKU labels by configured zone.

    ``decoder`` is injectable so callers can validate zone and mapping behavior
    without a camera or a barcode library installation.
    """
    if decoder is None:
        import zxingcpp

        decoder = zxingcpp.read_barcodes

    counts = Counter()
    unknown = set()
    for barcode in decoder(image):
        if getattr(barcode, "valid", True) is False:
            continue
        value = str(getattr(barcode, "text", "")).strip()
        if not value:
            continue
        position = getattr(barcode, "position", None)
        if position is None:
            continue
        corners = [
            getattr(position, name, None)
            for name in ("top_left", "top_right", "bottom_left", "bottom_right")
        ]
        if any(point is None for point in corners):
            continue
        center = (
            round(sum(point.x for point in corners) / len(corners)),
            round(sum(point.y for point in corners) / len(corners)),
        )
        zone_name = zone_at_point(center, polygons)
        if zone_name is None:
            continue
        sku = _barcode_sku(value, barcode_to_sku)
        if sku:
            counts[(str(sku), zone_name)] += 1
        else:
            unknown.add((value, zone_name))
    return counts, unknown

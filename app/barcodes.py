"""Barcode-to-SKU recognition helpers for fixed-camera scans."""

from collections import Counter
import re
from types import SimpleNamespace

import cv2
import numpy as np

from app.tracking import zone_at_point

_L_CODES = ("0001101", "0011001", "0010011", "0111101", "0100011", "0110001", "0101111", "0111011", "0110111", "0001011")
_G_CODES = ("0100111", "0110011", "0011011", "0100001", "0011101", "0111001", "0000101", "0010001", "0001001", "0010111")
_R_CODES = ("1110010", "1100110", "1101100", "1000010", "1011100", "1001110", "1010000", "1000100", "1001000", "1110100")
_EAN13_PARITY = ("LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG", "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL")


def ean13_svg(value):
    """Create a printable EAN-13 test label without a native image library."""
    value = str(value).strip()
    if len(value) != 13 or not value.isdigit():
        raise ValueError("EAN-13 labels require exactly 13 digits")
    checksum = (10 - sum(int(digit) * (1 if index % 2 == 0 else 3) for index, digit in enumerate(value[:12])) % 10) % 10
    if checksum != int(value[-1]):
        raise ValueError("The EAN-13 check digit is invalid")
    bits = "101"
    for digit, parity in zip(value[1:7], _EAN13_PARITY[int(value[0])]):
        bits += (_L_CODES if parity == "L" else _G_CODES)[int(digit)]
    bits += "01010"
    bits += "".join(_R_CODES[int(digit)] for digit in value[7:])
    bits += "101"
    module, quiet, bar_height, guard_height = 2, 10, 80, 88
    bars = []
    for index, bit in enumerate(bits):
        if bit == "1":
            is_guard = index < 3 or 45 <= index < 50 or index >= 92
            height = guard_height if is_guard else bar_height
            bars.append(f'<rect x="{(quiet + index) * module}" y="0" width="{module}" height="{height}"/>')
    width = (len(bits) + 2 * quiet) * module
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="108" viewBox="0 0 {width} 108">'
        f'<rect width="100%" height="100%" fill="white"/><g fill="black">{"".join(bars)}</g>'
        f'<text x="{width / 2}" y="104" text-anchor="middle" font-family="monospace" font-size="16">{value}</text></svg>'
    )


def qr_code_png(value):
    """Create a camera-test QR label containing the imported barcode value."""
    encoder = cv2.QRCodeEncoder_create()
    matrix = encoder.encode(str(value))
    image = cv2.resize(matrix, (480, 480), interpolation=cv2.INTER_NEAREST)
    image = cv2.copyMakeBorder(image, 48, 48, 48, 48, cv2.BORDER_CONSTANT, value=255)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError("Could not create the QR test label")
    return encoded.tobytes()


def _opencv_qr_reader(image):
    detector = cv2.QRCodeDetector()
    try:
        found, values, points, _straight = detector.detectAndDecodeMulti(image)
    except (AttributeError, cv2.error):
        found, points = False, None
        value, single_points, _straight = detector.detectAndDecode(image)
        values = [value] if value else []
        points = [single_points] if value and single_points is not None else []
        found = bool(values)
    results = []
    if found and points is not None:
        for value, quad in zip(values, points):
            if not value:
                continue
            corners = np.asarray(quad).reshape(-1, 2)
            if len(corners) < 4:
                continue
            point_objects = [SimpleNamespace(x=float(x), y=float(y)) for x, y in corners[:4]]
            results.append(SimpleNamespace(
                text=value,
                valid=True,
                position=SimpleNamespace(
                    top_left=point_objects[0], top_right=point_objects[1],
                    bottom_left=point_objects[3], bottom_right=point_objects[2],
                ),
            ))
    return results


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
        try:
            import zxingcpp

            decoder = zxingcpp.read_barcodes
        except ImportError:
            # QR labels provide a model-free fallback on machines that cannot
            # load ZXing's native library. Linear UPC/EAN reading needs ZXing.
            decoder = _opencv_qr_reader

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

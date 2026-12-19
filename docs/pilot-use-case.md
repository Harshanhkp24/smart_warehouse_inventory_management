# Practical pilot use case

## Problem the pilot targets

Small and mid-sized warehouses often have a manager-maintained stock file but still rely on periodic manual counts. The first release targets cycle counts of packaged units in a clearly bounded storage or staging area. It compares visible product labels with the manager's SKU list and highlights count and location differences.

This pilot is not a replacement for a WMS, ERP, or security camera system. The manager's inventory remains the expected-stock baseline. Camera scans update observed counts, and a manager investigates discrepancies before changing the source system.

## Operating flow

1. Export inventory from the current system as CSV with `sku`, `product_name`, `expected_zone`, and `expected_quantity`. Include a UPC, EAN, or GTIN in the optional `barcode` column when the product carries a readable label.
2. Configure a site and a camera name for each operational area. Configure a normalized zone polygon over the part of the camera image that represents a physical warehouse zone.
3. Position the camera so package barcodes are large, in focus, well lit, and visible. A wide security camera view usually cannot resolve small labels; use a fixed aisle or count-station view for the pilot.
4. Run a bounded RTSP scan. The system rejects poor-quality frames, reads visible barcodes, maps known codes to SKUs, and counts labels inside configured zones. Codes absent from the manager's list are shown as unknown.
5. Review expected-versus-observed counts, unknown labels, zone mismatches, and movement evidence. Export a CSV for the manager's existing workflow.

## Practical limits

- One inventory row currently represents one SKU and one expected zone. Start the pilot with SKUs assigned to a single mapped zone; multi-location stock needs a location-level inventory model.
- The barcode reader counts readable labels, not hidden units. It cannot infer a full pallet quantity from one visible carton label.
- The laptop-webcam test can use the generated QR label. Linear UPC/EAN reading requires ZXing's native module to load; if Windows Application Control blocks that module, use the QR fallback for a UI test or run the linear-barcode pilot on Linux/an approved machine.
- Multiple packages with readable codes can be counted as separate labels in the same frame. The scan is a cycle-count aid, not a continuous guarantee of stock-on-hand.
- SKU barcode labels need to be visible to the camera. If labels are not visible, use handheld scanning, RFID, or a site-trained recognition model.
- Camera credentials are entered for a scan and are not written to the site configuration. Production deployments should place credentials in a secret store and run a persistent worker near the camera network.

## Pilot acceptance criteria

- The manager can import the real stock export without changing their source system.
- A known, visible barcode maps to the correct SKU and configured zone.
- An unknown barcode is surfaced and does not change any SKU quantity.
- Blurred, dark, or low-resolution footage creates no new counts.
- The inventory comparison updates its observed snapshot while preserving imported expected quantities.
- A manual count in the pilot area is used to measure count accuracy before the workflow is expanded.

## Next integration step

CSV is the first system adapter because it works with most inventory tools. After the pilot validates the SKU and location contract, add a dedicated adapter for the warehouse's actual WMS/ERP API. Keep credentials and vendor-specific fields inside that adapter; do not make camera processing depend on one inventory vendor.

"""
Quick test of Unstructured hi_res extraction.

Install:
    pip install "unstructured[pdf]"
    # system deps (Ubuntu/Debian):
    sudo apt install poppler-utils tesseract-ocr
    # macOS: brew install poppler tesseract

Usage:
    python test_unstructured.py path/to/file.pdf
"""
import json
import sys
from collections import Counter
from pathlib import Path

from unstructured.partition.pdf import partition_pdf
from unstructured.staging.base import elements_to_json

pdf_path = Path(sys.argv[1])
out_dir = Path("unstructured_out") / pdf_path.stem
img_dir = out_dir / "images"
out_dir.mkdir(parents=True, exist_ok=True)

# --- 1. Parse -------------------------------------------------------------
elements = partition_pdf(
    filename=str(pdf_path),
    strategy="hi_res",                      # runs layout detection + table model
    infer_table_structure=True,             # Table.metadata.text_as_html
    extract_image_block_types=["Image"],    # crops saved to disk
    extract_image_block_output_dir=str(img_dir),
    # languages=["eng"],                    # set for OCR on scanned pages
)

elements_to_json(elements, filename=str(out_dir / "elements.json"))

# --- 2. Overview ----------------------------------------------------------
print("\n=== Element counts ===")
for category, n in Counter(el.category for el in elements).most_common():
    print(f"{category:20s} {n}")


# --- 3. Tables as HTML ----------------------------------------------------
def bbox(el):
    c = el.metadata.coordinates
    if not c:
        return None
    xs = [p[0] for p in c.points]
    ys = [p[1] for p in c.points]
    return min(xs), min(ys), max(xs), max(ys)


tables = [el for el in elements if el.category == "Table"]
print(f"\n=== {len(tables)} tables ===")
for i, t in enumerate(tables, 1):
    html = t.metadata.text_as_html or "(no html)"
    (out_dir / f"table_{i}_p{t.metadata.page_number}.html").write_text(html)
    print(f"[table {i}] page {t.metadata.page_number}, html chars: {len(html)}")

# --- 4. Leak check: text elements whose center lies inside a table --------
leaks = []
for el in elements:
    if el.category in ("Table", "Image", "Header", "Footer"):
        continue
    eb = bbox(el)
    if not eb:
        continue
    cx, cy = (eb[0] + eb[2]) / 2, (eb[1] + eb[3]) / 2
    for t in tables:
        if t.metadata.page_number != el.metadata.page_number:
            continue
        tb = bbox(t)
        if tb and tb[0] <= cx <= tb[2] and tb[1] <= cy <= tb[3]:
            leaks.append(el)
            break

print(f"\n=== Text elements inside table regions: {len(leaks)} ===")
for el in leaks[:10]:
    print(f"  p{el.metadata.page_number} [{el.category}] {el.text[:80]!r}")

# --- 5. Images ------------------------------------------------------------
crops = sorted(img_dir.glob("*")) if img_dir.exists() else []
print(f"\n=== {len(crops)} image/table crops saved in {img_dir} ===")

print(f"\nOutputs written to {out_dir}/")

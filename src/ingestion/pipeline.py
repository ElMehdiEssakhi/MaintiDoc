import hashlib
from pathlib import Path

from ingestion.parser import convert_pdf
from ingestion.images import extract_images, describe_image
from ingestion.nodes import chunk_doc
from store.index import get_index, delete_pdf


def file_hash(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n]


def ingest_pdf(pdf_path):
    pdf_path = Path(pdf_path)
    doc_id = file_hash(pdf_path)
    source_name = pdf_path.name

    delete_pdf(doc_id)  # re-ingesting the same file replaces it, no duplicates

    doc = convert_pdf(pdf_path)

    image_records = extract_images(doc, doc_id)
    for rec in image_records:
        rec["description"] = describe_image(rec)

    nodes = chunk_doc(doc, doc_id, source_name, image_records)
    get_index().insert_nodes(nodes)

    counts = {}
    for n in nodes:
        t = n.metadata["type"]
        counts[t] = counts.get(t, 0) + 1
    return {"doc_id": doc_id, "source": source_name, "counts": counts}
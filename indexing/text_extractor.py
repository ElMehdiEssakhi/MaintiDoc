"""Extraction du texte d'une page."""
from pathlib import Path

from config import make_doc


def extract_text(page, page_number: int, source: str,text_dir: Path, digest: str) -> list:
    text = page.get_text("text").strip()
    if not text:  # page vide ou scannée (OCR à prévoir plus tard)
        return []
    
    text_dir.mkdir(parents=True, exist_ok=True)
    (text_dir / f"{digest[:12]}_page{page_number:03d}_text.txt").write_text(text, encoding="utf-8")

    return [
        make_doc(
            text,
            doc_id=f"{digest[:12]}_page{page_number:03d}_text",
            source=source,
            page=page_number,
            content_type="text",
            document_id=digest,
        )
    ]

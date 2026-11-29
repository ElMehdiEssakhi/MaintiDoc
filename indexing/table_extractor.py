"""Extraction des tableaux d'une page, convertis en Markdown."""
from config import make_doc
from pathlib import Path

ROWS_PER_CHUNK = 15  # un gros tableau est coupé, l'en-tête est répété


def _clean(cell) -> str:
    if cell is None:
        return ""
    return str(cell).replace("\n", " ").replace("|", "\\|").strip()


def _to_markdown(header: list, rows: list) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in rows:
        row = (row + [""] * len(header))[: len(header)]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def extract_tables(page, page_number: int, source: str,table_dir: Path, digest: str) -> list:
    docs = []

    table_dir.mkdir(parents=True, exist_ok=True)
    for t_index, table in enumerate(page.find_tables().tables, start=1):
        rows = [[_clean(c) for c in row] for row in table.extract()]
        if len(rows) < 2:  # faux positif (une seule ligne)
            continue
        header, body = rows[0], rows[1:]
        for part, start in enumerate(range(0, len(body), ROWS_PER_CHUNK), start=1):
            chunk_rows = body[start : start + ROWS_PER_CHUNK]
            markdown = _to_markdown(header, chunk_rows)
            docs.append(
                make_doc(
                    f"Tableau {t_index}, page {page_number}\n{markdown}",
                    doc_id=f"{digest[:12]}_page{page_number:03d}_table{t_index}_{part}",
                    source=source,
                    page=page_number,
                    content_type="table",
                    table_index=t_index,
                    document_id=digest,
                )
            )
            (table_dir / f"{digest[:12]}_page{page_number:03d}_table{t_index}_{part}.txt").write_text(markdown, encoding="utf-8")
        
    return docs

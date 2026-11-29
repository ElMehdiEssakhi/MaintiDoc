"""Extraction des images d'une page (sauvegarde sur disque uniquement).

Étape 1 : on ne les indexe pas. L'étape 2 ajoutera la description
(modèle de vision) et l'embedding CLIP.
"""
from pathlib import Path

MIN_SIZE = 100  # ignore logos et icônes


def extract_images(pdf, page, page_number: int, digest: str,image_dir: Path, seen: set) -> list:
    """Retourne une liste de dicts : {path, page, index}.

    `seen` contient les xref déjà traités (images répétées sur chaque page).
    """
    image_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for index, info in enumerate(page.get_images(full=True), start=1):
        xref = info[0]
        if xref in seen:
            continue
        seen.add(xref)

        try:
            data = pdf.extract_image(xref)
            if data["width"] < MIN_SIZE or data["height"] < MIN_SIZE:
                continue

            path = image_dir / f"{digest[:12]}_page{page_number:03d}_image{index}.{data['ext']}"
            path.write_bytes(data["image"])
            results.append(
                {"path": str(path.resolve()), "page": page_number, "index": index}
            )
        except Exception as exc:
            print(f"Image ignorée (page {page_number}, #{index}) : {exc}")

    return results

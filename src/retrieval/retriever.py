from pathlib import Path
import base64
from config import TOP_K, MAX_IMAGES
from store.index import get_index

SRC_DIR = Path(__file__).resolve().parents[1]


def resolve_image_path(path):
    """Rows indexed before IMAGES_ROOT became absolute store paths relative to src/."""
    p = Path(path)
    if p.is_absolute():
        return p
    candidate = SRC_DIR / p
    return candidate if candidate.exists() else p


def image_to_data_url(path):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return f"data:image/png;base64,{data}"

def retrieve(question, k=TOP_K, max_images=MAX_IMAGES):
    hits = get_index().as_retriever(similarity_top_k=k).retrieve(question)

    context_parts, images, pages = [], [], set()
    for h in hits:
        m = h.node.metadata
        if m.get("page"):
            pages.add(m["page"])
        if m.get("type") == "image":
            path = m.get("image_path")
            if not path:
                continue
            path = resolve_image_path(path)
            if len(images) < max_images and Path(path).exists():
                images.append({"path": str(path), "page": m.get("page"), "data_url": image_to_data_url(path)})  # real image; the description is for retrieval only
        else:
            context_parts.append(f"[{m.get('source')} p.{m.get('page')}] {h.node.get_content()}")

    return {
        "context": "\n\n---\n\n".join(context_parts),
        "images": images,
        "pages": sorted(pages),
    }
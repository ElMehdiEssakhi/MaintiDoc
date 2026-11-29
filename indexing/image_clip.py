"""Embeddings CLIP (OpenCLIP laion2b_s34b_b79k) des images, dans une seconde table PGVector.

Image -> vecteur de 512 dimensions. Une requête texte est encodée par CLIP
dans le même espace, ce qui permet la recherche texte -> image.
"""
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import (MetadataFilter, MetadataFilters,
                                            VectorStoreQuery)
from llama_index.vector_stores.postgres import PGVectorStore

from config import DATABASE

# ViT-B-32 pré-entraîné avec le tag OpenCLIP "laion2b_s34b_b79k"
CLIP_MODEL = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
CLIP_DIM = 512
CLIP_TABLE = "image_clip"   # la vraie table s'appelle data_image_clip

_model = None
_processor = None


def _load_clip():
    global _model, _processor
    if _model is None:  # chargé une seule fois
        _processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
        _model = CLIPModel.from_pretrained(CLIP_MODEL)
        _model.eval()
    return _model, _processor


def encode_image(path: str) -> list:
    model, processor = _load_clip()
    image = Image.open(path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        features = model.get_image_features(**inputs)
    features = features / features.norm(dim=-1, keepdim=True)
    return features[0].tolist()


def encode_text(query: str) -> list:
    model, processor = _load_clip()
    inputs = processor(
        text=[query], return_tensors="pt", padding=True,
        truncation=True, max_length=77,   # limite de CLIP
    )
    with torch.no_grad():
        features = model.get_text_features(**inputs)
    features = features / features.norm(dim=-1, keepdim=True)
    return features[0].tolist()


def _get_store() -> PGVectorStore:
    return PGVectorStore.from_params(
        **DATABASE, table_name=CLIP_TABLE, embed_dim=CLIP_DIM
    )


def index_images_clip(images: list, source: str, digest: str):
    if not images:
        return

    store = _get_store()

    # Évite les doublons si le PDF est réindexé.
    store.delete_nodes(
        filters=MetadataFilters(filters=[MetadataFilter(key="pdf_id", value=digest)])
    )

    nodes = []
    for img in images:
        nodes.append(
            TextNode(
                id_=f"{digest}_p{img['page']}_img{img['index']}_clip",
                text=f"Image page {img['page']} de {source}",
                embedding=encode_image(img["path"]),
                metadata={
                    "source": source,
                    "page": img["page"],
                    "content_type": "image",
                    "image_path": img["path"],
                    "pdf_id": digest,
                },
            )
        )

    store.add(nodes)
    print(f"{len(nodes)} image(s) indexée(s) avec CLIP ({CLIP_MODEL}).")


def search_images(query: str, top_k: int = 3):
    result = _get_store().query(
        VectorStoreQuery(query_embedding=encode_text(query), similarity_top_k=top_k)
    )
    for node, score in zip(result.nodes, result.similarities):
        print(f"{score:.3f}  page {node.metadata['page']}  {node.metadata['image_path']}")
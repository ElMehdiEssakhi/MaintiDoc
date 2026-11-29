"""Étape 1 : PDF -> texte + tableaux -> embeddings bge-m3 -> PGVector.

Usage : python index.py mon_fichier.pdf [--output extracted]
"""
import argparse
import hashlib
from pathlib import Path

import pymupdf
from llama_index.core import Settings, StorageContext, VectorStoreIndex
#from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.node_parser import TokenTextSplitter
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

from config import (CHUNK_OVERLAP, CHUNK_SIZE, DATABASE, EMBED_DIM,
                    EMBED_MODEL, TABLE_NAME)
from image_extractor import extract_images
from table_extractor import extract_tables
from text_extractor import extract_text


def extract_pdf(pdf_path: str, output_dir: str):
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"PDF introuvable ou invalide : {pdf_path}")

    digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    image_dir = Path(output_dir) / "images"
    text_dir = Path(output_dir) / "text"
    table_dir = Path(output_dir) / "tables"
    documents, images, seen = [], [], set()

    with pymupdf.open(pdf_path) as pdf:
        for i, page in enumerate(pdf, start=1):
            try:
                found = page.find_tables().tables
            except Exception as exc:
                print(f"Page {i}: détection des tableaux échouée : {exc}")
                found = []
        
            texts = extract_text(page, i, pdf_path.name, text_dir, digest,[t.bbox for t in found])
            tables = extract_tables(found, i, pdf_path.name, table_dir, digest)
            imgs = extract_images(pdf, page, i, digest, image_dir, seen)

            documents += texts + tables
            images += imgs
            print(f"Page {i}: {len(texts)} texte, {len(tables)} tableau(x), "
                  f"{len(imgs)} image(s)")

    return documents, images, digest


def index_documents(documents, digest):
    if not documents:
        raise ValueError("Aucun contenu exploitable dans le PDF.")

    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    Settings.llm = None  # pas de LLM nécessaire pour l'indexation

    vector_store = PGVectorStore.from_params(
        **DATABASE,
        table_name=TABLE_NAME,
        embed_dim=EMBED_DIM,
        hnsw_kwargs={
            "hnsw_m": 16,
            "hnsw_ef_construction": 64,
            "hnsw_ef_search": 40,
            "hnsw_dist_method": "vector_cosine_ops",
        },
    )

    # Évite les doublons si le même PDF est réindexé.
    vector_store.delete_nodes(
        filters=MetadataFilters(
            filters=[MetadataFilter(key="document_id", value=digest)]
        )
    )

    VectorStoreIndex.from_documents(
        documents,
        storage_context=StorageContext.from_defaults(vector_store=vector_store),
        transformations=[TokenTextSplitter(chunk_size=CHUNK_SIZE,
                                          chunk_overlap=CHUNK_OVERLAP)],
        show_progress=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extraction et indexation d'un PDF")
    parser.add_argument("pdf", help="Chemin du PDF")
    parser.add_argument("--output", default="extracted", help="Dossier des images")
    args = parser.parse_args()

    docs, images, digest = extract_pdf(args.pdf, args.output)
    print(f"\n{len(docs)} documents (texte + tableaux), {len(images)} image(s) extraites")

    index_documents(docs, digest)
    print("Indexation terminée dans PostgreSQL / PGVector.")

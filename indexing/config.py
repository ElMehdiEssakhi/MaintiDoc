"""Configuration commune + fabrique de Documents LlamaIndex."""
import os
from dotenv import load_dotenv
from llama_index.core import Document

load_dotenv()

DATABASE = {
    "host": os.getenv("PG_HOST", "localhost"),
    "port": int(os.getenv("PG_PORT", "5432")),
    "database": os.getenv("PG_DATABASE", "pdf_rag"),
    "user": os.getenv("PG_USER", "pdf_user"),
    "password": os.getenv("PG_PASSWORD", ""),
}

EMBED_MODEL = "BAAI/bge-m3"
EMBED_DIM = 1024
TABLE_NAME = "pdf_embeddings"   # la vraie table s'appelle data_pdf_embeddings
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


def make_doc(text: str, doc_id: str, **metadata) -> Document:
    """Crée un Document avec un id stable.

    Les métadonnées sont exclues du texte embeddé (le vecteur ne représente
    que le contenu) et seul document_id est caché au LLM.
    """
    return Document(
        text=text,
        id_=doc_id,
        metadata=metadata,
        excluded_embed_metadata_keys=list(metadata.keys()),
        excluded_llm_metadata_keys=["document_id"],
    )

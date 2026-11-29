from pathlib import Path
from dotenv import load_dotenv
import os
load_dotenv()


# ---------- models ----------
EMBED_MODEL = "BAAI/bge-m3"
EMBED_DIM = 1024

# FreeLLMAPI: local OpenAI-compatible router on port 3001.
# Set LLM_API_KEY to the unified key from the FreeLLMAPI dashboard.
LLM_BASE_URL = "http://localhost:3001/v1"
LLM_API_KEY = os.getenv("LLM_API_KEY", "freellmapi-local")
LLM = "auto"      # "auto", "auto:fast", "auto:smart", a profile, or a model id
VLM = "auto"                                  # kept for backwards compatibility

# ---------- postgres / pgvector ----------
PG = dict(
        host=os.getenv("PG_HOST", "localhost"),
        port=int(os.getenv("PG_PORT", 5432)),
        database=os.getenv("PG_DATABASE", "pdf_rag"),
        user=os.getenv("PG_USER", "pdf_user"),
        password=os.getenv("PG_PASSWORD"),
    )
TABLE_NAME = "docling_nodes"          # pgvector table becomes data_docling_nodes

# ---------- ingestion ----------
SRC_DIR = Path(__file__).resolve().parent
IMAGES_ROOT = SRC_DIR / "data" / "images"   # absolute: independent of the CWD
MIN_IMG_PX = 100
CHUNK_TOKENS = 512

# ---------- retrieval / generation ----------
TOP_K = 6
MAX_IMAGES = 3
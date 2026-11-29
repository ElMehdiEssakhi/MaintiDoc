# MaintiDoc

**Agentic RAG over your PDFs.** Ask questions about your documents; answers are grounded in retrieved text **and figures**, with page numbers and a retrieval trace. Built with [Docling](https://github.com/docling-project/docling), [LlamaIndex](https://www.llamaindex.com/), [LangGraph](https://langchain-ai.github.io/langgraph/), PostgreSQL + [pgvector](https://github.com/pgvector/pgvector), and [Streamlit](https://streamlit.io/).

## How it works

1. **Ingest** — a PDF is parsed with Docling (no OCR; accurate table structure; figures extracted), split into text / table / image nodes, and embedded.
   - Text chunks: `HybridChunker`, ~512 tokens, metadata-aware.
   - Tables: kept as raw Markdown (+ caption).
   - Figures: saved under `src/data/images/<doc_id>/`, embedded using a **vision-capable LLM description** (with retries); small images (`< MIN_IMG_PX`, 100px) skipped.
2. **Store** — embeddings `BAAI/bge-m3` (1024-dim) in PostgreSQL + pgvector, table `docling_nodes` (physical table `data_docling_nodes`).
   - Re-ingesting the same file replaces it: `doc_id` = SHA-256 of the file (first 16 hex chars); old nodes + extracted images are deleted first.
3. **Retrieve + answer** — a LangGraph agent (`agent → tools → attach_images → agent`, `recursion_limit=12`, `temperature=0`) calls `retrieve_tool`:
   - `similarity_top_k = TOP_K = 6`, up to `MAX_IMAGES = 3` figures.
   - Retrieved text → tool content; figures → `ToolMessage.artifact`, re-injected as image blocks (base64 data URLs) in a follow-up message so a vision model can see them. Real image is used for display; the description is for retrieval only.
   - Page numbers are collected and cited; system prompt instructs the model to call `retrieve_tool` first and say so if the answer isn't there.

## Requirements

- **Python 3.14** (see `.python-version`); **[uv](https://docs.astral.sh/uv/)** (`uv.lock`, `.venv`)
- **PostgreSQL + pgvector** — `docker-compose.yml` provides `pgvector/pgvector:pg16`
  - db `pdf_rag`, user `pdf_user`, password `123`, port `5432` (dev defaults; override via env)
- An **OpenAI-compatible LLM endpoint with a vision-capable model**
  - default `LLM_BASE_URL = http://localhost:3001/v1` (comment in `src/config.py`: FreeLLMAPI local router on port 3001)
  - `LLM = "auto"` (`"auto"`, `"auto:fast"`, `"auto:smart"`, a profile, or a model id)
- Local embedding model `BAAI/bge-m3` (downloaded from Hugging Face; optional `HF_TOKEN`)

## Setup

```bash
# 1. install locked dependencies into .venv
uv sync

# 2. create .env (it is git-ignored; see keys below)
#    PG_HOST=localhost
#    PG_PORT=5432
#    PG_DATABASE=pdf_rag
#    PG_USER=pdf_user
#    PG_PASSWORD=123
#    LLM_API_KEY=...        # key for your OpenAI-compatible router; default "freellmapi-local"
#    HF_TOKEN=...           # optional, Hugging Face

# 3. start PostgreSQL + pgvector
docker compose up -d
```

Notes: `.env` is loaded with `python-dotenv`. The app reads **`PG_HOST`, `PG_PORT`, `PG_DATABASE`, `PG_USER`, `PG_PASSWORD`, `LLM_API_KEY`** (+ `HF_TOKEN` by Hugging Face). `LLM_BASE_URL`, `LLM`, embedding model, and retrieval knobs are set in `src/config.py`. (The UI references a `.env.example` template, but that file isn't in the repo.)

## Run

```bash
uv run streamlit run src/streamlit_app.py   # or: streamlit run src/streamlit_app.py
```

- Run from the **repo root** (`src/streamlit_app.py` fixes up `sys.path` itself).
- **UI:** sidebar → upload a PDF → **Ingest**; chat with **top-k=6** chunks + up to 3 figures; "Retrieval trace" expander; "Clear chat". PDFs are stored in `documents/`; figures extracted to `src/data/images/`.
- Page title `MaintiDoc`; app expects the LLM/router and pgvector to be reachable.

## Ingest a PDF (CLI / tests)

Run from `src/`:

```bash
cd src
python test_ingest.py      # ingest ../documents/test.pdf
python test_retrieve.py    # retrieve("a question your PDF can answer")
python -m agent.test       # tool-only check of retrieve_tool
python -m agent.agent      # agent smoke test
```

Programmatically:

```python
from models import setup_llm, setup_embed_model
setup_llm(); setup_embed_model()          # must run before ingesting
from ingestion.pipeline import ingest_pdf
print(ingest_pdf("documents/test.pdf"))   # -> {"doc_id", "source", "counts"}
```

`test_ingest.py` must run from `src/` (`../documents/test.pdf`).

## Sample evaluation

`questions_test_rag.csv` — French test questions (`id,question,reponse_attendue,document_source,type,modalite`) for the sample PDFs in `documents/`.

## Project layout

```
MaintiDoc/
├── src/
│   ├── streamlit_app.py     # Streamlit UI entry point
│   ├── config.py            # models, PostgreSQL, ingestion, retrieval settings
│   ├── models.py            # setup_llm() / setup_embed_model()
│   ├── agent/               # LangGraph agent
│   │   ├── graph.py         # agent -> tools -> attach_images -> agent
│   │   ├── tools.py         # retrieve_tool (content + artifact)
│   │   ├── prompts.py       # SYSTEM_PROMPT
│   │   ├── agent.py         # smoke test (python -m agent.agent)
│   │   └── test.py          # tool-only check (python -m agent.test)
│   ├── ingestion/
│   │   ├── parser.py        # Docling DocumentConverter
│   │   ├── pipeline.py      # ingest_pdf(): parse -> images -> chunk -> insert
│   │   ├── images.py        # extract_images + describe_image (VLM, retries)
│   │   └── nodes.py         # HybridChunker + LlamaIndex TextNodes
│   ├── retrieval/retriever.py # retrieve(): top-k + images + pages
│   ├── store/index.py       # PGVectorStore, get_index, delete_pdf
│   ├── app/streamlit_app.py # (empty placeholder)
│   ├── test_ingest.py       # CLI ingest test
│   └── test_retrieve.py     # CLI retrieval test
├── indexing/                # standalone alternative pipeline (see below)
├── documents/               # input PDFs
├── questions_test_rag.csv   # sample French eval questions
├── docker-compose.yml       # PostgreSQL + pgvector
├── pyproject.toml / uv.lock # project + locked deps
├── .python-version          # 3.14
└── .env / .gitignore
```

## `src/config.py` reference

| Setting | Default | Meaning |
|---|---|---|
| `EMBED_MODEL` | `BAAI/bge-m3` | HuggingFace embedding model |
| `EMBED_DIM` | `1024` | embedding dimension |
| `LLM_BASE_URL` | `http://localhost:3001/v1` | OpenAI-compatible router |
| `LLM_API_KEY` | env `LLM_API_KEY`, `freellmapi-local` | API key |
| `LLM` / `VLM` | `auto` | model id / profile |
| `PG_*` | `localhost`/`5432`/`pdf_rag`/`pdf_user`/env `PG_PASSWORD` | PostgreSQL connection |
| `TABLE_NAME` | `docling_nodes` | pgvector table (→ `data_docling_nodes`) |
| `IMAGES_ROOT` | `src/data/images` | extracted figure output |
| `MIN_IMG_PX` | `100` | min figure size |
| `CHUNK_TOKENS` | `512` | chunk size |
| `TOP_K` | `6` | retrieved chunks |
| `MAX_IMAGES` | `3` | figures per answer |

## Standalone `indexing/` pipeline

A second, experimental pipeline (standalone scripts, mostly French comments) using **Unstructured + PyMuPDF** instead of Docling, plus optional **CLIP image embeddings** into a second table. Outputs to `unstructured_out/`, `extracted/`, `docling_out/`, `output/`, `data/` (git-ignored). Not required for the main `src/` app.

```bash
cd indexing
python index.py mon_fichier.pdf [--output extracted]   # text + tables + images -> bge-m3 -> PGVector
python test_unstructured.py                            # Unstructured extraction test
```

- chunking `CHUNK_SIZE=800`, `CHUNK_OVERLAP=120`; table `pdf_embeddings` (→ `data_pdf_embeddings`); HNSW (`vector_cosine_ops`); same `PG_*` env; `EMBED_MODEL=BAAI/bge-m3`; no LLM needed for indexing.
- `image_clip.py` — OpenCLIP `laion2b_s34b_b79k` image embeddings in a second PGVector table + image search.

## Notes

- **Secrets:** `.env` is git-ignored; never commit keys. The `docker-compose.yml` password `123` is a local dev default.
- **Generated artifacts** (`.venv`, `__pycache__`, `.ipynb_checkpoints`, `unstructured_out/`, `docling_out/`, `extracted/`, `indexing/output/`, `indexing/data/`, `src/data/images/`, …) are git-ignored — see `.gitignore`.
- **Documents are French-language PDFs** in the samples; the agent answers in the user's language.
- A **vision-capable** model is required (figures are passed as images), not just a text model.

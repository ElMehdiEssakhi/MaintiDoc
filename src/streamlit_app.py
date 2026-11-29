"""Streamlit UI for MaintiDoc.

Run from the repo root:
    streamlit run src/streamlit_app.py
"""

import sys
import traceback
from pathlib import Path

# Streamlit runs this file directly; make the flat imports in src/ resolvable.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from config import LLM, LLM_API_KEY, LLM_BASE_URL, MAX_IMAGES, TOP_K

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ROOT / "documents"

st.set_page_config(page_title="MaintiDoc", page_icon="📄", layout="wide")


# ---------------------------------------------------------------- agent ----
@st.cache_resource(show_spinner="Loading embedding model…")
def get_graph():
    from agent.graph import graph
    return graph


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        )
    return str(content or "")


def run_agent(question: str) -> dict:
    from langchain_core.messages import AIMessage, ToolMessage

    result = get_graph().invoke(
        {"messages": [{"role": "user", "content": question}], "attached": []},
        config={"recursion_limit": 12},
    )

    answer, images, pages, trace = "", [], [], []
    for message in result["messages"]:
        if isinstance(message, ToolMessage):
            artifact = message.artifact or {}
            pages = sorted(set(pages) | set(artifact.get("pages", [])))
            for image in artifact.get("images", []):
                if image["path"] not in {i["path"] for i in images}:
                    images.append({"path": image["path"], "page": image.get("page")})
            trace.append(
                f"retrieve_tool → {len(artifact.get('images', []))} figure(s), "
                f"pages {artifact.get('pages') or '—'}"
            )
        elif isinstance(message, AIMessage):
            if message.tool_calls:
                trace.append(
                    "model called: " + ", ".join(c["name"] for c in message.tool_calls)
                )
            elif text_of(message.content).strip():
                answer = text_of(message.content)

    return {
        "question": question,
        "answer": answer or "_(the agent returned no answer)_",
        "images": images,
        "pages": pages,
        "trace": trace or ["no tool call — answered directly"],
    }


def render_assistant(turn: dict) -> None:
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])

        if turn["images"]:
            columns = st.columns(min(3, len(turn["images"])))
            for column, image in zip(columns, turn["images"]):
                column.image(image["path"], caption=f"p.{image['page']}")

        if turn["pages"]:
            st.caption("pages: " + ", ".join(str(p) for p in turn["pages"]))

        with st.expander("Retrieval trace"):
            for line in turn["trace"]:
                st.write("•", line)


def render_turn(turn: dict) -> None:
    with st.chat_message("user"):
        st.write(turn["question"])
    render_assistant(turn)


# -------------------------------------------------------------- sidebar ----
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Connection")
    st.caption(f"model: `{LLM}`")
    st.caption(f"router: `{LLM_BASE_URL}`")
    if LLM_API_KEY and LLM_API_KEY != "freellmapi-local":
        st.caption(f"key: `{LLM_API_KEY[:8]}…`")
    else:
        st.warning("LLM_API_KEY is not set in .env")

    st.divider()
    st.header("Documents")
    upload = st.file_uploader("Add a PDF", type=["pdf"])
    if upload is not None and st.button("Ingest", type="primary"):
        destination = DOCUMENTS / upload.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(upload.getvalue())

        with st.status(f"Ingesting {upload.name}…", expanded=True) as status:
            try:
                from models import setup_embed_model, setup_llm

                setup_llm()
                setup_embed_model()

                from ingestion.pipeline import ingest_pdf

                info = ingest_pdf(destination)
                status.update(label="Ingest complete", state="complete")
                st.json(info)
            except Exception:
                status.update(label="Ingest failed", state="error")
                st.code(traceback.format_exc())

    st.divider()
    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()

# ----------------------------------------------------------------- main ----
st.title("📄 MaintiDoc")
st.caption(
    f"Agentic RAG over your PDFs · top-{TOP_K} chunks · up to {MAX_IMAGES} figures per answer"
)

for turn in st.session_state.history:
    render_turn(turn)

question = st.chat_input("Ask about your documents…")
if question:
    with st.chat_message("user"):
        st.write(question)

    turn = None
    with st.spinner("Searching and answering…"):
        try:
            turn = run_agent(question)
        except Exception:
            st.error("The agent failed. Full traceback below.")
            st.code(traceback.format_exc())

    if turn is not None:
        st.session_state.history.append(turn)
        render_assistant(turn)

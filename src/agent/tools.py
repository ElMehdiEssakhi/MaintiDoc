from langchain_core.tools import tool

from retrieval.retriever import retrieve


@tool(response_format="content_and_artifact")
def retrieve_tool(question: str):
    """Retrieve relevant document chunks and figures for a question.

    Returns the matching text as tool content (visible to the model) and the
    figures as an artifact (not sent to the model; injected afterwards as a
    user message by the attach_images node).
    """
    result = retrieve(question)

    content = result["context"] or "(no text matched)"
    artifact = {
        "images": result["images"],   # [{"path", "page", "data_url"}]
        "pages": result["pages"],
    }
    return content, artifact
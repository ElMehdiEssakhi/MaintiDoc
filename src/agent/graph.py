"""Agent graph: agent -> tools -> attach_images -> agent -> END.

The tool keeps figures in ToolMessage.artifact, which is never sent to the
model. The attach_images node turns them into a HumanMessage with image
blocks, so the next model call can actually see the figures.
"""

from typing import Annotated, TypedDict

from langchain_core.messages import (AIMessage, AnyMessage, HumanMessage,
                                     SystemMessage, ToolMessage)
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from agent.prompts import SYSTEM_PROMPT
from agent.tools import retrieve_tool
from config import LLM, LLM_API_KEY, LLM_BASE_URL, MAX_IMAGES
from models import setup_embed_model

# query embedding is needed by retrieval (the LLM is only used by the agent)
setup_embed_model()


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    attached: list[str]          # image paths already shown to the model


model = ChatOpenAI(
    model=LLM,
    base_url=LLM_BASE_URL,       # http://localhost:3001/v1
    api_key=LLM_API_KEY,
    temperature=0,
    timeout=300,
    max_retries=5,
).bind_tools([retrieve_tool])


def agent_node(state: State):
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    return {"messages": [model.invoke(messages)]}


def attach_images(state: State):
    """Consume the artifacts of the latest tool batch and attach the images."""
    messages = state["messages"]

    # tool messages produced by the most recent model turn only
    last_ai = max(
        (i for i, m in enumerate(messages)
         if isinstance(m, AIMessage) and m.tool_calls),
        default=None,
    )
    if last_ai is None:
        return {}

    batch = [m for m in messages[last_ai + 1:] if isinstance(m, ToolMessage)]

    seen = set(state.get("attached", []))
    room = MAX_IMAGES - len(seen)
    if room <= 0:
        return {}

    images = [
        img
        for m in batch
        for img in (m.artifact or {}).get("images", [])
        if img.get("path") and img["path"] not in seen
    ][:room]

    if not images:
        return {}

    blocks = [{"type": "text",
               "text": "Figures retrieved for the current question:"}]
    blocks += [{"type": "image_url", "image_url": {"url": img["data_url"]}}
               for img in images]

    return {
        "messages": [HumanMessage(content=blocks)],
        "attached": list(seen) + [img["path"] for img in images],
    }


def route(state: State):
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END


def build_graph():
    graph = StateGraph(State)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode([retrieve_tool]))
    graph.add_node("attach_images", attach_images)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "attach_images")
    graph.add_edge("attach_images", "agent")
    return graph.compile()


graph = build_graph()

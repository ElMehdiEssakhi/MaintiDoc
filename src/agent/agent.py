"""Smoke test for the agent graph. Run from src/: python -m agent.agent"""

import sys

from agent.graph import graph

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def ask(question: str) -> dict:
    result = graph.invoke({
        "messages": [{"role": "user", "content": question}],
        "attached": [],
    })
    return {
        "answer": result["messages"][-1].content,
        "images": result["attached"],
        "messages": result["messages"],
    }


if __name__ == "__main__":
    q = ("In the scaled dot-product attention figure, list the boxes in "
         "order from the Q and K inputs to the output.")
    out = ask(q)

    for m in out["messages"]:
        kind = type(m).__name__
        tool_calls = getattr(m, "tool_calls", None)
        artifact = getattr(m, "artifact", None)
        if tool_calls:
            print(f"[{kind}] tool_calls={[c['name'] for c in tool_calls]}")
        elif artifact:
            print(f"[{kind}] artifact images={len(artifact.get('images', []))}")
        else:
            print(f"[{kind}] {str(m.content)[:120]}")

    print("\nANSWER:", out["answer"])
    print("IMAGES:", out["images"])

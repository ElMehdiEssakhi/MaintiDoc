"""Tool-only check. Run from src/: python -m agent.test

Direct .invoke() returns just the content string (no tool_call_id), so call
.func to see the (content, artifact) pair that ToolNode stores on ToolMessage.
"""

import sys

from models import setup_embed_model

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

setup_embed_model()

from agent.tools import retrieve_tool

content, artifact = retrieve_tool.func(question="whats attention")
print("content:", content[:300])
print("pages:", artifact["pages"])
print("images:", [img["path"] for img in artifact["images"]])

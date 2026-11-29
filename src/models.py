from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.core import Settings
from config import EMBED_MODEL, LLM, LLM_API_KEY, LLM_BASE_URL


def setup_llm():
    Settings.llm = OpenAILike(
        model=LLM,                       # must be a vision-capable model for image nodes
        api_base=LLM_BASE_URL,           # http://localhost:3001/v1
        api_key=LLM_API_KEY,
        is_chat_model=True,
        context_window=8192,
        max_tokens=4096,
        timeout=300.0,
        max_retries=5,
    )


def setup_embed_model():
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)

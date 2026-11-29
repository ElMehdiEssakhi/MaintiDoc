from models import setup_llm, setup_embed_model
setup_llm(); setup_embed_model()

from retrieval.retriever import retrieve
r = retrieve("a question your PDF can answer")
print(r["pages"], r["images"])
print(r["context"][:500])
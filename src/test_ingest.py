from models import setup_llm, setup_embed_model
setup_llm(); setup_embed_model()   # must run before ingesting

from ingestion.pipeline import ingest_pdf
print(ingest_pdf("../documents/test.pdf"))
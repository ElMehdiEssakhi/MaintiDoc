from transformers import AutoTokenizer
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc import DocItemLabel
from llama_index.core.schema import TextNode, NodeRelationship, RelatedNodeInfo
from config import CHUNK_TOKENS, EMBED_MODEL

chunker = HybridChunker(
    tokenizer=HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(EMBED_MODEL),
        max_tokens=CHUNK_TOKENS,
    )
)

def make_node(text,doc_id,source_name, **meta):
    node = TextNode(text=text, metadata={"doc_id": doc_id, "source": source_name, **meta})
    node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id=doc_id)
    node.excluded_embed_metadata_keys = ["doc_id", "source", "type", "page", "image_path"]
    node.excluded_llm_metadata_keys = ["doc_id", "source", "type", "page", "image_path", "headings"]
    return node

def chunk_doc(doc, doc_id, source_name,image_records):
    nodes = []

    # text chunks (skip chunks that are only tables, tables are handled below)
    for chunk in chunker.chunk(doc):
        items = chunk.meta.doc_items
        if items and all(i.label == DocItemLabel.TABLE for i in items):
            continue
        page = items[0].prov[0].page_no if items and items[0].prov else None
        nodes.append(make_node(chunk.text, doc_id=doc_id, source_name=source_name, type="text", page=page,
                            headings=" > ".join(chunk.meta.headings or [])))

    # tables as raw markdown
    for table in doc.tables:
        md = table.export_to_markdown(doc=doc)
        cap = table.caption_text(doc) or ""
        page = table.prov[0].page_no if table.prov else None
        nodes.append(make_node((cap + "\n\n" + md).strip(), doc_id=doc_id, source_name=source_name, type="table", page=page, headings=""))

    # images: text = VLM description, real file referenced in metadata
    for rec in image_records:
        nodes.append(make_node(rec["description"], doc_id=doc_id, source_name=source_name, type="image", page=rec["page"],
                            headings=rec["heading"], image_path=rec["path"]))

    
    return nodes

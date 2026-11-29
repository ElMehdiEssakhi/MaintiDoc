from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.postgres import PGVectorStore
from functools import lru_cache
import shutil
from config import PG, TABLE_NAME, EMBED_DIM,IMAGES_ROOT

vector_store = PGVectorStore.from_params(**PG, table_name=TABLE_NAME, embed_dim=EMBED_DIM)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
#index = VectorStoreIndex(nodes, storage_context=storage_context, show_progress=True)


@lru_cache(maxsize=1)
def get_index():
    store = PGVectorStore.from_params(**PG, table_name=TABLE_NAME, embed_dim=EMBED_DIM)
    return VectorStoreIndex.from_vector_store(store)

def delete_pdf(doc_id):
    get_index().delete_ref_doc(doc_id, delete_from_docstore=True)
    shutil.rmtree(IMAGES_ROOT / doc_id, ignore_errors=True)
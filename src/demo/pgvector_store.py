from uuid import uuid4
from langchain_core.documents import Document
from langchain_postgres import PGEngine, PGVectorStore
from langchain_postgres.v2.indexes import HNSWIndex
from langchain_postgres.v2.hybrid_search_config import (
    HybridSearchConfig,
    reciprocal_rank_fusion,
)
from demo.settings import settings
from demo.embeddings import embeddings


class KnowledgeBaseStore:
    def __init__(self, vector_size: int = 384):
        self.connection_string = settings.supabase_pgvector_connection_string
        self.table_name = "knowledgebase"
        self.documents: list[Document] = []

        self.engine = PGEngine.from_connection_string(
            url=self.connection_string)
        
        # self.engine.init_vectorstore_table(
        #     table_name=self.table_name,
        #     vector_size=vector_size,
        #     overwrite_existing=False,
        # )

        self.hybrid_config = HybridSearchConfig(
            fusion_function=reciprocal_rank_fusion,
            fusion_function_parameters={
                "rrf_k": 60,
                "fetch_top_k": 20,  
            },
            primary_top_k=20,    
            secondary_top_k=20,  
        )

        
        self.vector_store = PGVectorStore.create_sync(
            engine=self.engine,
            table_name=self.table_name,
            embedding_service=embeddings.client,
            hybrid_search_config=self.hybrid_config,
        )

    def ensure_indexes(self):
        """Run once after table creation (or during migrations) for production speed."""
        self.vector_store.apply_hybrid_search_index()

        hnsw_index = HNSWIndex(
            name=f"{self.table_name}_hnsw_idx",
            m=16,
            ef_construction=64,
        )
        self.vector_store.apply_vector_index(hnsw_index)

    def add_documents(self, documents: list[Document]):
        uuids = [str(uuid4()) for _ in range(len(documents))]
        self.vector_store.add_documents(documents, ids=uuids)
        self.documents.extend(documents)

    def query(self, query_text: str, top_k: int = 5) -> list[Document]:
        return self.vector_store.similarity_search(query_text, k=top_k)


pgVectorStoreInstance = KnowledgeBaseStore()
# Call once during setup/migration to create GIN + HNSW indexes:
# pgVectorStoreInstance.ensure_indexes()

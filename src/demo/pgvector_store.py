from langchain_postgres import PGVector
from demo.settings import settings
from demo.embeddings import embeddings
from uuid import uuid4
from langchain_core.documents import Document

class PGVectorStore:
    def __init__(self):
        self.connection_string = settings.supabase_pgvector_connection_string
        self.collection_name = "knowledgebase"
        self.documents: list[Document] = []
        self.vector_store = PGVector(
            embeddings=embeddings.client,
            collection_name=self.collection_name,
            connection=self.connection_string,
            use_jsonb=True,
        )

    def add_documents(self, documents):
        uuids = [str(uuid4()) for _ in range(len(documents))]
        self.vector_store.add_documents(documents, ids=uuids)
        self.documents.extend(documents)

    def query(self, query_text, top_k=5):
        return self.vector_store.similarity_search(query_text, top_k=top_k)



pgVectorStoreInstance = PGVectorStore()
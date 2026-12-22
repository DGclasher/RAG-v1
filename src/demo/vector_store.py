from langchain_chroma import Chroma
from pymupdf import Document
from demo.embeddings import embeddings
from uuid import uuid4

class VectorStore:
    def __init__(self):
        self.client = Chroma(
            collection_name="my_collection",
            persist_directory="chroma_db",
            embedding_function=embeddings.client,
        )
    def add_documents(self, documents: list[Document]) -> None:
        uuids = [str(uuid4()) for _ in range(len(documents))]
        self.client.add_documents(documents, ids=uuids)

    def query(self, query_text: str, top_k: int = 5) -> list[Document]:
        results = self.client.similarity_search(query_text, k=top_k)
        return results


vectorStore = VectorStore()


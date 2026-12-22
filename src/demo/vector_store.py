import re
from uuid import uuid4
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from demo.embeddings import embeddings


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_/\-]+", text.lower())


class VectorStore:
    def __init__(self):
        self.client = Chroma(
            collection_name="my_collection",
            persist_directory="chroma_db",
            embedding_function=embeddings.client,
        )
        self.documents: list[Document] = []
        self.bm25_retriever: BM25Retriever | None = None
        self.ensemble_retriever: EnsembleRetriever | None = None

        self._load_bm25_from_chroma()

    def _rebuild_retrievers(self, top_k: int = 5, weights: list[float] | None = None) -> None:
        if not self.documents:
            self.bm25_retriever = None
            self.ensemble_retriever = None
            return

        self.bm25_retriever = BM25Retriever.from_documents(
            self.documents,
            preprocess_func=tokenize,
        )
        self.bm25_retriever.k = top_k

        vector_retriever = self.client.as_retriever(search_kwargs={"k": top_k})

        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[vector_retriever, self.bm25_retriever],
            weights=weights or [0.5, 0.5],
        )

    def _load_bm25_from_chroma(self) -> None:
        existing = self.client.get(include=["documents", "metadatas"])
        if not existing["ids"]:
            return

        self.documents = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(existing["documents"], existing["metadatas"])
        ]
        self._rebuild_retrievers()

    def add_documents(self, documents: list[Document]) -> None:
        uuids = [str(uuid4()) for _ in range(len(documents))]
        self.client.add_documents(documents, ids=uuids)

        self.documents.extend(documents)
        self._rebuild_retrievers()

    def query_vector(self, query_text: str, top_k: int = 5) -> list[Document]:
        return self.client.similarity_search(query_text, k=top_k)

    def query_bm25(self, query_text: str, top_k: int = 5) -> list[Document]:
        if not self.bm25_retriever:
            return []
        self.bm25_retriever.k = top_k
        return self.bm25_retriever.invoke(query_text)

    def query_hybrid(
        self,
        query_text: str,
        top_k: int = 5,
        weights: list[float] | None = None,
    ) -> list[Document]:
        if not self.ensemble_retriever:
            return []
        self._rebuild_retrievers(top_k=top_k, weights=weights)
        return self.ensemble_retriever.invoke(query_text)[:top_k]


vectorStore = VectorStore()


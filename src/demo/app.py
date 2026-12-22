from demo.chunker import chunker
from demo.document_loader import loader
from demo.settings import settings
from demo.vector_store import vectorStore
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


def main() -> None:
    if not vectorStore.documents:
        loaded_documents = loader.load_documents()
        print(f"Loaded {len(loaded_documents)} documents.")
        chunked_documents = chunker.chunk_documents(loaded_documents)
        print(f"Chunked into {len(chunked_documents)} chunks.")
        vectorStore.add_documents(chunked_documents)
    else:
        print(f"Loaded {len(vectorStore.documents)} existing chunks from ChromaDB.")

    client = ChatOpenAI(
        model=settings.chat_model_name,
        temperature=settings.temperature,
        base_url="https://api.groq.com/openai/v1",
        api_key=settings.groq_api_key,
        max_tokens=settings.max_tokens,
    )
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer using only the context below. If the context does not answer the question, say so.\n\n{context}",
        ),
        ("human", "{question}"),
    ])
    chain = prompt | client | StrOutputParser()

    queries = [
        #"certification_expire_certification",
        #"How can I wipe out a learner's finished work and take away their diploma?",
        #"How do I filter courses using custom_field_value when the value is a date?",
        # 1. Exact random group key (p. 36-37) — zero semantic meaning
        "Which group has the key 8t4F20p98?",
        #"What are the dropdown_values for custom_field_2?"
    ]

    for query in queries:
        print(f"\n=== QUERY: {query} ===")
        for name, results in [
            ("VECTOR", vectorStore.query_vector(query, top_k=settings.top_k)),
            ("BM25  ", vectorStore.query_bm25(query, top_k=settings.top_k)),
            ("HYBRID", vectorStore.query_hybrid(query, top_k=settings.top_k)),
        ]:
            context = "\n\n".join(doc.page_content for doc in results)
            answer = chain.invoke({"context": context, "question": query})
            print(f"\n[{name}]\n{answer}")


if __name__ == "__main__":
    main()
from pathlib import Path

from demo.settings import settings
from demo.vector_store import vectorStore
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


def main() -> None:
    query_text = "What is the function of Backlight function of the remote?"
    results = vectorStore.query(query_text, top_k=settings.top_k)

    context_parts = []
    sources = []
    for index, result in enumerate(results, start=1):
        source = result.metadata.get("source", "Unknown source")
        source_name = Path(source).name
        page = result.metadata.get("page")
        page_label = (
            f", page {page + 1}"
            if isinstance(page, int) and not isinstance(page, bool)
            else ""
        )
        citation = f"[{index}]"
        context_parts.append(
            f"{citation} Source: {source_name}{page_label}\n{result.page_content}"
        )
        sources.append(f"{citation} {source_name}{page_label}")

    client = ChatOpenAI(
        model=settings.chat_model_name,
        temperature=settings.temperature,
        base_url="https://api.groq.com/openai/v1",
        api_key=settings.groq_api_key,
        max_tokens=settings.max_tokens,
    )

    prompt_with_context = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer the user's question using only the retrieved context. "
                "Cite supporting context inline using its bracketed source number "
                "(for example, [1]). If the context does not answer the question, "
                "say so.\n\n{context}",
            ),
            ("human", "{question}"),
        ]
    )

    chain = prompt_with_context | client | StrOutputParser()
    answer = chain.invoke(
        {
            "context": "\n\n".join(context_parts),
            "question": query_text,
        }
    )

    print(f"Question: {query_text}\n\n{answer}")
    if sources:
        print("\nSources:\n" + "\n".join(sources))


if __name__ == "__main__":
    main()

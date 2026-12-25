from demo.chunker import chunker
from demo.document_loader import loader
from demo.settings import settings
from demo.vector_store import vectorStore
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI
from langsmith import evaluate
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file
DATASET_NAME = "talentlms-hybrid-search-eval"

# if not vectorStore.documents:
#     loaded_docs = loader.load_documents()
#     chunked_docs = chunker.chunk_documents(loaded_docs)
#     vectorStore.add_documents(chunked_docs)

rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.1,
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)

llm = ChatOpenAI(
    base_url="https://api.groq.com/openai/v1",
    temperature=settings.temperature,
    model=settings.chat_model_name,
    api_key=settings.groq_api_key,
    max_tokens=settings.max_tokens,
    rate_limiter=rate_limiter,
    max_retries=5,
)

rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer using only the context below. If the context does not answer the question, say so.\n\n{context}",
    ),
    ("human", "{question}"),
])

rag_chain = rag_prompt | llm | StrOutputParser()

judge_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a strict grader. Compare the predicted answer against the reference answer. "
        "Reply with ONLY '1' if the predicted answer contains the core correct facts, or '0' otherwise.",
    ),
    (
        "human",
        "Question: {question}\nReference Answer: {reference}\nPredicted Answer: {prediction}",
    ),
])
judge_chain = judge_prompt | llm | StrOutputParser()


def context_recall(outputs, reference_outputs):
    if "context" not in outputs:
        return {
            "key": "context_recall",
            "score": None,
            "comment": "Target run failed; context was not returned.",
        }
    must_contain = reference_outputs.get("must_contain", [])
    if not must_contain:
        return 1.0
    context_lower = outputs["context"].lower()
    hits = sum(1 for kw in must_contain if kw.lower() in context_lower)
    return hits / len(must_contain)


def llm_judge_correctness(inputs, outputs, reference_outputs):
    if "answer" not in outputs:
        return {
            "key": "llm_judge_correctness",
            "score": None,
            "comment": "Target run failed; answer was not returned.",
        }
    verdict = judge_chain.invoke({
        "question": inputs["question"],
        "reference": reference_outputs["answer"],
        "prediction": outputs["answer"],
    }).strip()
    return 1 if verdict.startswith("1") else 0


def make_target(retriever_fn):
    def target(inputs):
        question = inputs["question"]
        docs = retriever_fn(question, top_k=settings.top_k)
        context = "\n\n".join(doc.page_content for doc in docs)
        answer = rag_chain.invoke({
            "context": context,
            "question": question,
        })
        return {
            "answer": answer,
            "context": context,
        }
    return target


for exp_name, fn in [
    ("vector-search", vectorStore.query_vector),
    ("bm25-search", vectorStore.query_bm25),
    ("hybrid-search", vectorStore.query_hybrid),
]:
    print(f"Running experiment: {exp_name}")
    evaluate(
        make_target(fn),
        data=DATASET_NAME,
        evaluators=[context_recall, llm_judge_correctness],
        experiment_prefix=exp_name,
        max_concurrency=1,
    )

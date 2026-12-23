from langchain_openai import OpenAIEmbeddings
from demo.settings import settings

class Embeddings:
    def __init__(self):
        self.model_name = settings.embedding_model_name
        self.client = OpenAIEmbeddings(
            model=self.model_name,
            base_url="https://openrouter.ai/api/v1",
            api_key=settings.openrouter_api_key,
            check_embedding_ctx_length=False,
        )

    # def embed_documents(self, texts: list[str]) -> list[list[float]]:
    #     return self.client.embed_documents(texts)

    # def embed_query(self, text: str) -> list[float]:
    #     return self.client.embed_query(text)

embeddings = Embeddings()
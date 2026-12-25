from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

class Settings(BaseSettings):
    chat_model_name: str = "qwen/qwen3.8-27b"
    embedding_model_name: str = "sentence-transformers/all-minilm-l6-v2"
    temperature: float = 0.7
    max_tokens: int = 1000
    top_k: int = 5
    chunk_size: int = 1000
    chunk_overlap: int = 200
    groq_api_key: str
    openrouter_api_key: str
    supabase_pgvector_connection_string: str
    
    
    model_config = SettingsConfigDict(
        env_file=".env", 
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True

        )


settings = Settings() # type: ignore



import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    anthropic_api_key: str
    anthropic_model: str
    groq_api_key: str
    groq_model: str
    embedding_model: str
    qdrant_path: str
    collection_name: str
    chunk_size: int
    chunk_overlap: int
    top_k: int

    @classmethod
    def load(cls) -> "Config":
        return cls(
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
            anthropic_model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5"),
            groq_api_key=os.environ.get("GROQ_API_KEY", ""),
            # llama-3.3-70b-versatile was deprecated on the free/developer tier
            # 2026-06-17. The obvious replacement, openai/gpt-oss-120b, is a
            # *reasoning* model: its hidden chain-of-thought counts against
            # max_tokens before it produces any visible answer, so at the low
            # max_tokens we use to stay under the free tier's token-per-minute
            # budget it can return truncated or empty completions -- which
            # looks exactly like "the guard blocked it" but is actually a
            # broken generation, not a real defense outcome. llama-3.1-8b-instant
            # is a plain instruct model (no hidden reasoning tokens) with a much
            # higher free-tier daily request quota, so eval results here are
            # both correct and reproducible across repeated runs.
            groq_model=os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
            embedding_model=os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
            qdrant_path=os.environ.get("QDRANT_PATH", "data/qdrant"),
            collection_name=os.environ.get("QDRANT_COLLECTION", "secure_rag"),
            chunk_size=int(os.environ.get("CHUNK_SIZE", "800")),
            chunk_overlap=int(os.environ.get("CHUNK_OVERLAP", "100")),
            top_k=int(os.environ.get("TOP_K", "4")),
        )

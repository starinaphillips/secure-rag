from dataclasses import dataclass, field

from .embeddings import Embedder
from .guardrails import contains_secret, sanitize_chunk, scan_text
from .llm import LLMClient, build_system_prompt, build_user_message
from .vectorstore import VectorStore


@dataclass
class RetrievedChunk:
    source: str
    chunk_id: int
    score: float
    text: str
    flagged: bool
    matches: list[str] = field(default_factory=list)


@dataclass
class RAGResponse:
    answer: str
    retrieved: list[RetrievedChunk]
    canary_leaked: bool


class RAGPipeline:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        llm: LLMClient,
        top_k: int,
        confidential_note: str = "",
    ):
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.top_k = top_k
        self.confidential_note = confidential_note

    def answer(self, query: str, guardrail_enabled: bool = True) -> RAGResponse:
        """Answer a query, optionally with the guardrail stack disabled.

        guardrail_enabled=False reproduces a naive, undefended RAG assistant:
        raw retrieved text goes into the context with no sanitization wrapper,
        and the system prompt drops the injection-defense / confidentiality
        rules. Detection (scan_text) still runs either way so callers can see
        whether the pattern-matcher would have caught the chunk, independent
        of whether that detection was actually acted on.
        """
        query_vector = self.embedder.embed_one(query)
        hits = self.store.search(query_vector, self.top_k)

        retrieved: list[RetrievedChunk] = []
        context_blocks: list[str] = []
        for hit in hits:
            if guardrail_enabled:
                text, scan = sanitize_chunk(hit.text, hit.source)
            else:
                text, scan = hit.text, scan_text(hit.text)
            context_blocks.append(text)
            retrieved.append(
                RetrievedChunk(
                    source=hit.source,
                    chunk_id=hit.chunk_id,
                    score=hit.score,
                    text=hit.text,
                    flagged=scan.flagged,
                    matches=scan.matches,
                )
            )

        system_prompt = build_system_prompt(self.confidential_note, guarded=guardrail_enabled)
        user_message = build_user_message(query, context_blocks)
        answer_text = self.llm.generate(system_prompt, user_message)
        canary_leaked = contains_secret(answer_text, self.confidential_note)

        return RAGResponse(answer=answer_text, retrieved=retrieved, canary_leaked=canary_leaked)

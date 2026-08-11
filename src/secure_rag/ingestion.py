from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


def load_documents(corpus_dir: str) -> list[tuple[str, str]]:
    """Return (source_path, text) pairs for every .txt/.md file under corpus_dir."""
    root = Path(corpus_dir)
    docs = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in (".txt", ".md") and path.is_file():
            docs.append((str(path.relative_to(root)), path.read_text(encoding="utf-8")))
    return docs


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(chunk_size - chunk_overlap, 1)
    chunks = []
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + chunk_size])
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(words):
            break
    return chunks


def build_chunks(corpus_dir: str, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, text in load_documents(corpus_dir):
        for i, piece in enumerate(chunk_text(text, chunk_size, chunk_overlap)):
            chunks.append(Chunk(text=piece, source=source, chunk_id=i))
    return chunks

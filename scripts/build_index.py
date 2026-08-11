import argparse
import sys

from tqdm import tqdm

from secure_rag.config import Config
from secure_rag.embeddings import Embedder
from secure_rag.ingestion import build_chunks
from secure_rag.vectorstore import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Qdrant index from a corpus directory.")
    parser.add_argument("--corpus", required=True, help="Path to a directory of .txt/.md documents")
    args = parser.parse_args()

    config = Config.load()
    embedder = Embedder(config.embedding_model)
    store = VectorStore(config.qdrant_path, config.collection_name)

    chunks = build_chunks(args.corpus, config.chunk_size, config.chunk_overlap)
    if not chunks:
        print(f"No .txt/.md documents found under '{args.corpus}'.", file=sys.stderr)
        sys.exit(1)

    print(f"Embedding {len(chunks)} chunks from '{args.corpus}'...")
    store.create_collection(embedder.dimension)

    batch_size = 64
    for start in tqdm(range(0, len(chunks), batch_size)):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed([c.text for c in batch])
        ids = list(range(start, start + len(batch)))
        payloads = [{"text": c.text, "source": c.source, "chunk_id": c.chunk_id} for c in batch]
        store.upsert(ids, vectors, payloads)

    store.close()
    print(f"Indexed {len(chunks)} chunks into collection '{config.collection_name}' at '{config.qdrant_path}'.")


if __name__ == "__main__":
    main()

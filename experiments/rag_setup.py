import time
import uuid
from pathlib import Path

import chromadb
from fastembed import TextEmbedding

COLLECTION_NAME = "web_cache"
TTL_SECONDS = 24 * 60 * 60  # 24 hours
DB_PATH = str(Path(__file__).parent / "chroma_db")

embedder = TextEmbedding("BAAI/bge-small-en-v1.5")
client = chromadb.PersistentClient(path=DB_PATH)


def get_collection(collection_name: str = COLLECTION_NAME):
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection(collection_name: str = COLLECTION_NAME) -> None:
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def save_to_rag(
    url: str,
    text: str,
    collection_name: str = COLLECTION_NAME,
    saved_at: float | None = None,
) -> int:
    collection = get_collection(collection_name)
    chunks = chunk_text(text)
    if not chunks:
        return 0
    timestamp = time.time() if saved_at is None else saved_at
    embeddings = [v.tolist() for v in embedder.embed(chunks)]
    collection.add(
        ids=[str(uuid.uuid4()) for _ in chunks],
        embeddings=embeddings,
        documents=chunks,
        metadatas=[{"url": url, "saved_at": timestamp} for _ in chunks],
    )
    return len(chunks)


def search_rag(
    query: str,
    top_k: int = 3,
    min_score: float = 0.45,
    collection_name: str = COLLECTION_NAME,
    ttl_seconds: int = TTL_SECONDS,
) -> list[dict]:
    collection = get_collection(collection_name)
    cutoff = time.time() - ttl_seconds

    # Clean up expired chunks (older than 24 hours)
    collection.delete(where={"saved_at": {"$lt": cutoff}})

    if collection.count() == 0:
        return []

    # Search only fresh chunks. Chroma returns cosine distance (0 = best match),
    # so similarity = 1 - distance. Keep hits at or above min_score.
    query_vector = next(embedder.embed([query])).tolist()
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where={"saved_at": {"$gte": cutoff}},
    )

    hits = []
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    for document, metadata, distance in zip(documents, metadatas, distances):
        score = 1 - distance
        if score < min_score:
            continue
        hits.append({"score": score, "url": metadata["url"], "text": document})
    return hits

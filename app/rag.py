import json
import math
import os
import re
from pathlib import Path
from uuid import uuid4

from app.gemini_client import get_gemini_client


BASE_DIR = Path(__file__).resolve().parent.parent

KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"

INDEX_PATH = Path(
    os.getenv(
        "RAG_INDEX_PATH",
        str(BASE_DIR / "data" / "knowledge_index.json"),
    )
)

TOP_K = int(os.getenv("RAG_TOP_K", "4"))
MIN_SIMILARITY = float(os.getenv("RAG_MIN_SIMILARITY", "0.35"))


def chunk_document(text: str, max_chars: int = 1200) -> list[str]:
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""

            for start in range(0, len(paragraph), max_chars):
                chunks.append(paragraph[start:start + max_chars])

            continue

        candidate = f"{current}\n\n{paragraph}".strip()

        if len(candidate) > max_chars and current:
            chunks.append(current)
            current = paragraph
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Embedding dimensions do not match.")

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if not norm_a or not norm_b:
        return 0.0

    return dot / (norm_a * norm_b)


async def ingest_knowledge_base() -> int:
    client = get_gemini_client()

    documents = []

    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        content = path.read_text(encoding="utf-8")

        for index, chunk in enumerate(chunk_document(content)):
            documents.append({
                "id": str(uuid4()),
                "source_id": path.stem,
                "title": path.stem.replace("_", " ").title(),
                "chunk_index": index,
                "text": chunk,
            })

    if not documents:
        raise ValueError("No Markdown knowledge documents found.")

    # Keep batches small to avoid oversized embedding requests.
    for start in range(0, len(documents), 20):
        batch = documents[start:start + 20]

        vectors = await client.embed([
            item["text"] for item in batch
        ])

        for item, vector in zip(batch, vectors):
            item["embedding"] = vector

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = INDEX_PATH.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(documents, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(INDEX_PATH)

    return len(documents)


async def retrieve_knowledge(query: str) -> list[dict]:
    if not INDEX_PATH.exists():
        raise RuntimeError(
            "Knowledge index does not exist. Run ingestion first."
        )

    documents = json.loads(INDEX_PATH.read_text(encoding="utf-8"))

    if not documents:
        return []

    client = get_gemini_client()
    query_vector = (await client.embed([query]))[0]

    results = []

    for document in documents:
        score = cosine_similarity(
            query_vector,
            document["embedding"],
        )

        if score >= MIN_SIMILARITY:
            results.append({
                "source_id": document["source_id"],
                "title": document["title"],
                "excerpt": document["text"],
                "similarity": round(score, 4),
            })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    return results[:TOP_K]
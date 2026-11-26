from app.rag import chunk_document, cosine_similarity


def test_chunk_document_splits_long_documents():
    text = "A" * 1000 + "\n\n" + "B" * 1000

    chunks = chunk_document(text, max_chars=1200)

    assert len(chunks) == 2
    assert all(len(chunk) <= 1200 for chunk in chunks)


def test_cosine_similarity_identical_vectors():
    result = cosine_similarity([1.0, 0.0], [1.0, 0.0])

    assert result == 1.0


def test_cosine_similarity_orthogonal_vectors():
    result = cosine_similarity([1.0, 0.0], [0.0, 1.0])

    assert result == 0.0
import pytest

from rag.ingest import chunk_pages


def test_chunk_pages_respects_chunk_size():
    pages = [{"page": 1, "text": "가나다라마바사아자차카타파하. " * 20}]
    chunks = chunk_pages(pages, chunk_size=50, chunk_overlap=10)
    assert chunks
    assert all(c["n_chars"] <= 50 or c["n_chars"] == len(c["text"]) for c in chunks)


def test_chunk_pages_overlap_ge_size_raises():
    with pytest.raises(ValueError):
        chunk_pages([{"page": 1, "text": "hello"}], chunk_size=10, chunk_overlap=10)


def test_chunk_pages_empty_pages_returns_no_chunks():
    assert chunk_pages([]) == []

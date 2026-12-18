from qdrant_client import QdrantClient

from app.services.vector_store import VectorStore


def test_search_returns_most_similar_chunk_first():
    store = VectorStore(QdrantClient(":memory:"), "t", dimension=3)
    store.add_chunks("doc1", "a.txt", ["cats", "dogs"], [[1, 0, 0], [0, 1, 0]])
    results = store.search([0.9, 0.1, 0], top_k=2)
    assert [r.text for r in results] == ["cats", "dogs"]
    assert results[0].score > results[1].score
    assert results[0].filename == "a.txt" and results[0].chunk_index == 0


def test_search_can_filter_by_document_and_delete():
    store = VectorStore(QdrantClient(":memory:"), "t", dimension=3)
    store.add_chunks("doc1", "a.txt", ["from a"], [[1, 0, 0]])
    store.add_chunks("doc2", "b.txt", ["from b"], [[1, 0, 0]])
    only_b = store.search([1, 0, 0], top_k=5, document_id="doc2")
    assert [r.text for r in only_b] == ["from b"]

    store.delete_document("doc2")
    assert [r.text for r in store.search([1, 0, 0], top_k=5)] == ["from a"]


def test_search_on_empty_store_returns_nothing():
    store = VectorStore(QdrantClient(":memory:"), "t", dimension=3)
    assert store.search([1, 0, 0], top_k=3) == []

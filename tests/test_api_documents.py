import pytest

from tests.test_text_extraction import make_pdf

LONG_TEXT = "\n\n".join(f"Paragraph {i}. " + "Some sentence about topic. " * 20 for i in range(6))


def upload(ctx, name="notes.txt", content=LONG_TEXT.encode(), **form):
    return ctx.client.post("/api/documents/upload", files={"file": (name, content)}, data=form)


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_upload_txt_with_each_strategy(ctx, strategy):
    response = upload(ctx, chunking_strategy=strategy, chunk_size=300, chunk_overlap=30)
    assert response.status_code == 201
    body = response.json()
    assert body["chunking_strategy"] == strategy
    assert body["chunk_count"] > 1
    assert body["filename"] == "notes.txt"
    # vectors really landed in the vector DB
    results = ctx.vector_store.search([1.0] * 64, top_k=100)
    assert len(results) == body["chunk_count"]


def test_upload_pdf(ctx):
    response = upload(ctx, name="doc.pdf", content=make_pdf("Interview policy text"))
    assert response.status_code == 201
    assert response.json()["chunk_count"] == 1


def test_default_strategy_is_recursive(ctx):
    assert upload(ctx).json()["chunking_strategy"] == "recursive"


def test_unsupported_file_type_is_rejected(ctx):
    response = upload(ctx, name="pic.png", content=b"x")
    assert response.status_code == 400


def test_empty_file_is_rejected(ctx):
    assert upload(ctx, content=b"  ").status_code == 422


def test_invalid_strategy_is_rejected(ctx):
    assert upload(ctx, chunking_strategy="magic").status_code == 422


def test_overlap_must_be_smaller_than_size(ctx):
    response = upload(ctx, chunk_size=100, chunk_overlap=100)
    assert response.status_code == 422
    assert "chunk_overlap" in response.json()["detail"]


def test_metadata_is_listed_and_fetchable(ctx):
    doc_id = upload(ctx).json()["id"]
    listed = ctx.client.get("/api/documents").json()
    assert [d["id"] for d in listed] == [doc_id]
    assert ctx.client.get(f"/api/documents/{doc_id}").json()["id"] == doc_id
    assert ctx.client.get("/api/documents/missing").status_code == 404

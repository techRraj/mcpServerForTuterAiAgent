"""Integration tests against a real pgvector instance (CI service container).

Uses deterministic fake vectors so no embedding model download is needed.
"""
import uuid
import pytest

from db import (
    init_db, close_pool, insert_document, insert_embeddings_batch,
    search_similar, create_department, delete_document,
    create_session, save_message, get_history,
)

DIM = 384


def fake_vec(index: int) -> list[float]:
    v = [0.0] * DIM
    v[index % DIM] = 1.0
    return v


@pytest.fixture(scope="module", autouse=True)
def database():
    init_db()
    yield
    close_pool()


def test_insert_and_search_roundtrip():
    doc_id = insert_document(content="JWT bearer tokens protect the API.", source="CI Test")
    insert_embeddings_batch([(doc_id, fake_vec(1))])

    hits = search_similar(fake_vec(1), top_k=5)

    assert any(h["id"] == doc_id for h in hits)
    assert hits[0]["similarity"] > 0.99
    delete_document(doc_id)


def test_department_isolation():
    """A user scoped to department A must never retrieve department B's documents."""
    suffix = uuid.uuid4().hex[:8]
    dept_a = create_department(f"CI A {suffix}", "test")
    dept_b = create_department(f"CI B {suffix}", "test")

    doc_a = insert_document(content="A confidential", source="CI A", department_id=dept_a)
    doc_b = insert_document(content="B confidential", source="CI B", department_id=dept_b)
    # identical vectors -> only the department filter can separate them
    insert_embeddings_batch([(doc_a, fake_vec(10)), (doc_b, fake_vec(10))])

    ids = [h["id"] for h in search_similar(fake_vec(10), top_k=10, department_id=dept_a)]

    assert doc_a in ids
    assert doc_b not in ids, "department isolation leaked"

    delete_document(doc_a)
    delete_document(doc_b)


def test_source_filter():
    doc_id = insert_document(content="Filtered doc", source="CI Filter Source")
    insert_embeddings_batch([(doc_id, fake_vec(20))])

    hits = search_similar(fake_vec(20), top_k=10, source_filter="CI Filter Source")
    assert hits and all(h["source"] == "CI Filter Source" for h in hits)

    delete_document(doc_id)


def test_history_returns_latest_messages_in_chronological_order():
    """Regression test: get_history once returned the OLDEST messages."""
    sid = create_session()
    for i in range(25):
        save_message(sid, "user", f"msg-{i}")

    hist = get_history(sid, limit=5)

    assert [m["content"] for m in hist] == [f"msg-{i}" for i in range(20, 25)]
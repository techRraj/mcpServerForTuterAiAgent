"""Pure-logic tests for sentence-aware chunking. No DB, no network."""
from db import chunk_text


def test_short_text_is_single_chunk():
    assert chunk_text("Hello world.") == ["Hello world."]


def test_blank_text_yields_nothing():
    assert chunk_text("   ") == []


def test_long_text_splits_into_multiple_chunks():
    text = "This is a sentence. " * 200          # ~3800 chars
    chunks = chunk_text(text, chunk_size=1000, chunk_overlap=200)
    assert len(chunks) > 1
    assert all(c.strip() for c in chunks), "empty chunk produced"
    assert all(len(c) <= 1000 for c in chunks), "chunk exceeded chunk_size"


def test_chunking_terminates_and_covers_text():
    text = "Another sentence here. " * 300
    chunks = chunk_text(text)
    # overlap means total length >= original, but must not explode
    assert len(chunks) < len(text) / 100
    assert sum(len(c) for c in chunks) >= len(text.strip()) * 0.9
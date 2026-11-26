import pytest

from src.rag.chunker import chunk_text


def test_short_text_single_chunk():
    assert chunk_text("Hello world.", 100, 10) == ["Hello world."]


def test_long_text_is_split_with_overlap():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert chunks[0].split()[-1] in chunks[1]


def test_no_text_lost():
    text = " ".join(f"w{i}" for i in range(200))
    chunks = chunk_text(text, 120, 20)
    joined = " ".join(chunks)
    for i in range(200):
        assert f"w{i}" in joined


def test_invalid_params():
    with pytest.raises(ValueError):
        chunk_text("abc", 0, 0)
    with pytest.raises(ValueError):
        chunk_text("abc", 10, 10)


def test_empty_text():
    assert chunk_text("   ", 100, 10) == []

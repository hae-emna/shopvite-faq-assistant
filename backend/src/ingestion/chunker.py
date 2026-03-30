import sys

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(docs: list) -> list:
    """
    Découpe les docs en chunks avec overlap.
    chunk_size=500 : assez petit pour la précision du retrieval
    chunk_overlap=50 : évite de couper une phrase au milieu d'une info clé
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "],
    )
    return splitter.split_documents(docs)


def test_chunk_documents_empty_list():
    assert chunk_documents([]) == []


def test_chunk_documents_short_doc_single_chunk():
    docs = [Document(page_content="Hello world")]
    out = chunk_documents(docs)
    assert len(out) == 1
    assert out[0].page_content == "Hello world"


def test_chunk_documents_splits_long_text():
    text = "word " * 200
    docs = [Document(page_content=text)]
    out = chunk_documents(docs)
    assert len(out) >= 2
    assert all(len(c.page_content) <= 500 for c in out)


def test_chunk_documents_preserves_metadata():
    docs = [
        Document(page_content="a" * 600, metadata={"source": "test.md"}),
    ]
    out = chunk_documents(docs)
    assert len(out) >= 1
    assert all(c.metadata.get("source") == "test.md" for c in out)


def test_chunk_documents_splitter_settings(monkeypatch):
    captured: dict = {}

    class FakeSplitter:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def split_documents(self, docs):
            return list(docs)

    monkeypatch.setattr(
        sys.modules[__name__],
        "RecursiveCharacterTextSplitter",
        FakeSplitter,
    )

    chunk_documents([Document(page_content="x")])

    assert captured == {
        "chunk_size": 500,
        "chunk_overlap": 50,
        "separators": ["\n\n", "\n", ".", " "],
    }

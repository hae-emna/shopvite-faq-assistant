import sys
from pathlib import Path

from langchain_community.document_loaders import (
    JSONLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document

LOADERS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader,
}


def load_documents(data_dir: str) -> list:
    """Charge tous les documents du répertoire data/."""
    docs = []
    root = Path(data_dir)
    entries = sorted(root.iterdir(), key=lambda p: p.name)
    for path in entries:
        if path.suffix == ".json":
            loader = JSONLoader(str(path), jq_schema=".[]", text_content=False)
        elif path.suffix in LOADERS:
            loader = LOADERS[path.suffix](str(path))
        else:
            continue
        loaded = loader.load()
        docs.extend(loaded)
    return docs


def test_load_documents_empty_dir(tmp_path):
    assert load_documents(str(tmp_path)) == []


def test_load_documents_skips_unknown_suffix(tmp_path):
    (tmp_path / "notes.xyz").write_text("binary", encoding="utf-8")
    assert load_documents(str(tmp_path)) == []


def test_load_documents_json_uses_expected_loader_args(monkeypatch, tmp_path):
    captured: dict = {}

    class FakeJSONLoader:
        def __init__(self, file_path: str, jq_schema: str, text_content: bool):
            captured["file_path"] = file_path
            captured["jq_schema"] = jq_schema
            captured["text_content"] = text_content

        def load(self):
            return [Document(page_content="from-json")]

    monkeypatch.setattr(sys.modules[__name__], "JSONLoader", FakeJSONLoader)
    json_path = tmp_path / "items.json"
    json_path.write_text("[]", encoding="utf-8")

    out = load_documents(str(tmp_path))

    assert captured == {
        "file_path": str(json_path),
        "jq_schema": ".[]",
        "text_content": False,
    }
    assert len(out) == 1
    assert out[0].page_content == "from-json"


def test_load_documents_merges_supported_files(monkeypatch, tmp_path):
    class FakeTextLoader:
        def __init__(self, file_path: str):
            self.file_path = file_path

        def load(self):
            return [Document(page_content=f"txt:{Path(self.file_path).name}")]

    class FakeJSONLoader:
        def __init__(self, *args, **kwargs):
            pass

        def load(self):
            return [Document(page_content="json-doc")]

    monkeypatch.setitem(LOADERS, ".txt", FakeTextLoader)
    monkeypatch.setattr(sys.modules[__name__], "JSONLoader", FakeJSONLoader)

    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "b.json").write_text("[{}]", encoding="utf-8")

    out = load_documents(str(tmp_path))
    contents = {d.page_content for d in out}

    assert contents == {"txt:a.txt", "json-doc"}

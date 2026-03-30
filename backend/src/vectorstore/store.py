import sys
from types import SimpleNamespace

from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from src.config import settings


def get_vectorstore(chunks=None) -> Chroma:
    """
    Retourne le vector store ChromaDB.
    Si chunks fournis → indexation. Sinon → chargement depuis le disque.
    """

    embeddings = HuggingFaceInferenceAPIEmbeddings(
        api_key=settings.HF_API_KEY,
        model_name=settings.EMBEDDING_MODEL,
    )

    if chunks:
        return Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=settings.CHROMA_DIR,
        )

    return Chroma(
        persist_directory=settings.CHROMA_DIR,
        embedding_function=embeddings,
    )


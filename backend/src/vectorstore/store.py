from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEndpointEmbeddings

from src.config import settings



def get_vectorstore(chunks=None) -> Chroma:
    """
    Retourne le vector store ChromaDB.
    Si chunks fournis → indexation. Sinon → chargement depuis le disque.
    """

    embeddings = HuggingFaceEndpointEmbeddings(
        repo_id=settings.EMBEDDING_MODEL,
        huggingfacehub_api_token=settings.HF_API_KEY,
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

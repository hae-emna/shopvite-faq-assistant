# LOAD SETTINGS FROM .ENV FILE
import os

from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    CHROMA_DIR: str = os.getenv("CHROMA_DIR", "chroma_db")
    HF_API_KEY: str = os.getenv("HF_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "Qwen/Qwen3.5-9B:together")
    LLM_ENABLE_THINKING: bool = os.getenv("LLM_ENABLE_THINKING", "false").lower() in (
        "1",
        "true",
        "yes",
    )
    LLM_MAX_NEW_TOKENS: int = int(os.getenv("LLM_MAX_NEW_TOKENS", "10000"))
    # Modèle Hub (chat completions) pour l'évaluation LLM-as-a-judge ; vide = même modèle que LLM_MODEL
    EVAL_JUDGE_MODEL: str = os.getenv("EVAL_JUDGE_MODEL", "")


settings = Settings()
# LOAD SETTINGS FROM .ENV FILE
import os

from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    CHROMA_DIR: str = os.getenv("CHROMA_DIR", "chroma_db")
    HF_API_KEY: str = os.getenv("HF_API_KEY", "")

settings = Settings()
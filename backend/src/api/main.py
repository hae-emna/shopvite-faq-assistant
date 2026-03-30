from fastapi import FastAPI
from src.api.routes import router

app = FastAPI(
    title="ShopVite FAQ Assistant",
    description="Assistant IA RAG pour le support client ShopVite",
    version="1.0.0"
)
app.include_router(router)
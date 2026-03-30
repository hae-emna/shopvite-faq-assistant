
from fastapi import APIRouter, HTTPException
from src.api.schemas import QuestionRequest, AnswerResponse
from src.generation.generator import generate_answer
from src.vectorstore.store import get_vectorstore

router = APIRouter()
vectorstore = get_vectorstore()  # chargé une fois au démarrage

@router.post("/ask", response_model=AnswerResponse)
async def ask(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide.")
    try:
        result = generate_answer(request.question, vectorstore)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur interne : {str(e)}")

@router.get("/health")
async def health():
    return {"status": "ok", "service": "ShopVite FAQ Assistant"}
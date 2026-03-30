from typing import Any

from huggingface_hub import InferenceClient

from src.config import settings
from src.generation.prompt import HUMAN_TEMPLATE, SYSTEM_PROMPT


def _hub_chat_completions(payload: dict[str, Any], *, timeout: int = 120) -> dict[str, Any]:
    api_key = settings.HF_API_KEY
    if not api_key:
        raise ValueError("HF_API_KEY requis pour l'inférence Hugging Face.")

    client = InferenceClient(api_key=api_key, timeout=timeout)
    model = payload["model"]
    messages = payload["messages"]

    kwargs: dict[str, Any] = {"model": model, "messages": messages}
    if payload.get("max_tokens") is not None:
        kwargs["max_tokens"] = payload["max_tokens"]
    if payload.get("temperature") is not None:
        kwargs["temperature"] = payload["temperature"]
    if payload.get("top_p") is not None:
        kwargs["top_p"] = payload["top_p"]
    ctk = payload.get("chat_template_kwargs")
    if ctk:
        kwargs["extra_body"] = {"chat_template_kwargs": ctk}

    completion = client.chat.completions.create(**kwargs)
    return dict(completion)


def _normalize_message_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
        return " ".join(parts).strip()
    return str(content).strip()


def _assistant_content_only(msg: dict[str, Any]) -> str:
    """Extrait uniquement message.content (normalisé), sans reasoning ni fusion."""
    return _normalize_message_content(msg.get("content"))


def compute_confidence(docs: list, question: str) -> str:
    """
    Calcule un score de confiance basique basé sur le nombre
    et la similarité des chunks récupérés.
    """
    if not docs:
        return "none"

    scores = [doc[1] for doc in docs if isinstance(doc, tuple)]

    if not scores:
        return "medium"

    avg_score = sum(scores) / len(scores)

    if avg_score < 0.3:
        return "high"
    elif avg_score < 0.6:
        return "medium"

    return "low"


def generate_answer(question: str, vectorstore) -> dict:
    """Pipeline complet : retrieval → prompt → génération (Hub Inference) → formatage."""

    results = vectorstore.similarity_search_with_score(question, k=3)
    docs = [r[0] for r in results]

    if not results or results[0][1] > 0.8:
        return {
            "answer": "Je n'ai pas d'information sur ce sujet dans notre documentation. "
                      "Pour toute question spécifique, contactez notre support : support@shopvite.fr",
            "sources": [],
            "confidence": "none",
        }

    context = "\n\n---\n\n".join([
        f"[{doc.metadata.get('source', 'inconnu')}]\n{doc.page_content}"
        for doc in docs
    ])

    sources = list(set([
        doc.metadata.get("source", "inconnu") for doc in docs
    ]))

    prompt = SYSTEM_PROMPT.format(context=context) + "\n\n" + HUMAN_TEMPLATE.format(question=question)

    payload = {
        "model": settings.LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": settings.LLM_MAX_NEW_TOKENS,
        "temperature": 0,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": settings.LLM_ENABLE_THINKING},
    }

    try:
        data = _hub_chat_completions(payload)
    except Exception:
        return {
            "answer": "Désolé, le service de réponse est temporairement indisponible.",
            "sources": sources,
            "confidence": compute_confidence(results, question),
        }

    choices = data.get("choices") or []
    if not choices:
        return {
            "answer": "Réponse du modèle inattendue (pas de choices).",
            "sources": sources,
            "confidence": compute_confidence(results, question),
        }

    msg = choices[0].get("message") or {}
    answer = _assistant_content_only(msg)

    conf = compute_confidence(results, question)

    return {
        "answer": answer,
        "sources": sources,
        "confidence": conf,
    }

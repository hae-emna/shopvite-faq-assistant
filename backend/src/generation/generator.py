import logging
import time
from typing import Any

from huggingface_hub import InferenceClient

from src.config import settings
from src.generation.prompt import HUMAN_TEMPLATE, SYSTEM_PROMPT

_log = logging.getLogger(__name__)


def _is_rate_limit_error(exc: BaseException) -> bool:
    code = getattr(exc, "status_code", None)
    if code is None and hasattr(exc, "response"):
        code = getattr(exc.response, "status_code", None)
    if code == 429:
        return True
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "too many requests" in msg


def _hub_chat_completions(
    payload: dict[str, Any],
    *,
    timeout: int = 120,
    max_retries: int = 6,
    retry_base_delay_s: float = 2.0,
    retry_max_delay_s: float = 90.0,
) -> dict[str, Any]:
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

    last_err: BaseException | None = None
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(**kwargs)
            return dict(completion)
        except Exception as e:
            last_err = e
            if attempt >= max_retries - 1 or not _is_rate_limit_error(e):
                raise
            delay = min(retry_max_delay_s, retry_base_delay_s * (2**attempt))
            _log.warning(
                "HF Inference rate limit / 429, nouvel essai %s/%s dans %.1fs — %s",
                attempt + 2,
                max_retries,
                delay,
                e,
            )
            time.sleep(delay)
    assert last_err is not None
    raise last_err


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


def retrieve_rag_context(question: str, vectorstore, k: int = 3) -> dict | None:
    """
    Récupère le contexte aligné sur le pipeline /ask (seuil distance > 0.8 → rejet).
    Retourne None si aucun contexte pertinent n'est servi au LLM.
    """
    results = vectorstore.similarity_search_with_score(question, k=k)
    if not results or results[0][1] > 0.8:
        return None
    docs = [r[0] for r in results]
    context = "\n\n---\n\n".join([
        f"[{doc.metadata.get('source', 'inconnu')}]\n{doc.page_content}"
        for doc in docs
    ])
    sources = list(set([
        doc.metadata.get("source", "inconnu") for doc in docs
    ]))
    return {"results": results, "context": context, "sources": sources}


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


_REFUSAL = {
    "answer": "Je n'ai pas d'information sur ce sujet dans notre documentation. "
              "Pour toute question spécifique, contactez notre support : support@shopvite.fr",
    "sources": [],
    "confidence": "none",
}


def generate_answer_from_trace(
    question: str,
    vectorstore,
    trace: dict | None,
    *,
    enable_thinking: bool | None = None,
) -> dict:
    """
    Génère une réponse à partir d'un contexte déjà récupéré (pas de second retrieval).
    `trace` est le dict renvoyé par `retrieve_rag_context`, ou None si rejet retrieval.
    `enable_thinking` : None → valeur `LLM_ENABLE_THINKING` du .env ; sinon force ce booléen (ex. False pour l'éval).
    """
    if trace is None:
        return dict(_REFUSAL)

    results = trace["results"]
    context = trace["context"]
    sources = trace["sources"]

    think = settings.LLM_ENABLE_THINKING if enable_thinking is None else enable_thinking

    prompt = SYSTEM_PROMPT.format(context=context) + "\n\n" + HUMAN_TEMPLATE.format(question=question)

    payload = {
        "model": settings.LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": settings.LLM_MAX_NEW_TOKENS,
        "temperature": 0,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": think},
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


def generate_answer(question: str, vectorstore) -> dict:
    """Pipeline complet : retrieval → prompt → génération (Hub Inference) → formatage."""
    trace = retrieve_rag_context(question, vectorstore)
    return generate_answer_from_trace(question, vectorstore, trace)

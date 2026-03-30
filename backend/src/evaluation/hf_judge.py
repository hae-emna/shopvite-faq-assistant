"""Évaluation faithfulness / answer relevancy via modèle chat sur Hugging Face Inference (sans RAGAS)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

_log = logging.getLogger(__name__)

from src.config import settings
from src.generation.generator import _hub_chat_completions, _normalize_message_content


def _coerce_dict(obj: Any) -> dict:
    if isinstance(obj, dict):
        return obj
    if obj is None:
        return {}
    md = getattr(obj, "model_dump", None)
    if callable(md):
        try:
            d = md()
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {}


def _assistant_text_for_judge(msg: Any) -> str:
    """
    Agrège tout texte utile du message assistant (Hub / Qwen / thinking).
    Le routeur renvoie souvent une réponse vide dans `content` et le JSON dans `reasoning`
    ou dans des blocs type reasoning/thinking.
    """
    if not isinstance(msg, dict):
        return ""

    parts: list[str] = []

    def add(s: Any) -> None:
        if isinstance(s, str) and s.strip():
            parts.append(s.strip())

    for key in ("reasoning", "reasoning_content", "thinking"):
        add(msg.get(key))

    raw = msg.get("content")
    add(_normalize_message_content(raw))

    if isinstance(raw, list):
        for block in raw:
            if isinstance(block, dict):
                btype = str(block.get("type") or "").lower()
                if btype in ("text", "reasoning", "thinking", "output_text"):
                    add(block.get("text"))
                    add(block.get("content"))
                else:
                    add(block.get("text"))
                    add(block.get("content"))
            elif isinstance(block, str):
                add(block)

    return "\n".join(parts).strip()


JUDGE_SYSTEM = """Tu es un évaluateur pour un assistant RAG (ShopVite, e-commerce FR).

Noter sur une échelle ENTIÈRE de 0 à 10 :
- faithfulness : chaque information factuelle de la RÉPONSE est-elle appuyée par le CONTEXTE (ou absence de contradiction) ? Pénalise les inventions. Si la réponse est un refus honnête (« pas d'information ») alors que le contexte est vide ou non pertinent, mets une note élevée.
- answer_relevancy : la RÉPONSE répond-elle directement à la QUESTION (complétude raisonnable pour une FAQ) ?

Réponds UNIQUEMENT un objet JSON sur une ligne, sans markdown :
{"faithfulness": <int 0-10>, "answer_relevancy": <int 0-10>, "note_ligne": "<une courte phrase en français>"}"""


def _judge_model_id() -> str:
    m = (settings.EVAL_JUDGE_MODEL or settings.LLM_MODEL or "").strip()
    if not m:
        raise ValueError("EVAL_JUDGE_MODEL ou LLM_MODEL requis pour le juge Hub.")
    return m


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"Pas de JSON objet dans la réponse juge : {text[:200]!r}")
    raw = text[start : end + 1]
    return json.loads(raw)


def _clamp_int_10(x: Any, key: str) -> float:
    if isinstance(x, bool):
        raise ValueError(f"{key} ne doit pas être booléen")
    v = int(x)
    v = max(0, min(10, v))
    return v / 10.0


def score_faithfulness_and_relevancy(
    *,
    question: str,
    answer: str,
    context: str,
    max_tokens: int = 10000,
) -> dict[str, Any]:
    """
    Retourne faithfulness et answer_relevancy dans [0, 1], plus note_ligne et métadonnées.
    """
    if not settings.HF_API_KEY:
        raise ValueError("HF_API_KEY requis pour le juge Hugging Face.")

    model = _judge_model_id()
    user = (
        f"QUESTION :\n{question}\n\n"
        f"CONTEXTE (extraits récupérés) :\n{context}\n\n"
        f"RÉPONSE DU SYSTÈME :\n{answer}\n"
    )
    _log.debug(
        "Juge Hub: model=%s, len(question)=%s, len(context)=%s, len(answer)=%s, len(user_prompt)=%s",
        model,
        len(question),
        len(context),
        len(answer),
        len(user),
    )

    # Un seul message « user » (comme le générateur RAG) : certains routeurs / Qwen laissent
    # `content` vide quand un message `system` séparé est utilisé avec le mode thinking.
    judge_prompt = (
        JUDGE_SYSTEM.strip()
        + "\n\n---\n\n"
        + user.strip()
        + "\n\nRappel : réponds par le seul JSON demandé, sans texte avant ou après."
    )

    data = _hub_chat_completions(
        {
            "model": model,
            "messages": [{"role": "user", "content": judge_prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "top_p": 0.95,
            # Qwen / routeur : sans ceci, la sortie part souvent dans le canal « thinking »
            # et `content` reste vide → échec du parse JSON.
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("Réponse juge vide (pas de choices).")
    ch0 = _coerce_dict(choices[0])
    msg = _coerce_dict(ch0.get("message"))

    text_out = _assistant_text_for_judge(msg)
    if not text_out:
        for key in ("text", "message_text", "content"):
            v = ch0.get(key)
            if isinstance(v, str) and v.strip():
                text_out = v.strip()
                break

    if not text_out:
        _log.warning(
            "Réponse juge sans texte exploitable — clés choice[0]: %s, clés message: %s, finish_reason=%r",
            list(ch0.keys()),
            list(msg.keys()) if msg else [],
            ch0.get("finish_reason"),
        )

    # Certain modèles renvoient du JSON dans un bloc ```json
    if "```" in text_out:
        m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text_out, re.IGNORECASE)
        if m:
            text_out = m.group(1)

    parsed = _extract_json_object(text_out)
    _log.debug("Juge: JSON parsé: %s", parsed)
    f = _clamp_int_10(parsed.get("faithfulness"), "faithfulness")
    r = _clamp_int_10(parsed.get("answer_relevancy"), "answer_relevancy")
    note = str(parsed.get("note_ligne") or "").strip()
    return {
        "faithfulness": f,
        "answer_relevancy": r,
        "note_ligne": note,
        "judge_model": model,
        "judge_raw": text_out[:2000],
    }

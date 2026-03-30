"""
Évaluation quantitative RAG : ≥10 questions, métriques faithfulness + answer relevancy
via modèle Hugging Face Hub (chat Inference), sans RAGAS.

Usage (depuis le dossier backend, avec .env et chroma_db indexé) :
  python scripts/run_rag_eval.py
  python scripts/run_rag_eval.py --out evaluation_report.md
  python scripts/run_rag_eval.py --log-level DEBUG
  python scripts/run_rag_eval.py --sleep-between 1.5 --max-retries 8
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("rag_eval")

# Racine backend sur sys.path
_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))
os.chdir(_BACKEND_ROOT)

from src.config import settings
from src.evaluation.hf_judge import score_faithfulness_and_relevancy
from src.generation.generator import (
    _is_rate_limit_error,
    generate_answer_from_trace,
    retrieve_rag_context,
)
from src.vectorstore.store import get_vectorstore

# Jeu minimal : 12 questions couvrant retours, garanties, livraison, catalogue, hors-scope
EVAL_QUESTIONS: list[str] = [
    "Combien de jours ai-je pour retourner un produit après réception ?",
    "Y a-t-il une exception de délai de retour pour les achats entre novembre et décembre ?",
    "Les écouteurs neufs sont-ils retournables chez ShopVite ?",
    "Quelle est la durée de la garantie légale de conformité sur les produits vendus par ShopVite ?",
    "Pendant combien de mois le défaut est-il présumé exister à la livraison sans preuve du client ?",
    "Quelle durée de garantie constructeur Samsung est indiquée pour les produits sur ShopVite ?",
    "À partir de quel montant en euros la livraison standard est-elle gratuite ?",
    "Combien coûte la livraison express et avant quelle heure faut-il commander ?",
    "Comment suivre mon colis après expédition chez ShopVite ?",
    "Quelle sera la météo à Paris demain ?",  # hors documentation
    "Comment initier une demande de retour sur le site shopvite.fr ?",
    "Quel est le prix promotionnel du Samsung Galaxy S24 dans le catalogue ShopVite ?",
]


def _escape_md_cell(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ").strip()


def _source_path_for_report(path_str: str) -> str:
    """Chemins relatifs au dépôt (`backend/...`) pour le rapport Markdown, sans chemins absolus."""
    if not path_str or path_str == "inconnu":
        return path_str
    p = Path(path_str)
    if not p.is_absolute():
        return p.as_posix()
    try:
        rel = p.resolve().relative_to(_BACKEND_ROOT)
        return f"backend/{rel.as_posix()}"
    except (ValueError, OSError):
        return p.name


def _retry_transient(
    fn,
    *,
    label: str,
    max_attempts: int,
    base_delay_s: float,
    max_delay_s: float,
):
    last: BaseException | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as e:
            last = e
            if attempt >= max_attempts - 1 or not _is_rate_limit_error(e):
                raise
            delay = min(max_delay_s, base_delay_s * (2**attempt))
            logger.warning(
                "%s: limite de débit / 429, essai %s/%s après %.1fs — %s",
                label,
                attempt + 2,
                max_attempts,
                delay,
                e,
            )
            time.sleep(delay)
    assert last is not None
    raise last


def _build_report_md(
    *,
    rows: list[dict],
    judge_id: str,
    fatal_note: str | None,
    partial: bool,
) -> str:
    valid = [
        x for x in rows
        if not x["error"] and x["faithfulness"] == x["faithfulness"]
    ]
    mean_f = sum(x["faithfulness"] for x in valid) / len(valid) if valid else float("nan")
    mean_r = sum(x["answer_relevancy"] for x in valid) / len(valid) if valid else float("nan")

    lines: list[str] = []
    lines.append("# Évaluation quantitative RAG (Hugging Face Hub — juge)")
    lines.append("")
    if fatal_note:
        lines.append(f"> **Erreur fatale (rapport partiel ou vide)** : {_escape_md_cell(fatal_note)}")
        lines.append("")
    if partial:
        lines.append(
            "> **Rapport partiel** : une ou plusieurs questions ont échoué ; les lignes concernées "
            "sont indiquées dans le tableau."
        )
        lines.append("")
    lines.append(f"- **Date (UTC)** : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"- **Questions prévues** : {len(EVAL_QUESTIONS)}")
    lines.append(f"- **Lignes dans le rapport** : {len(rows)}")
    lines.append(
        "- **Métriques** : *faithfulness* et *answer_relevancy* sur [0,1], "
        "issues d’un modèle chat sur le Hub (échelle 0–10 ramenée à 0–1). **Sans RAGAS.**"
    )
    lines.append(f"- **Modèle juge** : `{_escape_md_cell(judge_id)}`")
    lines.append(
        "- **Interprétation** : le juge compare la réponse au contexte effectivement récupéré "
        "(aligné sur le pipeline `/ask`) et à la question. Les scores reflètent le jugement "
        "du modèle, pas une vérité terrain étiquetée."
    )
    lines.append("")
    lines.append("## Synthèse")
    lines.append("")
    if valid:
        lines.append(
            f"| Moyenne faithfulness | Moyenne answer relevancy | Évaluations juge réussies |"
        )
        lines.append(f"| ---: | ---: | ---: |")
        lines.append(
            f"| {mean_f:.3f} | {mean_r:.3f} | {len(valid)}/{len(rows)} |"
        )
    else:
        lines.append(
            "Aucune évaluation juge complète (scores manquants ou erreurs). "
            "Vérifier `HF_API_KEY`, quotas Hub, ou colonne *Erreur* ci-dessous."
        )
    lines.append("")
    lines.append("## Tableau détaillé")
    lines.append("")
    lines.append(
        "| # | Question (abrégée) | Faithfulness | Answer relevancy | Sources | Commentaire juge |"
    )
    lines.append("| --- | --- | ---: | ---: | --- | --- |")
    for x in rows:
        q_short = _escape_md_cell(x["question"][:70] + ("…" if len(x["question"]) > 70 else ""))
        has_scores = x["faithfulness"] == x["faithfulness"]
        note_cell = _escape_md_cell(x["note"])
        w = (x.get("warnings") or "").strip()
        if w and has_scores:
            note_cell = f"{note_cell} — Avert. : {_escape_md_cell(w[:180])}" if note_cell else f"Avert. : {_escape_md_cell(w[:180])}"
        if x["error"] and not has_scores:
            lines.append(
                f"| {x['id']} | {q_short} | — | — | {_escape_md_cell(x['sources'])} | "
                f"**Erreur** : {_escape_md_cell(x['error'][:200])} |"
            )
        elif has_scores:
            lines.append(
                f"| {x['id']} | {q_short} | {x['faithfulness']:.3f} | {x['answer_relevancy']:.3f} | "
                f"{_escape_md_cell(x['sources'])} | {note_cell} |"
            )
        else:
            lines.append(
                f"| {x['id']} | {q_short} | — | — | {_escape_md_cell(x['sources'])} | "
                f"**Erreur** : {_escape_md_cell((x['error'] or 'Scores manquants')[:200])} |"
            )
    lines.append("")
    lines.append("## Commentaire global")
    lines.append("")
    lines.append(
        "Les scores agrégés résument la cohérence des réponses avec les extraits récupérés "
        "(*faithfulness*) et l’adéquation à l’intention de la question (*answer relevancy*). "
        "Une question hors documentation (ex. météo) doit idéalement montrer une réponse de refus "
        "avec *faithfulness* élevée si le contexte est vide ou non pertinent, et *relevancy* "
        "modérée à élevée si le refus traite bien la demande. Les écarts forts sur un lot précis "
        "invitent à revoir le découpage, le seuil de retrieval ou le prompt système."
    )
    lines.append("")
    lines.append("## Extraits de réponses (aperçu)")
    lines.append("")
    for x in rows:
        lines.append(f"### Q{x['id']}")
        lines.append("")
        lines.append(f"> {_escape_md_cell(x['answer_preview'])}")
        lines.append("")

    return "\n".join(lines)


def _evaluate_one_question(
    i: int,
    q: str,
    vs,
    *,
    max_retries: int,
    retry_base_delay_s: float,
    retry_max_delay_s: float,
) -> dict:
    """Une ligne de résultat ; n’élève pas — les erreurs sont stockées dans `error`."""
    f = r = float("nan")
    note = ""
    err_parts: list[str] = []
    warn_parts: list[str] = []
    answer = ""
    sources: list[str] = []

    t_q = time.perf_counter()
    logger.info("— Question %s/%s —", i, len(EVAL_QUESTIONS))
    logger.info("Texte: %s", q[:120] + ("…" if len(q) > 120 else ""))

    trace = None
    ctx = "(Aucun contexte servi au LLM — rejet retrieval ou vide.)"

    try:
        t_ret = time.perf_counter()
        trace = _retry_transient(
            lambda: retrieve_rag_context(q, vs),
            label=f"Q{i} retrieval",
            max_attempts=max_retries,
            base_delay_s=retry_base_delay_s,
            max_delay_s=retry_max_delay_s,
        )
        ret_s = time.perf_counter() - t_ret
        if trace:
            ctx = trace["context"]
            logger.info(
                "Retrieval terminé en %.1fs — contexte oui (~%s car.), sources: %s",
                ret_s,
                len(ctx),
                trace.get("sources") or "—",
            )
            logger.debug("Extrait contexte (200 premiers car.): %r", ctx[:200])
        else:
            logger.info(
                "Retrieval terminé en %.1fs — contexte non (seuil / vide)",
                ret_s,
            )
    except Exception as e:
        warn_parts.append(f"Retrieval: {e}")
        logger.warning("Q%s retrieval échoué (poursuite avec trace vide): %s", i, e)

    try:
        t_gen = time.perf_counter()
        gen = _retry_transient(
            lambda: generate_answer_from_trace(q, vs, trace, enable_thinking=False),
            label=f"Q{i} génération",
            max_attempts=max_retries,
            base_delay_s=retry_base_delay_s,
            max_delay_s=retry_max_delay_s,
        )
        gen_s = time.perf_counter() - t_gen
        answer = gen.get("answer") or ""
        sources = gen.get("sources") or []
        conf = gen.get("confidence", "—")
        logger.info(
            "Génération terminée en %.1fs — confiance=%s, sources=%s, réponse ~%s car.",
            gen_s,
            conf,
            sources or "—",
            len(answer),
        )
        logger.debug("Réponse (aperçu): %s", (answer[:400] + "…") if len(answer) > 400 else answer)
    except Exception as e:
        err_parts.append(f"Génération: {e}")
        logger.warning("Q%s génération échouée: %s", i, e)

    try:
        logger.info("Appel juge Hub (faithfulness + answer relevancy)…")
        t_j = time.perf_counter()
        ctx_for_judge = ctx[:12000] if isinstance(ctx, str) else str(ctx)[:12000]
        scores = _retry_transient(
            lambda: score_faithfulness_and_relevancy(
                question=q,
                answer=answer,
                context=ctx_for_judge,
            ),
            label=f"Q{i} juge",
            max_attempts=max_retries,
            base_delay_s=retry_base_delay_s,
            max_delay_s=retry_max_delay_s,
        )
        j_s = time.perf_counter() - t_j
        f = scores["faithfulness"]
        r = scores["answer_relevancy"]
        note = scores["note_ligne"]
        logger.info(
            "Juge terminé en %.1fs — faithfulness=%.3f, answer_relevancy=%.3f",
            j_s,
            f,
            r,
        )
        logger.info("Commentaire juge: %s", note or "—")
    except Exception as e:
        err_parts.append(f"Juge: {e}")
        logger.warning("Q%s juge échoué: %s", i, e)

    err = "; ".join(err_parts)
    warnings = "; ".join(warn_parts)
    logger.info(
        "Question %s/%s bouclée en %.1fs",
        i,
        len(EVAL_QUESTIONS),
        time.perf_counter() - t_q,
    )

    return {
        "id": i,
        "question": q,
        "faithfulness": f,
        "answer_relevancy": r,
        "sources": ", ".join(_source_path_for_report(s) for s in sources) if sources else "—",
        "note": note,
        "error": err,
        "warnings": warnings,
        "answer_preview": answer[:280] + ("…" if len(answer) > 280 else ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="evaluation_report.md",
        help="Fichier Markdown de sortie (relatif au dossier backend)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Verbosité des logs (défaut: INFO)",
    )
    parser.add_argument(
        "--sleep-between",
        type=float,
        default=0.75,
        help="Pause en secondes entre chaque question (réduit les 429 Hub ; 0 pour désactiver)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=6,
        help="Tentatives max par étape (retrieval / génération / juge) en cas de rate limit",
    )
    parser.add_argument(
        "--retry-base-delay",
        type=float,
        default=2.0,
        help="Délai de base exponentiel (secondes) entre retries rate limit (script)",
    )
    parser.add_argument(
        "--retry-max-delay",
        type=float,
        default=90.0,
        help="Plafond de backoff (secondes) pour les retries du script",
    )
    args = parser.parse_args()
    out_path = _BACKEND_ROOT / args.out

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )

    judge_id = (settings.EVAL_JUDGE_MODEL or settings.LLM_MODEL or "").strip()
    llm_id = (settings.LLM_MODEL or "").strip()
    logger.info(
        "Démarrage évaluation — %s questions | LLM réponses: %s | Juge: %s | pause inter-questions: %ss | "
        "thinking LLM désactivé pour l’éval (juge déjà sans thinking)",
        len(EVAL_QUESTIONS),
        llm_id or "(non défini)",
        judge_id or "(non défini)",
        args.sleep_between,
    )

    t0_all = time.perf_counter()
    rows: list[dict] = []
    fatal_note: str | None = None

    try:
        logger.info("Chargement du vector store (Chroma)…")
        t_vs = time.perf_counter()
        vs = get_vectorstore()
        logger.info("Vector store prêt en %.1fs", time.perf_counter() - t_vs)

        for i, q in enumerate(EVAL_QUESTIONS, start=1):
            try:
                row = _evaluate_one_question(
                    i,
                    q,
                    vs,
                    max_retries=max(1, args.max_retries),
                    retry_base_delay_s=max(0.5, args.retry_base_delay),
                    retry_max_delay_s=max(1.0, args.retry_max_delay),
                )
                rows.append(row)
            except Exception as e:
                logger.exception("Q%s exception non gérée (ligne d’erreur ajoutée)", i)
                rows.append({
                    "id": i,
                    "question": q,
                    "faithfulness": float("nan"),
                    "answer_relevancy": float("nan"),
                    "sources": "—",
                    "note": "",
                    "error": f"Exception: {e}",
                    "warnings": "",
                    "answer_preview": "",
                })

            if args.sleep_between > 0 and i < len(EVAL_QUESTIONS):
                time.sleep(args.sleep_between)

    except Exception as e:
        fatal_note = str(e)
        logger.exception("Erreur fatale pendant l’évaluation (un rapport sera tout de même produit)")

    partial = any(x.get("error") for x in rows) or fatal_note is not None
    md = _build_report_md(rows=rows, judge_id=judge_id, fatal_note=fatal_note, partial=partial)

    write_err: str | None = None
    fallback_path = _BACKEND_ROOT / "evaluation_report_fallback.md"
    wrote_fallback = False
    try:
        logger.info("Écriture du rapport Markdown: %s", out_path)
        t_w = time.perf_counter()
        out_path.write_text(md, encoding="utf-8")
        total_s = time.perf_counter() - t0_all
        valid = [x for x in rows if not x["error"] and x["faithfulness"] == x["faithfulness"]]
        mean_f = sum(x["faithfulness"] for x in valid) / len(valid) if valid else float("nan")
        mean_r = sum(x["answer_relevancy"] for x in valid) / len(valid) if valid else float("nan")
        logger.info(
            "Fichier écrit en %.2fs — durée totale: %.1fs — juge OK: %s/%s — moy. faithfulness=%s relevancy=%s",
            time.perf_counter() - t_w,
            total_s,
            len(valid),
            len(rows),
            f"{mean_f:.3f}" if mean_f == mean_f else "nan",
            f"{mean_r:.3f}" if mean_r == mean_r else "nan",
        )
        print(f"Rapport écrit : {out_path}", file=sys.stderr)
    except Exception as e:
        write_err = str(e)
        logger.exception("Échec écriture du rapport principal: %s", out_path)
        try:
            fallback_path.write_text(md, encoding="utf-8")
            wrote_fallback = True
            logger.error("Rapport écrit en secours : %s", fallback_path)
            print(f"Rapport écrit (secours) : {fallback_path}", file=sys.stderr)
        except Exception as e2:
            logger.exception("Échec aussi pour le fichier secours: %s", e2)
            print(
                f"ERREUR: impossible d'écrire le rapport ({write_err}).",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()

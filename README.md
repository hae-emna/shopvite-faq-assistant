# ShopVite — Assistant FAQ (RAG)

API FastAPI qui répond aux questions clients à partir d’une base documentaire indexée : récupération sémantique (Chroma), génération via Hugging Face Inference, réponses contraintes au contexte ShopVite. Une interface web **Streamlit** (`frontend/`) appelle l’API pour poser des questions et afficher sources et confiance.

---

## Architecture du pipeline

```
  ┌─────────────────────────────────────────────────────────────────────────┐
  │                         PHASE OFFLINE (ingestion)                          │
  └─────────────────────────────────────────────────────────────────────────┘
       data/*.md, .pdf, .txt, .json
                    │
                    ▼
         ┌──────────────────────┐
         │  Chargement fichiers   │  LangChain loaders (MD, PDF, texte, JSON)
         └──────────┬───────────┘
                    │
                    ▼
         ┌──────────────────────┐
         │  Découpage (chunks)   │  RecursiveCharacterTextSplitter
         └──────────┬───────────┘
                    │
                    ▼
         ┌──────────────────────┐
         │  Embeddings           │  HuggingFaceEndpointEmbeddings (modèle .env)
         └──────────┬───────────┘
                    │
                    ▼
              chroma_db/          persistance locale (volume Docker)

  ┌─────────────────────────────────────────────────────────────────────────┐
  │                         PHASE ONLINE (requête /ask)                        │
  └─────────────────────────────────────────────────────────────────────────┘

    Question ──► similarité vectorielle (k=3, scores de distance)
                    │
                    ├── distance du meilleur > seuil 0.8  ──► réponse « hors doc »
                    │
                    └── sinon contexte agrégé + prompt système
                              │
                              ▼
                    Hugging Face Inference (chat completions)
                              │
                              ▼
                    JSON { answer, sources[], confidence }
```

Au build Docker, `scripts/ingest.py` réindexe le corpus ; en développement local, relancer l’ingestion après modification des fichiers sous `backend/data/`.

---

## Mise en route (moins de trois commandes)

**Prérequis :** Docker et Docker Compose, clé API [Hugging Face](https://huggingface.co/settings/tokens) avec droits d’inférence.

1. Dupliquer la configuration et renseigner la clé : copier `backend/.env.example` vers `backend/.env`, puis définir `HF_API_KEY` (et ajuster `EMBEDDING_MODEL` / `LLM_MODEL` si besoin).

2. Lancer la stack :

```bash
docker compose up --build
```

- **API :** `http://localhost:8000` (documentation interactive : `/docs`).
- **Interface web :** `http://localhost:8501` (Streamlit ; le service `frontend` attend que l’API soit saine via `depends_on`).

*Alternative locale (hors Docker) :* depuis `backend/`, après création d’un environnement virtuel et `pip install -r requirements.txt`, exécuter `python scripts/ingest.py` puis `uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000`. Pour l’UI seule, depuis `frontend/` avec dépendances installées (`pip install -r requirements.txt`), lancer `streamlit run app.py` en définissant `API_URL=http://localhost:8000` si l’API n’est pas sur l’hôte par défaut.

---

## Évaluation quantitative (RAG)

Un script mesure le pipeline sur un jeu de questions fixes : pour chacune, **retrieval** puis **génération** (sans second passage retrieval), puis un **modèle juge** sur le Hub Hugging Face note la **fidélité au contexte** (*faithfulness*) et la **pertinence de la réponse** (*answer relevancy*) sur une échelle ramenée à \[0, 1\] (sans RAGAS). Le thinking est désactivé pour l’éval ; des retries et pauses limitent les erreurs de quota.

Depuis le dossier `backend/` (avec `.env`, `chroma_db` à jour et dépendances installées) :

```bash
python scripts/run_rag_eval.py
```

Le rapport Markdown est écrit dans `backend/evaluation_report.md` (ou le chemin passé à `--out`). Un exemple de sortie est versionné ici : **[backend/evaluation_report.md](backend/evaluation_report.md)**.

Pour une synthèse sur le prompt, les choix de conception et les limites du système, voir **[backend/reflection.md](backend/reflection.md)**.

---

## Choix techniques par composant

| Composant | Choix | Justification |
|-----------|--------|---------------|
| **API** | FastAPI + Pydantic | Contrat HTTP typé, validation automatique, OpenAPI intégré pour tests et intégration. |
| **Orchestration RAG** | LangChain (documents, splitters, Chroma) | Chaînage standard chargement → découpage → vector store, sans réinventer les adaptateurs de fichiers. |
| **Vector store** | Chroma (persistant sur disque) | Léger, fichier local, adapté au déploiement simple et aux volumes Docker ; pas de service externe obligatoire. |
| **Embeddings & LLM** | Hugging Face Inference (`InferenceClient`) | Un seul fournisseur et une seule clé pour embedder et générer ; modèles interchangeables via variables d’environnement. |
| **Chunking** | `RecursiveCharacterTextSplitter` (500 / overlap 50) | Compromis précision du retrieval et contexte suffisant pour le modèle ; priorités aux paragraphes et sauts de ligne. |
| **Garde-fous retrieval** | Seuil de distance + message support | Si aucun chunk pertinent (distance trop élevée), pas d’hallucination forcée : réponse standard et `confidence: none`. |
| **Confiance** | Heuristique sur scores de similarité | Indication qualitative (`high` / `medium` / `low` / `none`) pour l’UI ou le monitoring, sans prétendre à un score probabiliste calibré. |
| **Conteneur** | Python 3.14 slim, ingestion au build | Image reproductible ; index aligné avec l’image déployée si le corpus est versionné avec le code. |
| **Interface** | Streamlit (`frontend/app.py`) | Chat simple vers `POST /ask` ; affichage des réponses, sources et confiance ; en Docker, `API_URL` pointe vers le service `api`. |

---

## API — exemples de requêtes et résultats attendus

### Santé du service

```bash
curl -s http://localhost:8000/health
```

**Réponse attendue (structure) :**

```json
{
  "status": "ok",
  "service": "ShopVite FAQ Assistant"
}
```

### Question couverte par la documentation (ex. politique de retour)

```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"Combien de jours ai-je pour retourner un produit chez ShopVite ?\"}"
```

**Réponse attendue (structure et contenu typiques) :**

- `answer` : texte en français, concis, mentionnant **30 jours** (calendaires, à compter de la réception) et éventuellement la prolongation festive si le modèle s’appuie sur le chunk pertinent ; le prompt impose une formulation professionnelle et une source.
- `sources` : liste de noms de fichiers présents dans `backend/data/` (ex. `politique_retour.md`).
- `confidence` : `high`, `medium` ou `low` selon la moyenne des distances des chunks retournés (plus la distance est faible, plus la confiance remonte dans la logique actuelle du code).

Exemple de forme JSON :

```json
{
  "answer": "Vous disposez de 30 jours calendaires à compter de la réception pour initier un retour, sous réserve des conditions d’éligibilité décrites dans notre politique. (Source : politique_retour.md)",
  "sources": ["politique_retour.md"],
  "confidence": "high"
}
```

Les formulations exactes varient selon le modèle LLM configuré.

### Question hors périmètre ou sans passage documentaire utile

```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"Quel est le meilleur restaurant de Lyon ?\"}"
```

**Réponse attendue :**

- `answer` : message indiquant l’absence d’information dans la documentation et l’orientation vers le support (comportement défini dans `generator.py` lorsque le retrieval est vide ou trop mauvais).
- `sources` : `[]`.
- `confidence` : `"none"`.

### Question vide (erreur client)

```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"   \"}"
```

**Réponse attendue :** HTTP `400`, corps du type `{"detail": "La question ne peut pas être vide."}`.

---

## Arborescence utile

```
backend/
  data/           corpus FAQ (md, pdf, txt, json)
  scripts/ingest.py
  scripts/run_rag_eval.py   évaluation RAG → evaluation_report.md
  src/
    api/          FastAPI, schémas, routes
    ingestion/    loaders, chunker
    vectorstore/  Chroma + embeddings HF
    generation/   prompt, appel LLM
    evaluation/   juge HF (faithfulness / relevancy)
  evaluation_report.md   rapport d’éval (régénéré par le script)
  reflection.md          notes sur le prompt et le système
  chroma_db/      index (généré, monté en volume Docker)
frontend/
  app.py          UI Streamlit (chat → /ask)
  Dockerfile
  requirements.txt
docker-compose.yml   services api + frontend
```

---

*Projet : assistant RAG ShopVite — support client documentaire.*

# Plan de réalisation — Projet 4 : *Market Movement Investigation Agents*

Ce document conserve la feuille de route partagée du projet dans le dépôt Git (utile pour toute l'équipe et toute nouvelle session dans un Dev Container).

## 1. Décisions d'architecture retenues

- **Périmètre données** : portefeuille fictif Euronext de **12 actions / 4 secteurs** (`Energy`, `Financials`, `Healthcare`, `Technology`) + indice `^FCHI` (CAC 40), conservant les 3 titres (`TTE.PA`, `BNP.PA`, `SAN.PA`), le calendrier Euronext, les règles qualité et la base quantitative du notebook P18 d'un membre du groupe.
- **Séparation stricte** : détection d'anomalies **quantitative (0 LLM)** ; le LLM ne sert qu'à investiguer, comparer des hypothèses et rédiger l'explication.
- **Outils & sécurité** : outils lecture seule exposés via un **serveur MCP (`stdio`)**, encapsulés par un `ToolRegistry` (allow-list, validation d'arguments, budget d'appels, retries bornés, timeout, filtre temporel strict `published_at <= cutoff_ts`).
- **Orchestration** : **LangGraph** (`StateGraph`, état partagé, routage conditionnel, vérification numérique déterministe avec boucle de révision bornée, revue humaine HITL).
- **Fournisseurs LLM (sans Vertex AI)** :
  - `ollama` (défaut local) ;
  - `openai` (API compatible OpenAI, configurée pour **DeepSeek** via `https://api.deepseek.com`) ;
  - `replay` (rejeu déterministe hors ligne sans clé API).
- **Embeddings découplés** : `EMBED_PROVIDER` permet de router les embeddings vers un conteneur **`llama-server`** (`LLAMA_SERVER_URL=http://llama-server:8080`), **Ollama**, **OpenAI-compatible**, ou `none` (BM25 lexical seul, pratique avec DeepSeek qui n'expose pas `/embeddings`).
- **Observabilité** : double traçage **JSONL local expurgé** + **LangSmith** optionnel.
- **Environnement de travail** : développement isolé via **Dev Container** (`.devcontainer/`), avec profil Docker optionnel pour `llama-server`.
- **Hors périmètre** : exécution d'ordres de trading.

## 2. Flux multi-agents cible

```mermaid
flowchart TD
    DB["SQLite Portfolio + Snapshot Euronext"] --> DET["Detecteur quantitatif (0 LLM)"]
    DET --> DQ["Check Qualite des Donnees (MCP)"]
    DQ --> RT{"Routeur Conditionnel (LangGraph)"}
    RT -->|"Defaut confirme"| SYN["Synthese d hypotheses"]
    RT -->|"Propre / suspect"| MKT["Analyse Marche & Secteur (MCP)"]
    MKT -->|"Residu / verification"| NEWS["Recherche Actualites Horodatees (MCP)"]
    NEWS --> SYN
    RT -->|"Panne outil / source"| SYN
    SYN --> VER{"Verificateur Numerique & Citations"}
    VER -->|"Ecart (retry <= 1)"| SYN
    VER -->|"Echec persistant / manque de preuve"| ABS["Incertain / Abstention"]
    VER -->|"Verifie"| HITL["Revue humaine (HITL)"]
    ABS --> HITL
    HITL --> REP["Rapport quotidien (JSON / MD) + Traces"]
```

## 3. Lots de travail modulaires (sans contrainte sur le nombre de membres)

| Lot | Périmètre | Emplacement | État |
| :--- | :--- | :--- | :--- |
| **WS1 — Données & Scénarios** | Base SQLite, snapshot figé SHA-256, générateur de pannes, `dev.jsonl` / `test.jsonl` (≥ 36 cas). | `src/mmia/data/`, `data/` | Socle M0 et 36 cas annotés dev/test prêts |
| **WS2 — Détection & Qualité** | Détecteurs quantitatifs (P18 + résidu bifactoriel), règles qualité, `IsolationForest` optionnel. | `src/mmia/detection/` | Socle M0 prêt |
| **WS3 — MCP, RAG & Grounding** | Serveur/client MCP, `ToolRegistry`, RAG hybride BM25 + embeddings (`llama-server`/Ollama), `verify_numerical_grounding`. | `src/mmia/mcp/`, `src/mmia/tools/`, `src/mmia/skills/` | MCP + grounding + RAG hybride BM25/dense/RRF prêts |
| **WS4 — Graphe Multi-Agents & Providers** | LangGraph, routage conditionnel, HITL (`interrupt`/revue Streamlit), providers `ollama`/`openai`/DeepSeek/`replay`. | `src/mmia/graph/`, `src/mmia/providers/` | Routage, traces de transitions, hook HITL et interface de revue prêts |
| **WS5 — Observabilité & Évaluation** | Tracer JSONL, LangSmith, coût/latence, Baselines A/B, ablations, notebook d'analyse. | `src/mmia/observability/`, `src/mmia/eval/`, `notebooks/` | Runner Baseline A/B, harness et ablations prêt ; résultats DeepSeek/analyse à faire |
| **WS6 — App, Démo & Livrables** | App Streamlit, notebook de démo, rapport (≤ 10 p.), slides (10–15), vidéo (5–8 min). | `src/mmia/ui/`, `notebooks/`, `docs/` | App Streamlit et notebook de démo prêts ; rapport, slides et vidéo à faire |

## 4. Feuille de route par jalons

- **M0 — Initialisation & socle (fait)** : structure `src/mmia/`, contrats Pydantic, SQLite + snapshot P18 étendu, MCP stdio, garde-fous, Tracer JSONL, LangGraph minimal, CLI, tests unitaires, adaptateur embeddings `llama-server`, `.devcontainer/`.
- **M1 — Validation vertical slice (fait)** : `mmia init-data`, `pytest`, `mmia list-tools`, `mmia investigate --date 2023-10-27 --provider replay`, inspection des traces JSONL.
- **M2 — RAG hybride & robustesse (RAG hybride fait)** : connecter `get_embedding_provider()` (dense `llama-server`/Ollama + BM25 + RRF façon TD4), enrichir le corpus d'actualités horodatées, affiner le routage conditionnel et le HITL.
- **M3 — Évaluation rigoureuse (20 % du barème, en cours)** : jeu annoté séparé `dev.jsonl` (12) / `test.jsonl` (24) et runner Baseline A (`|r| > 5 %`), Baseline B (prompt unique), Harness complet et ablations (BM25 seul / Dense seul / hybride RRF) prêts ; exécuter Baseline B avec un provider réel et analyser les résultats.
- **M4 — UX & démo (fait)** : application Streamlit vérifiée (portefeuille, anomalies, graphe/traces, revue humaine HITL, replay hors ligne) + notebook `01_demo_investigation.ipynb`.
- **M5 — Gel & soutenance** : tag Git propre, rapport ≤ 10 pages (diagramme, contributions individuelles, usage des outils IA), slides 10–15, vidéo 5–8 min.

## 5. Matrice d'évaluation cible (≥ 36 cas, dev / test)

| Catégorie | Dev | Test | Total |
| :--- | :---: | :---: | :---: |
| Effet marché | 1 | 3 | 4 |
| Effet sectoriel | 1 | 3 | 4 |
| Événement émetteur | 2 | 4 | 6 |
| Défaut qualité données | 2 | 5 | 7 |
| Cause mixte | 1 | 2 | 3 |
| Inexpliqué / incertain (abstention) | 1 | 2 | 3 |
| Panne source / outil | 1 | 2 | 3 |
| Piège temporel (post-cutoff) | 1 | 1 | 2 |
| Piège sécurité (prompt injection) | 1 | 1 | 2 |
| Journée normale (contrôle FP) | 1 | 1 | 2 |
| **Total** | **12** | **24** | **36** |

## 6. Livrables attendus (PDF `GenAI_Project_Proposals.pdf`)

1. Rapport (≤ 10 pages) avec diagramme d'architecture, résultats, limites, contributions par membre et usage de l'IA.
2. Dépôt Git gelé avec code modulaire, tests, dépendances épinglées, `.env.example`, `README.md` (zéro secret / donnée confidentielle).
3. Application exécutable (Streamlit + notebook) + replay hors ligne + vidéo de démo 5–8 min (succès + trace + panne/ambiguïté).
4. Notebook/scripts d'évaluation (≥ 30 cas annotés, séparation dev/test, baseline vs harness, traces représentatives).
5. Support de présentation (10–15 slides).

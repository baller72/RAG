# RAG Agentic — V1

Première version d'un pipeline **RAG (Retrieval-Augmented Generation)** 100 % local, construit avec LangChain, ChromaDB et Ollama. L'application charge un document PDF, le découpe en chunks, les indexe dans une base vectorielle, puis répond aux questions de l'utilisateur en se basant uniquement sur les passages les plus pertinents.

## Réalisations

- **Chargement de documents** : lecture du PDF `data/documents/knowledge.pdf` via `PyPDFLoader`.
- **Découpage en chunks** : `RecursiveCharacterTextSplitter` avec `chunk_size=1000` et `chunk_overlap=200` pour préserver le contexte entre les fragments.
- **Base vectorielle persistante** : indexation des chunks dans ChromaDB (`data/chroma/`), collection `knowledge_base`, avec les embeddings `nomic-embed-text` servis par Ollama.
- **Recherche de similarité** : récupération des 4 chunks les plus proches de la question (`similarity_search`, k=4).
- **Génération de réponse** : le LLM `llama3.2:3b` (Ollama) répond à partir d'un prompt contraint — il n'utilise que le contexte fourni et signale explicitement si l'information est absente des documents.
- **Interface en ligne de commande** : exécution simple qui enchaîne ingestion, indexation et question interactive.

## Architecture

```
PDF (knowledge.pdf)
   │  PyPDFLoader
   ▼
Pages
   │  RecursiveCharacterTextSplitter (1000 / 200)
   ▼
Chunks
   │  OllamaEmbeddings (nomic-embed-text)
   ▼
ChromaDB (data/chroma/)  ── similarity_search (k=4) ──►  Contexte
                                                             │
Question utilisateur ─────────────────────────────────────►  Prompt
                                                             │
                                                    OllamaLLM (llama3.2:3b)
                                                             ▼
                                                         Réponse
```

## Structure du projet

```
.
├── data/
│   ├── chroma/              # Base vectorielle persistée (ChromaDB)
│   └── documents/
│       └── knowledge.pdf    # Document source de la base de connaissances
├── src/rag/
│   └── main.py              # Pipeline RAG complet (ingestion + requête)
├── main.py                  # Point d'entrée placeholder du projet uv
├── pyproject.toml           # Dépendances et configuration du projet
└── .env                     # Variables d'environnement (non versionné)
```

## Prérequis

- **Python ≥ 3.13**
- **[uv](https://docs.astral.sh/uv/)** pour la gestion des dépendances
- **[Ollama](https://ollama.com/)** installé et lancé, avec les modèles :

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

## Installation

```bash
uv sync
```

## Utilisation

```bash
uv run src/rag/main.py
```

Le script :
1. Charge et découpe le document `data/documents/knowledge.pdf`.
2. Crée (ou recrée) le vector store ChromaDB dans `data/chroma/`.
3. Attend une question au clavier et affiche la réponse générée à partir des chunks les plus pertinents.

## Stack technique

| Composant | Outil |
|---|---|
| Orchestration | LangChain |
| LLM | `llama3.2:3b` via Ollama (`langchain-ollama`) |
| Embeddings | `nomic-embed-text` via Ollama |
| Base vectorielle | ChromaDB (`langchain-chroma`) |
| Extraction PDF | `pypdf` (`langchain-community`) |
| Découpage | `langchain-text-splitters` |

## Pistes d'évolution

- Réutiliser le vector store existant au lieu de le recréer à chaque lancement.
- Ajouter une boucle de conversation multi-questions.
- Supporter plusieurs documents sources.
- Introduire un retriever avec reranking ou un agent outillé (volet « Agentic »).

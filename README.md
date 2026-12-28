

<h1 align="center">SAKU · Sentra Akuakultur</h1>

<p align="center">An Indonesian-language chatbot for whiteleg shrimp farmers</p>

<p align="center">
  <img src="docs/screenshots/chatbot.png" width="100%" alt="SAKU chat interface showing a farmer’s question and the chatbot’s reply in Indonesian">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat&amp;logo=python&amp;logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=flat&amp;logo=fastapi&amp;logoColor=white">
  <img alt="PostgreSQL" src="https://img.shields.io/badge/PostgreSQL-4169E1?style=flat&amp;logo=postgresql&amp;logoColor=white">
  <img alt="pgvector" src="https://img.shields.io/badge/pgvector-324B68?style=flat&amp;logo=postgresql&amp;logoColor=white">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-1675CE?style=flat&amp;logo=docker&amp;logoColor=white">
  <img alt="IndoBERT" src="https://img.shields.io/badge/IndoBERT-7549A8?style=flat">
  <img alt="SBERT" src="https://img.shields.io/badge/SBERT-9A427C?style=flat">
  <img alt="BM25" src="https://img.shields.io/badge/BM25-087967?style=flat">
</p>

## Table of Contents

1. [Overview](#overview)
2. [Workflow](#workflow)
3. [System Design](#system-design)
4. [Evaluation](#evaluation)
5. [Run Locally](#run-locally)
6. [Troubleshooting](#troubleshooting)
7. [Code Guide](#code-guide)
8. [Author](#author)

## Overview

SAKU helps farmers find answers to questions about shrimp farming, from pond preparation and water quality to feeding and disease. Farmers can ask questions in everyday Indonesian, try the chatbot as guests, or sign in to revisit, search, rename, and delete conversations.

I built SAKU for my undergraduate thesis at Halu Oleo University. I wanted to test whether combining **keyword matches** with **similarity in meaning** could retrieve more relevant answers than either approach alone.

## Workflow

The indexing script reads question–answer pairs from a CSV file,
generates embeddings, and stores the records in PostgreSQL with
pgvector. At startup, FastAPI loads the indexed data into memory
and builds the BM25 index.

<p align="center">
  <img src="./docs/diagrams/system-workflow.png"
       alt="SAKU System Workflow"
       width="750">
</p>

### How It Works

1. **Input Processing** — Receives and preprocesses user questions.
2. **Intent Classification** — Identifies the user's intent using IndoBERT in intent mode.
3. **Embedding Generation** — Converts questions into numerical vectors using SBERT.
4. **Hybrid Retrieval** — Combines BM25 keyword matching and cosine similarity.
5. **Threshold Evaluation** — Determines whether the retrieved answer is sufficiently relevant.
6. **Response Generation** — Returns the retrieved answer or generates a fallback response.

## System Design

These diagrams describe the research design. The admin review workflow is shown for context and may differ from the public build.


### Use case diagram

![Use case diagram](docs/diagrams/use-case-diagram.png)

### Sequence diagram

![Sequence diagram](docs/diagrams/sequence-diagram.png)

### Activity diagram

![Activity diagram](docs/diagrams/activity-diagram.png)

### Class diagram

![Class diagram](docs/diagrams/class-diagram.png)

### Model training workflow

![Model training workflow](docs/diagrams/training-workflow.png)

## Evaluation

Each experiment measures a different part of SAKU. The scores below come from separate evaluations.

| Experiment | Evaluation set | Result |
| --- | --- | --- |
| Intent classification, run 1 | 300 examples across 6 classes | 95.00% accuracy · 95.03% macro F1 |
| Retrieval weights | 20 questions per configuration | 17 correct answers out of 20 (85%) |
| Threshold selection | 50 cases per threshold | 91.18% F1 · 88.00% accuracy at a threshold of 0.84 |

### Intent classification

Each class had 50 examples. The classifier correctly labeled 285 of 300 examples. Macro precision was 95.19% and macro recall was 95.00%.

![Classification report](docs/evaluation/classification-report.png)

![Confusion matrix](docs/evaluation/confusion-matrix.png)

### Retrieval weights and threshold selection

Of seven configurations, 10% BM25 and 90% cosine similarity gave the most correct answers on this set. The hybrid approach answered 17 questions correctly, compared with 15 for cosine similarity alone and 10 for BM25 alone.

![Accuracy for seven retrieval configurations](docs/evaluation/retrieval-weights.png)

The threshold experiment compared seven cutoffs from 0.78 to 0.90. At 0.84, there were 31 true positives, 13 true negatives, 3 false positives, and 3 false negatives. This cutoff achieved the highest F1 and accuracy among the tested values.

![Threshold comparison across 50 cases](docs/evaluation/threshold-evaluation.png)

### User acceptance testing

![User evaluation results](docs/evaluation/uat-results.png)

## Run Locally

**Setup status:** A fresh clone needs a separate dataset and local configuration. The repository alone is insufficient for a full first run.

### 1. Clone the project

Install Git and Docker with the Compose plugin, then run:

```sh
git clone https://github.com/dwipratiwiy/saku-chatbot.git
cd saku-chatbot
```

### 2. Prepare the inputs

| Input | What to check |
| --- | --- |
| `Dataset Chatbot SAKU.csv` | Place the authorized dataset in the repository root. The importer expects the columns `Intent`, `Pertanyaan`, and `Jawaban`. Match the filename exactly, including spaces. |
| `main_intent_saku/` | Verify the tokenizer, configuration, and trained classifier weights are present. Both modes load the classifier at startup. |
| `.env` | Create this local file in the repository root. The FastAPI service references it in Compose. Keep credentials out of Git. |

Review the database and pgAdmin settings in `docker-compose.yml` before starting. Use local credentials and keep the database settings consistent across services. The first run may need internet access to download model files.

| Setting | Purpose |
| --- | --- |
| `RETRIEVAL_MODE` | Set to `intent` (default) or `direct`. |
| `MODEL_PATH_INTENT` | Path to the local classifier directory. Defaults to `main_intent_saku`. |
| `MODEL_PATH_SBERT` | Embedding model identifier or path. Use the same model for indexing and queries. |
| `GEMINI_API_KEY`, `GROQ_API_KEY` | Provider credentials for the corresponding integrations. |
| `FIREBASE_API_KEY`, `FIREBASE_AUTH_DOMAIN`, `FIREBASE_PROJECT_ID` | Firebase configuration for phone sign-in. |

### 3. Start the services

```sh
docker compose up -d postgres
docker compose exec postgres pg_isready -U postgres
```

Once PostgreSQL reports that it is accepting connections:

```sh
docker compose up -d --build fastapi
docker compose logs -f fastapi
```

Compose runs `embedding.py` before starting Uvicorn. Wait for application startup to complete, then open [SAKU](http://localhost:8000/) or the [interactive API docs](http://localhost:8000/docs).

To start the optional database UI, run `docker compose up -d pgadmin` and open [pgAdmin](http://localhost:5050/).

### 4. Try a guest question

```sh
curl -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"text":"Bagaimana cara menjaga kualitas air tambak udang vaname?","is_anonymous":true}'
```

Stop the services with `docker compose down`. Named volumes are retained.

## Troubleshooting

- **Compose reports a missing environment file.** Check that `.env` sits beside `docker-compose.yml`.
- **The API never starts.** Check `docker compose logs fastapi` for CSV, model, or database errors. If indexing fails, the startup command stops before Uvicorn runs.
- **The dataset fails validation.** Check the filename and header row against the input table above.
- **Port conflicts.** The default host ports are 8000 for FastAPI, 5432 for PostgreSQL, and 5050 for pgAdmin.

## Code Guide

| File | Responsibility |
| --- | --- |
| [main.py](main.py) | Web routes, chat requests, model loading, and retrieval |
| [embedding.py](embedding.py) | CSV validation, batch encoding, and indexing |
| [database.py](database.py) | Database access and session storage |
| [init.sql](init.sql) | Initial PostgreSQL schema |
| [docker-compose.yml](docker-compose.yml) | FastAPI, PostgreSQL 16 with pgvector, and pgAdmin |

## Author

[Dwi Pratiwi Aprilya Wahid](https://github.com/dwipratiwiy) · Informatics Engineering, Halu Oleo University

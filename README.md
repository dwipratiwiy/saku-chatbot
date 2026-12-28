# SAKU · Sentra Akuakultur

SAKU is an Indonesian-language chatbot for whiteleg shrimp farmers. Farmers can ask questions in everyday language and retrieve answers from a collection of aquaculture questions and answers.

I developed SAKU for my undergraduate thesis at Halu Oleo University. The project combines a FastAPI web application, an intent classifier, and a PostgreSQL knowledge base.

## How a question becomes an answer

1. The web client sends a question to `POST /chat`.
2. In the default `intent` mode, the classifier predicts one of six categories. The alternative `direct` mode skips intent prediction for retrieval.
3. The retrieval code uses sentence embeddings for semantic similarity and BM25 for keyword matching. The application loads the indexed data from PostgreSQL into memory at startup.
4. The API returns a response to the chat interface. Guests can try the chatbot with usage limits. Registered users can revisit, rename, search, and delete chat sessions.

## Run locally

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

## Code guide

| File | Responsibility |
| --- | --- |
| [main.py](main.py) | Web routes, chat requests, model loading, and retrieval |
| [embedding.py](embedding.py) | CSV validation, batch encoding, and indexing |
| [database.py](database.py) | Database access and session storage |
| [init.sql](init.sql) | Initial PostgreSQL schema |
| [docker-compose.yml](docker-compose.yml) | FastAPI, PostgreSQL 16 with pgvector, and pgAdmin |

## Evaluation

The [retrieval evaluation](hasil_evaluasi_retrieval.png) and [precision–recall curve](grafik_precision_recall_curve.png) document retrieval experiments. Intent classification accuracy measures category prediction separately from answer retrieval.

## Author

[Dwi Pratiwi Aprilya Wahid](https://github.com/dwipratiwiy) · Informatics Engineering, Halu Oleo University

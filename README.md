# ManualSupporter

ManualSupporter answers product questions with retrieval-augmented generation (RAG). It indexes PDF and Markdown manuals, retrieves relevant passages with Milvus hybrid search and HyDE, and supplements them with web results from a Model Context Protocol (MCP) search tool. Reciprocal rank fusion (RRF) combines the manual results before a BGE reranker scores them alongside the web results.

## Query workflow

```mermaid
flowchart TD
    Question["Product question"] --> Identify["Identify the product and rewrite the query"]
    Identify --> Product{"Product confirmed?"}
    Product -->|No| Clarify["Ask for a product name or model number"]
    Product -->|Yes| Hybrid["Milvus hybrid search"]
    Product -->|Yes| HyDE["HyDE retrieval in Milvus"]
    Product -->|Yes| Web["DashScope MCP web search"]
    Hybrid --> RRF["RRF of manual results"]
    HyDE --> RRF
    RRF --> Rerank["BGE reranker"]
    Web --> Rerank
    Rerank --> Answer["Generate an answer from ranked context"]
```

Manual import converts PDFs to Markdown when needed, processes referenced images, identifies the product, and stores dense and sparse embeddings for each document chunk in Milvus.

## Architecture

| Component | Role |
| --- | --- |
| FastAPI and Uvicorn | Uploads, task progress, chat, and server-sent events (SSE) |
| LangGraph | Document import and question-answering workflows |
| MinerU and Qwen | Hosted PDF-to-Markdown conversion and image captioning |
| BGE-M3, BGE reranker, and Milvus | Dense and sparse embeddings, hybrid retrieval, and reranking |
| DeepSeek and DashScope MCP | Product identification, query rewriting, web search, and answer generation |
| MinIO and MongoDB | Uploaded files and images, and chat history |

```text
app/
  api/          FastAPI entry points
  core/         Local paths and service wiring
  front/        Import and chat pages
  processor/    LangGraph workflows, state, and nodes
  prompt/       Model prompt templates
  schema/       API request and response models
  service/      Upload and query orchestration
  test/         Manual diagnostic scripts
  utils/        Clients, retrieval, task tracking, and SSE helpers
```

## Install

Use Python 3.12 and run the following commands from the repository root. Provide running Milvus, MinIO, and MongoDB services and account credentials for the applicable model providers.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item app/.env.example app/.env
New-Item -ItemType Directory -Force -Path app/temp_data
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`, copy the configuration with `cp app/.env.example app/.env`, and create the staging directory with `mkdir -p app/temp_data`.

Fill in `app/.env` before starting the applications. The MinerU conversion node uses the hosted HTTP API. The existing `mineru[all]` dependency is for local MinerU tooling and stays in the requirements file. CPU settings are shown in the example. Use the appropriate PyTorch build and update the two BGE device settings if running on a GPU.

| Settings | Purpose |
| --- | --- |
| `OPENAI_API_BASE`, `OPENAI_API_KEY`, `VL_MODEL` | OpenAI-compatible vision endpoint, key, and model ID |
| `DEEPSEEK_API_BASE`, `DEEPSEEK_API_KEY`, `LLM_MODEL` | DeepSeek endpoint, key, and model ID |
| `MCP_DASHSCOPE_BASE_URL` | DashScope MCP endpoint for `bailian_web_search`. It uses `OPENAI_API_KEY` for authorization. |
| `MINERU_TOKEN` | Token for hosted PDF conversion. Markdown import skips this conversion step. |
| `BGE_M3_*`, `BGE_RERANKER_*` | Model ID or path, device, and precision settings |
| `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_BUCKET_NAME` | Object storage. The current MinIO client uses HTTP and takes an endpoint in `host:port` form. |
| `MILVUS_URI`, `ITEM_NAME_COLLECTION`, `CHUNKS_COLLECTION` | Milvus connection and the shared product and document collections |
| `MONGO_URL`, `MONGO_DB_NAME` | Chat history connection and database |

## Run locally

Existing checkouts should move their local configuration and staging files to `app/.env` and `app/temp_data/` after upgrading. Keep the existing storage settings to continue using the same data.

Start one server per terminal from the repository root, with the virtual environment activated in both.

```powershell
python -m uvicorn app.api.import_router:create_api --factory --host 127.0.0.1 --port 8000
```

```powershell
python -m uvicorn app.api.query_router:create_api --factory --host 127.0.0.1 --port 8001
```

| Application | Browser page | API documentation |
| --- | --- | --- |
| Document import | `http://127.0.0.1:8000/front/import.html` | `http://127.0.0.1:8000/docs` |
| Knowledge base chat | `http://127.0.0.1:8001/front/chat.html` | `http://127.0.0.1:8001/docs` |

Use one worker per service for local development because task status and SSE queues live in the process that accepted the request. Keep the development servers on loopback. The applications currently allow requests from all origins and expose their API routes without application-level authentication.

1. Upload a PDF or Markdown manual in the import page. Wait for the import workflow to finish.
2. In chat, ask a question using the product's exact name or model number.
3. Try both chat response modes. Streaming displays workflow progress and incremental output. With **Stream responses** off, the page waits for the complete answer.

## API routes

| Service | Method and path | Purpose |
| --- | --- | --- |
| Import | `POST /upload` | Upload a multipart file in the `file` field and receive a task ID. |
| Import | `GET /status/{task_id}` | Poll the workflow's status, steps, and step durations. |
| Query | `POST /query` | Submit `query` with optional `session_id` and `is_stream`. Receive an answer or a streaming task ID. |
| Query | `GET /stream/{task_id}` | Open the event stream for a query task. |
| Query | `GET /history/{session_id}` | Read chat history. |
| Query | `DELETE /history/{session_id}` | Clear chat history. |

## Localization

The browser UI, progress labels, API descriptions, and fixed application messages are in English. The existing model prompts, retrieval inputs, Chinese punctuation rules, and diagnostic fixtures preserve current behavior for Chinese manuals. Image extraction in chat still recognizes the model's Chinese image markers. Generated answers, captions, and source document text can therefore contain Chinese.

See [Contributing](CONTRIBUTING.md) for development checks and [Changelog](CHANGELOG.md) for project history.

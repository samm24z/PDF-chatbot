# EVIDENCE AI

**Evidence-grounded document research from your PDFs.** EVIDENCE AI is a document intelligence workspace with a Streamlit interface and a FastAPI service. It extracts page-level text and provenance, indexes passages for hybrid retrieval, and produces answers with citations that can be checked against the source.

> The repository includes the application and a Render Blueprint. It does not include a deployed URL or screenshots. The Render Blueprint deploys the authenticated API; the Streamlit workspace can be run locally.

## Problem

Researching long reports, policies, contracts, and technical documents means searching across files, tracing statements back to pages, and checking when documents disagree. A plain chat interface can return fluent answers without making that verification easy.

## Proposed solution

EVIDENCE AI turns uploaded PDFs into page-aware passages, retrieves relevant evidence, and checks generated claims and citations against those passages. Users can ask questions, compare documents, explore an entity graph, analyze consistency, or run a repeatable retrieval evaluation.

## Features

- Seven research modes: Ask Anything, Deep Research, Compare Documents, Study Mode, Executive Brief, Explain Simply, and Data Extraction.
- Hybrid semantic and keyword retrieval, optional lexical reranking, and evidence selection.
- Page-level citations, source excerpts, and heuristic grounding checks.
- **Evidence Trail:** an interactive, persisted timeline from question interpretation through retrieval, cited evidence, claim links, and citation validation. It exposes processing artifacts without exposing private model reasoning.
- PDF ingestion with layout signals, repeated header/footer handling, optional OCR, metadata extraction, and section-aware chunks.
- Document knowledge graph with source and page provenance.
- Consistency review for possible contradictions, version changes, and documentation gaps.
- Saved conversations, answers, study attempts, exports, and evaluation runs in SQLite.
- Local Hugging Face models for key-free development, or hosted OpenAI-compatible generation and embeddings for deployment.
- Configurable upload, page-count, attachment, page-area, OCR, model-timeout, and retry limits.

## Architecture

```mermaid
flowchart LR
    User[Researcher] --> UI[Streamlit workspace]
    User --> API[FastAPI service]
    UI --> Services[Shared application services]
    API --> Services
    Services --> Extract[PDF extraction and optional OCR]
    Services --> Retrieve[Hybrid retrieval and evidence selection]
    Services --> Models[Local or OpenAI-compatible model adapters]
    Services --> Ground[Grounding and citation validation]
    Services --> SQLite[(SQLite: documents, pages, chunks, conversations)]
    Services --> FTS[(SQLite FTS5)]
    Services --> FAISS[(FAISS vector index)]
    Extract --> SQLite
```

The Streamlit UI and API use the same service-layer code. They are separate processes when run locally. The API deployment blueprint is single-instance and uses SQLite plus a persistent disk; it is not a multi-tenant or horizontally scaled configuration.

## Processing and answer workflow

```mermaid
flowchart TD
    A[Upload PDF] --> B[Validate filename, type, signature and byte limit]
    B --> C[Parse pages and enforce PDF resource limits]
    C --> D[Extract text, layout and optional OCR]
    D --> E[Normalize, classify and extract metadata]
    E --> F[Create page-aware chunks]
    F --> G[Generate local or hosted embeddings]
    G --> H[Persist pages, chunks, graph evidence and vectors]
    H --> I[Understand question and retrieve semantic plus keyword candidates]
    I --> J[Select evidence and assemble isolated context]
    J --> K[Generate answer from untrusted document data]
    K --> L[Validate claims and citations]
    L --> M[Persist Evidence Trail from actual processing artifacts]
    M --> N[Return answer, sources and evidence gaps]
```

Document text is treated as untrusted data. Application rules are kept separate from retrieved context, and the hosted adapter sends the policy as a system message and document/query data as a user message.

Evidence Trail stages are built from the interpreted retrieval query, passages admitted to the model context, answer citations, and grounding result. Each stage can be expanded to inspect its recorded details and source pages. The trail summarizes observable application steps; it does not display hidden chain-of-thought.

## Technologies

| Technology | Why it is used |
| --- | --- |
| Python | Shared implementation language for UI, API, and ingestion services. |
| Streamlit | Provides the interactive research workspace without a separate frontend build system. |
| FastAPI and Uvicorn | Typed HTTP API, health endpoint, and production ASGI server. |
| PyMuPDF | Reads PDF text, page metadata, layout blocks, and renders OCR inputs. |
| Tesseract and pytesseract | Optional OCR path for scanned pages. |
| SQLite and FTS5 | Local transactional storage and keyword search with no database server to operate. |
| FAISS | Local vector similarity search for semantic retrieval. |
| Sentence Transformers | Optional local sentence embeddings without a hosted API key. |
| Transformers and PyTorch | Optional local text generation. |
| OpenAI Python SDK | Configurable OpenAI-compatible hosted generation and embedding calls with request timeouts and retries. |
| Pydantic | Validates application settings and API request/response schemas. |
| pytest | Runs the unit, service, retrieval, PDF, citation, and API regression suite. |

## Repository structure

```text
.
├── app.py                         # Streamlit workspace
├── evidence_ai/
│   ├── api/                       # FastAPI app and local entry point
│   ├── components/                # Extraction, retrieval, generation and validation
│   ├── services/                  # Chat, document and research workflows
│   ├── config.py                  # Validated EVIDENCE_AI_* settings
│   └── database.py                # SQLite persistence and search
├── evaluation/                    # Synthetic demo-document and evaluation assets
├── tests/                         # pytest suite; external model calls are mocked
├── docs/architecture.md           # Detailed architecture and API reference
├── requirements.txt               # Deployment and application dependencies
├── requirements-local.txt         # Optional local inference dependencies
├── render.yaml                    # Single-instance Render API Blueprint
└── .env.example                   # Safe configuration template
```

## Installation and environment setup

Python 3.10 or newer is required. Create a virtual environment, install the base dependencies and copy the example settings:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

For key-free local generation and embeddings, install the local inference extras as well:

```bash
python -m pip install -r requirements-local.txt
```

Copy `.env.example` to `.env` and adjust non-secret settings. Local mode does not need a provider key. The example key and bearer token are placeholders; replace them before enabling hosted inference or API authentication. `.env` is excluded from Git.

### Run locally

Start the Streamlit workspace:

```bash
streamlit run app.py
```

In another terminal, start the optional local citation/API service:

```bash
python -m evidence_ai.api
```

The UI opens in Streamlit. The API listens on `127.0.0.1:8000`, exposes `/health`, and provides interactive docs at `/docs` when API bearer authentication is not configured. Both processes must use the same `EVIDENCE_AI_DATA_DIR` for citation files to resolve.

### Environment variables

All settings use the `EVIDENCE_AI_` prefix. Values below match the application defaults unless marked required. Render sets `PORT`; it is used by the API startup command.

| Variable | Default | Purpose |
| --- | --- | --- |
| `EVIDENCE_AI_DATA_DIR` | `data` | Root for SQLite, uploaded PDFs, and rotating logs. On Render, set to `/var/data` and attach a persistent disk there. |
| `EVIDENCE_AI_MAX_UPLOAD_SIZE_MB` | `50` | Maximum upload size in MiB. |
| `EVIDENCE_AI_MAX_PDF_PAGES` | `500` | Maximum parsed page count. |
| `EVIDENCE_AI_MAX_PDF_EMBEDDED_FILES` | `0` | Maximum embedded files accepted; zero rejects PDFs with attachments. |
| `EVIDENCE_AI_MAX_PDF_PAGE_AREA_POINTS` | `5000000` | Maximum page area before parsing/rendering is rejected. |
| `EVIDENCE_AI_OCR_ENABLED` | `false` | Enable OCR for scanned pages. Requires the Tesseract executable. |
| `EVIDENCE_AI_OCR_LANGUAGE` | `eng` | Tesseract language code. |
| `EVIDENCE_AI_OCR_TIMEOUT_SECONDS` | `30` | Per-page OCR timeout. |
| `EVIDENCE_AI_GENERATION_PROVIDER` | `local` | `local` or `openai_compatible`. |
| `EVIDENCE_AI_EMBEDDING_PROVIDER` | `local` | `local` or `openai_compatible`. |
| `EVIDENCE_AI_GENERATION_API_KEY` | unset | Required when either provider is hosted. Store as a secret; never commit it. |
| `EVIDENCE_AI_GENERATION_BASE_URL` | unset | Optional base URL for an OpenAI-compatible provider. Hosted mode sends questions and retrieved passages to this provider; review its data-handling terms. |
| `EVIDENCE_AI_GENERATION_MODEL_API` | `gpt-4.1-mini` | Hosted chat-completions model name. |
| `EVIDENCE_AI_EMBEDDING_MODEL_API` | `text-embedding-3-small` | Hosted embedding model name. |
| `EVIDENCE_AI_GENERATION_MODEL` | `google/flan-t5-base` | Local Transformers generation model. |
| `EVIDENCE_AI_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local Sentence Transformers model. |
| `EVIDENCE_AI_MODEL_TIMEOUT_SECONDS` | `120` | Hosted request timeout and local generation time budget. |
| `EVIDENCE_AI_MODEL_MAX_RETRIES` | `2` | Maximum hosted SDK retries or local transient retries. |
| `EVIDENCE_AI_MODEL_RETRY_BACKOFF_SECONDS` | `0.25` | Initial local retry backoff; doubles on each retry. |
| `EVIDENCE_AI_API_ACCESS_TOKEN` | unset | Optional bearer token, minimum 32 characters. When set, protects all API routes except `/health` and disables API docs. Render generates this value in the Blueprint. |
| `EVIDENCE_AI_CHUNK_SIZE` | `1200` | Chunk character budget. |
| `EVIDENCE_AI_CHUNK_OVERLAP` | `200` | Overlap for long units. Must be smaller than chunk size. |
| `EVIDENCE_AI_RETRIEVAL_TOP_K` | `5` | Final retrieval count. |
| `EVIDENCE_AI_RETRIEVAL_CANDIDATE_MULTIPLIER` | `4` | Candidate pool multiplier before final selection. |
| `EVIDENCE_AI_RETRIEVAL_SIMILARITY_THRESHOLD` | `0.15` | Minimum semantic similarity score; keyword hits are unaffected. |
| `EVIDENCE_AI_RETRIEVAL_RRF_CONSTANT` | `60` | Reciprocal-rank fusion constant. |
| `EVIDENCE_AI_RETRIEVAL_SEMANTIC_ENABLED` | `true` | Enable FAISS semantic retrieval. |
| `EVIDENCE_AI_RETRIEVAL_KEYWORD_ENABLED` | `true` | Enable SQLite FTS5 retrieval. |
| `EVIDENCE_AI_RETRIEVAL_RERANKING_ENABLED` | `true` | Enable local lexical reranking. |
| `EVIDENCE_AI_EVIDENCE_MINIMUM_RELEVANCE` | `0.12` | Minimum evidence relevance. |
| `EVIDENCE_AI_GROUNDING_MINIMUM_OVERLAP` | `0.2` | Minimum lexical overlap used by grounding checks. |
| `EVIDENCE_AI_CONTEXT_MAX_CHARS` | `12000` | Maximum assembled evidence context size. |
| `HOST` | `127.0.0.1` | Optional host for `python -m evidence_ai.api`; Render's start command binds to `0.0.0.0`. |
| `PORT` | `8000` locally | API listening port. Render injects this value for web services. |

## Render deployment

The checked-in Blueprint deploys the **FastAPI service**, not the Streamlit UI. It binds to Render's injected `PORT`, checks database readiness at `/health`, enables bearer-token authentication, and stores state under `/var/data`. The Blueprint selects hosted generation and embeddings so it does not need to download local language models during requests.

1. Push this repository to GitHub and choose **New + → Blueprint** in Render.
2. Select the repository and review `render.yaml`.
3. Provide `EVIDENCE_AI_GENERATION_API_KEY` when Render prompts for the secret. For another OpenAI-compatible service, set `EVIDENCE_AI_GENERATION_BASE_URL` and the corresponding model names in the service environment.
4. Create the service and retain the generated `EVIDENCE_AI_API_ACCESS_TOKEN` as a secret. Send it as `Authorization: Bearer <token>` for API routes. `/health` remains public for Render health checks.
5. Check `/health` for service readiness. API documentation is disabled when the access token is configured. Application logs are emitted to the console and rotated under the configured data directory.

The Blueprint attaches a persistent disk, which Render only supports on paid web-service plans. Render's default filesystem is ephemeral, so SQLite and uploaded files would otherwise be lost on restart or deploy. The attached-disk setup is single-instance; SQLite, local files, and in-memory FAISS indexes are not configured for horizontal scaling or multi-user tenant isolation. The deployed service exposes the API; run the Streamlit UI locally for the complete interactive portfolio demo. A shared hosted UI/API deployment needs a shared database and object storage architecture.

See [Render Web Services](https://render.com/docs/web-services), [Render Persistent Disks](https://render.com/docs/disks), and the [Blueprint reference](https://render.com/docs/blueprint-spec) for service and storage behavior.

## Testing

Install the development dependencies, then run:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests use fakes and mocks for model calls, so the suite does not require paid API access or downloaded model weights. Coverage includes API routes, PDF extraction, ingestion, retrieval, citations, document comparison, consistency, evaluation, prompt-injection boundaries, upload checks, and resource limits.

## Evaluation metrics

The built-in evaluation workflow reports Recall@K, Precision@K, MRR, Hit Rate@K, retrieval/context relevance, lexical answer/reference overlap, faithfulness, citation accuracy and coverage, groundedness, unsupported claims, and latency. These are deterministic heuristic checks, not calibrated model-quality scores. The included example corpus is synthetic and is for workflow demonstration; no benchmark score is claimed here.

## Screenshots

No screenshots are included yet. Add genuine captures of the dashboard, evidence citations, knowledge graph, and evaluation view here when available.

## Limitations

- OCR is optional and requires a separately installed Tesseract executable and language data.
- Local models download weights on first use and need sufficient memory and disk space.
- OpenAI-compatible provider mode requires an account and API key; calls may incur provider charges.
- Classification, metadata, consistency analysis, graph extraction, data extraction, and evaluation metrics include heuristic logic and need human review.
- Prompt-injection defenses reduce risk but cannot guarantee that every model will follow policy for every adversarial document.
- PDF limits reduce resource-exhaustion exposure but do not sandbox the native PDF parser.
- API bearer authentication is a shared service token, not per-user identity or document access control.
- The API does not include request rate limiting; protect the bearer token and monitor hosted inference usage.
- The Render API deployment uses one service instance and disk-backed SQLite. It is intended for a controlled demonstration, not high-availability or multi-tenant production workloads.

## Future scope

- Shared relational storage and object storage for multi-instance deployment.
- Per-user authentication and workspace-level authorization.
- Deployment of the Streamlit UI alongside the API using a supported shared-storage architecture.
- Broader representative evaluation corpora and human-reviewed quality assessments.
- Additional provider adapters and managed OCR options.

## License

This project is distributed under the [MIT License](LICENSE).

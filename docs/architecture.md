# EVIDENCE AI architecture

## Overview

The project keeps Streamlit as the local UI and puts document and AI behavior in
`evidence_ai`. Services depend on component interfaces and SQLite, not on
Streamlit or FastAPI. The FastAPI adapter and Streamlit UI both call the same
services, so a future API deployment does not require reimplementing retrieval
or ingestion.

```text
Streamlit app.py ─┐
                  ├── evidence_ai.services ── components
FastAPI adapter ──┘           │                   ├── PyMuPDF / OCR
                              │                   ├── local HF models
                              └── SQLite ─────────┴── FAISS index
```

## Code layout

```text
app.py
htmlTemplates.py
evidence_ai/
  api/
    app.py                 FastAPI factory and HTTP routes
    __main__.py            Local API entry point
  components/
    citations.py
    chunking.py
    classification.py
    context_assembly.py
    consistency.py
    evaluation.py            Deterministic reference and lexical metrics
    embeddings.py
    generation.py
    grounding.py
    knowledge_graph.py
    layout_detection.py
    metadata_extraction.py
    ocr.py
    pdf_extraction.py
    preprocessing.py
    reranking.py
    retrieval.py
    section_detection.py
    upload_validation.py
    vector_store.py
  services/
    analytics.py
    chat.py
    comparison.py
    consistency.py
    conversations.py
    documents.py
    evaluation.py            Evaluation orchestration, run persistence, comparisons
    exports.py
    knowledge_graph.py
    research_modes.py
  ui/
    components.py           Reusable Streamlit presentation components
  config.py                Environment-backed Pydantic settings
  container.py             Composition root / dependency wiring
  database.py              SQLite schema and repositories
  errors.py                Expected application exceptions
  logging_config.py        Console and rotating file logging
  schemas.py               Pydantic domain and API models
tests/
docs/
```

`schemas.py` is the current domain-contract layer. Services orchestrate use
cases; components implement replaceable operations. LangChain is not used:
there is no chain or agent behavior that warrants the extra abstraction in this
local prototype.

## Persistence model

SQLite is the source of truth at `EVIDENCE_AI_DATA_DIR/evidence_ai.sqlite3`.
Foreign keys and WAL mode are enabled. Schema creation is idempotent and occurs
when the database object is initialized. Additive column migrations preserve
existing local databases; a versioned migration framework is still needed for
future production schema changes.

| Table | Purpose |
| --- | --- |
| `documents` | UUID, original filename, MIME type, byte size, SHA-256, processing status/stage, document type/confidence, extracted metadata, OCR status, page/chunk counts, duration, error, timestamps |
| `pages` | Extracted text keyed by document and 1-based page number, original filename, layout, extraction/OCR state, headings, lists, paragraphs, tables, and page metadata |
| `chunks` | UUID/embedding ID, filename, page range, section, document type, token estimate, text, serialized float32 embedding and dimension |
| `chunks_fts` | SQLite FTS5 index for lexical retrieval |
| `processing_steps` | Per-document stage state, timestamps, stage details, and errors |
| `conversations` | Persistent conversation IDs and creation timestamps |
| `messages` | User/assistant turns, optional research-mode label and structured output payload |
| `message_citations` | Per-answer source ID, document/page metadata, excerpt, and optional chunk reference |
| `saved_answers` | Saved assistant answers, linked to persistent message history |
| `quiz_attempts` | Local Study Mode selections and server-checked quiz scores |
| `kg_entities` | Canonical graph nodes keyed by normalized name and entity type |
| `kg_entity_aliases` | Resolved spelling variants for canonical entity nodes |
| `kg_entity_mentions` | Document, filename, page, evidence excerpt, extraction confidence, and entity-match confidence |
| `kg_indexed_documents` | Idempotent marker and counts for graph indexing/backfill |
| `kg_relationships` | Deduplicated directed predicate edges between canonical nodes |
| `kg_relationship_evidence` | Per-document/page provenance for every extracted relationship |
| `evaluation_runs` | Persisted evaluation inputs, per-case results, aggregate metrics, model/retrieval configuration, and run time |

The FAISS index is an in-memory search structure rebuilt from SQLite embeddings
when the service container starts or the indexed corpus changes. SQLite remains
the durable source of truth; avoiding binary index deserialization also avoids
trusting a replaceable local FAISS file at startup.

## Processing pipeline

1. Validate `.pdf` extension, content type, PDF signature, non-empty body, and
   configured byte limit; generate a UUID and SHA-256.
2. Store the original bytes under an ID-derived name using a temporary file
   and atomic replace. Persist document metadata and a processing-step record.
3. Extract each page with PyMuPDF: text blocks, images, tables when supported,
   page geometry, low-text/empty/scanned indicators, and PDF-level metadata.
4. Only image-bearing pages with fewer than 60 extracted characters are
   considered scanned. OCR is called for these pages only when enabled; the
   pluggable Tesseract adapter records success, no-text, disabled, or failure
   without aborting extraction of the remaining pages.
5. Detect repeated margin lines across pages; preserve page text, tables,
   headings, lists, paragraphs, section heading, extraction method, OCR state,
   original filename, and page metadata. Unicode and whitespace cleanup keeps
   paragraph separators and all source fields.
6. Classify using local rules across academic papers, research documents,
   reports, books, technical documentation, resumes, contracts, policies,
   invoices, meeting notes, and general documents. The result includes a
   confidence score and matched signals. Metadata extraction attempts title,
   author, date, organization, abstract, keywords, sections, and topics, with
   per-field confidence/source hints where available.
7. Build chunks at paragraph, heading, and section boundaries. Adjacent
   paragraphs are compared using the configured local Sentence Transformer
   (with a deterministic lexical fallback in tests); chunk budgets vary by
   document type. Every chunk retains its ID/embedding ID, original filename,
   document ID, page start/end, section, document type, token estimate, and
   text. Token counts are estimates, not model-tokenizer guarantees.
8. Batch-embed chunks, store float32 vectors and FTS entries in SQLite, and
   rebuild the in-memory FAISS index. Persist page-level data, document
   metadata, counts, OCR status, processing duration, and final `ready` state.
9. Run the local knowledge-graph extractor over page text and persist entity
   mentions, canonical aliases, relationship edges, and their evidence in the
   same SQLite transaction as the processed pages and chunks.
10. Record each processing stage (`validation` through `persistence`) with
   status, timestamps, counts, and errors. Batch ingestion isolates failures
   so one malformed PDF does not prevent later files from being processed.

Document statuses are `pending → processing → ready` or `failed`. The UI
surfaces stage progress, OCR status, page/chunk counts, duration, and errors.
OCR requires explicit enablement and an installed Tesseract executable.

## Document knowledge graph

`KnowledgeGraphExtractor` applies local rules for dates, technologies,
organizations, people cues, projects, policies, events, locations, terminology,
and requirement statements. It recognizes explicit relationship phrases such
as `works for`, `owns`, `uses`, `relates to`, `applies to`, `occurred on`, and
requirements under page headings. Every candidate carries its original
filename, document ID, page number, and an excerpt from that page. It does not
call a remote service or require a graph database.

SQLite stores canonical entities, aliases, page-level mentions, relationships,
and relationship evidence. Names are normalized by case and punctuation;
same-type candidates with a string similarity of at least 0.92 share a node.
Similarity and extraction confidence remain attached to provenance so fuzzy
matches are inspectable. Matching is intentionally conservative and does not
merge across entity types. Document deletion cascades through graph provenance
and removes orphaned nodes and edges.

Previously processed documents are backfilled once at service startup; the
index marker prevents repeated work on later starts.

The Streamlit graph explorer supports source/type/search filters, node
selection, one-hop expansion, and evidence links. The graph retrieval service
uses matched nodes and their neighbors to expand the query, then runs the
existing hybrid retriever again. It supplements semantic/keyword retrieval;
generated answers still cite passages retrieved from the original documents.
Rule-based entity and relationship extraction is approximate and should be
reviewed against the displayed page excerpts.

## Retrieval and answer pipeline

1. Query understanding classifies the request and resolves short follow-ups
   using the previous user question only. It never uses earlier assistant
   answers as evidence; each turn performs retrieval again.
2. FAISS semantic retrieval and SQLite FTS5 keyword retrieval run in parallel.
   The configurable hybrid ranker combines results with reciprocal-rank fusion.
   Document, source, page-range, type, and section filters are applied before
   candidates are returned. Similarity thresholds apply to semantic hits;
   keyword matches remain eligible. Optional lexical reranking and evidence
   selection reduce reliance on initial retrieval order. When graph nodes
   match a query, their connected entity names form a supplementary query
   expansion; the original query is still retrieved independently.
3. Context assembly assigns stable `[S#]` markers and includes validated
   filename, page range, and section metadata within a configured character
   budget. Citation records are stored separately from answer text.
4. The local Hugging Face text-to-text generator receives the current question,
   optional follow-up context, and retrieved passages. The prompt treats
   document text as untrusted and requires citations for factual claims.
5. Claim-level validation checks that each substantive claim has a known marker
   and sufficient lexical overlap with its cited passage. Uncited, unsupported,
   invalidly cited, or empty-evidence answers return exactly:
   “I could not find sufficient evidence in the uploaded documents to answer
   this confidently.” The UI renders validated citations as PDF page links and
   shows evidence cards with excerpts, relevance scores, and support reasons.

The grounding check is deliberately described as a **heuristic**, not a
guarantee against hallucinations. Replace it with a calibrated entailment or
claim-verification evaluator before making high-stakes claims.

## Research modes

The `ResearchModeService` composes specialized tasks using `ChatService`'s
retrieval, context assembly, generation, citation, and grounding components;
it does not create a separate model pipeline per mode.

- **Ask Anything** uses the existing conversational retrieval path. Each turn
  retrieves evidence again; previous user questions may resolve follow-ups,
  while prior assistant text is never treated as evidence.
- **Deep Research** issues several focused retrieval queries, deduplicates
  evidence, and synthesizes a cited report. Its process summary lists questions,
  selected documents, gathered passage counts, and retrieval gaps only; it does
  not expose hidden chain-of-thought.
- **Compare Documents** retrieves evidence by document and comparison
  dimension, then asks the shared grounded generator for a cited Markdown
  table. A report is withheld if validated citations do not cover at least two
  selected documents.
- **Study Mode** requests typed JSON study materials, validates factual answers,
  definitions, notes, and explanations against cited passages, and omits
  unsupported items. Quiz correctness is checked against the saved quiz
  payload, not a client-supplied answer key; attempts are stored in SQLite.
- **Executive Brief** and **Explain Simply** use the standard grounded response
  path with mode-specific output instructions. Briefs can be exported to
  Markdown or locally rendered PDF.
- **Data Extraction** applies local patterns to retrieved passages for dates,
  deadlines, labeled names, requirements, and currency amounts. Each row points
  to a stored citation and CSV export uses that citation metadata. It is
  intentionally presented as non-exhaustive heuristic extraction.

The mode service persists structured output in the associated assistant
message so research steps, study materials, and extracted rows can be rendered
again from conversation history. Quiz statistics are stored locally and are
not statistically calibrated assessments of learning.

## Document consistency intelligence

`ConsistencyAnalysisService` reads page-level text for selected ready
documents and returns typed contradiction, possible-update, and missing-
information findings. `ConsistencyAnalyzer` pairs statements only when their
normalized sentence context matches after substituting a candidate value or
predicate. Explicit periods, populations, and conditions remain part of that
context, which reduces—but cannot eliminate—false matches. It recognizes
numeric/date, financial, requirement, policy, definition, and name-pattern
differences; matching is local and does not require an LLM.

Each compared statement includes its document, page, excerpt, and available
source date/version. Older/newer ordering is reported as a possible update,
not proof that an older source is obsolete; intent remains unclear unless the
newer source is explicitly marked revised/updated. Missing-information results
cite explicit gap markers, unanswered source questions, or the closest
reviewed context for a user query. The latter is labeled as reviewed context
and explicitly does not treat absence from the selected text as proof of
absence elsewhere.

The Streamlit intelligence panel provides an interactive consistency
dashboard and supports topic-specific missing-information questions. The
FastAPI endpoint is `POST /consistency/analyze`. Results are generated
on-demand and are not persisted. Confidence values are heuristic indicators,
not calibrated probabilities; inspect the linked passages and verify scope,
assumptions, source authority, and effective dates before resolving a finding.

## RAG evaluation and regression testing

`EvaluationService` runs a Pydantic-validated dataset against selected ready
documents using the production `ChatService` retrieval and answer-generation
paths. It does not create conversations or persist generated answers as chat
messages. Each case records retrieved chunk/source/page IDs, answer text,
latencies, pass/fail state, and computed metrics. Evaluation runs are stored as
JSON payloads in the local `evaluation_runs` SQLite table and can be retrieved
or compared through the service/API.

The bundled `evaluation/example_dataset.json` covers fact retrieval, multi-hop
reasoning, summarization, comparison, numeric questions, insufficient evidence,
and contradiction detection. Expected source references match selected
document IDs or exact filenames; expected pages label relevant retrieved
chunks, and supporting evidence provides lexical relevance references. A
missing selected source/page is surfaced as a failed case instead of silently
producing a score. `evaluation/create_demo_documents.py` creates the two
synthetic, one-page PDFs expected by the example dataset; upload them normally
before running the dashboard or `POST /evaluation/run`.

A sourced case passes retrieval when at least one expected source/page chunk is
retrieved within K; with generation enabled it must also pass the existing
citation/grounding checks. An insufficient-evidence case must produce the
application's exact abstention; in retrieval-only mode it passes only when no
chunks are returned. This pass/fail convention is separate from the continuous
metrics and is recorded with each case.

The local metrics are deliberately explicit:

- Recall@K, Precision@K (denominator K), MRR, and Hit Rate@K use expected
  source/page-labeled chunks as relevance judgments. They are `null` when the
  case supplies no expected source, or its source/page cannot be found.
- Retrieval relevance measures supporting-evidence term coverage in the
  retrieved passages. Context relevance measures query-term coverage.
- Answer relevance is token-set F1 against the expected answer.
- Faithfulness and citation coverage use the existing claim-level lexical
  citation validator. Citation accuracy checks returned citation IDs and page
  ranges against the retrieved source map. Groundedness is a binary result for
  validated claims (or the exact abstention response). Unsupported
  claims are counted.
- The overall RAG score is the uncalibrated arithmetic mean of available
  per-case metric values. It is not a calibrated probability or a universal
  quality score. No LLM judge is used. Token usage remains `null` because the
  current local generation adapter exposes no actual usage counts.
- Retrieval/response latency is measured with a monotonic timer for each
  actual case. Inference latency depends on model warm-up, hardware, and cache
  state; compare runs under similar conditions.

The UI accepts the bundled dataset or a custom JSON upload, supports top-K,
reranking, and retrieval-only runs, shows category metrics and failed cases,
and compares persisted run metrics. The API routes are `POST /evaluation/run`,
`GET /evaluation/runs`, `GET /evaluation/runs/{run_id}`, and
`GET /evaluation/runs/{current_run_id}/compare/{baseline_run_id}`. Comparison
responses flag changes in dataset, cases, documents, or model/retrieval
settings so unlike runs are not mistaken for controlled regressions. Developers
should rerun the same dataset and corpus after changing chunking, retrieval,
embeddings, prompts, or models. The synthetic demonstration corpus is
illustrative, not representative evidence of production quality.

## Streamlit workspace

The interface uses a dark, responsive three-panel research workspace rather
than Streamlit's default chatbot layout. The sidebar provides document
selection, workspace/conversation navigation, saved answers, and settings. The
dashboard surfaces library metrics, recent sessions, recent insights, and
multi-file ingestion progress. The workspace pairs persistent chat history and
answer actions with a collapsible evidence panel containing validated source
excerpts, page links, metadata, entities, and topics. Copy, feedback, and
follow-up controls are presentation concerns; answer generation and evidence
validation remain in the service layer. Saved answers are persisted in SQLite.

The current local text-generation provider is synchronous, so the UI shows
processing status rather than simulated token streaming. Streamlit's uploader
buffers files before backend validation; configure the Streamlit upload limit
alongside `EVIDENCE_AI_MAX_UPLOAD_SIZE_MB` for deployments. The checked-in
`.streamlit/config.toml` sets the Streamlit limit to 50 MB to match the default
backend limit.

## Configuration

Settings are read from `EVIDENCE_AI_*` environment variables, with `.env`
support for local development:

| Variable | Default | Description |
| --- | --- | --- |
| `EVIDENCE_AI_DATA_DIR` | `data` | SQLite database, PDF uploads, and logs root |
| `EVIDENCE_AI_MAX_UPLOAD_SIZE_MB` | `50` | Maximum accepted PDF size |
| `EVIDENCE_AI_OCR_ENABLED` | `false` | Use OCR for pages with little/no extracted text |
| `EVIDENCE_AI_OCR_LANGUAGE` | `eng` | Tesseract language code |
| `EVIDENCE_AI_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `EVIDENCE_AI_GENERATION_MODEL` | `google/flan-t5-base` | Local text-to-text generation model |
| `EVIDENCE_AI_CHUNK_SIZE` | `1200` | Character and estimated-token budget used by semantic chunking |
| `EVIDENCE_AI_CHUNK_OVERLAP` | `200` | Overlap used when an individual paragraph must be split |
| `EVIDENCE_AI_RETRIEVAL_TOP_K` | `5` | Number of final retrieved chunks |
| `EVIDENCE_AI_RETRIEVAL_CANDIDATE_MULTIPLIER` | `4` | Candidate pool multiplier before final top-K selection |
| `EVIDENCE_AI_RETRIEVAL_SIMILARITY_THRESHOLD` | `0.15` | Minimum cosine score for FAISS hits; keyword hits are unaffected |
| `EVIDENCE_AI_RETRIEVAL_RRF_CONSTANT` | `60` | Reciprocal-rank fusion constant |
| `EVIDENCE_AI_RETRIEVAL_SEMANTIC_ENABLED` | `true` | Enable FAISS retrieval |
| `EVIDENCE_AI_RETRIEVAL_KEYWORD_ENABLED` | `true` | Enable FTS5 retrieval |
| `EVIDENCE_AI_RETRIEVAL_RERANKING_ENABLED` | `true` | Enable local lexical reranking |
| `EVIDENCE_AI_EVIDENCE_MINIMUM_RELEVANCE` | `0.12` | Minimum relevance used when selecting evidence |
| `EVIDENCE_AI_GROUNDING_MINIMUM_OVERLAP` | `0.2` | Minimum lexical overlap for cited claim validation |
| `EVIDENCE_AI_CONTEXT_MAX_CHARS` | `12000` | Approximate generation context budget |

No API key is required. Hugging Face model weights download on first use; set
the standard Hugging Face cache environment variables if a custom cache
location is needed. OCR additionally requires the Tesseract executable installed
on the host.

## Interfaces

Start Streamlit with `streamlit run app.py`. Start the local HTTP API with
`python -m evidence_ai.api`; it binds to loopback (`127.0.0.1:8000`) and exposes
OpenAPI docs at `/docs`. Run this API alongside Streamlit to enable the UI's
clickable PDF page-citation links; both processes must use the same data
directory.

| Method | Route | Function |
| --- | --- | --- |
| `GET` | `/health` | Database-backed readiness check |
| `GET` | `/documents` | List document metadata and status |
| `GET` | `/documents/{document_id}/file` | Serve the original PDF inline for page citations |
| `POST` | `/documents` | Validate, store, and process an uploaded PDF |
| `DELETE` | `/documents/{document_id}` | Remove the PDF, metadata, chunks, and search entries |
| `POST` | `/chat` | Retrieve evidence and persist an answer/citations |
| `POST` | `/research` | Run a selected research mode using the shared service layer |
| `POST` | `/messages/{message_id}/quiz-attempts` | Score and persist a Study Mode quiz selection |
| `GET` | `/conversations/{conversation_id}/messages` | Read persistent conversation turns |
| `POST` | `/documents/compare` | Compare high-frequency terms between two documents |
| `GET` | `/documents/{document_id}/knowledge-graph` | Read persisted graph data for one document |
| `GET` | `/knowledge-graph` | Search/filter graph nodes and one-hop relationships |
| `GET` | `/knowledge-graph/retrieve` | Return related entities and evidence for a query |
| `GET` | `/analytics` | Return local document/index/conversation counts |
| `POST` | `/evaluation/run` | Run reference-labeled retrieval and answer evaluations |
| `GET` | `/evaluation/runs` | List recent persisted evaluation runs |
| `GET` | `/evaluation/runs/{run_id}` | Retrieve a persisted evaluation run |
| `GET` | `/evaluation/runs/{current_run_id}/compare/{baseline_run_id}` | Compare evaluation run metrics |

## Operational and security notes

- Local uploads are stored under the data directory using generated UUID names;
  original filenames are metadata only. The data directory contains sensitive
  document text and is not encrypted.
- The default API binds to loopback and has no authentication or tenant
  isolation. Do not bind it to a public interface without adding authentication,
  authorization, rate limits, and per-user data scoping.
- PDF signatures and configured byte size are checked, but page-count,
  decompression, CPU-time, and memory limits are not yet enforced. Streamlit can
  buffer an upload before service validation; configure its `server.maxUploadSize`
  setting as an additional limit when deploying.
- Prompt injection remains possible in retrieved documents. The prompt labels
  document text as untrusted, but this is not a security boundary.
- Document classification and metadata extraction are rule-based heuristics;
  document type and inferred metadata can be uncertain. Semantic chunking uses
  local paragraph embeddings, but the token budget is only an estimate.
- The section detector, repeated-header/footer detector, lexical reranker,
  grounding check, research-mode planner, data extraction, and knowledge-graph
  extractor are lightweight baselines, not production-grade NLP.
- FAISS is rebuilt in memory from SQLite vectors when the service container
  starts. Very large collections will need incremental indexing, background
  jobs, and a managed/vector database backend.
- The local FLAN-T5 model runs on CPU by default and may be slow or memory
  intensive. No cloud provider or paid inference service is configured.
- Schema evolution currently uses additive `PRAGMA table_info` checks and
  `ALTER TABLE` statements. Adopt a versioned migration system before complex
  production schema changes.
- Requirements declare minimum versions but are not lockfile-pinned. Resolve and
  lock the exact model/runtime stack before repeatable deployment.


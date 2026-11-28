# EVIDENCE AI — Document Intelligence & Reasoning Workspace

EVIDENCE AI currently retains the original local PDF chat workflow: upload PDFs,
process them, and ask evidence-grounded questions. The Streamlit UI and FastAPI
adapter share the same service layer.

The Streamlit experience is a dark, three-panel research workspace with a
document dashboard, persistent conversation navigation, evidence cards,
citation links, answer actions, and multi-file processing status. Run the app
with `streamlit run app.py`; start the FastAPI adapter in a second terminal when
you want citation links to open the original PDF pages.

The ingestion backend now extracts and persists page-level provenance, detects
layout signals and repeated headers/footers, conditionally runs OCR on scanned
pages, classifies document types with confidence, extracts heuristic document
metadata, and creates paragraph/section-aware chunks with page ranges. Each
processing stage reports status, errors, counts, and duration; a failed file
does not stop later files in a batch. Classification, topic extraction, and
token counts are heuristic and should be treated as estimates.

The workspace provides seven research modes: Ask Anything, Deep Research,
Compare Documents, Study Mode, Executive Brief, Explain Simply, and Data
Extraction. They share the same retrieval, evidence context, citation, and
grounding services. Deep Research shows user-facing search steps and evidence
gaps; Study Mode saves quiz attempts locally; Executive Brief supports Markdown
and PDF export; Data Extraction provides cited rows and CSV export. Structured
generation and pattern-based extraction remain heuristic and should be checked
against the linked source passages.

The Document Knowledge Graph incrementally extracts locally recognized
entities and relationships, preserves each mention's document/page excerpt,
resolves spelling variants with conservative confidence-scored matching, and
stores graph data in SQLite. The interactive graph explorer filters by source,
type, and entity search; graph neighbors supplement (and do not replace) the
existing hybrid retrieval path. Previously processed ready documents are
backfilled once. Entity and relation extraction is
rule-based—not a comprehensive named-entity model—so inspect evidence before
relying on a graph link.

Document Consistency Intelligence compares context-matched claims across
selected documents, reports version/date-ordered possible updates, and surfaces
explicit documentation gaps or unanswered questions with page-level citations.
Ask a topic-specific missing-information question from the workspace
intelligence panel. Results are heuristic review candidates—not verified
contradictions or calibrated confidence estimates—and do not declare older
documents obsolete without supporting version/date evidence.

## RAG evaluation and regression testing

The Evaluation dashboard runs the included reference-labeled dataset against
selected ready documents. It measures Recall@K, Precision@K, MRR, Hit Rate@K,
retrieval/context relevance, answer/reference overlap, claim support, citation
accuracy/coverage, unsupported claims, and retrieval/response latency. Runs and
the retrieval/model configuration are saved locally in SQLite; choose a prior
run to inspect metric deltas. Developers can edit
[`evaluation/example_dataset.json`](evaluation/example_dataset.json) or upload a
custom JSON dataset with question, expected answer, source filename/ID, page,
supporting evidence, difficulty, and category.

Create the two synthetic PDFs referenced by the example dataset, then upload
them through the normal document UI:

```powershell
python evaluation/create_demo_documents.py
streamlit run app.py
```

In the Overview page, open **RAG evaluation**, keep the example dataset, select
the two demo PDFs, and run the evaluation. The results are calculated from
retrieval and generation performed during that run; the dataset is not a
precomputed score. Disable answer generation for a faster retrieval-only
regression run. Repeat after changing chunking, retrieval, embeddings, prompts,
or models, then select the earlier run to compare results. The HTTP equivalents
are `POST /evaluation/run`, `GET /evaluation/runs`, and
`GET /evaluation/runs/{run_id}/compare/{baseline_run_id}`.

Metrics are deterministic local checks, not an LLM-as-judge or calibrated
accuracy claims. Answer relevance and evidence relevance use lexical overlap;
claim support reuses the application's heuristic citation validator. The
overall RAG score is the uncalibrated arithmetic mean of available per-case
metrics. Retrieval metrics are `N/A` when a case has no expected evidence or
its reference source/page is absent. Token usage is shown only when the
generation adapter provides actual token counts; the current local adapter
does not. The demo documents are synthetic and intended to demonstrate the
workflow, not validate quality on a representative corpus.

See [docs/architecture.md](docs/architecture.md) for component boundaries,
storage schema, processing pipelines, environment variables, API routes, and
known limitations.

---

## ✅ Prerequisites

- Python 3.10+ installed
- `pip` package manager  
- A terminal (CMD, PowerShell, or Bash)  
- Internet access for the first download of public Hugging Face models

---

## ⚙️ Setup Instructions

### 🔹 Step 1: Create and activate a virtual environment

If not already created, you can create a virtual environment with:

```
python -m venv venv
```

Then activate it:

- **Windows (CMD):**
  ```
  venv\Scripts\activate
  ```

- **Windows (PowerShell):**
  ```
  .\venv\Scripts\Activate.ps1
  ```

- **macOS/Linux:**
  ```
  source venv/bin/activate
  ```

---

### 🔹 Step 2: Install Required Packages

```
python -m pip install -r requirements.txt
```

The default embedding and generation models run locally and do not require paid
services or API keys. The first run downloads public model files and needs
internet access, disk space, and sufficient RAM. Set `EVIDENCE_AI_DATA_DIR` to
choose where the local SQLite database, uploaded PDFs, and logs live.

---

### 🔹 Step 3: Run the Application

Navigate to the project folder (if not already there), then run:

```
streamlit run app.py
```

To start the optional local HTTP API instead:

```
python -m evidence_ai.api
```

The API listens on `127.0.0.1:8000`; its interactive docs are at
`http://127.0.0.1:8000/docs`. When using Streamlit, run the API in a second
terminal to enable clickable PDF citation links. Both processes should use the
same `EVIDENCE_AI_DATA_DIR`.

---

### ✅ Step 4: Open in Browser

Once the app launches, it will automatically open in your **default web browser**.  
If not, the terminal will show a local URL which you can copy and paste into your browser.

---

## 🛑 Troubleshooting

- If `streamlit` is not found, make sure your virtual environment is activated and the package is installed.
- OCR is disabled by default. To enable it, install the Tesseract executable,
  then set `EVIDENCE_AI_OCR_ENABLED=true`. `EVIDENCE_AI_OCR_LANGUAGE` defaults
  to `eng`.
- Model loading is local and can be slow on CPU. Configure
  `EVIDENCE_AI_EMBEDDING_MODEL` or `EVIDENCE_AI_GENERATION_MODEL` to use another
  compatible public model.

Run the unit tests with:

```
python -m unittest discover -s tests -v
```

---



import array
import difflib
import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator
from uuid import uuid4

from evidence_ai.schemas import (
    AnalyticsSnapshot,
    ChunkData,
    ConversationSummary,
    DocumentRecord,
    DocumentStatus,
    EvaluationRun,
    DocumentClassification,
    DocumentMetadata,
    ExtractedPage,
    GraphEntityCandidate,
    GraphProvenance,
    KnowledgeGraphEntity,
    KnowledgeGraphExtraction,
    KnowledgeGraphRelationship,
    KnowledgeGraphSnapshot,
    MessageRecord,
    ProcessingStage,
    ProcessingStepRecord,
    ProcessingStepStatus,
    RetrievedChunk,
    SavedAnswerRecord,
)


class SQLiteDatabase:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    byte_size INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    classification TEXT,
                    document_type TEXT NOT NULL DEFAULT 'general_document',
                    classification_confidence REAL NOT NULL DEFAULT 0,
                    extracted_metadata TEXT NOT NULL DEFAULT '{}',
                    processing_stage TEXT,
                    ocr_status TEXT NOT NULL DEFAULT 'not_started',
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    processing_duration_seconds REAL,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pages (
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    page_number INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    original_filename TEXT,
                    section_heading TEXT,
                    extraction_method TEXT NOT NULL DEFAULT 'pymupdf_text',
                    ocr_status TEXT NOT NULL DEFAULT 'not_needed',
                    is_empty INTEGER NOT NULL DEFAULT 0,
                    is_scanned INTEGER NOT NULL DEFAULT 0,
                    has_little_text INTEGER NOT NULL DEFAULT 0,
                    headings_json TEXT NOT NULL DEFAULT '[]',
                    lists_json TEXT NOT NULL DEFAULT '[]',
                    paragraphs_json TEXT NOT NULL DEFAULT '[]',
                    tables_json TEXT NOT NULL DEFAULT '[]',
                    page_metadata_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (document_id, page_number)
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    page_number INTEGER NOT NULL,
                    page_start INTEGER,
                    page_end INTEGER,
                    filename TEXT,
                    embedding_id TEXT,
                    start_char INTEGER NOT NULL,
                    end_char INTEGER NOT NULL,
                    section TEXT,
                    text TEXT NOT NULL,
                    document_type TEXT NOT NULL DEFAULT 'general_document',
                    token_count INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks(document_id);
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL
                        REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    mode TEXT,
                    mode_payload_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS quiz_attempts (
                    id TEXT PRIMARY KEY,
                    message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
                    question_id TEXT NOT NULL,
                    selected_option TEXT NOT NULL,
                    correct_option TEXT NOT NULL,
                    is_correct INTEGER NOT NULL,
                    attempted_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS quiz_attempts_message_idx
                    ON quiz_attempts(message_id, attempted_at);
                CREATE TABLE IF NOT EXISTS saved_answers (
                    message_id TEXT PRIMARY KEY
                        REFERENCES messages(id) ON DELETE CASCADE,
                    saved_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_conversation_idx
                    ON messages(conversation_id, created_at);
                CREATE TABLE IF NOT EXISTS message_citations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
                    chunk_id TEXT REFERENCES chunks(id) ON DELETE SET NULL,
                    source_id TEXT NOT NULL,
                    document_id TEXT,
                    document_title TEXT,
                    filename TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    page_start INTEGER,
                    page_end INTEGER,
                    section TEXT,
                    excerpt TEXT NOT NULL,
                    relevance_score REAL NOT NULL DEFAULT 0,
                    support_reason TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS processing_steps (
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    error TEXT,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (document_id, stage)
                );
                CREATE INDEX IF NOT EXISTS processing_steps_document_idx
                    ON processing_steps(document_id);
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    document_id UNINDEXED,
                    page_number UNINDEXED,
                    section UNINDEXED,
                    text,
                    tokenize = 'unicode61'
                );
                CREATE TABLE IF NOT EXISTS kg_entities (
                    id TEXT PRIMARY KEY,
                    canonical_name TEXT NOT NULL,
                    normalized_name TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(normalized_name, entity_type)
                );
                CREATE TABLE IF NOT EXISTS kg_entity_aliases (
                    alias_key TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL REFERENCES kg_entities(id) ON DELETE CASCADE,
                    alias TEXT NOT NULL,
                    PRIMARY KEY(alias_key, entity_type)
                );
                CREATE INDEX IF NOT EXISTS kg_entity_aliases_entity_idx
                    ON kg_entity_aliases(entity_id);
                CREATE TABLE IF NOT EXISTS kg_entity_mentions (
                    id TEXT PRIMARY KEY,
                    entity_id TEXT NOT NULL REFERENCES kg_entities(id) ON DELETE CASCADE,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    evidence_excerpt TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    resolution_confidence REAL NOT NULL,
                    UNIQUE(entity_id, document_id, page_number, evidence_excerpt)
                );
                CREATE INDEX IF NOT EXISTS kg_entity_mentions_document_idx
                    ON kg_entity_mentions(document_id, page_number);
                CREATE TABLE IF NOT EXISTS kg_indexed_documents (
                    document_id TEXT PRIMARY KEY
                        REFERENCES documents(id) ON DELETE CASCADE,
                    indexed_at TEXT NOT NULL,
                    entity_count INTEGER NOT NULL,
                    relationship_count INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS kg_relationships (
                    id TEXT PRIMARY KEY,
                    source_entity_id TEXT NOT NULL
                        REFERENCES kg_entities(id) ON DELETE CASCADE,
                    target_entity_id TEXT NOT NULL
                        REFERENCES kg_entities(id) ON DELETE CASCADE,
                    predicate TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    UNIQUE(source_entity_id, predicate, target_entity_id)
                );
                CREATE TABLE IF NOT EXISTS kg_relationship_evidence (
                    id TEXT PRIMARY KEY,
                    relationship_id TEXT NOT NULL
                        REFERENCES kg_relationships(id) ON DELETE CASCADE,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    evidence_excerpt TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    UNIQUE(relationship_id, document_id, page_number, evidence_excerpt)
                );
                CREATE INDEX IF NOT EXISTS kg_relationship_evidence_document_idx
                    ON kg_relationship_evidence(document_id, page_number);
                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS evaluation_runs_created_idx
                    ON evaluation_runs(created_at DESC);
                """
            )
            self._migrate_schema(connection)

    @staticmethod
    def _migrate_schema(connection: sqlite3.Connection) -> None:
        additions = {
            "documents": {
                "document_type": "TEXT NOT NULL DEFAULT 'general_document'",
                "classification_confidence": "REAL NOT NULL DEFAULT 0",
                "extracted_metadata": "TEXT NOT NULL DEFAULT '{}'",
                "processing_stage": "TEXT",
                "ocr_status": "TEXT NOT NULL DEFAULT 'not_started'",
                "chunk_count": "INTEGER NOT NULL DEFAULT 0",
                "processing_duration_seconds": "REAL",
            },
            "pages": {
                "original_filename": "TEXT",
                "section_heading": "TEXT",
                "extraction_method": "TEXT NOT NULL DEFAULT 'pymupdf_text'",
                "ocr_status": "TEXT NOT NULL DEFAULT 'not_needed'",
                "is_empty": "INTEGER NOT NULL DEFAULT 0",
                "is_scanned": "INTEGER NOT NULL DEFAULT 0",
                "has_little_text": "INTEGER NOT NULL DEFAULT 0",
                "headings_json": "TEXT NOT NULL DEFAULT '[]'",
                "lists_json": "TEXT NOT NULL DEFAULT '[]'",
                "paragraphs_json": "TEXT NOT NULL DEFAULT '[]'",
                "tables_json": "TEXT NOT NULL DEFAULT '[]'",
                "page_metadata_json": "TEXT NOT NULL DEFAULT '{}'",
            },
            "chunks": {
                "page_start": "INTEGER",
                "page_end": "INTEGER",
                "filename": "TEXT",
                "embedding_id": "TEXT",
                "document_type": "TEXT NOT NULL DEFAULT 'general_document'",
                "token_count": "INTEGER NOT NULL DEFAULT 0",
                "metadata_json": "TEXT NOT NULL DEFAULT '{}'",
            },
            "message_citations": {
                "document_id": "TEXT",
                "document_title": "TEXT",
                "page_start": "INTEGER",
                "page_end": "INTEGER",
                "relevance_score": "REAL NOT NULL DEFAULT 0",
                "support_reason": "TEXT NOT NULL DEFAULT ''",
            },
            "messages": {
                "mode": "TEXT",
                "mode_payload_json": "TEXT NOT NULL DEFAULT '{}'",
            },
        }
        for table, columns in additions.items():
            existing = {
                row["name"]
                for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for name, declaration in columns.items():
                if name not in existing:
                    connection.execute(
                        f"ALTER TABLE {table} ADD COLUMN {name} {declaration}"
                    )
        connection.execute(
            """
            UPDATE documents
            SET document_type = classification
            WHERE document_type = 'general_document'
                AND classification IS NOT NULL
                AND classification != 'general'
            """
        )
        connection.execute(
            """
            UPDATE message_citations
            SET document_id = COALESCE(
                    document_id,
                    (SELECT document_id FROM chunks WHERE chunks.id = message_citations.chunk_id)
                ),
                page_start = COALESCE(page_start, page_number),
                page_end = COALESCE(page_end, page_number)
            """
        )
        connection.execute(
            """
            UPDATE chunks
            SET page_start = COALESCE(page_start, page_number),
                page_end = COALESCE(page_end, page_number),
                embedding_id = COALESCE(embedding_id, id),
                filename = COALESCE(
                    filename,
                    (SELECT filename FROM documents WHERE documents.id = chunks.document_id)
                ),
                document_type = CASE
                    WHEN document_type = 'general_document' THEN COALESCE(
                        (SELECT document_type FROM documents
                         WHERE documents.id = chunks.document_id),
                        document_type
                    )
                    ELSE document_type
                END
            """
        )

    def health_check(self) -> None:
        with self._connection() as connection:
            connection.execute("SELECT 1").fetchone()

    def create_document(self, document: DocumentRecord) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO documents (
                    id, filename, content_type, byte_size, sha256, status,
                    page_count, classification, document_type,
                    classification_confidence, extracted_metadata, processing_stage,
                    ocr_status, chunk_count, processing_duration_seconds, error,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document.id,
                    document.filename,
                    document.content_type,
                    document.byte_size,
                    document.sha256,
                    document.status.value,
                    document.page_count,
                    document.classification,
                    document.document_type,
                    document.classification_confidence,
                    json.dumps(document.extracted_metadata),
                    document.processing_stage.value if document.processing_stage else None,
                    document.ocr_status,
                    document.chunk_count,
                    document.processing_duration_seconds,
                    document.error,
                    document.created_at.isoformat(),
                    document.updated_at.isoformat(),
                ),
            )

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return _document_from_row(row) if row else None

    def get_ready_document_by_sha256(self, sha256: str) -> DocumentRecord | None:
        """Return an exact-content match only when its prior ingest succeeded."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE sha256 = ? AND status = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (sha256, DocumentStatus.READY.value),
            ).fetchone()
        return _document_from_row(row) if row else None

    def get_failed_document_by_sha256(self, sha256: str) -> DocumentRecord | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE sha256 = ? AND status = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (sha256, DocumentStatus.FAILED.value),
            ).fetchone()
        return _document_from_row(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [_document_from_row(row) for row in rows]

    def update_document_status(
        self,
        document_id: str,
        status: DocumentStatus,
        error: str | None = None,
        processing_stage: ProcessingStage | None = None,
    ) -> None:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE documents
                SET status = ?, error = ?, processing_stage = COALESCE(?, processing_stage),
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status.value,
                    error,
                    processing_stage.value if processing_stage else None,
                    _now(),
                    document_id,
                ),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Document {document_id} does not exist")

    def mark_document_failed(
        self,
        document_id: str,
        error: str,
        processing_stage: ProcessingStage | None = None,
        processing_duration_seconds: float | None = None,
        ocr_status: str | None = None,
    ) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                UPDATE documents
                SET status = ?, error = ?, processing_stage = ?,
                    processing_duration_seconds = ?, ocr_status = COALESCE(?, ocr_status),
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    DocumentStatus.FAILED.value,
                    error[:1000],
                    processing_stage.value if processing_stage else None,
                    processing_duration_seconds,
                    ocr_status,
                    _now(),
                    document_id,
                ),
            )

    def initialize_processing_steps(self, document_id: str) -> None:
        now = _now()
        with self._connection() as connection:
            for stage in ProcessingStage:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO processing_steps(
                        document_id, stage, status, details_json
                    ) VALUES (?, ?, ?, '{}')
                    """,
                    (
                        document_id,
                        stage.value,
                        ProcessingStepStatus.PENDING.value,
                    ),
                )
            connection.execute(
                """
                UPDATE processing_steps
                SET status = ?, started_at = ?, completed_at = ?, error = NULL
                WHERE document_id = ? AND stage = ?
                """,
                (
                    ProcessingStepStatus.IN_PROGRESS.value,
                    now,
                    None,
                    document_id,
                    ProcessingStage.VALIDATION.value,
                ),
            )

    def update_processing_step(
        self,
        document_id: str,
        stage: ProcessingStage,
        status: ProcessingStepStatus,
        error: str | None = None,
        details: dict | None = None,
    ) -> None:
        now = _now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO processing_steps(
                    document_id, stage, status, started_at, completed_at, error, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id, stage) DO UPDATE SET
                    status = excluded.status,
                    started_at = CASE
                        WHEN excluded.status = 'in_progress'
                        THEN COALESCE(processing_steps.started_at, excluded.started_at)
                        ELSE processing_steps.started_at
                    END,
                    completed_at = CASE
                        WHEN excluded.status IN ('completed', 'failed', 'skipped')
                        THEN excluded.completed_at
                        ELSE processing_steps.completed_at
                    END,
                    error = excluded.error,
                    details_json = CASE
                        WHEN ? THEN excluded.details_json
                        ELSE processing_steps.details_json
                    END
                """,
                (
                    document_id,
                    stage.value,
                    status.value,
                    now if status == ProcessingStepStatus.IN_PROGRESS else None,
                    now if status
                    in {
                        ProcessingStepStatus.COMPLETED,
                        ProcessingStepStatus.FAILED,
                        ProcessingStepStatus.SKIPPED,
                    }
                    else None,
                    error[:1000] if error else None,
                    json.dumps(details or {}, default=str),
                    details is not None,
                ),
            )
            if status == ProcessingStepStatus.IN_PROGRESS:
                connection.execute(
                    """
                    UPDATE documents SET processing_stage = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (stage.value, now, document_id),
                )
            elif status == ProcessingStepStatus.COMPLETED and details:
                page_count = details.get("page_count")
                chunk_count = details.get("chunk_count")
                ocr_status = details.get("ocr_status")
                if page_count is not None or chunk_count is not None or ocr_status:
                    connection.execute(
                        """
                        UPDATE documents
                        SET page_count = COALESCE(?, page_count),
                            chunk_count = COALESCE(?, chunk_count),
                            ocr_status = COALESCE(?, ocr_status),
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            page_count,
                            chunk_count,
                            ocr_status,
                            now,
                            document_id,
                        ),
                    )

    def get_processing_steps(self, document_id: str) -> list[ProcessingStepRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM processing_steps
                WHERE document_id = ?
                ORDER BY rowid
                """,
                (document_id,),
            ).fetchall()
        return [
            ProcessingStepRecord(
                document_id=row["document_id"],
                stage=row["stage"],
                status=row["status"],
                started_at=row["started_at"],
                completed_at=row["completed_at"],
                error=row["error"],
                details=_load_json(row["details_json"], {}),
            )
            for row in rows
        ]

    def save_processed_document(
        self,
        document_id: str,
        pages: list[ExtractedPage],
        chunks: list[ChunkData],
        classification: str | DocumentClassification,
        metadata: DocumentMetadata | dict | None = None,
        ocr_status: str = "not_needed",
        processing_duration_seconds: float | None = None,
        knowledge_graph: KnowledgeGraphExtraction | None = None,
    ) -> None:
        if isinstance(classification, DocumentClassification):
            document_type = classification.document_type
            classification_confidence = classification.confidence
        else:
            document_type = classification or "general_document"
            classification_confidence = 0.0
        if isinstance(metadata, DocumentMetadata):
            extracted_metadata = metadata.model_dump()
        else:
            extracted_metadata = metadata or {}
        with self._connection() as connection:
            document_row = connection.execute(
                "SELECT filename FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if document_row is None:
                raise KeyError(f"Document {document_id} does not exist")
            original_filename = document_row["filename"]
            for page in pages:
                connection.execute(
                    """
                    INSERT INTO pages (
                        document_id, page_number, text, original_filename,
                        section_heading, extraction_method, ocr_status, is_empty,
                        is_scanned, has_little_text, headings_json, lists_json,
                        paragraphs_json, tables_json, page_metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        page.page_number,
                        page.text,
                        page.filename or original_filename,
                        page.section_heading,
                        page.extraction_method,
                        page.ocr_status,
                        int(page.is_empty),
                        int(page.is_scanned),
                        int(page.has_little_text),
                        json.dumps(page.headings),
                        json.dumps(page.lists),
                        json.dumps(page.paragraphs),
                        json.dumps(page.tables),
                        json.dumps(page.page_metadata, default=str),
                    ),
                )
            for chunk in chunks:
                if chunk.embedding is None:
                    raise ValueError(f"Chunk {chunk.id} has no embedding")
                vector = array.array("f", chunk.embedding)
                connection.execute(
                    """
                    INSERT INTO chunks (
                        id, document_id, page_number, page_start, page_end, filename,
                        embedding_id, start_char, end_char, section, text,
                        document_type, token_count, metadata_json, embedding, embedding_dim
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.id,
                        document_id,
                        chunk.page_number,
                        chunk.page_start,
                        chunk.page_end,
                        chunk.filename or original_filename,
                        chunk.embedding_id,
                        chunk.start_char,
                        chunk.end_char,
                        chunk.section,
                        chunk.text,
                        chunk.document_type or document_type,
                        chunk.token_count,
                        json.dumps(chunk.metadata, default=str),
                        vector.tobytes(),
                        len(vector),
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO chunks_fts(chunk_id, document_id, page_number, section, text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.id,
                        document_id,
                        str(chunk.page_start),
                        chunk.section or "",
                        chunk.text,
                    ),
                )
            cursor = connection.execute(
                """
                UPDATE documents
                SET status = ?, page_count = ?, classification = ?, document_type = ?,
                    classification_confidence = ?, extracted_metadata = ?,
                    processing_stage = ?, ocr_status = ?, chunk_count = ?,
                    processing_duration_seconds = ?, error = NULL, updated_at = ?
                WHERE id = ?
                """,
                (
                    DocumentStatus.READY.value,
                    len(pages),
                    document_type,
                    document_type,
                    classification_confidence,
                    json.dumps(extracted_metadata, default=str),
                    ProcessingStage.PERSISTENCE.value,
                    ocr_status,
                    len(chunks),
                    processing_duration_seconds,
                    _now(),
                    document_id,
                ),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"Document {document_id} does not exist")
            if knowledge_graph is not None:
                self._save_knowledge_graph(
                    connection,
                    document_id,
                    knowledge_graph,
                )

    def _save_knowledge_graph(
        self,
        connection: sqlite3.Connection,
        document_id: str,
        extraction: KnowledgeGraphExtraction,
    ) -> None:
        for candidate in extraction.entities:
            self._save_graph_mention(connection, candidate)
        for relation in extraction.relationships:
            subject = GraphEntityCandidate(
                name=relation.subject,
                entity_type=relation.subject_type,
                confidence=max(0.5, relation.confidence - 0.05),
                evidence=relation.evidence,
                document_id=relation.document_id,
                filename=relation.filename,
                page_number=relation.page_number,
            )
            target = GraphEntityCandidate(
                name=relation.object,
                entity_type=relation.object_type,
                confidence=max(0.5, relation.confidence - 0.05),
                evidence=relation.evidence,
                document_id=relation.document_id,
                filename=relation.filename,
                page_number=relation.page_number,
            )
            source_id, _ = self._save_graph_mention(connection, subject)
            target_id, _ = self._save_graph_mention(connection, target)
            connection.execute(
                """
                INSERT OR IGNORE INTO kg_relationships (
                    id, source_entity_id, target_entity_id, predicate, confidence
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    source_id,
                    target_id,
                    relation.predicate,
                    relation.confidence,
                ),
            )
            edge = connection.execute(
                """
                SELECT id FROM kg_relationships
                WHERE source_entity_id = ? AND predicate = ? AND target_entity_id = ?
                """,
                (source_id, relation.predicate, target_id),
            ).fetchone()
            connection.execute(
                "UPDATE kg_relationships SET confidence = MAX(confidence, ?) WHERE id = ?",
                (relation.confidence, edge["id"]),
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO kg_relationship_evidence (
                    id, relationship_id, document_id, filename, page_number,
                    evidence_excerpt, confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    edge["id"],
                    relation.document_id,
                    relation.filename,
                    relation.page_number,
                    relation.evidence,
                    relation.confidence,
                ),
            )
        connection.execute(
            """
            INSERT OR REPLACE INTO kg_indexed_documents (
                document_id, indexed_at, entity_count, relationship_count
            ) VALUES (?, ?, ?, ?)
            """,
            (
                document_id,
                _now(),
                len(extraction.entities),
                len(extraction.relationships),
            ),
        )

    def save_knowledge_graph(
        self,
        document_id: str,
        extraction: KnowledgeGraphExtraction,
    ) -> None:
        with self._connection() as connection:
            exists = connection.execute(
                "SELECT 1 FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if exists is None:
                raise KeyError(f"Document {document_id} does not exist")
            self._save_knowledge_graph(connection, document_id, extraction)

    def list_documents_without_knowledge_graph(self) -> list[DocumentRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT d.* FROM documents d
                LEFT JOIN kg_indexed_documents g ON g.document_id = d.id
                WHERE d.status = ? AND g.document_id IS NULL
                ORDER BY d.created_at
                """,
                (DocumentStatus.READY.value,),
            ).fetchall()
        return [_document_from_row(row) for row in rows]

    def _save_graph_mention(
        self,
        connection: sqlite3.Connection,
        candidate: GraphEntityCandidate,
    ) -> tuple[str, float]:
        normalized = _normalize_graph_name(candidate.name)
        if not normalized:
            raise ValueError("Knowledge graph entities must have a searchable name.")
        alias = connection.execute(
            """
            SELECT entity_id FROM kg_entity_aliases
            WHERE alias_key = ? AND entity_type = ?
            """,
            (normalized, candidate.entity_type),
        ).fetchone()
        resolution_confidence = 1.0
        if alias:
            entity_id = alias["entity_id"]
        else:
            exact = connection.execute(
                """
                SELECT id FROM kg_entities
                WHERE normalized_name = ? AND entity_type = ?
                """,
                (normalized, candidate.entity_type),
            ).fetchone()
            if exact:
                entity_id = exact["id"]
            else:
                same_type = connection.execute(
                    """
                    SELECT id, normalized_name FROM kg_entities
                    WHERE entity_type = ?
                    """,
                    (candidate.entity_type,),
                ).fetchall()
                closest_id = None
                closest_score = 0.0
                if len(normalized) >= 5:
                    for row in same_type:
                        score = difflib.SequenceMatcher(
                            None, normalized, row["normalized_name"]
                        ).ratio()
                        if score > closest_score:
                            closest_id = row["id"]
                            closest_score = score
                if closest_id is not None and closest_score >= 0.92:
                    entity_id = closest_id
                    resolution_confidence = closest_score
                else:
                    entity_id = str(uuid4())
                    connection.execute(
                        """
                        INSERT INTO kg_entities (
                            id, canonical_name, normalized_name, entity_type,
                            confidence, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            entity_id,
                            candidate.name,
                            normalized,
                            candidate.entity_type,
                            candidate.confidence,
                            _now(),
                        ),
                    )
                    if closest_score >= 0.65:
                        resolution_confidence = closest_score
        connection.execute(
            """
            INSERT OR IGNORE INTO kg_entity_aliases (
                alias_key, entity_type, entity_id, alias
            ) VALUES (?, ?, ?, ?)
            """,
            (normalized, candidate.entity_type, entity_id, candidate.name),
        )
        connection.execute(
            "UPDATE kg_entities SET confidence = MAX(confidence, ?) WHERE id = ?",
            (candidate.confidence, entity_id),
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO kg_entity_mentions (
                id, entity_id, document_id, filename, page_number,
                evidence_excerpt, confidence, resolution_confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid4()),
                entity_id,
                candidate.document_id,
                candidate.filename,
                candidate.page_number,
                candidate.evidence,
                candidate.confidence,
                resolution_confidence,
            ),
        )
        return entity_id, resolution_confidence

    def get_knowledge_graph(
        self,
        *,
        document_ids: list[str] | None = None,
        entity_type: str | None = None,
        query: str | None = None,
        center_entity_id: str | None = None,
        limit: int = 200,
    ) -> KnowledgeGraphSnapshot:
        if document_ids == []:
            return KnowledgeGraphSnapshot()
        limit = min(max(limit, 1), 500)
        query_terms = set(re.findall(r"[\w]{2,}", (query or "").casefold()))
        with self._connection() as connection:
            entity_rows = connection.execute(
                """
                SELECT DISTINCT e.* FROM kg_entities e
                JOIN kg_entity_mentions m ON m.entity_id = e.id
                WHERE (? IS NULL OR e.entity_type = ?)
                    AND (? IS NULL OR m.document_id IN (
                        SELECT value FROM json_each(?)
                    ))
                ORDER BY e.canonical_name COLLATE NOCASE
                LIMIT 5000
                """,
                (
                    entity_type,
                    entity_type,
                    None if document_ids is None else 1,
                    None if document_ids is None else json.dumps(document_ids),
                ),
            ).fetchall()
            if not entity_rows:
                return KnowledgeGraphSnapshot()
            entity_ids = [row["id"] for row in entity_rows]
            placeholders = ",".join("?" for _ in entity_ids)
            alias_rows = connection.execute(
                f"""
                SELECT entity_id, alias FROM kg_entity_aliases
                WHERE entity_id IN ({placeholders})
                ORDER BY alias COLLATE NOCASE
                """,
                entity_ids,
            ).fetchall()
            aliases_by_id: dict[str, list[str]] = {}
            for row in alias_rows:
                aliases_by_id.setdefault(row["entity_id"], []).append(row["alias"])

            entity_match = {
                row["id"]
                for row in entity_rows
                if not query_terms
                or query_terms.intersection(
                    re.findall(
                        r"[\w]{2,}",
                        " ".join(
                            [row["canonical_name"]]
                            + aliases_by_id.get(row["id"], [])
                        ).casefold(),
                    )
                )
            }
            if center_entity_id:
                center_exists = connection.execute(
                    f"SELECT 1 FROM kg_entities WHERE id = ? AND id IN ({placeholders})",
                    [center_entity_id, *entity_ids],
                ).fetchone()
                entity_match = {center_entity_id} if center_exists else set()
            if query_terms and not entity_match:
                return KnowledgeGraphSnapshot()

            relation_rows = connection.execute(
                """
                SELECT DISTINCT r.* FROM kg_relationships r
                JOIN kg_relationship_evidence re ON re.relationship_id = r.id
                WHERE (? IS NULL OR re.document_id IN (
                    SELECT value FROM json_each(?)
                ))
                ORDER BY r.confidence DESC
                LIMIT 5000
                """,
                (
                    None if document_ids is None else 1,
                    None if document_ids is None else json.dumps(document_ids),
                ),
            ).fetchall()
            if center_entity_id:
                relation_rows = [
                    row
                    for row in relation_rows
                    if center_entity_id
                    in (row["source_entity_id"], row["target_entity_id"])
                ]
            elif query_terms:
                relation_rows = [
                    row
                    for row in relation_rows
                    if row["source_entity_id"] in entity_match
                    or row["target_entity_id"] in entity_match
                ]
            selected_ids = set(entity_match)
            if query_terms or center_entity_id:
                for row in relation_rows:
                    selected_ids.add(row["source_entity_id"])
                    selected_ids.add(row["target_entity_id"])
            if len(selected_ids) > limit:
                priority = [
                    entity_id for entity_id in entity_ids if entity_id in entity_match
                ] + [
                    entity_id
                    for entity_id in entity_ids
                    if entity_id in selected_ids and entity_id not in entity_match
                ]
                selected_ids = set(priority[:limit])
            selected_ids.intersection_update(entity_ids)
            if not selected_ids:
                return KnowledgeGraphSnapshot()
            selected_list = [
                entity_id for entity_id in entity_ids if entity_id in selected_ids
            ]
            selected_placeholders = ",".join("?" for _ in selected_list)
            mention_rows = connection.execute(
                f"""
                SELECT * FROM kg_entity_mentions
                WHERE entity_id IN ({selected_placeholders})
                    AND (? IS NULL OR document_id IN (
                        SELECT value FROM json_each(?)
                    ))
                ORDER BY confidence DESC, page_number
                """,
                [
                    *selected_list,
                    None if document_ids is None else 1,
                    None if document_ids is None else json.dumps(document_ids),
                ],
            ).fetchall()
            evidence_by_entity: dict[str, list[GraphProvenance]] = {}
            for row in mention_rows:
                evidence_by_entity.setdefault(row["entity_id"], []).append(
                    GraphProvenance(
                        document_id=row["document_id"],
                        filename=row["filename"],
                        page_number=row["page_number"],
                        excerpt=row["evidence_excerpt"],
                        confidence=row["confidence"],
                        resolution_confidence=row["resolution_confidence"],
                    )
                )
            rows_by_id = {row["id"]: row for row in entity_rows}
            entities = [
                KnowledgeGraphEntity(
                    id=entity_id,
                    name=rows_by_id[entity_id]["canonical_name"],
                    entity_type=rows_by_id[entity_id]["entity_type"],
                    aliases=aliases_by_id.get(entity_id, []),
                    confidence=rows_by_id[entity_id]["confidence"],
                    evidence=evidence_by_entity.get(entity_id, []),
                )
                for entity_id in selected_ids
                if entity_id in rows_by_id
            ]
            relationships: list[KnowledgeGraphRelationship] = []
            for row in relation_rows:
                if (
                    row["source_entity_id"] not in selected_ids
                    or row["target_entity_id"] not in selected_ids
                ):
                    continue
                evidence_rows = connection.execute(
                    """
                    SELECT * FROM kg_relationship_evidence
                    WHERE relationship_id = ?
                        AND (? IS NULL OR document_id IN (
                            SELECT value FROM json_each(?)
                        ))
                    ORDER BY confidence DESC, page_number
                    """,
                    (
                        row["id"],
                        None if document_ids is None else 1,
                        None if document_ids is None else json.dumps(document_ids),
                    ),
                ).fetchall()
                if not evidence_rows:
                    continue
                relationships.append(
                    KnowledgeGraphRelationship(
                        id=row["id"],
                        source_entity_id=row["source_entity_id"],
                        target_entity_id=row["target_entity_id"],
                        source_name=rows_by_id[row["source_entity_id"]]["canonical_name"],
                        target_name=rows_by_id[row["target_entity_id"]]["canonical_name"],
                        predicate=row["predicate"],
                        confidence=row["confidence"],
                        evidence=[
                            GraphProvenance(
                                document_id=evidence["document_id"],
                                filename=evidence["filename"],
                                page_number=evidence["page_number"],
                                excerpt=evidence["evidence_excerpt"],
                                confidence=evidence["confidence"],
                            )
                            for evidence in evidence_rows
                        ],
                    )
                )
        return KnowledgeGraphSnapshot(
            entities=entities[:limit],
            relationships=relationships[: limit * 2],
        )

    def list_vectors(self) -> list[tuple[str, list[float]]]:
        entries = []
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, embedding, embedding_dim FROM chunks ORDER BY rowid"
            ).fetchall()
        for row in rows:
            vector = array.array("f")
            vector.frombytes(row["embedding"])
            if len(vector) != row["embedding_dim"]:
                raise ValueError(f"Stored embedding for chunk {row['id']} is corrupted")
            entries.append((row["id"], vector.tolist()))
        return entries

    def list_chunk_ids(self, document_ids: list[str]) -> list[str]:
        if not document_ids:
            return []
        placeholders = ",".join("?" for _ in document_ids)
        with self._connection() as connection:
            rows = connection.execute(
                f"SELECT id FROM chunks WHERE document_id IN ({placeholders})",
                document_ids,
            ).fetchall()
        return [row["id"] for row in rows]

    def search_keyword(
        self,
        query: str,
        limit: int,
        document_ids: list[str] | None = None,
        page_filters=None,
        source_filters: list[str] | None = None,
        document_types: list[str] | None = None,
        sections: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        terms = re.findall(r"[\w]{2,}", query.casefold())
        if (
            not terms
            or document_ids == []
            or source_filters == []
            or document_types == []
            or sections == []
        ):
            return []
        match_query = " OR ".join(f'"{term}"' for term in terms)
        sql = """
            SELECT c.id AS chunk_id, c.document_id, COALESCE(c.filename, d.filename) AS filename,
                   c.page_number, c.page_start, c.page_end, c.embedding_id,
                   c.document_type, c.metadata_json, c.section, c.text,
                   bm25(chunks_fts) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.chunk_id
            JOIN documents d ON d.id = c.document_id
            WHERE chunks_fts MATCH ?
        """
        parameters: list[object] = [match_query]
        sql, parameters = _apply_chunk_filters(
            sql,
            parameters,
            document_ids,
            page_filters,
            source_filters,
            document_types,
            sections,
        )
        sql += " ORDER BY rank LIMIT ?"
        parameters.append(limit)
        with self._connection() as connection:
            rows = connection.execute(sql, parameters).fetchall()
        return [
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                filename=row["filename"],
                page_number=row["page_number"],
                page_start=row["page_start"],
                page_end=row["page_end"],
                section=row["section"] or None,
                text=row["text"],
                score=float(row["rank"]),
                keyword_score=float(row["rank"]),
                document_type=row["document_type"],
                embedding_id=row["embedding_id"],
                metadata=_load_json(row["metadata_json"], {}),
            )
            for row in rows
        ]

    def filter_chunk_ids(
        self,
        document_ids: list[str] | None = None,
        page_filters=None,
        source_filters: list[str] | None = None,
        document_types: list[str] | None = None,
        sections: list[str] | None = None,
    ) -> set[str]:
        if (
            document_ids == []
            or source_filters == []
            or document_types == []
            or sections == []
        ):
            return set()
        sql = "SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id WHERE 1=1"
        sql, parameters = _apply_chunk_filters(
            sql,
            [],
            document_ids,
            page_filters,
            source_filters,
            document_types,
            sections,
        )
        with self._connection() as connection:
            rows = connection.execute(sql, parameters).fetchall()
        return {row["id"] for row in rows}

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[RetrievedChunk]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT c.id AS chunk_id, c.document_id, COALESCE(c.filename, d.filename) AS filename,
                       c.page_number, c.page_start, c.page_end, c.embedding_id,
                       c.document_type, c.metadata_json, c.section, c.text
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE c.id IN ({placeholders})
                """,
                chunk_ids,
            ).fetchall()
        by_id = {
            row["chunk_id"]: RetrievedChunk(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                filename=row["filename"],
                page_number=row["page_number"],
                page_start=row["page_start"],
                page_end=row["page_end"],
                section=row["section"],
                text=row["text"],
                score=0.0,
                document_type=row["document_type"],
                embedding_id=row["embedding_id"],
                metadata=_load_json(row["metadata_json"], {}),
            )
            for row in rows
        }
        return [by_id[chunk_id] for chunk_id in chunk_ids if chunk_id in by_id]

    def delete_document(self, document_id: str) -> bool:
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM chunks_fts WHERE document_id = ?", (document_id,)
            )
            cursor = connection.execute(
                "DELETE FROM documents WHERE id = ?", (document_id,)
            )
            connection.execute(
                """
                DELETE FROM kg_relationships
                WHERE NOT EXISTS (
                    SELECT 1 FROM kg_relationship_evidence
                    WHERE relationship_id = kg_relationships.id
                )
                """
            )
            connection.execute(
                """
                DELETE FROM kg_entities
                WHERE NOT EXISTS (
                    SELECT 1 FROM kg_entity_mentions
                    WHERE entity_id = kg_entities.id
                )
                """
            )
        return cursor.rowcount > 0

    def get_pages(self, document_id: str) -> list[ExtractedPage]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM pages WHERE document_id = ? ORDER BY page_number
                """,
                (document_id,),
            ).fetchall()
        return [
            ExtractedPage(
                document_id=document_id,
                filename=row["original_filename"],
                page_number=row["page_number"],
                text=row["text"],
                section_heading=row["section_heading"],
                extraction_method=row["extraction_method"],
                ocr_status=row["ocr_status"],
                is_empty=bool(row["is_empty"]),
                is_scanned=bool(row["is_scanned"]),
                has_little_text=bool(row["has_little_text"]),
                headings=_load_json(row["headings_json"], []),
                lists=_load_json(row["lists_json"], []),
                paragraphs=_load_json(row["paragraphs_json"], []),
                tables=_load_json(row["tables_json"], []),
                page_metadata=_load_json(row["page_metadata_json"], {}),
            )
            for row in rows
        ]

    def create_conversation(self) -> str:
        conversation_id = str(uuid4())
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO conversations(id, created_at) VALUES (?, ?)",
                (conversation_id, _now()),
            )
        return conversation_id

    def conversation_exists(self, conversation_id: str) -> bool:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        return row is not None

    def save_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        mode: str | None = None,
        mode_payload: dict | None = None,
    ) -> MessageRecord:
        message = MessageRecord(
            id=str(uuid4()),
            conversation_id=conversation_id,
            role=role,
            content=content,
            created_at=datetime.now(timezone.utc),
            mode=mode,
            mode_payload=mode_payload or {},
        )
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO messages(
                    id, conversation_id, role, content, created_at, mode,
                    mode_payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message.id,
                    message.conversation_id,
                    message.role,
                    message.content,
                    message.created_at.isoformat(),
                    message.mode,
                    json.dumps(message.mode_payload, default=str),
                ),
            )
        return message

    def get_messages(self, conversation_id: str) -> list[MessageRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM messages WHERE conversation_id = ?
                ORDER BY created_at, rowid
                """,
                (conversation_id,),
            ).fetchall()
        messages = []
        for row in rows:
            values = dict(row)
            values["mode_payload"] = _load_json(
                values.pop("mode_payload_json", None),
                {},
            )
            messages.append(MessageRecord.model_validate(values))
        return messages

    def list_recent_conversations(self, limit: int = 8) -> list[ConversationSummary]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT c.id, c.created_at,
                       COALESCE(
                           (SELECT content FROM messages
                            WHERE conversation_id = c.id AND role = 'user'
                            ORDER BY created_at, rowid LIMIT 1),
                           'New research workspace'
                       ) AS title,
                       COALESCE(
                           (SELECT MAX(created_at) FROM messages
                            WHERE conversation_id = c.id),
                           c.created_at
                       ) AS last_activity
                FROM conversations c
                ORDER BY last_activity DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [
            ConversationSummary.model_validate(dict(row))
            for row in rows
        ]

    def save_answer(self, message_id: str) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO saved_answers(message_id, saved_at)
                VALUES (?, ?)
                """,
                (message_id, _now()),
            )

    def is_answer_saved(self, message_id: str) -> bool:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM saved_answers WHERE message_id = ?",
                (message_id,),
            ).fetchone()
        return row is not None

    def list_saved_answers(self, limit: int = 50) -> list[SavedAnswerRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT m.id AS message_id, m.conversation_id, m.content AS answer,
                       sa.saved_at,
                       COALESCE(
                           (SELECT u.content FROM messages u
                            WHERE u.conversation_id = m.conversation_id
                              AND u.role = 'user' AND u.rowid < m.rowid
                            ORDER BY u.rowid DESC LIMIT 1),
                           'Saved answer'
                       ) AS question
                FROM saved_answers sa
                JOIN messages m ON m.id = sa.message_id
                WHERE m.role = 'assistant'
                ORDER BY sa.saved_at DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [
            SavedAnswerRecord.model_validate(dict(row))
            for row in rows
        ]

    def save_citations(self, message_id: str, citations, source_chunks: dict) -> None:
        chunk_by_source = {
            source_id: chunk.chunk_id for source_id, chunk in source_chunks.items()
        }
        with self._connection() as connection:
            for citation in citations:
                connection.execute(
                    """
                    INSERT INTO message_citations(
                        message_id, chunk_id, source_id, document_id, document_title,
                        filename, page_number,
                        page_start, page_end, section, excerpt, relevance_score,
                        support_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        message_id,
                        chunk_by_source.get(citation.source_id),
                        citation.source_id,
                        citation.document_id,
                        citation.document_title,
                        citation.filename,
                        citation.page_number,
                        citation.page_start,
                        citation.page_end,
                        citation.section,
                        citation.excerpt,
                        citation.relevance_score,
                        citation.support_reason,
                    ),
                )

    def get_message_citations(self, message_id: str) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT source_id, document_id, document_title, filename, page_number,
                       page_start, page_end, section, excerpt, relevance_score,
                       support_reason
                FROM message_citations WHERE message_id = ?
                ORDER BY id
                """,
                (message_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_quiz_attempt(
        self,
        message_id: str,
        question_id: str,
        selected_option: str,
    ) -> dict:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT mode, mode_payload_json
                FROM messages
                WHERE id = ? AND role = 'assistant'
                """,
                (message_id,),
            ).fetchone()
            if row is None or row["mode"] != "study_mode":
                raise ValueError("Quiz attempts require a saved Study Mode answer.")

            payload = _load_json(row["mode_payload_json"], {})
            study_pack = payload.get("study_pack") or {}
            question = next(
                (
                    item
                    for item in study_pack.get("quiz_questions", [])
                    if item.get("id") == question_id
                ),
                None,
            )
            if question is None:
                raise ValueError("The quiz question was not found.")
            options = question.get("options") or {}
            selected = selected_option.strip().upper()
            if selected not in options:
                raise ValueError("The selected quiz option is invalid.")
            correct_option = str(question.get("correct_option", "")).upper()
            if correct_option not in options:
                raise ValueError("The saved quiz question has no valid answer.")

            connection.execute(
                """
                INSERT INTO quiz_attempts(
                    id, message_id, question_id, selected_option, correct_option,
                    is_correct, attempted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    message_id,
                    question_id,
                    selected,
                    correct_option,
                    int(selected == correct_option),
                    _now(),
                ),
            )
            summary = connection.execute(
                """
                SELECT COUNT(*) AS attempt_count,
                       COALESCE(SUM(is_correct), 0) AS correct_count
                FROM quiz_attempts WHERE message_id = ?
                """,
                (message_id,),
            ).fetchone()
        return {
            "question_id": question_id,
            "correct": selected == correct_option,
            "correct_option": correct_option,
            "correct_count": summary["correct_count"],
            "attempt_count": summary["attempt_count"],
        }

    def get_quiz_attempts(self, message_id: str) -> dict[str, dict]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT question_id, selected_option, correct_option, is_correct
                FROM quiz_attempts
                WHERE message_id = ?
                ORDER BY attempted_at DESC, rowid DESC
                """,
                (message_id,),
            ).fetchall()
        latest = {}
        for row in rows:
            latest.setdefault(
                row["question_id"],
                {
                    "selected_option": row["selected_option"],
                    "correct_option": row["correct_option"],
                    "is_correct": bool(row["is_correct"]),
                },
            )
        return latest

    def get_quiz_summary(self, message_id: str) -> dict[str, int]:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS attempt_count,
                       COALESCE(SUM(is_correct), 0) AS correct_count
                FROM quiz_attempts WHERE message_id = ?
                """,
                (message_id,),
            ).fetchone()
        return {
            "attempt_count": row["attempt_count"],
            "correct_count": row["correct_count"],
        }

    def analytics(self) -> AnalyticsSnapshot:
        with self._connection() as connection:
            document_counts = connection.execute(
                """
                SELECT COUNT(*) AS total,
                       SUM(status = 'ready') AS ready,
                       SUM(status = 'failed') AS failed
                FROM documents
                """
            ).fetchone()
            chunk_count = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            conversation_count = connection.execute(
                "SELECT COUNT(*) FROM conversations"
            ).fetchone()[0]
            message_count = connection.execute(
                "SELECT COUNT(*) FROM messages"
            ).fetchone()[0]
        return AnalyticsSnapshot(
            document_count=document_counts["total"] or 0,
            ready_document_count=document_counts["ready"] or 0,
            failed_document_count=document_counts["failed"] or 0,
            chunk_count=chunk_count,
            conversation_count=conversation_count,
            message_count=message_count,
        )

    def save_evaluation_run(self, run: EvaluationRun) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO evaluation_runs(run_id, created_at, payload_json)
                VALUES (?, ?, ?)
                """,
                (run.run_id, run.created_at.isoformat(), run.model_dump_json()),
            )

    def get_evaluation_run(self, run_id: str) -> EvaluationRun | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT payload_json FROM evaluation_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return EvaluationRun.model_validate_json(row["payload_json"]) if row else None

    def list_evaluation_runs(self, limit: int = 50) -> list[EvaluationRun]:
        if limit < 1:
            raise ValueError("Evaluation run limit must be positive.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT payload_json FROM evaluation_runs
                ORDER BY created_at DESC LIMIT ?
                """,
                (min(limit, 200),),
            ).fetchall()
        return [
            EvaluationRun.model_validate_json(row["payload_json"])
            for row in rows
        ]


def _normalize_graph_name(name: str) -> str:
    return re.sub(r"[^\w]+", " ", name.casefold()).strip()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(value: str | None, fallback):
    if not value:
        return fallback
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return fallback


def _document_from_row(row: sqlite3.Row) -> DocumentRecord:
    values = dict(row)
    values["extracted_metadata"] = _load_json(
        values.get("extracted_metadata"), {}
    )
    return DocumentRecord.model_validate(values)


def _apply_chunk_filters(
    sql: str,
    parameters: list[object],
    document_ids: list[str] | None,
    page_filters,
    source_filters: list[str] | None,
    document_types: list[str] | None,
    sections: list[str] | None,
) -> tuple[str, list[object]]:
    if document_ids is not None:
        sql += f" AND c.document_id IN ({','.join('?' for _ in document_ids)})"
        parameters.extend(document_ids)
    if source_filters is not None:
        placeholders = ",".join("?" for _ in source_filters)
        sql += (
            f" AND (c.document_id IN ({placeholders})"
            f" OR c.id IN ({placeholders})"
            f" OR d.filename IN ({placeholders}))"
        )
        parameters.extend(source_filters)
        parameters.extend(source_filters)
        parameters.extend(source_filters)
    if page_filters:
        page_clauses = []
        for page_filter in page_filters:
            page_start = page_filter.page_start
            page_end = page_filter.page_end or page_start
            clause = (
                "(COALESCE(c.page_end, c.page_number) >= ?"
                " AND COALESCE(c.page_start, c.page_number) <= ?"
            )
            parameters.extend([page_start, page_end])
            if page_filter.document_id:
                clause += " AND c.document_id = ?"
                parameters.append(page_filter.document_id)
            page_clauses.append(clause + ")")
        sql += f" AND ({' OR '.join(page_clauses)})"
    if document_types is not None:
        sql += f" AND c.document_type IN ({','.join('?' for _ in document_types)})"
        parameters.extend(document_types)
    if sections is not None:
        sql += f" AND c.section IN ({','.join('?' for _ in sections)})"
        parameters.extend(sections)
    return sql, parameters


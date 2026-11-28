import tempfile
import unittest
from contextlib import nullcontext
import os
import sqlite3
from pathlib import Path
from unittest.mock import patch

from evidence_ai.components.citations import CitationGenerator
from evidence_ai.components.chunking import TextChunker
from evidence_ai.components.context_assembly import ContextAssembler
from evidence_ai.components.grounding import GroundingChecker
from evidence_ai.components.reranking import LexicalReranker
from evidence_ai.components.preprocessing import normalize_page
from evidence_ai.components.retrieval import HybridRetriever
from evidence_ai.config import Settings
from evidence_ai.database import SQLiteDatabase
from evidence_ai.errors import DocumentProcessingError, UploadValidationError
from evidence_ai.schemas import (
    ChatRequest,
    DocumentStatus,
    ExtractedPage,
    PageRangeFilter,
    ProcessingStepStatus,
)
from evidence_ai.services.chat import ChatService
from evidence_ai.services.chat import ABSTENTION
from evidence_ai.services.conversations import ConversationManager
from evidence_ai.services.documents import DocumentService


class FakeExtractor:
    def __init__(self, pages=None, error=None):
        self.pages = pages or [
            ExtractedPage(
                page_number=1,
                text="FINANCIAL SUMMARY\nRevenue increased by 15 percent in the reviewed period.",
            )
        ]
        self.error = error

    def extract(self, _content):
        if self.error:
            raise self.error
        return self.pages


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[1.0, float(len(text) % 7 + 1)] for text in texts]

    def embed_query(self, text):
        return [1.0, float(len(text) % 7 + 1)]


class FakeVectorIndex:
    def __init__(self):
        self.entries = []

    def rebuild(self, entries):
        self.entries = entries

    def locked(self):
        return nullcontext()

    @property
    def has_index(self):
        return bool(self.entries)

    @property
    def size(self):
        return len(self.entries)

    def search(self, vector, limit):
        return [(chunk_id, 0.9) for chunk_id, _ in self.entries[:limit]]


class FakeClassifier:
    def classify(self, text):
        return "financial"


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.top_k = 4

    def retrieve(self, _query, _document_ids=None, **_filters):
        return self.chunks


class FakeGenerator:
    def generate(self, _prompt, **_kwargs):
        return "Revenue increased by 15 percent in the reviewed period. [S1]"


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.settings = Settings(data_dir=Path(self.temp_dir.name), chunk_size=300, chunk_overlap=30)
        self.database = SQLiteDatabase(self.settings.database_path)
        self.vector_index = FakeVectorIndex()
        self.documents = DocumentService(
            settings=self.settings,
            database=self.database,
            extractor=FakeExtractor(),
            normalizer=normalize_page,
            classifier=FakeClassifier(),
            chunker=TextChunker(self.settings.chunk_size, self.settings.chunk_overlap),
            embedder=FakeEmbedder(),
            vector_index=self.vector_index,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_ingestion_persists_status_pages_chunks_and_search_terms(self):
        reported_steps = []
        document = self.documents.ingest(
            "report.pdf",
            b"%PDF-1.7\nfake but signature-valid test content",
            "application/pdf",
            progress_callback=reported_steps.append,
        )

        self.assertEqual(document.status, DocumentStatus.READY)
        self.assertEqual(document.page_count, 1)
        self.assertEqual(document.classification, "financial")
        self.assertEqual(document.chunk_count, 1)
        self.assertEqual(document.ocr_status, "not_needed")
        self.assertIn("title", document.extracted_metadata)
        self.assertEqual(len(self.database.get_pages(document.id)), 1)
        steps = self.database.get_processing_steps(document.id)
        self.assertTrue(steps)
        self.assertTrue(
            all(step.status == ProcessingStepStatus.COMPLETED for step in steps)
        )
        self.assertEqual(len(reported_steps), 20)
        self.assertTrue(self.vector_index.entries)
        hits = self.database.search_keyword("revenue increased", 5)
        self.assertEqual(hits[0].document_id, document.id)
        filtered_hits = self.database.search_keyword(
            "revenue increased",
            5,
            document_ids=[document.id],
            page_filters=[
                PageRangeFilter(
                    document_id=document.id,
                    page_start=1,
                    page_end=1,
                )
            ],
            source_filters=["report.pdf"],
            document_types=["financial"],
        )
        excluded_hits = self.database.search_keyword(
            "revenue increased",
            5,
            document_ids=[document.id],
            page_filters=[PageRangeFilter(page_start=2, page_end=4)],
        )
        self.assertEqual(len(filtered_hits), 1)
        self.assertEqual(excluded_hits, [])
        self.assertTrue((self.settings.uploads_dir / f"{document.id}.pdf").is_file())
        self.assertEqual(list(self.settings.uploads_dir.glob("*.tmp")), [])

    def test_identical_ready_upload_returns_existing_record_without_reprocessing(self):
        content = b"%PDF-1.7\nduplicate test content"
        first = self.documents.ingest("first.pdf", content, "application/pdf")
        second = self.documents.ingest("renamed.pdf", content, "application/pdf")
        self.assertEqual(first.id, second.id)
        self.assertEqual(len(self.database.list_documents()), 1)

    def test_reupload_retries_failed_document_without_duplicate_records(self):
        content = b"%PDF-1.7\nretry after temporary failure"
        self.documents.extractor.error = RuntimeError("temporary extraction outage")
        with self.assertRaises(DocumentProcessingError):
            self.documents.ingest("retry.pdf", content, "application/pdf")
        self.assertEqual(len(self.database.list_documents()), 1)

        self.documents.extractor.error = None
        retried = self.documents.ingest("retry.pdf", content, "application/pdf")

        self.assertEqual(retried.status, DocumentStatus.READY)
        self.assertEqual(len(self.database.list_documents()), 1)
        self.assertEqual(len(self.database.get_pages(retried.id)), 1)

    def test_batch_ingestion_continues_after_a_file_fails(self):
        class SelectiveExtractor(FakeExtractor):
            def extract(self, content):
                if b"broken" in content:
                    raise DocumentProcessingError("invalid test PDF")
                return super().extract(content)

        service = DocumentService(
            settings=self.settings,
            database=self.database,
            extractor=SelectiveExtractor(),
            normalizer=normalize_page,
            classifier=FakeClassifier(),
            chunker=TextChunker(self.settings.chunk_size, self.settings.chunk_overlap),
            embedder=FakeEmbedder(),
            vector_index=self.vector_index,
        )

        results = service.ingest_batch(
            [
                ("broken.pdf", b"%PDF-1.7 broken", "application/pdf"),
                ("valid.pdf", b"%PDF-1.7 valid", "application/pdf"),
            ]
        )

        self.assertIsNotNone(results[0].error)
        self.assertIsNotNone(results[1].document)
        self.assertEqual(results[1].document.status, DocumentStatus.READY)
        self.assertEqual(len(self.database.list_documents()), 2)

    def test_existing_database_schema_is_migrated_additively(self):
        path = Path(self.temp_dir.name) / "legacy.sqlite3"
        connection = sqlite3.connect(path)
        try:
            connection.executescript(
                """
                CREATE TABLE documents (
                    id TEXT PRIMARY KEY, filename TEXT NOT NULL,
                    content_type TEXT NOT NULL, byte_size INTEGER NOT NULL,
                    sha256 TEXT NOT NULL, status TEXT NOT NULL,
                    page_count INTEGER NOT NULL DEFAULT 0, classification TEXT,
                    error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE pages (
                    document_id TEXT NOT NULL, page_number INTEGER NOT NULL,
                    text TEXT NOT NULL, PRIMARY KEY(document_id, page_number)
                );
                CREATE TABLE chunks (
                    id TEXT PRIMARY KEY, document_id TEXT NOT NULL,
                    page_number INTEGER NOT NULL, start_char INTEGER NOT NULL,
                    end_char INTEGER NOT NULL, section TEXT, text TEXT NOT NULL,
                    embedding BLOB NOT NULL, embedding_dim INTEGER NOT NULL
                );
                INSERT INTO documents VALUES (
                    'legacy-id', 'legacy.pdf', 'application/pdf', 10, 'hash',
                    'ready', 1, 'general', NULL, '2024-01-01', '2024-01-01'
                );
                INSERT INTO pages VALUES ('legacy-id', 1, 'Legacy page text');
                INSERT INTO chunks VALUES (
                    'legacy-chunk', 'legacy-id', 1, 0, 12, NULL,
                    'Legacy chunk text', X'0000803F', 1
                );
                """
            )
        finally:
            connection.close()

        database = SQLiteDatabase(path)
        migrated = database.get_document("legacy-id")

        self.assertEqual(migrated.document_type, "general_document")
        self.assertEqual(migrated.extracted_metadata, {})
        self.assertEqual(migrated.chunk_count, 0)
        self.assertEqual(
            database.get_pages("legacy-id")[0].text,
            "Legacy page text",
        )
        migrated_chunk = database.get_chunks_by_ids(["legacy-chunk"])[0]
        self.assertEqual(migrated_chunk.page_start, 1)
        self.assertEqual(migrated_chunk.page_end, 1)
        self.assertEqual(migrated_chunk.filename, "legacy.pdf")
        with database._connection() as connection:
            message_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(messages)")
            }
            quiz_table = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'quiz_attempts'"
            ).fetchone()
        self.assertIn("mode_payload_json", message_columns)
        self.assertIsNotNone(quiz_table)

    def test_upload_validation_rejects_non_pdf_and_oversized_content(self):
        with self.assertRaises(UploadValidationError):
            self.documents.ingest("report.txt", b"%PDF-1.7")
        with self.assertRaises(UploadValidationError):
            self.documents.ingest("report.pdf", b"not a pdf")

        small_limit = Settings(
            data_dir=Path(self.temp_dir.name) / "limited",
            max_upload_size_mb=1,
        )
        limited_service = DocumentService(
            settings=small_limit,
            database=SQLiteDatabase(small_limit.database_path),
            extractor=FakeExtractor(),
            normalizer=normalize_page,
            classifier=FakeClassifier(),
            chunker=TextChunker(small_limit.chunk_size, small_limit.chunk_overlap),
            embedder=FakeEmbedder(),
            vector_index=FakeVectorIndex(),
        )
        with self.assertRaises(UploadValidationError):
            limited_service.validate_upload("large.pdf", b"%PDF-" + b"x" * (1024 * 1024))

    def test_failed_processing_status_is_persisted(self):
        failing_service = DocumentService(
            settings=self.settings,
            database=self.database,
            extractor=FakeExtractor(error=DocumentProcessingError("parse failed")),
            normalizer=normalize_page,
            classifier=FakeClassifier(),
            chunker=TextChunker(self.settings.chunk_size, self.settings.chunk_overlap),
            embedder=FakeEmbedder(),
            vector_index=FakeVectorIndex(),
        )

        with self.assertRaises(DocumentProcessingError):
            failing_service.ingest("broken.pdf", b"%PDF-1.7\ncontent")

        failed = self.database.list_documents()[0]
        self.assertEqual(failed.status, DocumentStatus.FAILED)
        self.assertIn("parse failed", failed.error)

    def test_scanned_document_without_ocr_persists_page_and_ocr_status(self):
        scanned_page = ExtractedPage(
            page_number=1,
            text="",
            is_scanned=True,
            has_little_text=True,
            ocr_status="disabled",
            page_metadata={"image_count": 1},
        )
        service = DocumentService(
            settings=self.settings,
            database=self.database,
            extractor=FakeExtractor(pages=[scanned_page]),
            normalizer=normalize_page,
            classifier=FakeClassifier(),
            chunker=TextChunker(self.settings.chunk_size, self.settings.chunk_overlap),
            embedder=FakeEmbedder(),
            vector_index=self.vector_index,
        )

        with self.assertRaisesRegex(DocumentProcessingError, "Enable OCR"):
            service.ingest("scanned.pdf", b"%PDF-1.7 scanned")

        failed = self.database.list_documents()[0]
        self.assertEqual(failed.page_count, 1)
        self.assertEqual(failed.ocr_status, "disabled")
        self.assertEqual(
            self.database.get_processing_steps(failed.id)[4].status,
            ProcessingStepStatus.FAILED,
        )

    def test_delete_removes_document_metadata_file_and_fts_rows(self):
        document = self.documents.ingest("report.pdf", b"%PDF-1.7\ncontent")
        stored_path = self.settings.uploads_dir / f"{document.id}.pdf"
        self.documents.delete(document.id)

        self.assertFalse(stored_path.exists())
        self.assertIsNone(self.database.get_document(document.id))
        self.assertEqual(self.database.search_keyword("revenue", 5), [])

    def test_chat_persists_messages_and_source_citations(self):
        document = self.documents.ingest("report.pdf", b"%PDF-1.7\ncontent")
        chunk = self.database.search_keyword("revenue", 1)[0]
        chat = ChatService(
            conversations=ConversationManager(self.database),
            retriever=FakeRetriever([chunk]),
            context_assembler=ContextAssembler(),
            generator=FakeGenerator(),
            citation_generator=CitationGenerator(),
            grounding_checker=GroundingChecker(),
            context_max_chars=1000,
        )

        response = chat.answer(
            ChatRequest(question="What happened to revenue?", document_ids=[document.id])
        )

        messages = self.database.get_messages(response.conversation_id)
        self.assertTrue(response.grounded)
        self.assertEqual([message.role for message in messages], ["user", "assistant"])
        self.assertEqual(len(response.citations), 1)
        self.assertEqual(
            self.database.get_message_citations(messages[-1].id)[0]["page_number"], 1
        )
        stored_citation = self.database.get_message_citations(messages[-1].id)[0]
        self.assertEqual(stored_citation["document_id"], document.id)
        self.assertTrue(stored_citation["support_reason"])

    def test_chat_can_regenerate_without_duplicating_the_user_question(self):
        document = self.documents.ingest("report.pdf", b"%PDF-1.7\ncontent")
        chunk = self.database.search_keyword("revenue", 1)[0]
        chat = ChatService(
            conversations=ConversationManager(self.database),
            retriever=FakeRetriever([chunk]),
            context_assembler=ContextAssembler(),
            generator=FakeGenerator(),
            citation_generator=CitationGenerator(),
            grounding_checker=GroundingChecker(),
            context_max_chars=1000,
        )
        request = ChatRequest(question="What happened to revenue?", document_ids=[document.id])

        first_response = chat.answer(request)
        regenerated_response = chat.answer(
            request.model_copy(update={"conversation_id": first_response.conversation_id}),
            record_user_message=False,
        )

        messages = self.database.get_messages(first_response.conversation_id)
        self.assertEqual(
            [message.role for message in messages],
            ["user", "assistant", "assistant"],
        )
        self.assertEqual(regenerated_response.answer, first_response.answer)

    def test_recent_conversations_include_a_useful_title(self):
        conversations = ConversationManager(self.database)
        conversation_id = conversations.create()
        conversations.add_message(
            conversation_id,
            "user",
            "What are the report's main findings?",
        )

        recent = conversations.list_recent()

        self.assertEqual(recent[0].id, conversation_id)
        self.assertEqual(recent[0].title, "What are the report's main findings?")

    def test_saved_answers_are_persistent_and_include_their_question(self):
        conversations = ConversationManager(self.database)
        conversation_id = conversations.create()
        conversations.add_message(conversation_id, "user", "What changed?")
        answer = conversations.add_message(
            conversation_id,
            "assistant",
            "Revenue increased by 15 percent. [S1]",
        )

        conversations.save_answer(answer.id)
        conversations.save_answer(answer.id)

        saved = conversations.list_saved_answers()
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].message_id, answer.id)
        self.assertEqual(saved[0].question, "What changed?")
        self.assertEqual(saved[0].answer, "Revenue increased by 15 percent. [S1]")

    def test_chat_abstains_when_the_cited_chunk_does_not_support_the_claim(self):
        document = self.documents.ingest("report.pdf", b"%PDF-1.7\ncontent")
        chunk = self.database.search_keyword("revenue", 1)[0]

        class UnsupportedGenerator:
            def generate(self, _prompt, **_kwargs):
                return "The company closed three offices. [S1]"

        chat = ChatService(
            conversations=ConversationManager(self.database),
            retriever=FakeRetriever([chunk]),
            context_assembler=ContextAssembler(),
            generator=UnsupportedGenerator(),
            citation_generator=CitationGenerator(),
            grounding_checker=GroundingChecker(),
            context_max_chars=1000,
        )

        response = chat.answer(
            ChatRequest(question="What happened to revenue?", document_ids=[document.id])
        )

        self.assertEqual(response.answer, ABSTENTION)
        self.assertFalse(response.grounded)
        self.assertEqual(response.citations, [])
        assistant = self.database.get_messages(response.conversation_id)[-1]
        self.assertEqual(self.database.get_message_citations(assistant.id), [])

    def test_empty_document_filter_does_not_return_all_documents(self):
        document = self.documents.ingest("report.pdf", b"%PDF-1.7\ncontent")
        self.assertEqual(self.database.search_keyword("revenue", 5, []), [])
        self.assertIsNotNone(self.database.get_document(document.id))

    def test_hybrid_retrieval_respects_document_filter_for_vector_hits(self):
        self.documents.ingest("first.pdf", b"%PDF-1.7\nfirst")
        selected = self.documents.ingest("second.pdf", b"%PDF-1.7\nsecond")
        retriever = HybridRetriever(
            self.database,
            FakeEmbedder(),
            self.vector_index,
            LexicalReranker(),
            top_k=5,
        )

        results = retriever.retrieve("revenue", [selected.id])

        self.assertTrue(results)
        self.assertEqual({chunk.document_id for chunk in results}, {selected.id})

    def test_service_container_starts_without_loading_model_packages(self):
        settings = Settings(data_dir=Path(self.temp_dir.name) / "startup")
        with patch("evidence_ai.container.configure_logging"):
            from evidence_ai.container import build_services

            services = build_services(settings)

        services.database.health_check()
        self.assertEqual(services.documents.list_documents(), [])

    def test_settings_read_validated_environment_values(self):
        with patch.dict(
            os.environ,
            {
                "EVIDENCE_AI_MAX_UPLOAD_SIZE_MB": "12",
                "EVIDENCE_AI_OCR_ENABLED": "true",
                "EVIDENCE_AI_CHUNK_SIZE": "900",
                "EVIDENCE_AI_CHUNK_OVERLAP": "100",
            },
        ):
            settings = Settings.from_env()

        self.assertEqual(settings.max_upload_size_mb, 12)
        self.assertTrue(settings.ocr_enabled)
        self.assertEqual(settings.chunk_size, 900)


if __name__ == "__main__":
    unittest.main()

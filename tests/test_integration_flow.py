import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import pymupdf

from evidence_ai.components.chunking import TextChunker
from evidence_ai.components.citations import CitationGenerator
from evidence_ai.components.context_assembly import ContextAssembler
from evidence_ai.components.grounding import GroundingChecker
from evidence_ai.components.knowledge_graph import KnowledgeGraphExtractor
from evidence_ai.components.pdf_extraction import PyMuPDFExtractor
from evidence_ai.components.preprocessing import normalize_page
from evidence_ai.components.reranking import LexicalReranker
from evidence_ai.components.retrieval import HybridRetriever
from evidence_ai.config import Settings
from evidence_ai.database import SQLiteDatabase
from evidence_ai.schemas import ChatRequest, DocumentStatus
from evidence_ai.services.chat import ChatService
from evidence_ai.services.comparison import DocumentComparisonService
from evidence_ai.services.conversations import ConversationManager
from evidence_ai.services.documents import DocumentService
from evidence_ai.services.knowledge_graph import KnowledgeGraphService


class DeterministicEmbedder:
    def embed_documents(self, texts):
        return [[1.0, float(len(text) % 11 + 1)] for text in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class MemoryVectorIndex:
    def __init__(self):
        self.entries = []

    @contextmanager
    def locked(self):
        yield

    def rebuild(self, entries):
        self.entries = list(entries)

    @property
    def has_index(self):
        return bool(self.entries)

    @property
    def size(self):
        return len(self.entries)

    def search(self, _vector, limit):
        return [(chunk_id, 0.9) for chunk_id, _ in self.entries[:limit]]


class DeterministicGenerator:
    def generate(self, _prompt, **_kwargs):
        return "The Operations team owns launch readiness for Project Atlas. [S1]"


class SimpleClassifier:
    @staticmethod
    def classify(text):
        return "report" if "report" in text.lower() else "general_document"


def make_pdf(page_texts):
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        page.insert_text((72, 72), text)
    content = document.tobytes()
    document.close()
    return content


class IntegratedWorkflowTests(unittest.TestCase):
    def test_real_pdf_ingest_retrieval_citation_graph_and_cleanup(self):
        with tempfile.TemporaryDirectory() as root:
            settings = Settings(
                data_dir=Path(root),
                chunk_size=400,
                chunk_overlap=40,
            )
            database = SQLiteDatabase(settings.database_path)
            vector_index = MemoryVectorIndex()
            embedder = DeterministicEmbedder()
            documents = DocumentService(
                settings=settings,
                database=database,
                extractor=PyMuPDFExtractor(),
                normalizer=normalize_page,
                classifier=SimpleClassifier(),
                chunker=TextChunker(settings.chunk_size, settings.chunk_overlap),
                embedder=embedder,
                vector_index=vector_index,
                knowledge_graph_extractor=KnowledgeGraphExtractor(),
            )

            first = documents.ingest(
                "atlas-plan.pdf",
                make_pdf(
                    [
                        "Project Atlas planning report. This page gives background.",
                        "The Operations team owns launch readiness for Project Atlas.",
                    ]
                ),
                "application/pdf",
            )
            second = documents.ingest(
                "atlas-update.pdf",
                make_pdf(["Project Atlas update report. Finance owns budget tracking."]),
                "application/pdf",
            )

            self.assertEqual(first.status, DocumentStatus.READY)
            self.assertEqual(second.status, DocumentStatus.READY)
            self.assertEqual(first.page_count, 2)
            self.assertEqual(len(database.get_pages(first.id)), 2)
            self.assertGreater(first.chunk_count, 0)
            self.assertGreater(vector_index.size, 0)

            conversations = ConversationManager(database)
            retriever = HybridRetriever(
                database,
                embedder,
                vector_index,
                LexicalReranker(),
                top_k=3,
            )
            chat = ChatService(
                conversations=conversations,
                retriever=retriever,
                context_assembler=ContextAssembler(),
                generator=DeterministicGenerator(),
                citation_generator=CitationGenerator(),
                grounding_checker=GroundingChecker(),
                context_max_chars=4000,
            )
            answer = chat.answer(
                ChatRequest(
                    question="Who owns launch readiness?",
                    document_ids=[first.id],
                )
            )
            self.assertTrue(answer.grounded)
            self.assertEqual(len(answer.citations), 1)
            self.assertEqual(answer.citations[0].document_id, first.id)
            self.assertEqual(answer.citations[0].page_number, 2)
            self.assertIsNotNone(answer.evidence_trail)
            evidence_stage = next(
                stage for stage in answer.evidence_trail.stages if stage.id == "evidence"
            )
            self.assertTrue(evidence_stage.items)
            self.assertEqual(evidence_stage.items[0].page_start, 2)
            saved_answer = database.get_messages(answer.conversation_id)[-1]
            self.assertEqual(
                saved_answer.mode_payload["evidence_trail"]["stages"][0]["id"],
                "question",
            )

            follow_up = chat.answer(
                ChatRequest(
                    question="Who owns launch readiness?",
                    conversation_id=answer.conversation_id,
                    document_ids=[first.id],
                )
            )
            self.assertTrue(follow_up.grounded)
            self.assertEqual(
                [message.role for message in database.get_messages(answer.conversation_id)],
                ["user", "assistant", "user", "assistant"],
            )

            graph = KnowledgeGraphService(database)
            graph_snapshot = graph.get_graph(document_ids=[first.id])
            self.assertTrue(graph_snapshot.entities)
            comparison = DocumentComparisonService(database).compare(first.id, second.id)
            self.assertEqual(
                {item["id"] for item in comparison["documents"]},
                {first.id, second.id},
            )

            stored_path, _ = documents.get_stored_pdf(first.id)
            first_chunk_ids = set(database.list_chunk_ids([first.id]))
            documents.delete(first.id)
            self.assertFalse(stored_path.exists())
            self.assertIsNone(database.get_document(first.id))
            remaining_chunk_ids = {chunk_id for chunk_id, _ in database.list_vectors()}
            self.assertTrue(first_chunk_ids.isdisjoint(remaining_chunk_ids))
            self.assertEqual(
                database.search_keyword("launch readiness", 10, [first.id]), []
            )
            self.assertIsNotNone(database.get_document(second.id))


if __name__ == "__main__":
    unittest.main()

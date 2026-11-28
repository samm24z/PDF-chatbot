import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from evidence_ai.components.knowledge_graph import KnowledgeGraphExtractor
from evidence_ai.components.citations import CitationGenerator
from evidence_ai.components.context_assembly import ContextAssembler
from evidence_ai.components.grounding import GroundingChecker
from evidence_ai.config import Settings
from evidence_ai.database import SQLiteDatabase
from evidence_ai.schemas import (
    ChunkData,
    DocumentRecord,
    DocumentStatus,
    ExtractedPage,
    RetrievedChunk,
)
from evidence_ai.services.chat import ChatService
from evidence_ai.services.knowledge_graph import KnowledgeGraphService


class KnowledgeGraphTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = SQLiteDatabase(
            Settings(data_dir=Path(self.temp_dir.name)).database_path
        )
        self.extractor = KnowledgeGraphExtractor()
        self.graph = KnowledgeGraphService(self.database, self.extractor)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_extracts_typed_entities_relationships_and_page_provenance(self):
        page = ExtractedPage(
            filename="research.pdf",
            page_number=3,
            section_heading="Security",
            text=(
                "Dr. Alice Smith works for Acme Corporation. "
                "Project Atlas uses Hugging Face. "
                "The Nova Conference occurred on March 2, 2024. "
                "The access policy must encrypt records."
            ),
        )

        extraction = self.extractor.extract("doc-1", [page])

        entity_types = {(entity.name, entity.entity_type) for entity in extraction.entities}
        self.assertIn(("Alice Smith", "person"), entity_types)
        self.assertIn(("Acme Corporation", "organization"), entity_types)
        self.assertIn(("Project Atlas", "project"), entity_types)
        self.assertIn(("Hugging Face", "technology"), entity_types)
        self.assertIn(("Nova Conference", "event"), entity_types)
        self.assertIn(("March 2, 2024", "date"), entity_types)
        self.assertIn(("must encrypt records", "requirement"), entity_types)
        self.assertTrue(
            all(
                entity.document_id == "doc-1"
                and entity.filename == "research.pdf"
                and entity.page_number == 3
                and entity.evidence
                for entity in extraction.entities
            )
        )
        self.assertTrue(
            any(
                relation.predicate == "works_for"
                and relation.subject == "Alice Smith"
                and relation.object == "Acme Corporation"
                and relation.page_number == 3
                and relation.evidence
                for relation in extraction.relationships
            )
        )
        self.assertTrue(
            any(
                relation.predicate == "uses"
                and relation.subject == "Project Atlas"
                and relation.object == "Hugging Face"
                for relation in extraction.relationships
            )
        )
        self.assertTrue(
            any(
                relation.predicate == "belongs_to"
                and relation.object == "Security"
                for relation in extraction.relationships
            )
        )

    def test_incremental_entity_resolution_keeps_aliases_and_provenance(self):
        first_page = ExtractedPage(
            filename="first.pdf",
            page_number=1,
            text="Hugging Face provides model tooling.",
        )
        second_page = ExtractedPage(
            filename="second.pdf",
            page_number=2,
            text="HuggingFace provides model tooling.",
        )
        self._save_document("doc-1", "first.pdf", first_page)
        self._save_document("doc-2", "second.pdf", second_page)

        snapshot = self.graph.get_graph(
            document_ids=["doc-1", "doc-2"],
            entity_type="technology",
        )

        self.assertEqual(len(snapshot.entities), 1)
        entity = snapshot.entities[0]
        self.assertEqual(entity.name, "Hugging Face")
        self.assertEqual(len(entity.evidence), 2)
        self.assertEqual(
            {item.filename for item in entity.evidence},
            {"first.pdf", "second.pdf"},
        )
        self.assertGreater(
            min(item.resolution_confidence for item in entity.evidence),
            0.92,
        )

    def test_graph_retrieval_returns_related_entities_and_relationship_evidence(self):
        page = ExtractedPage(
            filename="project.pdf",
            page_number=4,
            text="Project Atlas uses Hugging Face.",
        )
        self._save_document("doc-3", "project.pdf", page)

        result = self.graph.retrieve("Hugging Face", ["doc-3"])

        self.assertIn("Project Atlas", result.related_terms)
        self.assertTrue(
            any(
                relationship.predicate == "uses"
                and relationship.source_name == "Project Atlas"
                and relationship.target_name == "Hugging Face"
                and relationship.evidence[0].page_number == 4
                for relationship in result.relationships
            )
        )

    def test_document_filter_does_not_leak_graph_entities(self):
        self._save_document(
            "doc-a",
            "a.pdf",
            ExtractedPage(filename="a.pdf", page_number=1, text="Python is useful."),
        )
        self._save_document(
            "doc-b",
            "b.pdf",
            ExtractedPage(filename="b.pdf", page_number=1, text="FAISS is useful."),
        )

        graph = self.graph.get_graph(document_ids=["doc-a"])

        self.assertTrue(graph.entities)
        self.assertTrue(
            all(
                evidence.document_id == "doc-a"
                for entity in graph.entities
                for evidence in entity.evidence
            )
        )
        self.assertFalse(any(entity.name == "FAISS" for entity in graph.entities))

    def test_existing_ready_documents_are_backfilled_once(self):
        page = ExtractedPage(
            filename="legacy.pdf",
            page_number=1,
            text="Project Atlas uses Python.",
        )
        self._create_unindexed_document("legacy-doc", "legacy.pdf", page)

        self.graph.index_existing_documents()
        self.graph.index_existing_documents()
        snapshot = self.graph.get_graph(document_ids=["legacy-doc"])

        self.assertIn("Project Atlas", {entity.name for entity in snapshot.entities})
        project = next(entity for entity in snapshot.entities if entity.name == "Project Atlas")
        self.assertEqual(len(project.evidence), 1)

    def test_graph_expansion_supplements_existing_hybrid_retrieval(self):
        base_chunk = self._retrieved_chunk(
            "base",
            "Hugging Face model tooling is discussed in the source.",
        )
        graph_chunk = self._retrieved_chunk(
            "graph",
            "Project Atlas uses Hugging Face for document analysis.",
        )

        class FakeRetriever:
            top_k = 3

            def __init__(self):
                self.queries = []

            def retrieve(self, query, *_args, **_kwargs):
                self.queries.append(query)
                return [graph_chunk] if "Project Atlas" in query else [base_chunk]

        class FakeKnowledgeGraph:
            @staticmethod
            def related_terms(_query, _document_ids, **_kwargs):
                return ["Hugging Face", "Project Atlas"]

        retriever = FakeRetriever()
        chat = ChatService(
            conversations=None,
            retriever=retriever,
            context_assembler=ContextAssembler(),
            generator=None,
            citation_generator=CitationGenerator(),
            grounding_checker=GroundingChecker(),
            context_max_chars=1000,
            knowledge_graph=FakeKnowledgeGraph(),
        )

        evidence = chat.retrieve_evidence(
            "Hugging Face",
            ["doc-1"],
            top_k=3,
        )

        self.assertEqual(len(retriever.queries), 2)
        self.assertEqual({chunk.chunk_id for chunk in evidence}, {"base", "graph"})

    @staticmethod
    def _retrieved_chunk(chunk_id, text):
        return RetrievedChunk(
            chunk_id=chunk_id,
            document_id="doc-1",
            filename="research.pdf",
            page_number=1,
            text=text,
            score=0.9,
            semantic_score=0.8,
        )

    def _save_document(self, document_id, filename, page):
        now = datetime.now(timezone.utc)
        self.database.create_document(
            DocumentRecord(
                id=document_id,
                filename=filename,
                content_type="application/pdf",
                byte_size=10,
                sha256=document_id,
                status=DocumentStatus.PENDING,
                created_at=now,
                updated_at=now,
            )
        )
        page.document_id = document_id
        extraction = self.extractor.extract(document_id, [page], filename)
        text = page.text
        self.database.save_processed_document(
            document_id,
            [page],
            [
                ChunkData(
                    id=f"chunk-{document_id}",
                    embedding_id=f"chunk-{document_id}",
                    document_id=document_id,
                    filename=filename,
                    page_number=page.page_number,
                    page_start=page.page_number,
                    page_end=page.page_number,
                    start_char=0,
                    end_char=len(text),
                    text=text,
                    embedding=[1.0, 0.0],
                )
            ],
            classification="report",
            knowledge_graph=extraction,
        )

    def _create_unindexed_document(self, document_id, filename, page):
        now = datetime.now(timezone.utc)
        self.database.create_document(
            DocumentRecord(
                id=document_id,
                filename=filename,
                content_type="application/pdf",
                byte_size=10,
                sha256=document_id,
                status=DocumentStatus.PENDING,
                created_at=now,
                updated_at=now,
            )
        )
        page.document_id = document_id
        self.database.save_processed_document(
            document_id,
            [page],
            [
                ChunkData(
                    id=f"chunk-{document_id}",
                    embedding_id=f"chunk-{document_id}",
                    document_id=document_id,
                    filename=filename,
                    page_number=page.page_number,
                    page_start=page.page_number,
                    page_end=page.page_number,
                    start_char=0,
                    end_char=len(page.text),
                    text=page.text,
                    embedding=[1.0, 0.0],
                )
            ],
            classification="report",
        )


if __name__ == "__main__":
    unittest.main()

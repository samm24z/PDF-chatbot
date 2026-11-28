import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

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
    QuizAttemptRequest,
    ResearchMode,
    ResearchModeRequest,
    RetrievedChunk,
)
from evidence_ai.services.chat import ChatService
from evidence_ai.services.conversations import ConversationManager
from evidence_ai.services.research_modes import ResearchModeService


class FakeRetriever:
    top_k = 5

    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, _query, document_ids=None, **_filters):
        if document_ids is None:
            return self.chunks
        allowed = set(document_ids)
        return [chunk for chunk in self.chunks if chunk.document_id in allowed]


class FakeGenerator:
    def generate(self, prompt, **_kwargs):
        if "Markdown comparison table" in prompt:
            return (
                "| Dimension | First report | Second report | Cross-document notes |\n"
                "| --- | --- | --- | --- |\n"
                "| Key arguments | Revenue increased by 15 percent [S1] | "
                "Revenue increased by 15 percent [S2] | "
                "Not found in retrieved evidence |"
            )
        return "Revenue increased by 15 percent in the reviewed period. [S1]"


class StudyGenerator:
    def generate(self, _prompt, **_kwargs):
        return json.dumps(
            {
                "flashcards": [
                    {
                        "id": "flash-1",
                        "question": "What happened to revenue?",
                        "answer": "Revenue increased by 15 percent.",
                        "source_ids": ["S1"],
                    }
                ],
                "quiz_questions": [
                    {
                        "id": "quiz-1",
                        "question": "How did revenue change?",
                        "options": {
                            "A": "It increased by 15 percent.",
                            "B": "It decreased by 15 percent.",
                            "C": "It remained unchanged.",
                        },
                        "correct_option": "A",
                        "explanation": (
                            "Revenue increased by 15 percent in the reviewed period."
                        ),
                        "source_ids": ["S1"],
                    }
                ],
                "short_answer_questions": [],
                "long_answer_questions": [],
                "important_topics": [],
                "revision_notes": [],
                "glossary": [],
                "chapter_summaries": [],
            }
        )


class ResearchModeTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = SQLiteDatabase(
            Settings(data_dir=Path(self.temp_dir.name)).database_path
        )
        self.documents = {}
        self.chunks = []
        for document_id, filename, text in (
            (
                "doc-a",
                "first-report.pdf",
                "Revenue increased by 15 percent in the reviewed period.",
            ),
            (
                "doc-b",
                "second-report.pdf",
                "Revenue increased by 15 percent in the reviewed period.",
            ),
        ):
            now = datetime.now(timezone.utc)
            document = DocumentRecord(
                id=document_id,
                filename=filename,
                content_type="application/pdf",
                byte_size=10,
                sha256=document_id,
                status=DocumentStatus.READY,
                page_count=1,
                created_at=now,
                updated_at=now,
            )
            self.database.create_document(document)
            chunk = RetrievedChunk(
                chunk_id=f"chunk-{document_id}",
                document_id=document_id,
                filename=filename,
                page_number=1,
                page_start=1,
                page_end=1,
                section="Results",
                text=text,
                score=0.9,
                semantic_score=0.9,
                metadata={"document_title": filename},
            )
            self.database.save_processed_document(
                document_id,
                [ExtractedPage(page_number=1, filename=filename, text=text)],
                [
                    ChunkData(
                        id=chunk.chunk_id,
                        embedding_id=chunk.chunk_id,
                        document_id=document_id,
                        filename=filename,
                        page_number=1,
                        page_start=1,
                        page_end=1,
                        start_char=0,
                        end_char=len(text),
                        section="Results",
                        text=text,
                        embedding=[1.0, 0.0],
                        metadata={"document_title": filename},
                    )
                ],
                classification="report",
                metadata={"title": filename},
            )
            self.documents[document_id] = self.database.get_document(document_id)
            self.chunks.append(chunk)
        self.conversations = ConversationManager(self.database)
        self.chat = ChatService(
            conversations=self.conversations,
            retriever=FakeRetriever(self.chunks),
            context_assembler=ContextAssembler(),
            generator=FakeGenerator(),
            citation_generator=CitationGenerator(),
            grounding_checker=GroundingChecker(),
            context_max_chars=12000,
        )
        self.research = ResearchModeService(
            self.conversations,
            self.chat,
            self.database,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_ask_anything_mode_delegates_to_the_existing_chat_pipeline(self):
        response = self.research.run(
            ResearchModeRequest(
                mode=ResearchMode.ASK_ANYTHING,
                question="What happened to revenue?",
                document_ids=["doc-a"],
            )
        )

        self.assertTrue(response.grounded)
        self.assertEqual(response.mode, ResearchMode.ASK_ANYTHING)
        self.assertEqual(
            [message.role for message in self.database.get_messages(response.conversation_id)],
            ["user", "assistant"],
        )

    def test_deep_research_retrieves_for_each_question_and_persists_process(self):
        response = self.research.run(
            ResearchModeRequest(
                mode=ResearchMode.DEEP_RESEARCH,
                question="What happened to revenue?",
                document_ids=["doc-a"],
            )
        )

        self.assertTrue(response.grounded)
        self.assertEqual(len(response.questions_investigated), 4)
        self.assertEqual(response.documents_searched, ["first-report.pdf"])
        self.assertEqual(response.research_steps[-1].status, "completed")
        messages = self.database.get_messages(response.conversation_id)
        self.assertEqual(messages[-1].mode, ResearchMode.DEEP_RESEARCH.value)
        self.assertEqual(
            messages[-1].mode_payload["questions_investigated"],
            response.questions_investigated,
        )

    def test_compare_mode_cites_both_selected_documents(self):
        response = self.research.run(
            ResearchModeRequest(
                mode=ResearchMode.COMPARE_DOCUMENTS,
                question="Compare the key arguments.",
                document_ids=["doc-a", "doc-b"],
            )
        )

        self.assertTrue(response.grounded)
        self.assertEqual(
            {citation.document_id for citation in response.citations},
            {"doc-a", "doc-b"},
        )
        self.assertIn("| Dimension |", response.answer)

    def test_executive_brief_and_simple_explanation_use_grounded_generation(self):
        for mode in (
            ResearchMode.EXECUTIVE_BRIEF,
            ResearchMode.EXPLAIN_SIMPLY,
        ):
            with self.subTest(mode=mode):
                response = self.research.run(
                    ResearchModeRequest(
                        mode=mode,
                        question="Explain the revenue result.",
                        document_ids=["doc-a"],
                    )
                )
                self.assertTrue(response.grounded)
                self.assertTrue(response.citations)
                self.assertEqual(response.mode, mode)

    def test_data_extraction_returns_cited_rows_and_csv(self):
        source_text = (
            "Author: Ada Lovelace. Payment of $250.00 is due by 2025-01-30. "
            "The supplier must submit a report."
        )
        chunk = self.chunks[0].model_copy(update={"text": source_text})
        self.chat.retriever = FakeRetriever([chunk])

        response = self.research.run(
            ResearchModeRequest(
                mode=ResearchMode.DATA_EXTRACTION,
                question="Extract all dates, deadlines, names, requirements and amounts.",
                document_ids=["doc-a"],
            )
        )

        categories = {item.category for item in response.extracted_items}
        self.assertTrue({"name", "deadline", "amount", "requirement"} <= categories)
        self.assertTrue(response.grounded)
        csv_text = self.research.extraction_csv(
            [item.model_dump() for item in response.extracted_items],
            [citation.model_dump() for citation in response.citations],
        )
        self.assertIn("Ada Lovelace", csv_text)
        self.assertIn("2025-01-30", csv_text)
        self.assertIn("first-report.pdf", csv_text)

    def test_study_quiz_attempts_are_saved_and_scored_server_side(self):
        self.chat.generator = StudyGenerator()

        response = self.research.run(
            ResearchModeRequest(
                mode=ResearchMode.STUDY_MODE,
                question="Create study material about revenue.",
                document_ids=["doc-a"],
            )
        )
        message = self.database.get_messages(response.conversation_id)[-1]
        self.assertIsNotNone(response.study_pack)
        self.assertEqual(len(response.study_pack.quiz_questions), 1)

        attempt = self.research.record_quiz_attempt(
            message.id,
            QuizAttemptRequest(question_id="quiz-1", selected_option="B"),
        )

        self.assertFalse(attempt.correct)
        self.assertEqual(attempt.correct_option, "A")
        self.assertEqual(self.database.get_quiz_summary(message.id)["attempt_count"], 1)
        self.assertEqual(
            self.database.get_quiz_attempts(message.id)["quiz-1"]["selected_option"],
            "B",
        )


if __name__ == "__main__":
    unittest.main()

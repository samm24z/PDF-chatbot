import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from evidence_ai.components.consistency import ConsistencyAnalyzer
from evidence_ai.config import Settings
from evidence_ai.database import SQLiteDatabase
from evidence_ai.errors import DocumentNotFoundError
from evidence_ai.schemas import (
    ConsistencyAnalysisRequest,
    DocumentRecord,
    DocumentStatus,
    ExtractedPage,
)
from evidence_ai.services.consistency import ConsistencyAnalysisService


class ConsistencyAnalyzerTests(unittest.TestCase):
    def setUp(self):
        self.analyzer = ConsistencyAnalyzer()

    def test_detects_value_conflicts_with_citations_and_context(self):
        first = _document("doc-a", "plan-a.pdf")
        second = _document("doc-b", "plan-b.pdf")
        pages = {
            "doc-a": [
                _page(
                    "doc-a",
                    "plan-a.pdf",
                    2,
                    "The annual program budget is $10 million for Region A. "
                    "The completion rate was 70% for Region A in 2024.",
                )
            ],
            "doc-b": [
                _page(
                    "doc-b",
                    "plan-b.pdf",
                    5,
                    "The annual program budget is $12 million for Region A. "
                    "The completion rate was 80% for Region B in 2024.",
                )
            ],
        }

        contradictions, outdated, _, _ = self.analyzer.analyze(
            [first, second], pages
        )

        self.assertEqual(len(contradictions), 1)
        finding = contradictions[0]
        self.assertEqual(finding.contradiction_type, "financial_figure")
        self.assertIn("$10 million", finding.statement_a.text)
        self.assertIn("$12 million", finding.statement_b.text)
        self.assertEqual(finding.statement_a.citation.page_number, 2)
        self.assertEqual(finding.statement_b.citation.page_number, 5)
        self.assertEqual(finding.statement_a.citation.document_id, "doc-a")
        self.assertEqual(outdated, [])

    def test_does_not_merge_statements_with_different_context(self):
        first = _document("doc-a", "region-a.pdf")
        second = _document("doc-b", "region-b.pdf")
        pages = {
            "doc-a": [
                _page(
                    "doc-a",
                    "region-a.pdf",
                    1,
                    "The completion rate was 70% for Region A in 2024.",
                )
            ],
            "doc-b": [
                _page(
                    "doc-b",
                    "region-b.pdf",
                    1,
                    "The completion rate was 80% for Region B in 2024.",
                )
            ],
        }

        contradictions, outdated, _, _ = self.analyzer.analyze(
            [first, second], pages
        )

        self.assertEqual(contradictions, [])
        self.assertEqual(outdated, [])

    def test_orders_versioned_updates_without_declaring_old_document_obsolete(self):
        old = _document(
            "old",
            "plan-v1.pdf",
            {"date": "2024-01-15", "version": "1.0"},
        )
        new = _document(
            "new",
            "plan-updated-v2.pdf",
            {"date": "2025-01-15", "version": "2.0"},
        )
        pages = {
            "old": [
                _page("old", "plan-v1.pdf", 3, "The launch date is March 1, 2025.")
            ],
            "new": [
                _page(
                    "new",
                    "plan-updated-v2.pdf",
                    4,
                    "The launch date is April 1, 2025.",
                )
            ],
        }

        contradictions, outdated, _, summaries = self.analyzer.analyze(
            [old, new], pages
        )

        self.assertEqual(contradictions, [])
        self.assertEqual(len(outdated), 1)
        self.assertEqual(outdated[0].contradiction_type, "date")
        self.assertEqual(outdated[0].statement_a.citation.document_id, "old")
        self.assertEqual(outdated[0].statement_b.citation.document_id, "new")
        self.assertEqual(outdated[0].change_appears_intentional, "likely_intentional")
        self.assertIn("not proof that the older document is obsolete", outdated[0].explanation)
        self.assertEqual(
            {summary.version for summary in summaries},
            {"1.0", "2.0"},
        )

    def test_low_confidence_dates_do_not_order_conflicting_sources(self):
        first = _document(
            "doc-a",
            "first.pdf",
            {"date": "2023", "field_confidence": {"date": 0.4}},
        )
        second = _document(
            "doc-b",
            "second.pdf",
            {"date": "2025", "field_confidence": {"date": 0.4}},
        )
        pages = {
            "doc-a": [
                _page("doc-a", "first.pdf", 1, "The target rate is 70%.")
            ],
            "doc-b": [
                _page("doc-b", "second.pdf", 1, "The target rate is 80%.")
            ],
        }

        contradictions, outdated, _, _ = self.analyzer.analyze(
            [first, second], pages
        )

        self.assertEqual(len(contradictions), 1)
        self.assertEqual(outdated, [])

    def test_detects_name_and_requirement_conflicts(self):
        first = _document("doc-a", "first.pdf")
        second = _document("doc-b", "second.pdf")
        pages = {
            "doc-a": [
                _page(
                    "doc-a",
                    "first.pdf",
                    1,
                    "The project lead is Alice Smith. Staff must submit the report.",
                )
            ],
            "doc-b": [
                _page(
                    "doc-b",
                    "second.pdf",
                    1,
                    "The project lead is Bob Jones. Staff must not submit the report.",
                )
            ],
        }

        contradictions, _, _, _ = self.analyzer.analyze([first, second], pages)

        self.assertEqual(
            {finding.contradiction_type for finding in contradictions},
            {"name", "requirement"},
        )
        self.assertTrue(
            all(
                finding.statement_a.citation.excerpt
                and finding.statement_b.citation.excerpt
                for finding in contradictions
            )
        )

    def test_detects_definition_and_policy_statement_differences(self):
        first = _document("doc-a", "policy-a.pdf")
        second = _document("doc-b", "policy-b.pdf")
        pages = {
            "doc-a": [
                _page(
                    "doc-a",
                    "policy-a.pdf",
                    1,
                    "Data residency means storage within the EU. "
                    "The access policy requires encryption at rest.",
                )
            ],
            "doc-b": [
                _page(
                    "doc-b",
                    "policy-b.pdf",
                    1,
                    "Data residency means storage within the US. "
                    "The access policy prohibits encryption at rest.",
                )
            ],
        }

        contradictions, _, _, _ = self.analyzer.analyze([first, second], pages)

        self.assertEqual(
            {finding.contradiction_type for finding in contradictions},
            {"definition", "policy"},
        )

    def test_reports_explicit_and_question_specific_information_gaps_with_sources(self):
        document = _document("doc-a", "plan.pdf")
        pages = {
            "doc-a": [
                _page(
                    "doc-a",
                    "plan.pdf",
                    7,
                    "The approval owner is TBD. "
                    "Which team is accountable for the launch?",
                )
            ]
        }

        _, _, missing, _ = self.analyzer.analyze(
            [document],
            pages,
            "Which acceptance requirements are missing?",
        )

        self.assertGreaterEqual(len(missing), 2)
        self.assertTrue(
            all(gap.citations and gap.citations[0].page_number == 7 for gap in missing)
        )
        self.assertTrue(
            any(gap.gap_type == "documentation_gap" for gap in missing)
        )
        self.assertTrue(
            any(gap.gap_type == "unanswered_question" for gap in missing)
        )
        self.assertTrue(
            any(gap.gap_type == "missing_requirement" for gap in missing)
        )

    def test_merges_repeated_gap_markers_and_keeps_each_source_citation(self):
        first = _document("doc-a", "plan-a.pdf")
        second = _document("doc-b", "plan-b.pdf")
        pages = {
            "doc-a": [
                _page("doc-a", "plan-a.pdf", 1, "The data owner is TBD.")
            ],
            "doc-b": [
                _page("doc-b", "plan-b.pdf", 3, "The data owner is TBD.")
            ],
        }

        _, _, missing, _ = self.analyzer.analyze([first, second], pages)

        self.assertEqual(len(missing), 1)
        self.assertEqual(
            {citation.document_id for citation in missing[0].citations},
            {"doc-a", "doc-b"},
        )


class ConsistencyServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = SQLiteDatabase(
            Settings(data_dir=Path(self.temp_dir.name)).database_path
        )
        self.service = ConsistencyAnalysisService(self.database)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_rejects_unknown_documents(self):
        with self.assertRaises(DocumentNotFoundError):
            self.service.analyze(
                ConsistencyAnalysisRequest(document_ids=["missing"])
            )

    def test_rejects_documents_that_are_not_ready(self):
        self.database.create_document(_document("pending", "pending.pdf", status=DocumentStatus.PENDING))

        with self.assertRaisesRegex(ValueError, "not ready"):
            self.service.analyze(
                ConsistencyAnalysisRequest(document_ids=["pending"])
            )


def _document(
    document_id: str,
    filename: str,
    metadata: dict | None = None,
    status: DocumentStatus = DocumentStatus.READY,
) -> DocumentRecord:
    now = datetime.now(timezone.utc)
    return DocumentRecord(
        id=document_id,
        filename=filename,
        content_type="application/pdf",
        byte_size=100,
        sha256=f"hash-{document_id}",
        status=status,
        page_count=1,
        extracted_metadata=metadata or {},
        created_at=now,
        updated_at=now,
    )


def _page(
    document_id: str,
    filename: str,
    page_number: int,
    text: str,
) -> ExtractedPage:
    return ExtractedPage(
        document_id=document_id,
        filename=filename,
        page_number=page_number,
        text=text,
    )


if __name__ == "__main__":
    unittest.main()

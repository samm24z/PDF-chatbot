import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from evidence_ai.components.citations import CitationGenerator
from evidence_ai.components.citation_validation import CitationValidator
from evidence_ai.components.context_assembly import ContextAssembler
from evidence_ai.components.classification import DocumentClassifier
from evidence_ai.components.evidence_selection import EvidenceSelector
from evidence_ai.components.grounding import GroundingChecker
from evidence_ai.components.layout_detection import PageLayoutDetector
from evidence_ai.components.metadata_extraction import DocumentMetadataExtractor
from evidence_ai.components.pdf_extraction import PyMuPDFExtractor
from evidence_ai.components.chunking import TextChunker
from evidence_ai.components.query_understanding import QueryUnderstandingService
from evidence_ai.schemas import ExtractedPage, RetrievedChunk


class FakePdfDocument:
    def __init__(self, pages):
        self.pages = pages
        self.closed = False

    def __iter__(self):
        return iter(self.pages)

    def __len__(self):
        return len(self.pages)

    def close(self):
        self.closed = True


class FakeOCR:
    def __init__(self, text):
        self.text = text
        self.called = 0

    def extract_page(self, page):
        self.called += 1
        return self.text


class PdfExtractionTests(unittest.TestCase):
    def _pymupdf_module(self, document):
        module = ModuleType("pymupdf")
        module.open = lambda stream, filetype: document
        return module

    def test_extracts_page_text_and_closes_pdf(self):
        document = FakePdfDocument(
            [SimpleNamespace(get_text=lambda mode: "First page text.")]
        )
        with patch.dict(sys.modules, {"pymupdf": self._pymupdf_module(document)}):
            pages = PyMuPDFExtractor().extract(b"%PDF-1.7")

        self.assertEqual([(page.page_number, page.text) for page in pages], [(1, "First page text.")])
        self.assertTrue(document.closed)

    def test_ocr_fills_pages_without_extractable_text(self):
        document = FakePdfDocument(
            [
                SimpleNamespace(
                    get_text=lambda mode: "",
                    get_images=lambda full: [object()],
                )
            ]
        )
        ocr = FakeOCR("Recognized scanned text.")
        with patch.dict(sys.modules, {"pymupdf": self._pymupdf_module(document)}):
            pages = PyMuPDFExtractor(ocr=ocr, ocr_enabled=True).extract(b"%PDF-1.7")

        self.assertEqual(pages[0].text, "Recognized scanned text.")
        self.assertEqual(ocr.called, 1)
        self.assertTrue(pages[0].is_scanned)
        self.assertEqual(pages[0].ocr_status, "completed")

    def test_ocr_is_not_triggered_for_text_pages_or_image_free_blank_pages(self):
        pages = [
            SimpleNamespace(
                get_text=lambda mode: (
                    "This page contains enough existing text to avoid triggering "
                    "OCR despite containing an embedded image."
                ),
                get_images=lambda full: [object()],
            ),
            SimpleNamespace(
                get_text=lambda mode: "",
                get_images=lambda full: [],
            ),
            SimpleNamespace(
                get_text=lambda mode: "Short page text.",
                get_images=lambda full: [(1,)],
                get_image_rects=lambda xref: [
                    SimpleNamespace(width=10, height=10)
                ],
                rect=SimpleNamespace(width=100, height=100),
            ),
        ]
        ocr = FakeOCR("should not be used")
        document = FakePdfDocument(pages)
        with patch.dict(sys.modules, {"pymupdf": self._pymupdf_module(document)}):
            extracted = PyMuPDFExtractor(ocr=ocr, ocr_enabled=True).extract(
                b"%PDF-1.7"
            )

        self.assertEqual(ocr.called, 0)
        self.assertTrue(extracted[1].is_empty)
        self.assertFalse(extracted[2].is_scanned)


class DocumentUnderstandingTests(unittest.TestCase):
    def test_repeated_headers_and_footers_are_removed_and_lists_detected(self):
        pages = [
            ExtractedPage(
                page_number=1,
                text="ACME REPORT\nOverview\n\nBody paragraph.\n\n- First action\nPage 1",
                page_metadata={"top_lines": ["ACME REPORT"], "bottom_lines": ["Page 1"]},
            ),
            ExtractedPage(
                page_number=2,
                text="ACME REPORT\nResults\n\nSecond body paragraph.\n\n1. Second action\nPage 2",
                page_metadata={"top_lines": ["ACME REPORT"], "bottom_lines": ["Page 2"]},
            ),
        ]

        processed = PageLayoutDetector().process(pages)

        self.assertNotIn("ACME REPORT", processed[0].text)
        self.assertNotIn("Page 2", processed[1].text)
        self.assertEqual(processed[0].lists, ["- First action"])
        self.assertIn("Overview", processed[0].headings)

    def test_classification_metadata_and_semantic_chunk_provenance(self):
        page1 = ExtractedPage(
            page_number=1,
            text="Invoice Number: 1042\nAmount Due: $250.00\n\nPayment terms are net thirty days.",
            filename="invoice.pdf",
            headings=["Invoice"],
            paragraphs=[
                "Invoice Number: 1042",
                "Amount Due: $250.00",
                "Payment terms are net thirty days.",
            ],
        )
        page2 = ExtractedPage(
            page_number=2,
            text="Organization: Acme Corporation\n\nDue date: 2025-01-30",
            filename="invoice.pdf",
            paragraphs=["Organization: Acme Corporation", "Due date: 2025-01-30"],
        )

        classification = DocumentClassifier().classify(
            page1.text + "\n" + page2.text
        )
        metadata = DocumentMetadataExtractor().extract(
            [page1, page2],
            {"title": "Invoice 1042"},
        )
        chunks = TextChunker(
            chunk_size=1000,
            chunk_overlap=20,
            semantic_similarity=lambda left, right: 0.0,
        ).split(
            "doc-1",
            [page1, page2],
            filename="invoice.pdf",
            document_type=classification.document_type,
        )

        self.assertEqual(classification.document_type, "invoice")
        self.assertGreater(classification.confidence, 0)
        self.assertEqual(metadata.title, "Invoice 1042")
        self.assertEqual(metadata.organization, "Acme Corporation")
        self.assertEqual(metadata.date, "2025-01-30")
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(chunk.embedding_id == chunk.id for chunk in chunks))
        self.assertTrue(all(chunk.filename == "invoice.pdf" for chunk in chunks))
        self.assertTrue(
            all(chunk.page_start <= chunk.page_end for chunk in chunks)
        )
        aliased = chunks[0].model_dump(by_alias=True)
        self.assertIn("chunk_id", aliased)
        self.assertIn("chunk_text", aliased)

        spanning = TextChunker(
            chunk_size=1000,
            chunk_overlap=20,
            semantic_similarity=lambda left, right: 1.0,
        ).split(
            "doc-2",
            [
                ExtractedPage(
                    page_number=1,
                    text="First page content about evidence.",
                    section_heading="Overview",
                    paragraphs=["First page content about evidence."],
                ),
                ExtractedPage(
                    page_number=2,
                    text="Second page content about evidence.",
                    section_heading="Overview",
                    paragraphs=["Second page content about evidence."],
                ),
            ],
            filename="report.pdf",
        )
        self.assertEqual(len(spanning), 2)
        self.assertEqual(
            [(chunk.page_start, chunk.page_end) for chunk in spanning],
            [(1, 1), (2, 2)],
        )


class EvidenceComponentTests(unittest.TestCase):
    def test_removes_citations_not_present_in_retrieved_sources(self):
        source = RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            filename="report.pdf",
            page_number=1,
            text="Revenue increased during the reviewed period.",
            score=1.0,
        )

        answer = CitationGenerator().sanitize_answer(
            "Revenue increased [S1]. Unsupported claim [S99].",
            {"S1": source},
        )

        self.assertIn("[S1]", answer)
        self.assertNotIn("[S99]", answer)

    def test_context_limit_matches_text_used_for_grounding(self):
        chunk = RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            filename="report.pdf",
            page_number=1,
            text="Revenue increased during the reviewed period. " * 10,
            score=1.0,
        )

        context, sources = ContextAssembler().assemble([chunk], max_chars=70)
        included_chunk = sources["S1"]

        self.assertLessEqual(len(context), 70)
        self.assertIn(included_chunk.text, context)
        self.assertFalse(
            GroundingChecker().is_grounded(
                "The company acquired three new factories.", [included_chunk]
            )
        )

    def test_follow_up_rewrite_uses_prior_question_not_prior_answer(self):
        understanding = QueryUnderstandingService().understand(
            "What were its risks?",
            "Summarize the 2024 project findings.",
        )

        self.assertTrue(understanding.rewritten)
        self.assertEqual(understanding.intent, "follow_up")
        self.assertIn("2024 project findings", understanding.retrieval_query)
        self.assertIn("its risks", understanding.retrieval_query)

    def test_evidence_selector_does_not_trust_initial_retrieval_order(self):
        irrelevant = RetrievedChunk(
            chunk_id="irrelevant",
            document_id="doc-1",
            filename="report.pdf",
            page_number=1,
            text="The unrelated appendix contains regional office addresses.",
            score=0.99,
            semantic_score=0.04,
        )
        relevant = RetrievedChunk(
            chunk_id="relevant",
            document_id="doc-1",
            filename="report.pdf",
            page_number=8,
            text="Revenue increased by 15 percent during the reporting period.",
            score=0.02,
            semantic_score=0.72,
        )

        selected = EvidenceSelector(minimum_relevance=0.12).select(
            "What happened to revenue?",
            [irrelevant, relevant],
            limit=3,
        )

        self.assertEqual([chunk.chunk_id for chunk in selected], ["relevant"])
        self.assertGreaterEqual(selected[0].relevance_score, 0.7)

    def test_citation_validation_rejects_uncited_and_unsupported_claims(self):
        source = RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            filename="report.pdf",
            page_number=8,
            text="Revenue increased by 15 percent during the reporting period.",
            score=0.03,
            relevance_score=0.9,
        )
        validator = CitationValidator(GroundingChecker())

        valid = validator.validate(
            "Explicitly stated facts:\nRevenue increased by 15 percent during the reporting period. [S1]",
            {"S1": source},
        )
        unsupported = validator.validate(
            "The company closed three offices. [S1]",
            {"S1": source},
        )
        invalid = validator.validate(
            "Revenue increased by 15 percent during the reporting period. [S9]",
            {"S1": source},
        )

        self.assertTrue(valid.grounded)
        self.assertEqual(valid.used_source_ids, ["S1"])
        self.assertFalse(unsupported.grounded)
        self.assertFalse(invalid.grounded)
        self.assertEqual(invalid.invalid_citations, ["S9"])

    def test_model_page_and_filename_references_are_not_trusted(self):
        source = RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            filename="report.pdf",
            page_number=8,
            text="Revenue increased by 15 percent during the reporting period.",
            score=0.03,
            relevance_score=0.9,
        )

        result = CitationValidator(GroundingChecker()).validate(
            "Revenue increased by 15 percent during the reporting period, as stated on page 99 in invented.pdf. [S1]",
            {"S1": source},
        )

        self.assertNotIn("page 99", result.sanitized_answer.casefold())
        self.assertNotIn("invented.pdf", result.sanitized_answer.casefold())
        self.assertTrue(result.grounded)


if __name__ == "__main__":
    unittest.main()

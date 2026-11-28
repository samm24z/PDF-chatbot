import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from evidence_ai.components.citation_validation import CitationValidator
from evidence_ai.components.citations import CitationGenerator
from evidence_ai.components.context_assembly import ContextAssembler
from evidence_ai.components.evaluation import retrieval_metrics, token_f1
from evidence_ai.components.grounding import GroundingChecker
from evidence_ai.database import SQLiteDatabase
from evidence_ai.schemas import (
    DocumentStatus,
    EvaluationCase,
    EvaluationDataset,
    EvaluationRunRequest,
    EvaluationSource,
    GroundedAnswer,
    RetrievedChunk,
)
from evidence_ai.services.evaluation import ABSTENTION, EvaluationService


def _chunk(
    chunk_id: str = "chunk-1",
    text: str = "The Operations team owns launch readiness.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        filename="Plan v1.pdf",
        page_number=1,
        page_start=1,
        page_end=1,
        text=text,
        score=0.8,
        relevance_score=0.9,
    )


class FakeDatabase:
    def __init__(self):
        self.documents = [
            SimpleNamespace(
                id="doc-1",
                filename="Plan v1.pdf",
                status=DocumentStatus.READY,
            )
        ]
        self.chunks = [_chunk()]
        self.runs = {}

    def list_documents(self):
        return self.documents

    def list_chunk_ids(self, document_ids):
        return [
            chunk.chunk_id
            for chunk in self.chunks
            if chunk.document_id in document_ids
        ]

    def get_chunks_by_ids(self, chunk_ids):
        return [chunk for chunk in self.chunks if chunk.chunk_id in chunk_ids]

    def save_evaluation_run(self, run):
        self.runs[run.run_id] = run

    def get_evaluation_run(self, run_id):
        return self.runs.get(run_id)

    def list_evaluation_runs(self, limit=50):
        return list(self.runs.values())[:limit]


class FakeChat:
    def __init__(self, chunks):
        self.chunks = chunks
        self.retriever = SimpleNamespace(
            reranking_enabled=False,
            top_k=3,
            similarity_threshold=0.15,
            rrf_constant=60,
            semantic_enabled=True,
            keyword_enabled=True,
        )
        self.context_assembler = ContextAssembler()
        self.citation_generator = CitationGenerator()
        self.citation_validator = CitationValidator(GroundingChecker(0.2))

    def retrieve_evidence(self, question, document_ids, **_kwargs):
        if "satisfaction" in question.casefold():
            return []
        return self.chunks[:3]

    def generate_from_evidence(self, question, chunks):
        if not chunks:
            return (
                GroundedAnswer(
                    answer=ABSTENTION,
                    grounded=False,
                    confidence_label="low",
                    evidence_coverage="none",
                ),
                {},
            )
        _, sources = self.context_assembler.assemble(chunks, 5000)
        answer = "The Operations team owns launch readiness. [S1]"
        assessment = self.citation_validator.validate(answer, sources)
        citations = self.citation_generator.generate(
            sources,
            assessment.used_source_ids,
            assessment.supporting_terms,
        )
        return (
            GroundedAnswer(
                answer=assessment.sanitized_answer,
                citations=citations,
                grounded=assessment.grounded,
                confidence_label="high" if assessment.grounded else "low",
                evidence_coverage=assessment.evidence_coverage,
            ),
            sources,
        )


class UnsupportedFakeChat(FakeChat):
    def generate_from_evidence(self, question, chunks):
        _, sources = self.context_assembler.assemble(chunks, 5000)
        citation = self.citation_generator.generate(sources)[0].model_copy(
            update={"page_number": 2}
        )
        return (
            GroundedAnswer(
                answer="The payment deadline is 90 days. [S1]",
                citations=[citation],
                grounded=False,
                confidence_label="low",
                evidence_coverage="none",
            ),
            sources,
        )


def _settings():
    return SimpleNamespace(
        embedding_model="local-embedder",
        generation_model="local-generator",
        chunk_size=800,
        chunk_overlap=100,
        evidence_minimum_relevance=0.1,
        grounding_minimum_overlap=0.2,
        context_max_chars=10000,
    )


class EvaluationComponentTests(unittest.TestCase):
    def test_example_dataset_covers_all_required_categories(self):
        dataset_path = (
            Path(__file__).resolve().parents[1]
            / "evaluation"
            / "example_dataset.json"
        )
        dataset = EvaluationDataset.model_validate_json(
            dataset_path.read_text(encoding="utf-8")
        )

        self.assertEqual(len(dataset.cases), 7)
        self.assertEqual(
            {case.category for case in dataset.cases},
            {
                "fact_retrieval",
                "multi_hop_reasoning",
                "summarization",
                "comparison",
                "numeric_questions",
                "insufficient_evidence",
                "contradiction_detection",
            },
        )
        self.assertTrue(
            all(
                source.page is not None
                for case in dataset.cases
                for source in case.expected_sources
            )
        )

    def test_reference_metrics_use_the_requested_k(self):
        metrics = retrieval_metrics(
            ["irrelevant", "expected", "other"],
            {"expected", "another-expected"},
            2,
        )

        self.assertEqual(metrics["recall_at_k"], 0.5)
        self.assertEqual(metrics["precision_at_k"], 0.5)
        self.assertEqual(metrics["mean_reciprocal_rank"], 0.5)
        self.assertEqual(metrics["hit_rate_at_k"], 1.0)

    def test_retrieval_metrics_are_not_fabricated_without_ground_truth(self):
        metrics = retrieval_metrics(["chunk-1"], set(), 5)

        self.assertIsNone(metrics["recall_at_k"])
        self.assertIsNone(metrics["precision_at_k"])
        self.assertIsNone(metrics["mean_reciprocal_rank"])
        self.assertIsNone(metrics["hit_rate_at_k"])

    def test_answer_overlap_metric_is_bounded_and_case_insensitive(self):
        self.assertEqual(
            token_f1("Operations owns launch readiness", "operations owns launch readiness"),
            1.0,
        )
        self.assertLess(
            token_f1("The launch is ready", "The launch is delayed"),
            1.0,
        )


class EvaluationServiceTests(unittest.TestCase):
    def setUp(self):
        self.database = FakeDatabase()
        self.chat = FakeChat(self.database.chunks)
        self.service = EvaluationService(self.database, self.chat, _settings())

    def test_run_measures_retrieval_answer_grounding_and_persists_results(self):
        dataset = EvaluationDataset(
            name="focused test",
            cases=[
                EvaluationCase(
                    id="owner",
                    question="Which team owns launch readiness?",
                    expected_answer="The Operations team owns launch readiness.",
                    expected_sources=[
                        EvaluationSource(
                            document="Plan v1.pdf",
                            page=1,
                            supporting_evidence=[
                                "The Operations team owns launch readiness."
                            ],
                        )
                    ],
                    difficulty="easy",
                    category="fact_retrieval",
                )
            ],
        )

        run = self.service.run(
            EvaluationRunRequest(dataset=dataset, document_ids=["doc-1"], top_k=3)
        )

        result = run.case_results[0]
        self.assertTrue(result.passed)
        self.assertEqual(run.metrics.recall_at_k, 1.0)
        self.assertEqual(run.metrics.precision_at_k, 1 / 3)
        self.assertEqual(run.metrics.mean_reciprocal_rank, 1.0)
        self.assertEqual(run.metrics.faithfulness, 1.0)
        self.assertEqual(run.metrics.citation_accuracy, 1.0)
        self.assertEqual(run.metrics.citation_coverage, 1.0)
        self.assertEqual(run.metrics.unsupported_claims, 0)
        self.assertIsNone(run.token_usage)
        self.assertEqual(self.database.get_evaluation_run(run.run_id), run)
        self.assertEqual(len(self.database.list_evaluation_runs()), 1)

    def test_insufficient_evidence_case_requires_a_real_abstention(self):
        dataset = EvaluationDataset(
            name="abstention test",
            cases=[
                EvaluationCase(
                    id="unknown",
                    question="What is the projected customer satisfaction increase?",
                    expected_answer=ABSTENTION,
                    difficulty="medium",
                    category="insufficient_evidence",
                )
            ],
        )

        run = self.service.run(
            EvaluationRunRequest(dataset=dataset, document_ids=["doc-1"])
        )

        self.assertTrue(run.case_results[0].passed)
        self.assertEqual(run.metrics.answer_relevance, 1.0)
        self.assertEqual(run.metrics.groundedness, 1.0)
        self.assertIsNone(run.metrics.recall_at_k)

    def test_missing_expected_document_is_reported_as_failed_case(self):
        dataset = EvaluationDataset(
            name="missing source test",
            cases=[
                EvaluationCase(
                    id="missing",
                    question="Which team owns launch readiness?",
                    expected_answer="The team is Operations.",
                    expected_sources=[
                        EvaluationSource(document="missing.pdf", page=4)
                    ],
                    difficulty="easy",
                    category="fact_retrieval",
                )
            ],
        )

        run = self.service.run(
            EvaluationRunRequest(dataset=dataset, document_ids=["doc-1"])
        )

        self.assertFalse(run.case_results[0].passed)
        self.assertIn("not selected", run.case_results[0].error)
        self.assertIsNone(run.metrics.recall_at_k)

    def test_unsupported_claim_and_wrong_citation_page_fail_the_case(self):
        self.service.chat = UnsupportedFakeChat(self.database.chunks)
        dataset = EvaluationDataset(
            name="grounding failure",
            cases=[
                EvaluationCase(
                    id="unsupported",
                    question="Which team owns launch readiness?",
                    expected_answer="The Operations team owns launch readiness.",
                    expected_sources=[
                        EvaluationSource(document="Plan v1.pdf", page=1)
                    ],
                    difficulty="easy",
                    category="fact_retrieval",
                )
            ],
        )

        run = self.service.run(
            EvaluationRunRequest(dataset=dataset, document_ids=["doc-1"])
        )

        result = run.case_results[0]
        self.assertFalse(result.passed)
        self.assertEqual(result.metrics.faithfulness, 0.0)
        self.assertEqual(result.metrics.citation_accuracy, 0.0)
        self.assertEqual(result.metrics.unsupported_claims, 1)

    def test_generation_can_be_disabled_for_retrieval_regressions(self):
        dataset = EvaluationDataset(
            name="retrieval only",
            cases=[
                EvaluationCase(
                    id="owner",
                    question="Which team owns launch readiness?",
                    expected_answer="The Operations team owns launch readiness.",
                    expected_sources=[
                        EvaluationSource(document="Plan v1.pdf", page=1)
                    ],
                    difficulty="easy",
                    category="fact_retrieval",
                )
            ],
        )

        run = self.service.run(
            EvaluationRunRequest(
                dataset=dataset,
                document_ids=["doc-1"],
                include_generation=False,
            )
        )

        self.assertTrue(run.case_results[0].passed)
        self.assertIsNone(run.metrics.answer_relevance)
        self.assertIsNone(run.metrics.faithfulness)

    def test_comparison_flags_changed_dataset_and_retrieval_settings(self):
        dataset = EvaluationDataset(
            name="comparison test",
            version="1",
            cases=[
                EvaluationCase(
                    id="owner",
                    question="Which team owns launch readiness?",
                    expected_answer="The Operations team owns launch readiness.",
                    expected_sources=[
                        EvaluationSource(document="Plan v1.pdf", page=1)
                    ],
                    difficulty="easy",
                    category="fact_retrieval",
                )
            ],
        )
        baseline = self.service.run(
            EvaluationRunRequest(dataset=dataset, document_ids=["doc-1"])
        )
        current = self.service.run(
            EvaluationRunRequest(
                dataset=dataset.model_copy(update={"version": "2"}),
                document_ids=["doc-1"],
                top_k=2,
            )
        )

        comparison = self.service.compare_runs(current.run_id, baseline.run_id)

        self.assertIn(
            "Dataset names or versions differ; interpret score deltas cautiously.",
            comparison.comparison_notes,
        )
        self.assertIn(
            "Retrieval, model, or generation settings differ between runs.",
            comparison.comparison_notes,
        )

    def test_sqlite_persists_evaluation_runs(self):
        dataset = EvaluationDataset(
            name="sqlite test",
            cases=[
                EvaluationCase(
                    id="owner",
                    question="Which team owns launch readiness?",
                    expected_answer="The Operations team owns launch readiness.",
                    expected_sources=[
                        EvaluationSource(document="Plan v1.pdf", page=1)
                    ],
                    difficulty="easy",
                    category="fact_retrieval",
                )
            ],
        )
        run = self.service.run(
            EvaluationRunRequest(dataset=dataset, document_ids=["doc-1"])
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            database = SQLiteDatabase(Path(temp_dir) / "evaluation.sqlite3")
            database.save_evaluation_run(run)

            restored = database.get_evaluation_run(run.run_id)
            listed = database.list_evaluation_runs()

        self.assertEqual(restored, run)
        self.assertEqual([item.run_id for item in listed], [run.run_id])


if __name__ == "__main__":
    unittest.main()

import unittest
import tempfile
from datetime import datetime, timezone
from types import SimpleNamespace
from pathlib import Path

from fastapi.testclient import TestClient

from evidence_ai.api.app import create_app
from evidence_ai.config import Settings
from evidence_ai.errors import UploadValidationError
from evidence_ai.errors import StorageError
from evidence_ai.schemas import GraphRetrievalResult, KnowledgeGraphSnapshot
from evidence_ai.schemas import (
    ConsistencyAnalysisResponse,
    ConsistencyDocument,
    EvaluationMetrics,
    EvaluationRun,
    EvaluationRunComparison,
)


class FakeDatabase:
    def health_check(self):
        return None


class FakeDocuments:
    def ingest(self, filename, content, content_type):
        raise UploadValidationError("invalid test upload")

    def get_stored_pdf(self, _document_id):
        return self.path, SimpleNamespace(filename="sample.pdf")


class FakeResearchModes:
    def run(self, _request):
        raise ValueError("the selected document is not ready")

    def record_quiz_attempt(self, _message_id, _request):
        raise ValueError("the selected option is invalid")


class FakeKnowledgeGraph:
    @staticmethod
    def get_graph(**_kwargs):
        return KnowledgeGraphSnapshot()

    @staticmethod
    def retrieve(_query, _document_ids=None, **_kwargs):
        return GraphRetrievalResult(related_terms=["Project Atlas"])


class FakeConsistency:
    def analyze(self, request):
        self.request = request
        return ConsistencyAnalysisResponse(
            documents=[
                ConsistencyDocument(
                    document_id="doc-1",
                    filename="plan.pdf",
                    document_title="Plan",
                )
            ]
        )


class FakeEvaluation:
    def __init__(self):
        self.run_record = EvaluationRun(
            run_id="run-1",
            dataset_name="API test",
            dataset_version="1",
            dataset_fingerprint="fingerprint",
            created_at=datetime.now(timezone.utc),
            document_ids=["doc-1"],
            top_k=5,
            generation_included=False,
            reranking=False,
            metrics=EvaluationMetrics(overall_rag_score=0.5),
            average_retrieval_latency_ms=1.0,
            average_response_latency_ms=1.0,
        )

    def run(self, request):
        self.request = request
        return self.run_record

    def list_runs(self, limit):
        return [self.run_record][:limit]

    def get_run(self, run_id):
        return self.run_record if run_id == self.run_record.run_id else None

    def compare_runs(self, current_id, baseline_id):
        if (
            current_id != self.run_record.run_id
            or baseline_id != self.run_record.run_id
        ):
            raise ValueError("the evaluation run was not found")
        return EvaluationRunComparison(
            current=self.run_record,
            baseline=self.run_record,
            metric_deltas={"overall_rag_score": 0.0},
        )


class ApiTests(unittest.TestCase):
    def test_configured_api_token_protects_routes_but_not_health(self):
        class EmptyDocuments:
            @staticmethod
            def list_documents():
                return []

        settings = Settings(api_access_token="test-access-token-that-is-not-a-real-secret")
        services = SimpleNamespace(
            settings=settings,
            database=FakeDatabase(),
            documents=EmptyDocuments(),
        )
        client = TestClient(create_app(services))

        health = client.get("/health")
        unauthorized = client.get("/documents")
        authorized = client.get(
            "/documents",
            headers={"Authorization": "Bearer test-access-token-that-is-not-a-real-secret"},
        )
        docs = client.get("/docs")

        self.assertEqual(health.status_code, 200)
        self.assertEqual(unauthorized.status_code, 401)
        self.assertEqual(authorized.status_code, 200)
        self.assertEqual(authorized.json(), [])
        self.assertEqual(docs.status_code, 401)

    def test_storage_errors_hide_internal_paths_from_api_responses(self):
        class BrokenDocuments:
            def get_stored_pdf(self, _document_id):
                raise StorageError("Could not read C:\\private\\data.pdf token=secret")

        client = TestClient(
            create_app(SimpleNamespace(documents=BrokenDocuments())),
            raise_server_exceptions=False,
        )
        response = client.get("/documents/doc-id/file")
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "The requested file could not be accessed."})
        self.assertNotIn("secret", response.text)

    def test_health_check_reports_service_readiness(self):
        services = SimpleNamespace(database=FakeDatabase())
        client = TestClient(create_app(services))

        response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "version": "0.1.0"})

    def test_upload_validation_error_is_returned_as_client_error(self):
        services = SimpleNamespace(
            database=FakeDatabase(),
            settings=Settings(max_upload_size_mb=1),
            documents=FakeDocuments(),
        )
        client = TestClient(create_app(services))

        response = client.post(
            "/documents",
            files={"file": ("sample.pdf", b"%PDF-1.7", "application/pdf")},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "invalid test upload")

    def test_document_file_is_served_inline_for_page_citations(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "document.pdf"
            path.write_bytes(b"%PDF-1.7 test")
            documents = FakeDocuments()
            documents.path = path
            services = SimpleNamespace(
                database=FakeDatabase(),
                settings=Settings(max_upload_size_mb=1),
                documents=documents,
            )
            client = TestClient(create_app(services))

            response = client.get("/documents/document-id/file#page=8")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertTrue(response.headers["content-disposition"].startswith("inline"))
        self.assertEqual(response.content, b"%PDF-1.7 test")

    def test_research_mode_validation_errors_are_client_errors(self):
        services = SimpleNamespace(
            database=FakeDatabase(),
            research_modes=FakeResearchModes(),
        )
        client = TestClient(create_app(services))

        response = client.post(
            "/research",
            json={
                "mode": "deep_research",
                "question": "What changed?",
                "document_ids": ["doc-1"],
            },
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], "the selected document is not ready")

    def test_quiz_attempt_validation_errors_are_client_errors(self):
        services = SimpleNamespace(
            database=FakeDatabase(),
            research_modes=FakeResearchModes(),
        )
        client = TestClient(create_app(services))

        response = client.post(
            "/messages/message-1/quiz-attempts",
            json={"question_id": "quiz-1", "selected_option": "Z"},
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], "the selected option is invalid")

    def test_graph_retrieval_route_returns_related_entities(self):
        services = SimpleNamespace(knowledge_graph=FakeKnowledgeGraph())
        client = TestClient(create_app(services))

        response = client.get(
            "/knowledge-graph/retrieve",
            params={"query": "Hugging Face", "document_ids": ["doc-1"]},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["related_terms"], ["Project Atlas"])

    def test_consistency_analysis_route_returns_structured_document_sources(self):
        consistency = FakeConsistency()
        client = TestClient(create_app(SimpleNamespace(consistency=consistency)))

        response = client.post(
            "/consistency/analyze",
            json={
                "document_ids": ["doc-1"],
                "question": "What information is missing?",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["documents"][0]["document_title"],
            "Plan",
        )
        self.assertEqual(consistency.request.document_ids, ["doc-1"])
        self.assertEqual(consistency.request.question, "What information is missing?")

    def test_consistency_analysis_route_rejects_duplicate_document_ids(self):
        client = TestClient(create_app(SimpleNamespace(consistency=FakeConsistency())))

        response = client.post(
            "/consistency/analyze",
            json={"document_ids": ["doc-1", "doc-1"]},
        )

        self.assertEqual(response.status_code, 422)

    def test_evaluation_routes_run_list_fetch_and_compare_persisted_results(self):
        evaluation = FakeEvaluation()
        client = TestClient(create_app(SimpleNamespace(evaluation=evaluation)))
        dataset = {
            "name": "API test",
            "cases": [
                {
                    "id": "fact-1",
                    "question": "What is stated?",
                    "expected_answer": "A stated fact.",
                    "expected_sources": [
                        {"document": "sample.pdf", "page": 1}
                    ],
                    "difficulty": "easy",
                    "category": "fact_retrieval",
                }
            ],
        }

        run_response = client.post(
            "/evaluation/run",
            json={
                "dataset": dataset,
                "document_ids": ["doc-1"],
                "include_generation": False,
            },
        )
        list_response = client.get("/evaluation/runs")
        detail_response = client.get("/evaluation/runs/run-1")
        compare_response = client.get(
            "/evaluation/runs/run-1/compare/run-1"
        )

        self.assertEqual(run_response.status_code, 200)
        self.assertEqual(run_response.json()["run_id"], "run-1")
        self.assertEqual(evaluation.request.dataset.name, "API test")
        self.assertEqual(list_response.json()[0]["run_id"], "run-1")
        self.assertEqual(detail_response.json()["metrics"]["overall_rag_score"], 0.5)
        self.assertEqual(
            compare_response.json()["metric_deltas"]["overall_rag_score"],
            0.0,
        )

    def test_evaluation_run_rejects_duplicate_document_ids(self):
        client = TestClient(create_app(SimpleNamespace(evaluation=FakeEvaluation())))

        response = client.post(
            "/evaluation/run",
            json={
                "dataset": {
                    "name": "API test",
                    "cases": [
                        {
                            "id": "fact-1",
                            "question": "What is stated?",
                            "expected_answer": "A stated fact.",
                            "difficulty": "easy",
                            "category": "fact_retrieval",
                        }
                    ],
                },
                "document_ids": ["doc-1", "doc-1"],
            },
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()

import hashlib
import logging
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

from evidence_ai.components.evaluation import (
    context_relevance,
    mean,
    retrieval_metrics,
    terms,
    token_f1,
)
from evidence_ai.errors import EvidenceAIError
from evidence_ai.schemas import (
    DocumentStatus,
    EvaluationCase,
    EvaluationCaseResult,
    EvaluationCategory,
    EvaluationCategoryResult,
    EvaluationMetrics,
    EvaluationRetrievedSource,
    EvaluationRun,
    EvaluationRunComparison,
    EvaluationRunRequest,
    EvaluationSource,
    Citation,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)
ABSTENTION = (
    "I could not find sufficient evidence in the uploaded documents to answer this confidently."
)
_SCORE_FIELDS = (
    "recall_at_k",
    "precision_at_k",
    "mean_reciprocal_rank",
    "hit_rate_at_k",
    "retrieval_relevance",
    "answer_relevance",
    "faithfulness",
    "citation_accuracy",
    "citation_coverage",
    "groundedness",
    "context_relevance",
)


class RetrievalEvaluator:
    def recall_at_k(self, retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
        if not relevant_ids:
            return 0.0
        found = set(retrieved_ids[:k]) & relevant_ids
        return len(found) / len(relevant_ids)

    def reciprocal_rank(self, retrieved_ids: list[str], relevant_ids: set[str]) -> float:
        for rank, item_id in enumerate(retrieved_ids, start=1):
            if item_id in relevant_ids:
                return 1.0 / rank
        return 0.0


class EvaluationService:
    def __init__(self, database, chat, settings) -> None:
        self.database = database
        self.chat = chat
        self.settings = settings

    def run(self, request: EvaluationRunRequest) -> EvaluationRun:
        documents = {
            document.id: document
            for document in self.database.list_documents()
            if document.id in request.document_ids
        }
        missing_ids = set(request.document_ids) - set(documents)
        if missing_ids:
            raise ValueError(
                "Unknown evaluation documents: " + ", ".join(sorted(missing_ids))
            )
        not_ready = [
            document.filename
            for document in documents.values()
            if document.status != DocumentStatus.READY
        ]
        if not_ready:
            raise ValueError(
                "Evaluation requires ready documents: " + ", ".join(not_ready)
            )

        corpus_chunks = self.database.get_chunks_by_ids(
            self.database.list_chunk_ids(request.document_ids)
        )
        case_results = [
            self._evaluate_case(
                case,
                request,
                documents,
                corpus_chunks,
            )
            for case in request.dataset.cases
        ]
        metrics = self._aggregate_metrics(case_results)
        category_results = self._aggregate_categories(case_results)
        run = EvaluationRun(
            run_id=str(uuid4()),
            dataset_name=request.dataset.name,
            dataset_version=request.dataset.version,
            dataset_fingerprint=hashlib.sha256(
                request.dataset.model_dump_json().encode("utf-8")
            ).hexdigest(),
            created_at=datetime.now(timezone.utc),
            document_ids=request.document_ids,
            top_k=request.top_k,
            generation_included=request.include_generation,
            reranking=(
                self.chat.retriever.reranking_enabled
                if request.rerank is None
                else request.rerank
            ),
            configuration=self._configuration(),
            metrics=metrics,
            category_results=category_results,
            case_results=case_results,
            failed_case_ids=[
                result.case_id for result in case_results if not result.passed
            ],
            average_retrieval_latency_ms=mean(
                [result.retrieval_latency_ms for result in case_results]
            )
            or 0.0,
            average_response_latency_ms=mean(
                [result.response_latency_ms for result in case_results]
            )
            or 0.0,
            token_usage=None,
            evaluation_notes=[
                "Scores use deterministic reference matching and lexical overlap; no LLM judge was used.",
                "The overall RAG score is an uncalibrated arithmetic mean of available case metrics.",
                "Token usage is unavailable because the local generator does not expose usage counts.",
                (
                    "Generation was disabled; answer, citation, and grounding metrics are not included."
                    if not request.include_generation
                    else "Retrieval/context relevance and claim support are heuristic lexical measures; retrieval ranking still uses the configured local retriever."
                ),
            ],
        )
        self.database.save_evaluation_run(run)
        logger.info(
            "Evaluation run %s completed: %d/%d cases passed",
            run.run_id,
            len(case_results) - len(run.failed_case_ids),
            len(case_results),
        )
        return run

    def get_run(self, run_id: str) -> EvaluationRun | None:
        return self.database.get_evaluation_run(run_id)

    def list_runs(self, limit: int = 50) -> list[EvaluationRun]:
        return self.database.list_evaluation_runs(limit)

    def compare_runs(
        self,
        current_run_id: str,
        baseline_run_id: str,
    ) -> EvaluationRunComparison:
        current = self.get_run(current_run_id)
        baseline = self.get_run(baseline_run_id)
        if current is None or baseline is None:
            missing = (
                current_run_id if current is None else baseline_run_id
            )
            raise ValueError(f"Evaluation run {missing} was not found.")
        deltas = {}
        for field in _SCORE_FIELDS:
            current_value = getattr(current.metrics, field)
            baseline_value = getattr(baseline.metrics, field)
            deltas[field] = (
                current_value - baseline_value
                if current_value is not None and baseline_value is not None
                else None
            )
        deltas["overall_rag_score"] = (
            current.metrics.overall_rag_score - baseline.metrics.overall_rag_score
            if current.metrics.overall_rag_score is not None
            and baseline.metrics.overall_rag_score is not None
            else None
        )
        comparison_notes = []
        if (
            current.dataset_name != baseline.dataset_name
            or current.dataset_version != baseline.dataset_version
            or current.dataset_fingerprint != baseline.dataset_fingerprint
        ):
            comparison_notes.append(
                "Dataset names or versions differ; interpret score deltas cautiously."
            )
        if {
            result.case_id for result in current.case_results
        } != {result.case_id for result in baseline.case_results}:
            comparison_notes.append(
                "The runs contain different case IDs; aggregate deltas are not like-for-like."
            )
        if current.document_ids != baseline.document_ids:
            comparison_notes.append(
                "The selected source documents differ between runs."
            )
        if (
            current.top_k != baseline.top_k
            or current.generation_included != baseline.generation_included
            or current.reranking != baseline.reranking
            or current.configuration != baseline.configuration
        ):
            comparison_notes.append(
                "Retrieval, model, or generation settings differ between runs."
            )
        return EvaluationRunComparison(
            current=current,
            baseline=baseline,
            metric_deltas=deltas,
            comparison_notes=comparison_notes,
        )

    def _evaluate_case(
        self,
        case: EvaluationCase,
        request: EvaluationRunRequest,
        documents: dict,
        corpus_chunks: list[RetrievedChunk],
    ) -> EvaluationCaseResult:
        relevant_ids, expected_evidence, missing_references = self._expected_relevance(
            case.expected_sources,
            documents,
            corpus_chunks,
        )
        reference_error = "; ".join(missing_references) or None
        retrieval_started = perf_counter()
        try:
            retrieved = self.chat.retrieve_evidence(
                case.question,
                request.document_ids,
                top_k=request.top_k,
                rerank=request.rerank,
            )
        except (EvidenceAIError, RuntimeError, ValueError, OSError) as exc:
            elapsed = (perf_counter() - retrieval_started) * 1000
            logger.exception("Evaluation retrieval failed for case %s", case.id)
            return self._failed_case(
                case,
                elapsed,
                "Retrieval failed. Check application logs for details.",
            )
        retrieval_latency = (perf_counter() - retrieval_started) * 1000
        retrieval_values = retrieval_metrics(
            [chunk.chunk_id for chunk in retrieved],
            relevant_ids,
            request.top_k,
        )
        context_score = context_relevance(
            case.question,
            [chunk.text for chunk in retrieved],
        )
        retrieval_relevance = (
            mean(
                [
                    max(
                        (
                            _evidence_coverage(evidence, chunk.text)
                            for evidence in expected_evidence
                        ),
                        default=0.0,
                    )
                    for chunk in retrieved
                ]
            )
            if expected_evidence
            else None
        )

        answer = None
        citations: list[Citation] = []
        response_latency = retrieval_latency
        answer_metrics: dict[str, float | int | None] = {
            "answer_relevance": None,
            "faithfulness": None,
            "citation_accuracy": None,
            "citation_coverage": None,
            "groundedness": None,
            "unsupported_claims": 0,
        }
        citation_assessment = None
        generation_error = None
        if request.include_generation:
            generation_started = perf_counter()
            try:
                answer_result, sources = self.chat.generate_from_evidence(
                    case.question,
                    retrieved,
                )
                answer = answer_result.answer
                citations = answer_result.citations
                citation_assessment = self.chat.citation_validator.validate(
                    answer,
                    sources,
                    evidence_sufficient=bool(sources),
                )
                elapsed_generation = (perf_counter() - generation_started) * 1000
                response_latency += elapsed_generation
                answer_metrics = self._answer_metrics(
                    case,
                    answer_result,
                    sources,
                    citation_assessment,
                )
            except (EvidenceAIError, RuntimeError, ValueError, OSError) as exc:
                elapsed_generation = (perf_counter() - generation_started) * 1000
                response_latency += elapsed_generation
                generation_error = "Answer generation failed. Check application logs for details."
                logger.exception("Evaluation generation failed for case %s", case.id)

        metrics = EvaluationMetrics(
            **retrieval_values,
            retrieval_relevance=retrieval_relevance,
            context_relevance=context_score,
            **answer_metrics,
        )
        metrics.overall_rag_score = mean(
            [getattr(metrics, field) for field in _SCORE_FIELDS]
        )
        passed = not reference_error and not generation_error
        if case.expected_sources:
            passed = passed and bool(
                relevant_ids
                & {chunk.chunk_id for chunk in retrieved[: request.top_k]}
            )
        if request.include_generation:
            if case.category == "insufficient_evidence":
                passed = passed and bool(
                    answer and ABSTENTION.casefold() in answer.casefold()
                )
            else:
                passed = passed and bool(
                    citation_assessment
                    and citation_assessment.grounded
                    and not citation_assessment.invalid_citations
                    and not citation_assessment.unsupported_claims
                )
        elif case.category == "insufficient_evidence":
            passed = passed and not retrieved

        return EvaluationCaseResult(
            case_id=case.id,
            question=case.question,
            expected_answer=case.expected_answer,
            expected_sources=case.expected_sources,
            category=case.category,
            difficulty=case.difficulty,
            passed=passed,
            metrics=metrics,
            retrieved_sources=[
                EvaluationRetrievedSource(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page_start=chunk.page_start or chunk.page_number,
                    page_end=chunk.page_end or chunk.page_number,
                    relevance_score=chunk.relevance_score,
                )
                for chunk in retrieved
            ],
            citations=citations,
            answer=answer,
            error=reference_error or generation_error,
            retrieval_latency_ms=retrieval_latency,
            response_latency_ms=response_latency,
        )

    @staticmethod
    def _expected_relevance(
        expected_sources: list[EvaluationSource],
        documents: dict,
        corpus_chunks: list[RetrievedChunk],
    ) -> tuple[set[str], list[str], list[str]]:
        relevant_ids = set()
        evidence = []
        missing_references = []
        for expected in expected_sources:
            matching_documents = [
                document_id
                for document_id, document in documents.items()
                if expected.document.casefold()
                in {document_id.casefold(), document.filename.casefold()}
            ]
            if not matching_documents:
                missing_references.append(
                    f"Expected source {expected.document!r} is not selected."
                )
                continue
            matching_chunk_ids = set()
            for chunk in corpus_chunks:
                if chunk.document_id not in matching_documents:
                    continue
                page_start = chunk.page_start or chunk.page_number
                page_end = chunk.page_end or page_start
                if (
                    expected.page is not None
                    and not page_start <= expected.page <= page_end
                ):
                    continue
                relevant_ids.add(chunk.chunk_id)
                matching_chunk_ids.add(chunk.chunk_id)
            if not matching_chunk_ids:
                page_label = (
                    f" page {expected.page}" if expected.page is not None else ""
                )
                missing_references.append(
                    f"Expected source {expected.document!r}{page_label} has no indexed chunks."
                )
            evidence.extend(
                passage.strip()
                for passage in expected.supporting_evidence
                if passage.strip()
            )
        return relevant_ids, evidence, missing_references

    @staticmethod
    def _answer_metrics(
        case: EvaluationCase,
        answer_result,
        sources: dict[str, RetrievedChunk],
        assessment,
    ) -> dict[str, float | int | None]:
        is_abstention = (
            answer_result.answer.strip().casefold() == ABSTENTION.casefold()
        )
        checked = 0 if is_abstention else assessment.claims_checked
        supported = 0 if is_abstention else assessment.claims_supported
        citation_total = len(answer_result.citations)
        citation_valid = sum(
            1
            for citation in answer_result.citations
            if citation.source_id in sources
            and citation.document_id == sources[citation.source_id].document_id
            and citation.page_number
            >= (sources[citation.source_id].page_start or sources[citation.source_id].page_number)
            and citation.page_number
            <= (sources[citation.source_id].page_end or sources[citation.source_id].page_number)
        )
        groundedness = (
            1.0
            if is_abstention
            or (answer_result.grounded and assessment.grounded)
            else 0.0
        )
        return {
            "answer_relevance": token_f1(
                answer_result.answer,
                case.expected_answer,
            ),
            "faithfulness": supported / checked if checked else None,
            "citation_accuracy": (
                citation_valid / citation_total
                if citation_total
                else 0.0
                if checked
                else None
            ),
            "citation_coverage": (
                max(0, checked - len(assessment.uncited_claims)) / checked
                if checked
                else None
            ),
            "groundedness": groundedness,
            "unsupported_claims": (
                0 if is_abstention else len(assessment.unsupported_claims)
            ),
        }

    @staticmethod
    def _failed_case(
        case: EvaluationCase,
        elapsed: float,
        error: str,
    ) -> EvaluationCaseResult:
        return EvaluationCaseResult(
            case_id=case.id,
            question=case.question,
            expected_answer=case.expected_answer,
            expected_sources=case.expected_sources,
            category=case.category,
            difficulty=case.difficulty,
            passed=False,
            metrics=EvaluationMetrics(),
            error=error,
            retrieval_latency_ms=elapsed,
            response_latency_ms=elapsed,
        )

    def _aggregate_metrics(
        self,
        results: list[EvaluationCaseResult],
    ) -> EvaluationMetrics:
        values = {
            field: mean([getattr(result.metrics, field) for result in results])
            for field in _SCORE_FIELDS
        }
        values["unsupported_claims"] = sum(
            result.metrics.unsupported_claims for result in results
        )
        values["overall_rag_score"] = mean(
            [result.metrics.overall_rag_score for result in results]
        )
        return EvaluationMetrics(**values)

    @staticmethod
    def _aggregate_categories(
        results: list[EvaluationCaseResult],
    ) -> list[EvaluationCategoryResult]:
        categories: list[EvaluationCategory] = [
            "fact_retrieval",
            "multi_hop_reasoning",
            "summarization",
            "comparison",
            "numeric_questions",
            "insufficient_evidence",
            "contradiction_detection",
        ]
        category_results = []
        for category in categories:
            category_cases = [
                result for result in results if result.category == category
            ]
            if not category_cases:
                continue
            passed_count = sum(result.passed for result in category_cases)
            category_results.append(
                EvaluationCategoryResult(
                    category=category,
                    case_count=len(category_cases),
                    passed_count=passed_count,
                    failed_count=len(category_cases) - passed_count,
                    average_rag_score=mean(
                        [
                            result.metrics.overall_rag_score
                            for result in category_cases
                        ]
                    ),
                )
            )
        return category_results

    def _configuration(self) -> dict:
        retriever = self.chat.retriever
        return {
            "embedding_model": self.settings.embedding_model,
            "generation_model": self.settings.generation_model,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "retrieval_top_k": retriever.top_k,
            "similarity_threshold": retriever.similarity_threshold,
            "rrf_constant": retriever.rrf_constant,
            "semantic_enabled": retriever.semantic_enabled,
            "keyword_enabled": retriever.keyword_enabled,
            "reranking_enabled": retriever.reranking_enabled,
            "evidence_minimum_relevance": self.settings.evidence_minimum_relevance,
            "grounding_minimum_overlap": self.settings.grounding_minimum_overlap,
            "context_max_chars": self.settings.context_max_chars,
            "judge": "none",
        }


def _evidence_coverage(expected: str, actual: str) -> float:
    expected_terms = terms(expected)
    if not expected_terms:
        return 0.0
    return len(expected_terms & terms(actual)) / len(expected_terms)

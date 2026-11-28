from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class ProcessingStage(str, Enum):
    VALIDATION = "validation"
    IDENTIFICATION = "identification"
    EXTRACTION = "extraction"
    PAGE_PROCESSING = "page_processing"
    CLEANING = "cleaning"
    CLASSIFICATION_METADATA = "classification_metadata"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    PERSISTENCE = "persistence"


class ProcessingStepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class ResearchMode(str, Enum):
    ASK_ANYTHING = "ask_anything"
    DEEP_RESEARCH = "deep_research"
    COMPARE_DOCUMENTS = "compare_documents"
    STUDY_MODE = "study_mode"
    EXECUTIVE_BRIEF = "executive_brief"
    EXPLAIN_SIMPLY = "explain_simply"
    DATA_EXTRACTION = "data_extraction"


class DocumentRecord(BaseModel):
    id: str
    filename: str
    content_type: str
    byte_size: int
    sha256: str
    status: DocumentStatus
    page_count: int = 0
    classification: str | None = None
    document_type: str = "general_document"
    classification_confidence: float = 0.0
    extracted_metadata: dict[str, Any] = Field(default_factory=dict)
    processing_stage: ProcessingStage | None = None
    ocr_status: str = "not_started"
    chunk_count: int = 0
    processing_duration_seconds: float | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class ExtractedPage(BaseModel):
    document_id: str | None = None
    filename: str | None = None
    page_number: int = Field(ge=1)
    text: str
    section_heading: str | None = None
    extraction_method: str = "pymupdf_text"
    ocr_status: str = "not_needed"
    is_empty: bool = False
    is_scanned: bool = False
    has_little_text: bool = False
    headings: list[str] = Field(default_factory=list)
    lists: list[str] = Field(default_factory=list)
    paragraphs: list[str] = Field(default_factory=list)
    tables: list[str] = Field(default_factory=list)
    page_metadata: dict[str, Any] = Field(default_factory=dict)


class ExtractionResult(BaseModel):
    pages: list[ExtractedPage]
    pdf_metadata: dict[str, Any] = Field(default_factory=dict)
    scanned_page_count: int = 0
    ocr_page_count: int = 0


class DocumentClassification(BaseModel):
    document_type: str
    confidence: float = Field(ge=0, le=1)
    matched_signals: list[str] = Field(default_factory=list)


class DocumentMetadata(BaseModel):
    title: str | None = None
    author: str | None = None
    date: str | None = None
    organization: str | None = None
    abstract: str | None = None
    keywords: list[str] = Field(default_factory=list)
    major_sections: list[str] = Field(default_factory=list)
    main_topics: list[str] = Field(default_factory=list)
    field_confidence: dict[str, float] = Field(default_factory=dict)
    sources: dict[str, str] = Field(default_factory=dict)


class ChunkData(BaseModel):
    id: str = Field(serialization_alias="chunk_id")
    embedding_id: str
    document_id: str
    filename: str
    page_number: int = Field(ge=1)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    section: str | None = None
    text: str = Field(serialization_alias="chunk_text")
    document_type: str = "general_document"
    token_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    text: str
    score: float
    semantic_score: float | None = None
    keyword_score: float | None = None
    relevance_score: float | None = None
    document_type: str = "general_document"
    embedding_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    source_id: str
    document_id: str
    document_title: str
    filename: str
    page_number: int
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    excerpt: str
    relevance_score: float = Field(default=0.0, ge=0, le=1)
    support_reason: str = ""


class MessageRecord(BaseModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime
    mode: str | None = None
    mode_payload: dict[str, Any] = Field(default_factory=dict)


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: datetime
    last_activity: datetime


class SavedAnswerRecord(BaseModel):
    message_id: str
    conversation_id: str
    question: str
    answer: str
    saved_at: datetime


class PageRangeFilter(BaseModel):
    document_id: str | None = None
    page_start: int = Field(ge=1)
    page_end: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_page_range(self) -> "PageRangeFilter":
        if self.page_end is not None and self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start")
        return self


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    conversation_id: str | None = None
    document_ids: list[str] | None = None
    page_filters: list[PageRangeFilter] | None = None
    source_filters: list[str] | None = None
    document_types: list[str] | None = None
    sections: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    similarity_threshold: float | None = Field(default=None, ge=-1, le=1)
    rerank: bool | None = None

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Question must not be blank.")
        return normalized


class ResearchModeRequest(BaseModel):
    mode: ResearchMode
    question: str = Field(min_length=1, max_length=10000)
    conversation_id: str | None = None
    document_ids: list[str] = Field(min_length=1, max_length=20)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Question must not be blank.")
        return normalized

    @field_validator("document_ids")
    @classmethod
    def unique_document_ids(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("Document IDs must be unique.")
        return value


class QueryUnderstanding(BaseModel):
    original_question: str
    retrieval_query: str
    intent: Literal[
        "fact_lookup",
        "summary",
        "comparison",
        "definition",
        "follow_up",
        "exploratory",
    ]
    rewritten: bool = False


class GroundingAssessment(BaseModel):
    grounded: bool
    confidence_label: Literal["low", "medium", "high"]
    evidence_coverage: Literal["none", "partial", "complete"]
    claims_checked: int = 0
    claims_supported: int = 0
    unsupported_claims: list[str] = Field(default_factory=list)
    uncited_claims: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    used_source_ids: list[str] = Field(default_factory=list)
    supporting_terms: dict[str, list[str]] = Field(default_factory=dict)
    sanitized_answer: str = ""
    notes: list[str] = Field(default_factory=list)


class DocumentComparisonRequest(BaseModel):
    first_document_id: str
    second_document_id: str


class GroundedAnswer(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool
    confidence_label: Literal["low", "medium", "high"] = "low"
    evidence_coverage: Literal["none", "partial", "complete"] = "none"
    grounding_notes: list[str] = Field(default_factory=list)
    claims_checked: int = Field(default=0, ge=0)
    claims_supported: int = Field(default=0, ge=0)
    invalid_citation_count: int = Field(default=0, ge=0)


class EvidenceTrailItem(BaseModel):
    title: str
    detail: str
    source_id: str | None = None
    document_id: str | None = None
    filename: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    excerpt: str | None = None
    score: float | None = None
    related_source_ids: list[str] = Field(default_factory=list)


class EvidenceTrailStage(BaseModel):
    id: str
    title: str
    status: Literal["completed", "partial", "not_found"]
    summary: str
    items: list[EvidenceTrailItem] = Field(default_factory=list)


class EvidenceTrail(BaseModel):
    stages: list[EvidenceTrailStage]


class ChatResponse(GroundedAnswer):
    conversation_id: str
    evidence_trail: EvidenceTrail | None = None


class ResearchStep(BaseModel):
    title: str
    detail: str
    status: Literal["completed", "partial", "not_found"]


class StudyFlashcard(BaseModel):
    id: str
    question: str
    answer: str
    source_ids: list[str] = Field(default_factory=list)


class StudyQuizQuestion(BaseModel):
    id: str
    question: str
    options: dict[str, str] = Field(min_length=2, max_length=6)
    correct_option: str
    explanation: str
    source_ids: list[str] = Field(default_factory=list)


class StudyQuestion(BaseModel):
    id: str
    question: str
    answer: str
    source_ids: list[str] = Field(default_factory=list)


class StudyNote(BaseModel):
    text: str
    source_ids: list[str] = Field(default_factory=list)


class StudyTerm(BaseModel):
    term: str
    definition: str
    source_ids: list[str] = Field(default_factory=list)


class StudyPack(BaseModel):
    flashcards: list[StudyFlashcard] = Field(default_factory=list, max_length=30)
    quiz_questions: list[StudyQuizQuestion] = Field(default_factory=list, max_length=20)
    short_answer_questions: list[StudyQuestion] = Field(
        default_factory=list, max_length=20
    )
    long_answer_questions: list[StudyQuestion] = Field(
        default_factory=list, max_length=10
    )
    important_topics: list[StudyNote] = Field(default_factory=list, max_length=20)
    revision_notes: list[StudyNote] = Field(default_factory=list, max_length=30)
    glossary: list[StudyTerm] = Field(default_factory=list, max_length=30)
    chapter_summaries: list[StudyNote] = Field(default_factory=list, max_length=20)


class ExtractedDataItem(BaseModel):
    id: str
    category: Literal["date", "deadline", "name", "requirement", "amount"]
    value: str
    source_id: str


class ResearchModeResponse(ChatResponse):
    mode: ResearchMode
    research_steps: list[ResearchStep] = Field(default_factory=list)
    questions_investigated: list[str] = Field(default_factory=list)
    documents_searched: list[str] = Field(default_factory=list)
    missing_questions: list[str] = Field(default_factory=list)
    study_pack: StudyPack | None = None
    extracted_items: list[ExtractedDataItem] = Field(default_factory=list)


class QuizAttemptRequest(BaseModel):
    question_id: str = Field(min_length=1, max_length=100)
    selected_option: str = Field(min_length=1, max_length=10)


class QuizAttemptResponse(BaseModel):
    question_id: str
    correct: bool
    correct_option: str
    correct_count: int
    attempt_count: int


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


class AnalyticsSnapshot(BaseModel):
    document_count: int
    ready_document_count: int
    failed_document_count: int
    chunk_count: int
    conversation_count: int
    message_count: int


class ProcessingStepRecord(BaseModel):
    document_id: str
    stage: ProcessingStage
    status: ProcessingStepStatus
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class BatchIngestionResult(BaseModel):
    filename: str
    document: DocumentRecord | None = None
    error: str | None = None


class KnowledgeTriple(BaseModel):
    subject: str
    predicate: str
    object: str
    document_id: str
    page_number: int


class GraphEntityCandidate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    entity_type: str = Field(min_length=1, max_length=40)
    confidence: float = Field(ge=0, le=1)
    evidence: str = Field(min_length=1, max_length=800)
    document_id: str
    filename: str
    page_number: int = Field(ge=1)


class GraphRelationshipCandidate(BaseModel):
    subject: str = Field(min_length=1, max_length=200)
    subject_type: str = Field(default="concept", min_length=1, max_length=40)
    predicate: str = Field(min_length=1, max_length=80)
    object: str = Field(min_length=1, max_length=200)
    object_type: str = Field(default="concept", min_length=1, max_length=40)
    confidence: float = Field(ge=0, le=1)
    evidence: str = Field(min_length=1, max_length=800)
    document_id: str
    filename: str
    page_number: int = Field(ge=1)


class KnowledgeGraphExtraction(BaseModel):
    entities: list[GraphEntityCandidate] = Field(default_factory=list)
    relationships: list[GraphRelationshipCandidate] = Field(default_factory=list)


class GraphProvenance(BaseModel):
    document_id: str
    filename: str
    page_number: int = Field(ge=1)
    excerpt: str
    confidence: float = Field(ge=0, le=1)
    resolution_confidence: float = Field(default=1.0, ge=0, le=1)


class KnowledgeGraphEntity(BaseModel):
    id: str
    name: str
    entity_type: str
    aliases: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    evidence: list[GraphProvenance] = Field(default_factory=list)


class KnowledgeGraphRelationship(BaseModel):
    id: str
    source_entity_id: str
    target_entity_id: str
    source_name: str
    target_name: str
    predicate: str
    confidence: float = Field(ge=0, le=1)
    evidence: list[GraphProvenance] = Field(default_factory=list)


class KnowledgeGraphSnapshot(BaseModel):
    entities: list[KnowledgeGraphEntity] = Field(default_factory=list)
    relationships: list[KnowledgeGraphRelationship] = Field(default_factory=list)


class GraphRetrievalResult(BaseModel):
    related_terms: list[str] = Field(default_factory=list)
    entities: list[KnowledgeGraphEntity] = Field(default_factory=list)
    relationships: list[KnowledgeGraphRelationship] = Field(default_factory=list)


class ConsistencyAnalysisRequest(BaseModel):
    document_ids: list[str] = Field(min_length=1, max_length=20)
    question: str | None = Field(default=None, max_length=1000)

    @field_validator("document_ids")
    @classmethod
    def unique_document_ids(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("Document IDs must be unique.")
        return value

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None


class ConsistencyCitation(BaseModel):
    document_id: str
    document_title: str
    filename: str
    page_number: int = Field(ge=1)
    excerpt: str = Field(min_length=1)
    evidence_role: Literal["statement", "reviewed_context"] = "statement"


class ConsistencyStatement(BaseModel):
    text: str
    citation: ConsistencyCitation
    source_date: str | None = None
    version: str | None = None


class ConsistencyFinding(BaseModel):
    id: str
    title: str
    statement_a: ConsistencyStatement
    statement_b: ConsistencyStatement
    explanation: str
    contradiction_type: Literal[
        "date",
        "statistic",
        "financial_figure",
        "requirement",
        "name",
        "definition",
        "policy",
        "recommendation",
        "project_detail",
        "statement",
        "conclusion",
    ]
    severity: Literal["low", "medium", "high"]
    confidence: float = Field(ge=0, le=1)
    suggested_action: str
    change_appears_intentional: Literal[
        "likely_intentional", "unclear", "not_indicated"
    ] | None = None


class MissingInformationGap(BaseModel):
    id: str
    topic: str
    gap_type: Literal[
        "missing_topic",
        "unanswered_question",
        "missing_requirement",
        "missing_data",
        "missing_supporting_evidence",
        "documentation_gap",
    ]
    explanation: str
    citations: list[ConsistencyCitation] = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)


class ConsistencyDocument(BaseModel):
    document_id: str
    filename: str
    document_title: str
    source_date: str | None = None
    version: str | None = None


class ConsistencyAnalysisResponse(BaseModel):
    documents: list[ConsistencyDocument]
    contradictions: list[ConsistencyFinding] = Field(default_factory=list)
    outdated_information: list[ConsistencyFinding] = Field(default_factory=list)
    missing_information: list[MissingInformationGap] = Field(default_factory=list)
    analysis_notes: list[str] = Field(default_factory=list)


EvaluationCategory = Literal[
    "fact_retrieval",
    "multi_hop_reasoning",
    "summarization",
    "comparison",
    "numeric_questions",
    "insufficient_evidence",
    "contradiction_detection",
]


class EvaluationSource(BaseModel):
    document: str = Field(min_length=1, max_length=500)
    page: int | None = Field(default=None, ge=1)
    supporting_evidence: list[str] = Field(default_factory=list, max_length=20)


class EvaluationCase(BaseModel):
    id: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=4000)
    expected_answer: str = Field(min_length=1, max_length=10000)
    expected_sources: list[EvaluationSource] = Field(default_factory=list, max_length=20)
    difficulty: Literal["easy", "medium", "hard"]
    category: EvaluationCategory


class EvaluationDataset(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    version: str = Field(default="1.0", max_length=40)
    cases: list[EvaluationCase] = Field(min_length=1, max_length=500)

    @field_validator("cases")
    @classmethod
    def unique_case_ids(cls, value: list[EvaluationCase]) -> list[EvaluationCase]:
        identifiers = [case.id for case in value]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Evaluation case IDs must be unique.")
        return value


class EvaluationRunRequest(BaseModel):
    dataset: EvaluationDataset
    document_ids: list[str] = Field(min_length=1, max_length=50)
    top_k: int = Field(default=5, ge=1, le=50)
    include_generation: bool = True
    rerank: bool | None = None

    @field_validator("document_ids")
    @classmethod
    def unique_document_ids(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("Document IDs must be unique.")
        return value


class EvaluationMetrics(BaseModel):
    overall_rag_score: float | None = Field(default=None, ge=0, le=1)
    recall_at_k: float | None = Field(default=None, ge=0, le=1)
    precision_at_k: float | None = Field(default=None, ge=0, le=1)
    mean_reciprocal_rank: float | None = Field(default=None, ge=0, le=1)
    hit_rate_at_k: float | None = Field(default=None, ge=0, le=1)
    retrieval_relevance: float | None = Field(default=None, ge=0, le=1)
    answer_relevance: float | None = Field(default=None, ge=0, le=1)
    faithfulness: float | None = Field(default=None, ge=0, le=1)
    citation_accuracy: float | None = Field(default=None, ge=0, le=1)
    citation_coverage: float | None = Field(default=None, ge=0, le=1)
    groundedness: float | None = Field(default=None, ge=0, le=1)
    context_relevance: float | None = Field(default=None, ge=0, le=1)
    unsupported_claims: int = Field(default=0, ge=0)


class EvaluationRetrievedSource(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_start: int
    page_end: int
    relevance_score: float | None = None


class EvaluationCaseResult(BaseModel):
    case_id: str
    question: str
    expected_answer: str
    expected_sources: list[EvaluationSource] = Field(default_factory=list)
    category: EvaluationCategory
    difficulty: Literal["easy", "medium", "hard"]
    passed: bool
    metrics: EvaluationMetrics
    retrieved_sources: list[EvaluationRetrievedSource] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    answer: str | None = None
    error: str | None = None
    retrieval_latency_ms: float
    response_latency_ms: float


class EvaluationCategoryResult(BaseModel):
    category: EvaluationCategory
    case_count: int
    passed_count: int
    failed_count: int
    average_rag_score: float | None = None


class EvaluationRun(BaseModel):
    run_id: str
    dataset_name: str
    dataset_version: str
    dataset_fingerprint: str
    created_at: datetime
    document_ids: list[str]
    top_k: int
    generation_included: bool
    reranking: bool
    configuration: dict[str, Any] = Field(default_factory=dict)
    metrics: EvaluationMetrics
    category_results: list[EvaluationCategoryResult] = Field(default_factory=list)
    case_results: list[EvaluationCaseResult] = Field(default_factory=list)
    failed_case_ids: list[str] = Field(default_factory=list)
    average_retrieval_latency_ms: float
    average_response_latency_ms: float
    token_usage: dict[str, int] | None = None
    evaluation_notes: list[str] = Field(default_factory=list)


class EvaluationRunComparison(BaseModel):
    current: EvaluationRun
    baseline: EvaluationRun
    metric_deltas: dict[str, float | None] = Field(default_factory=dict)
    comparison_notes: list[str] = Field(default_factory=list)


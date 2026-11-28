from dataclasses import dataclass

from evidence_ai.components.citations import CitationGenerator
from evidence_ai.components.chunking import TextChunker
from evidence_ai.components.classification import DocumentClassifier
from evidence_ai.components.context_assembly import ContextAssembler
from evidence_ai.components.citation_validation import CitationValidator
from evidence_ai.components.embeddings import SentenceTransformerEmbedder
from evidence_ai.components.evidence_selection import EvidenceSelector
from evidence_ai.components.generation import LocalHuggingFaceGenerator
from evidence_ai.components.grounding import GroundingChecker
from evidence_ai.components.layout_detection import PageLayoutDetector
from evidence_ai.components.metadata_extraction import DocumentMetadataExtractor
from evidence_ai.components.ocr import TesseractOCR
from evidence_ai.components.openai_compatible import OpenAICompatibleEmbedder, OpenAICompatibleGenerator
from evidence_ai.components.pdf_extraction import PyMuPDFExtractor
from evidence_ai.components.preprocessing import normalize_page
from evidence_ai.components.query_understanding import QueryUnderstandingService
from evidence_ai.components.reranking import LexicalReranker
from evidence_ai.components.retrieval import HybridRetriever
from evidence_ai.components.vector_store import FaissVectorIndex
from evidence_ai.config import Settings
from evidence_ai.database import SQLiteDatabase
from evidence_ai.logging_config import configure_logging
from evidence_ai.services.analytics import AnalyticsService
from evidence_ai.services.chat import ChatService
from evidence_ai.services.comparison import DocumentComparisonService
from evidence_ai.services.consistency import ConsistencyAnalysisService
from evidence_ai.services.conversations import ConversationManager
from evidence_ai.services.documents import DocumentService
from evidence_ai.services.evaluation import EvaluationService
from evidence_ai.services.knowledge_graph import KnowledgeGraphService
from evidence_ai.services.research_modes import ResearchModeService


@dataclass
class ServiceContainer:
    settings: Settings
    database: SQLiteDatabase
    documents: DocumentService
    conversations: ConversationManager
    chat: ChatService
    analytics: AnalyticsService
    comparison: DocumentComparisonService
    consistency: ConsistencyAnalysisService
    research_modes: ResearchModeService
    knowledge_graph: KnowledgeGraphService
    evaluation: EvaluationService


def build_services(settings: Settings | None = None) -> ServiceContainer:
    settings = settings or Settings.from_env()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(settings.data_dir)
    database = SQLiteDatabase(settings.database_path)
    knowledge_graph = KnowledgeGraphService(database)
    knowledge_graph.index_existing_documents()
    if settings.embedding_provider == "openai_compatible":
        embedder = OpenAICompatibleEmbedder(
            settings.generation_api_key,
            settings.embedding_model_api,
            settings.generation_base_url,
            settings.model_timeout_seconds,
            settings.model_max_retries,
        )
    else:
        embedder = SentenceTransformerEmbedder(
            settings.embedding_model,
            settings.model_max_retries,
            settings.model_retry_backoff_seconds,
        )
    vector_index = FaissVectorIndex()
    stored_vectors = database.list_vectors()
    if stored_vectors:
        vector_index.rebuild(stored_vectors)
    conversations = ConversationManager(database)
    ocr = (
        TesseractOCR(settings.ocr_language, settings.ocr_timeout_seconds)
        if settings.ocr_enabled
        else None
    )
    extractor = PyMuPDFExtractor(
        ocr=ocr,
        ocr_enabled=settings.ocr_enabled,
        max_pages=settings.max_pdf_pages,
        max_embedded_files=settings.max_pdf_embedded_files,
        max_page_area_points=settings.max_pdf_page_area_points,
    )
    documents = DocumentService(
        settings=settings,
        database=database,
        extractor=extractor,
        normalizer=normalize_page,
        classifier=DocumentClassifier(),
        chunker=TextChunker(
            settings.chunk_size,
            settings.chunk_overlap,
            semantic_embedder=embedder,
        ),
        embedder=embedder,
        vector_index=vector_index,
        layout_detector=PageLayoutDetector(),
        metadata_extractor=DocumentMetadataExtractor(),
        knowledge_graph_extractor=knowledge_graph.extractor,
    )
    retriever = HybridRetriever(
        database,
        embedder,
        vector_index,
        LexicalReranker(),
        settings.retrieval_top_k,
        candidate_multiplier=settings.retrieval_candidate_multiplier,
        similarity_threshold=settings.retrieval_similarity_threshold,
        rrf_constant=settings.retrieval_rrf_constant,
        semantic_enabled=settings.retrieval_semantic_enabled,
        keyword_enabled=settings.retrieval_keyword_enabled,
        reranking_enabled=settings.retrieval_reranking_enabled,
    )
    grounding_checker = GroundingChecker(settings.grounding_minimum_overlap)
    generator = (
        OpenAICompatibleGenerator(
            settings.generation_api_key,
            settings.generation_model_api,
            settings.generation_base_url,
            settings.model_timeout_seconds,
            settings.model_max_retries,
        )
        if settings.generation_provider == "openai_compatible"
        else LocalHuggingFaceGenerator(
            settings.generation_model,
            settings.model_timeout_seconds,
            settings.model_max_retries,
            settings.model_retry_backoff_seconds,
        )
    )
    chat = ChatService(
        conversations,
        retriever,
        ContextAssembler(),
        generator,
        CitationGenerator(),
        grounding_checker,
        settings.context_max_chars,
        query_understanding=QueryUnderstandingService(),
        evidence_selector=EvidenceSelector(settings.evidence_minimum_relevance),
        citation_validator=CitationValidator(grounding_checker),
        knowledge_graph=knowledge_graph,
    )
    return ServiceContainer(
        settings=settings,
        database=database,
        documents=documents,
        conversations=conversations,
        chat=chat,
        analytics=AnalyticsService(database),
        comparison=DocumentComparisonService(database),
        consistency=ConsistencyAnalysisService(database),
        research_modes=ResearchModeService(conversations, chat, database),
        knowledge_graph=knowledge_graph,
        evaluation=EvaluationService(database, chat, settings),
    )


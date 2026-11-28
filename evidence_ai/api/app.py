import logging
import secrets

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, Response

from evidence_ai.container import ServiceContainer, build_services
from evidence_ai.errors import (
    ComponentUnavailableError,
    ConversationNotFoundError,
    DocumentNotFoundError,
    DocumentProcessingError,
    EvidenceAIError,
    StorageError,
    UploadValidationError,
)
from evidence_ai.schemas import (
    ChatRequest,
    ChatResponse,
    ConsistencyAnalysisRequest,
    ConsistencyAnalysisResponse,
    DocumentComparisonRequest,
    EvaluationRun,
    EvaluationRunComparison,
    EvaluationRunRequest,
    GraphRetrievalResult,
    HealthResponse,
    KnowledgeGraphSnapshot,
    QuizAttemptRequest,
    QuizAttemptResponse,
    ResearchModeRequest,
    ResearchModeResponse,
)

logger = logging.getLogger(__name__)


def create_app(services: ServiceContainer | None = None) -> FastAPI:
    service_container = services or build_services()
    configured_token = getattr(
        getattr(service_container, "settings", None), "api_access_token", None
    )
    access_token = (
        configured_token.get_secret_value() if configured_token else None
    )
    application = FastAPI(
        title="EVIDENCE AI API",
        version="0.1.0",
        description="Local document intelligence services.",
        docs_url=None if access_token else "/docs",
        redoc_url=None if access_token else "/redoc",
        openapi_url=None if access_token else "/openapi.json",
    )

    @application.middleware("http")
    async def require_access_token(request: Request, call_next):
        if access_token and request.url.path != "/health":
            scheme, separator, supplied = request.headers.get(
                "authorization", ""
            ).partition(" ")
            if (
                scheme.casefold() != "bearer"
                or not separator
                or not secrets.compare_digest(supplied, access_token)
            ):
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    headers={"WWW-Authenticate": "Bearer"},
                    content={"detail": "Authentication required."},
                )
        return await call_next(request)

    @application.exception_handler(UploadValidationError)
    async def upload_error_handler(_request: Request, exc: UploadValidationError):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc)},
        )

    @application.exception_handler(DocumentNotFoundError)
    async def not_found_handler(_request: Request, exc: DocumentNotFoundError):
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc)},
        )

    @application.exception_handler(ConversationNotFoundError)
    async def conversation_not_found_handler(
        _request: Request, exc: ConversationNotFoundError
    ):
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc)},
        )

    @application.exception_handler(ComponentUnavailableError)
    async def component_error_handler(_request: Request, exc: ComponentUnavailableError):
        logger.error("Unavailable application component: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": "A required application component is unavailable."},
        )

    @application.exception_handler(EvidenceAIError)
    async def application_error_handler(_request: Request, exc: EvidenceAIError):
        logger.error(
            "Application request failed",
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": "The request could not be completed."},
        )

    @application.get("/health", response_model=HealthResponse, tags=["operations"])
    def health() -> HealthResponse:
        service_container.database.health_check()
        return HealthResponse(status="ok", version="0.1.0")

    @application.get("/documents", tags=["documents"])
    def list_documents():
        return service_container.documents.list_documents()

    @application.get("/documents/{document_id}/file", tags=["documents"])
    def document_file(document_id: str) -> FileResponse:
        path, document = service_container.documents.get_stored_pdf(document_id)
        return FileResponse(
            path,
            media_type="application/pdf",
            filename=document.filename,
            content_disposition_type="inline",
        )

    @application.post(
        "/documents",
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
    )
    async def upload_document(file: UploadFile = File(...)):
        maximum_bytes = service_container.settings.max_upload_size_mb * 1024 * 1024
        try:
            content = await file.read(maximum_bytes + 1)
        finally:
            await file.close()
        if len(content) > maximum_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Upload exceeds the {service_container.settings.max_upload_size_mb} MB limit.",
            )
        return service_container.documents.ingest(
            file.filename or "",
            content,
            file.content_type,
        )

    @application.delete(
        "/documents/{document_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["documents"],
    )
    def delete_document(document_id: str) -> Response:
        service_container.documents.delete(document_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @application.post("/chat", response_model=ChatResponse, tags=["chat"])
    def chat(request: ChatRequest) -> ChatResponse:
        return service_container.chat.answer(request)

    @application.post(
        "/research",
        response_model=ResearchModeResponse,
        tags=["research"],
    )
    def research(request: ResearchModeRequest) -> ResearchModeResponse:
        try:
            return service_container.research_modes.run(request)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    @application.post(
        "/messages/{message_id}/quiz-attempts",
        response_model=QuizAttemptResponse,
        tags=["research"],
    )
    def quiz_attempt(
        message_id: str,
        request: QuizAttemptRequest,
    ) -> QuizAttemptResponse:
        try:
            return service_container.research_modes.record_quiz_attempt(
                message_id,
                request,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    @application.get("/conversations/{conversation_id}/messages", tags=["chat"])
    def conversation_messages(conversation_id: str):
        return service_container.conversations.get_messages(conversation_id)

    @application.post("/documents/compare", tags=["research"])
    def compare_documents(request: DocumentComparisonRequest):
        return service_container.comparison.compare(
            request.first_document_id,
            request.second_document_id,
        )

    @application.post(
        "/consistency/analyze",
        response_model=ConsistencyAnalysisResponse,
        tags=["research"],
    )
    def analyze_consistency(
        request: ConsistencyAnalysisRequest,
    ) -> ConsistencyAnalysisResponse:
        try:
            return service_container.consistency.analyze(request)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    @application.post(
        "/evaluation/run",
        response_model=EvaluationRun,
        tags=["evaluation"],
    )
    def run_evaluation(request: EvaluationRunRequest) -> EvaluationRun:
        try:
            return service_container.evaluation.run(request)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    @application.get(
        "/evaluation/runs",
        response_model=list[EvaluationRun],
        tags=["evaluation"],
    )
    def list_evaluation_runs(
        limit: int = Query(default=20, ge=1, le=100),
    ) -> list[EvaluationRun]:
        return service_container.evaluation.list_runs(limit)

    @application.get(
        "/evaluation/runs/{run_id}",
        response_model=EvaluationRun,
        tags=["evaluation"],
    )
    def evaluation_run(run_id: str) -> EvaluationRun:
        result = service_container.evaluation.get_run(run_id)
        if result is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Evaluation run {run_id} was not found.",
            )
        return result

    @application.get(
        "/evaluation/runs/{current_run_id}/compare/{baseline_run_id}",
        response_model=EvaluationRunComparison,
        tags=["evaluation"],
    )
    def compare_evaluation_runs(
        current_run_id: str,
        baseline_run_id: str,
    ) -> EvaluationRunComparison:
        try:
            return service_container.evaluation.compare_runs(
                current_run_id,
                baseline_run_id,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    @application.get("/documents/{document_id}/knowledge-graph", tags=["research"])
    def document_knowledge_graph(document_id: str) -> KnowledgeGraphSnapshot:
        document = service_container.database.get_document(document_id)
        if document is None:
            raise DocumentNotFoundError(f"Document {document_id} was not found.")
        return service_container.knowledge_graph.get_graph(
            document_ids=[document_id],
        )

    @application.get(
        "/knowledge-graph",
        response_model=KnowledgeGraphSnapshot,
        tags=["research"],
    )
    def knowledge_graph(
        document_ids: list[str] | None = Query(default=None),
        entity_type: str | None = None,
        query: str | None = None,
        center_entity_id: str | None = None,
        limit: int = Query(default=200, ge=1, le=500),
    ) -> KnowledgeGraphSnapshot:
        return service_container.knowledge_graph.get_graph(
            document_ids=document_ids,
            entity_type=entity_type,
            query=query,
            center_entity_id=center_entity_id,
            limit=limit,
        )

    @application.get(
        "/knowledge-graph/retrieve",
        response_model=GraphRetrievalResult,
        tags=["research"],
    )
    def retrieve_knowledge_graph(
        query: str = Query(min_length=1, max_length=1000),
        document_ids: list[str] | None = Query(default=None),
        limit: int = Query(default=12, ge=1, le=50),
    ) -> GraphRetrievalResult:
        return service_container.knowledge_graph.retrieve(
            query,
            document_ids,
            limit=limit,
        )

    @application.get("/analytics", tags=["operations"])
    def analytics():
        return service_container.analytics.snapshot()

    @application.exception_handler(DocumentProcessingError)
    async def processing_error_handler(_request: Request, exc: DocumentProcessingError):
        logger.error(
            "Document processing request failed",
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": "The PDF could not be processed. Check the file and retry."},
        )

    @application.exception_handler(StorageError)
    async def storage_error_handler(_request: Request, exc: StorageError):
        logger.error(
            "Storage request failed",
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "The requested file could not be accessed."},
        )

    @application.exception_handler(Exception)
    async def unexpected_error_handler(_request: Request, exc: Exception):
        logger.error(
            "Unhandled API error",
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal error occurred."},
        )

    return application



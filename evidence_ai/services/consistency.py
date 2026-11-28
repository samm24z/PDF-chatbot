import logging

from evidence_ai.components.consistency import ConsistencyAnalyzer
from evidence_ai.errors import DocumentNotFoundError
from evidence_ai.schemas import (
    ConsistencyAnalysisRequest,
    ConsistencyAnalysisResponse,
    DocumentStatus,
)

logger = logging.getLogger(__name__)


class ConsistencyAnalysisService:
    def __init__(
        self,
        database,
        analyzer: ConsistencyAnalyzer | None = None,
    ) -> None:
        self.database = database
        self.analyzer = analyzer or ConsistencyAnalyzer()

    def analyze(
        self, request: ConsistencyAnalysisRequest
    ) -> ConsistencyAnalysisResponse:
        documents = []
        pages_by_document = {}
        for document_id in request.document_ids:
            document = self.database.get_document(document_id)
            if document is None:
                raise DocumentNotFoundError(
                    f"Document {document_id} was not found."
                )
            if document.status != DocumentStatus.READY:
                raise ValueError(
                    f"Document {document.filename} is not ready for analysis."
                )
            documents.append(document)
            pages_by_document[document_id] = self.database.get_pages(document_id)

        contradictions, outdated, missing, summaries = self.analyzer.analyze(
            documents,
            pages_by_document,
            request.question,
        )
        logger.info(
            "Consistency analysis completed for %d documents: %d conflicts, "
            "%d possible updates, %d gaps",
            len(documents),
            len(contradictions),
            len(outdated),
            len(missing),
        )
        notes = [
            "Findings are heuristic candidates, not verified legal, financial, or factual determinations.",
            "Sentence context is kept during matching; check dates, populations, assumptions, and source authority before resolving a finding.",
            "A missing-information result describes gaps visible in the selected text and does not prove that the information is absent elsewhere.",
        ]
        if not any(page.text.strip() for pages in pages_by_document.values() for page in pages):
            notes.append(
                "No extracted page text was available, so content-level analysis could not be performed."
            )
        elif not missing and not request.question:
            notes.append(
                "No explicit missing-information markers or unanswered document questions were found."
            )
        return ConsistencyAnalysisResponse(
            documents=summaries,
            contradictions=contradictions,
            outdated_information=outdated,
            missing_information=missing,
            analysis_notes=notes,
        )

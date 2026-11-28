import hashlib
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from uuid import UUID, uuid4

from evidence_ai.components.layout_detection import PageLayoutDetector
from evidence_ai.components.knowledge_graph import KnowledgeGraphExtractor
from evidence_ai.components.metadata_extraction import DocumentMetadataExtractor
from evidence_ai.components.upload_validation import UploadValidator
from evidence_ai.errors import (
    DocumentNotFoundError,
    DocumentProcessingError,
    EvidenceAIError,
    StorageError,
)
from evidence_ai.schemas import (
    BatchIngestionResult,
    DocumentClassification,
    DocumentMetadata,
    DocumentRecord,
    DocumentStatus,
    ExtractionResult,
    ExtractedPage,
    ProcessingStage,
    ProcessingStepRecord,
    ProcessingStepStatus,
)

logger = logging.getLogger(__name__)


class DocumentService:
    def __init__(
        self,
        settings,
        database,
        extractor,
        normalizer,
        classifier,
        chunker,
        embedder,
        vector_index,
        validator=None,
        layout_detector=None,
        metadata_extractor=None,
        knowledge_graph_extractor=None,
    ) -> None:
        self.settings = settings
        self.database = database
        self.extractor = extractor
        self.normalizer = normalizer
        self.classifier = classifier
        self.chunker = chunker
        self.embedder = embedder
        self.vector_index = vector_index
        self.validator = validator or UploadValidator(
            self.settings.max_upload_size_mb
        )
        self.layout_detector = layout_detector or PageLayoutDetector()
        self.metadata_extractor = metadata_extractor or DocumentMetadataExtractor()
        self.knowledge_graph_extractor = (
            knowledge_graph_extractor or KnowledgeGraphExtractor()
        )
        self.settings.uploads_dir.mkdir(parents=True, exist_ok=True)

    def validate_upload(
        self, filename: str, content: bytes, content_type: str | None = None
    ) -> str:
        return self.validator.validate(filename, content, content_type)

    def ingest(
        self,
        filename: str,
        content: bytes,
        content_type: str | None = None,
        progress_callback: Callable[[ProcessingStepRecord], None] | None = None,
    ) -> DocumentRecord:
        safe_name = self.validate_upload(filename, content, content_type)
        fingerprint = hashlib.sha256(content).hexdigest()
        existing = getattr(self.database, "get_ready_document_by_sha256", None)
        if existing is not None:
            match = existing(fingerprint)
            if match is not None:
                logger.info("Skipping duplicate document upload; existing_id=%s", match.id)
                return match
        failed_lookup = getattr(self.database, "get_failed_document_by_sha256", None)
        if failed_lookup is not None:
            failed_match = failed_lookup(fingerprint)
            if failed_match is not None:
                # Re-uploading identical content retries a failed ingest without
                # accumulating failed records or leaving partial index entries.
                try:
                    self._upload_path(failed_match.id).unlink(missing_ok=True)
                    if self.database.delete_document(failed_match.id):
                        with self.vector_index.locked():
                            self.vector_index.rebuild(self.database.list_vectors())
                    logger.info("Retrying failed document ingest; prior_id=%s", failed_match.id)
                except OSError:
                    logger.exception("Could not clean up failed upload before retry")
                    raise StorageError("Could not prepare the failed upload for retry.")
        document_id = str(uuid4())
        started = time.monotonic()
        now = datetime.now(timezone.utc)
        record = DocumentRecord(
            id=document_id,
            filename=safe_name,
            content_type="application/pdf",
            byte_size=len(content),
            sha256=fingerprint,
            status=DocumentStatus.PENDING,
            created_at=now,
            updated_at=now,
        )
        self.database.create_document(record)
        self.database.initialize_processing_steps(document_id)
        current_stage = ProcessingStage.VALIDATION
        extraction_result = ExtractionResult(pages=[])
        pages = []
        try:
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.IN_PROGRESS,
                callback=progress_callback,
            )
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.COMPLETED,
                {"filename": safe_name, "size_bytes": len(content)},
                progress_callback,
            )
            current_stage = ProcessingStage.IDENTIFICATION
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.IN_PROGRESS,
                callback=progress_callback,
            )
            self._write_upload(document_id, content)
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.COMPLETED,
                {
                    "document_id": document_id,
                    "sha256": record.sha256,
                    "stored_filename": f"{document_id}.pdf",
                },
                progress_callback,
            )

            self.database.update_document_status(
                document_id,
                DocumentStatus.PROCESSING,
                processing_stage=ProcessingStage.EXTRACTION,
            )
            current_stage = ProcessingStage.EXTRACTION
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.IN_PROGRESS,
                callback=progress_callback,
            )
            extraction_result = self._extract(content)
            pages = [
                page.model_copy(
                    update={"document_id": document_id, "filename": safe_name}
                )
                for page in extraction_result.pages
            ]
            if not pages:
                raise DocumentProcessingError("The PDF contains no pages.")
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.COMPLETED,
                {
                    "page_count": len(pages),
                    "scanned_page_count": extraction_result.scanned_page_count,
                    "ocr_page_count": extraction_result.ocr_page_count,
                    "ocr_status": self._ocr_status(pages),
                    "empty_page_count": sum(page.is_empty for page in pages),
                },
                progress_callback,
            )

            current_stage = ProcessingStage.PAGE_PROCESSING
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.IN_PROGRESS,
                callback=progress_callback,
            )
            pages = self.layout_detector.process(pages)
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.COMPLETED,
                {
                    "heading_count": sum(len(page.headings) for page in pages),
                    "table_count": sum(len(page.tables) for page in pages),
                    "list_item_count": sum(len(page.lists) for page in pages),
                },
                progress_callback,
            )

            current_stage = ProcessingStage.CLEANING
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.IN_PROGRESS,
                callback=progress_callback,
            )
            pages = [self.normalizer(page) for page in pages]
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.COMPLETED,
                {
                    "page_count": len(pages),
                    "empty_page_count": sum(page.is_empty for page in pages),
                },
                progress_callback,
            )
            if not any(page.text.strip() for page in pages):
                if any(
                    page.is_scanned and page.ocr_status == "disabled"
                    for page in pages
                ):
                    raise DocumentProcessingError(
                        "No text was extracted from scanned pages. Enable OCR to index this PDF."
                    )
                raise DocumentProcessingError(
                    "The document contains no text that can be indexed."
                )

            current_stage = ProcessingStage.CLASSIFICATION_METADATA
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.IN_PROGRESS,
                callback=progress_callback,
            )
            document_text = "\n".join(page.text for page in pages)
            classification_result = self.classifier.classify(document_text)
            if isinstance(classification_result, str):
                classification = DocumentClassification(
                    document_type=classification_result,
                    confidence=0.0,
                )
            else:
                classification = classification_result
            metadata: DocumentMetadata = self.metadata_extractor.extract(
                pages,
                extraction_result.pdf_metadata,
            )
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.COMPLETED,
                {
                    "document_type": classification.document_type,
                    "classification_confidence": classification.confidence,
                    "metadata_fields": sum(
                        value is not None
                        for value in metadata.model_dump().values()
                        if not isinstance(value, (list, dict))
                    ),
                    "section_count": len(metadata.major_sections),
                },
                progress_callback,
            )

            current_stage = ProcessingStage.CHUNKING
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.IN_PROGRESS,
                callback=progress_callback,
            )
            chunks = self.chunker.split(
                document_id,
                pages,
                filename=safe_name,
                document_type=classification.document_type,
                document_title=metadata.title,
            )
            if not chunks:
                raise DocumentProcessingError("The PDF did not produce any text chunks.")
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.COMPLETED,
                {"chunk_count": len(chunks)},
                progress_callback,
            )

            current_stage = ProcessingStage.EMBEDDING
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.IN_PROGRESS,
                callback=progress_callback,
            )
            vectors = self.embedder.embed_documents([chunk.text for chunk in chunks])
            if len(vectors) != len(chunks):
                raise DocumentProcessingError(
                    "The embedding service returned an invalid result."
                )
            chunks = [
                chunk.model_copy(update={"embedding": vector})
                for chunk, vector in zip(chunks, vectors)
            ]
            knowledge_graph = self.knowledge_graph_extractor.extract(
                document_id,
                pages,
                safe_name,
            )
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.COMPLETED,
                {"embedded_chunk_count": len(vectors)},
                progress_callback,
            )

            current_stage = ProcessingStage.INDEXING
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.IN_PROGRESS,
                callback=progress_callback,
            )
            with self.vector_index.locked():
                entries = self.database.list_vectors() + [
                    (chunk.id, chunk.embedding)
                    for chunk in chunks
                    if chunk.embedding is not None
                ]
                self.vector_index.rebuild(entries)
                self._report_stage(
                    document_id,
                    current_stage,
                    ProcessingStepStatus.COMPLETED,
                    {"indexed_chunk_count": len(chunks)},
                    progress_callback,
                )
                current_stage = ProcessingStage.PERSISTENCE
                self._report_stage(
                    document_id,
                    current_stage,
                    ProcessingStepStatus.IN_PROGRESS,
                    callback=progress_callback,
                )
                try:
                    self.database.save_processed_document(
                        document_id,
                        pages,
                        chunks,
                        classification,
                        metadata=metadata,
                        ocr_status=self._ocr_status(pages),
                        processing_duration_seconds=time.monotonic() - started,
                        knowledge_graph=knowledge_graph,
                    )
                except Exception:
                    self.vector_index.rebuild(self.database.list_vectors())
                    raise
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.COMPLETED,
                {"page_count": len(pages), "chunk_count": len(chunks)},
                progress_callback,
            )
            completed = self.database.get_document(document_id)
            if completed is None:
                raise DocumentNotFoundError(
                    f"Document {document_id} disappeared during processing."
                )
            return completed
        except Exception as exc:
            logger.exception("Document processing failed for %s", document_id)
            self._report_failure(
                document_id,
                current_stage,
                exc,
                progress_callback,
            )
            try:
                with self.vector_index.locked():
                    self.vector_index.rebuild(self.database.list_vectors())
            except Exception:
                logger.exception("Could not restore the vector index after a failed ingest")
            try:
                self.database.mark_document_failed(
                    document_id,
                    str(exc) if isinstance(exc, EvidenceAIError) else (
                        "Processing failed. Check application logs for details."
                    ),
                    processing_stage=current_stage,
                    processing_duration_seconds=time.monotonic() - started,
                    ocr_status=self._ocr_status(pages) if pages else None,
                )
            except Exception:
                logger.exception("Could not persist failed status for %s", document_id)
            if isinstance(exc, EvidenceAIError):
                raise
            raise DocumentProcessingError(
                "Document processing failed. Check application logs for details."
            ) from exc

    def ingest_batch(
        self,
        uploads: list[tuple[str, bytes, str | None]],
        progress_callback: Callable[[ProcessingStepRecord], None] | None = None,
    ) -> list[BatchIngestionResult]:
        results = []
        for filename, content, content_type in uploads:
            try:
                document = self.ingest(
                    filename,
                    content,
                    content_type,
                    progress_callback=progress_callback,
                )
                results.append(BatchIngestionResult(filename=filename, document=document))
            except Exception as exc:
                logger.exception("Batch ingestion failed for %s", filename)
                results.append(
                    BatchIngestionResult(
                        filename=filename,
                        error=(
                            str(exc)
                            if isinstance(exc, EvidenceAIError)
                            else "Processing failed. Check application logs for details."
                        ),
                    )
                )
        return results

    def _extract(self, content: bytes) -> ExtractionResult:
        extract_document = getattr(self.extractor, "extract_document", None)
        result = extract_document(content) if extract_document else self.extractor.extract(content)
        if isinstance(result, ExtractionResult):
            return result
        return ExtractionResult(pages=result)

    def _report_stage(
        self,
        document_id: str,
        stage: ProcessingStage,
        status: ProcessingStepStatus,
        details: dict | None = None,
        callback: Callable[[ProcessingStepRecord], None] | None = None,
    ) -> None:
        self.database.update_processing_step(
            document_id,
            stage,
            status,
            details=details,
        )
        if callback is not None:
            step = next(
                item
                for item in self.database.get_processing_steps(document_id)
                if item.stage == stage
            )
            try:
                callback(step)
            except Exception:
                logger.exception(
                    "Progress callback failed during %s for %s",
                    stage.value,
                    document_id,
                )

    def _report_failure(
        self,
        document_id: str,
        current_stage: ProcessingStage,
        error: Exception,
        callback: Callable[[ProcessingStepRecord], None] | None,
    ) -> None:
        try:
            self._report_stage(
                document_id,
                current_stage,
                ProcessingStepStatus.FAILED,
                {
                    "error": (
                        str(error)[:500]
                        if isinstance(error, EvidenceAIError)
                        else "Processing failed. See application logs for diagnostics."
                    )
                },
                callback,
            )
            steps = self.database.get_processing_steps(document_id)
            stage_order = list(ProcessingStage)
            failed_index = stage_order.index(current_stage)
            for step in steps:
                if (
                    stage_order.index(step.stage) > failed_index
                    and step.status == ProcessingStepStatus.PENDING
                ):
                    self._report_stage(
                        document_id,
                        step.stage,
                        ProcessingStepStatus.SKIPPED,
                        callback=callback,
                    )
        except Exception:
            logger.exception("Could not persist processing failure details for %s", document_id)

    @staticmethod
    def _ocr_status(pages: list[ExtractedPage]) -> str:
        scanned_pages = [page for page in pages if page.is_scanned]
        if not scanned_pages:
            return "not_needed"
        completed = sum(page.ocr_status == "completed" for page in scanned_pages)
        if completed == len(scanned_pages):
            return "completed"
        if completed:
            return "partial"
        if all(page.ocr_status == "disabled" for page in scanned_pages):
            return "disabled"
        return "failed"

    def list_documents(self) -> list[DocumentRecord]:
        return self.database.list_documents()

    def delete(self, document_id: str) -> None:
        document = self.database.get_document(document_id)
        if document is None:
            raise DocumentNotFoundError(f"Document {document_id} was not found.")
        path = self._upload_path(document_id)
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.exception("Could not remove stored PDF %s", document_id)
            raise StorageError("Could not remove the stored PDF.") from exc
        with self.vector_index.locked():
            if not self.database.delete_document(document_id):
                raise DocumentNotFoundError(f"Document {document_id} was not found.")
            self.vector_index.rebuild(self.database.list_vectors())

    def get_stored_pdf(self, document_id: str) -> tuple[Path, DocumentRecord]:
        try:
            normalized_id = str(UUID(document_id))
        except ValueError as exc:
            raise DocumentNotFoundError(
                f"Document {document_id} was not found."
            ) from exc
        document = self.database.get_document(normalized_id)
        if document is None:
            raise DocumentNotFoundError(f"Document {document_id} was not found.")
        path = self._upload_path(normalized_id)
        if not path.is_file():
            raise StorageError(f"The stored PDF for {document_id} is unavailable.")
        return path, document

    def _upload_path(self, document_id: str) -> Path:
        return self.settings.uploads_dir / f"{document_id}.pdf"

    def _write_upload(self, document_id: str, content: bytes) -> None:
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.settings.uploads_dir,
                prefix=f".{document_id}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, self._upload_path(document_id))
        except OSError as exc:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise StorageError("Could not safely store uploaded PDF.") from exc

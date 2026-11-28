import logging

from evidence_ai.errors import ComponentUnavailableError, DocumentProcessingError
from evidence_ai.schemas import ExtractionResult, ExtractedPage

logger = logging.getLogger(__name__)


class PyMuPDFExtractor:
    def __init__(
        self,
        ocr=None,
        ocr_enabled: bool = False,
        ocr_min_text_chars: int = 60,
        max_pages: int = 500,
        max_embedded_files: int = 0,
        max_page_area_points: float = 5000000,
    ) -> None:
        self.ocr = ocr
        self.ocr_enabled = ocr_enabled
        self.ocr_min_text_chars = ocr_min_text_chars
        self.max_pages = max_pages
        self.max_embedded_files = max_embedded_files
        self.max_page_area_points = max_page_area_points

    def extract(self, content: bytes) -> list[ExtractedPage]:
        return self.extract_document(content).pages

    def extract_document(self, content: bytes) -> ExtractionResult:
        try:
            import pymupdf
        except ImportError as exc:
            raise ComponentUnavailableError(
                "PDF extraction requires the PyMuPDF package."
            ) from exc

        try:
            document = pymupdf.open(stream=content, filetype="pdf")
            try:
                page_count = getattr(document, "page_count", None)
                if page_count is None:
                    page_count = len(document)
                if page_count > self.max_pages:
                    raise DocumentProcessingError(
                        f"PDF exceeds the {self.max_pages}-page processing limit."
                    )
                embedded_count = getattr(document, "embfile_count", lambda: 0)()
                if embedded_count > self.max_embedded_files:
                    raise DocumentProcessingError(
                        "PDF contains embedded files, which are not supported."
                    )
                pages = []
                scanned_page_count = 0
                ocr_page_count = 0
                for page_number, page in enumerate(document, start=1):
                    rect = getattr(page, "rect", None)
                    page_area = (
                        max(0, rect.width) * max(0, rect.height)
                        if rect is not None
                        else 0
                    )
                    if page_area > self.max_page_area_points:
                        raise DocumentProcessingError(
                            "PDF page dimensions exceed the processing limit."
                        )
                    page_result, scanned, ocr_used = self._extract_page(page, page_number)
                    pages.append(page_result)
                    scanned_page_count += int(scanned)
                    ocr_page_count += int(ocr_used)
                if not pages:
                    raise DocumentProcessingError("The PDF contains no pages.")
                metadata = getattr(document, "metadata", None) or {}
                return ExtractionResult(
                    pages=pages,
                    pdf_metadata={
                        str(key): value
                        for key, value in metadata.items()
                        if value is not None
                        and len(str(value)) <= 10000
                    },
                    scanned_page_count=scanned_page_count,
                    ocr_page_count=ocr_page_count,
                )
            finally:
                document.close()
        except DocumentProcessingError:
            raise
        except Exception as exc:
            logger.exception("PDF extraction failed")
            raise DocumentProcessingError("The PDF could not be read.") from exc

    def _extract_page(self, page, page_number: int) -> tuple[ExtractedPage, bool, bool]:
        text = page.get_text("text") or ""
        blocks = page.get_text("blocks") or []
        block_values = []
        top_lines = []
        bottom_lines = []
        height = getattr(getattr(page, "rect", None), "height", 0) or 0
        for block in blocks:
            if not isinstance(block, (tuple, list)) or len(block) < 5:
                continue
            block_text = str(block[4] or "").strip()
            if not block_text:
                continue
            block_values.append(block_text)
            if height:
                top, bottom = block[1], block[3]
                if bottom <= height * 0.15:
                    top_lines.extend(line.strip() for line in block_text.splitlines() if line.strip())
                if top >= height * 0.85:
                    bottom_lines.extend(line.strip() for line in block_text.splitlines() if line.strip())

        try:
            images = page.get_images(full=True)
            image_count = len(images)
        except (AttributeError, TypeError):
            images = []
            image_count = 0

        tables, table_error = self._extract_tables(page)
        extracted_text = text.strip()
        has_little_text = len(extracted_text) < self.ocr_min_text_chars
        width = getattr(getattr(page, "rect", None), "width", None)
        image_coverage = self._image_coverage(page, images, width, height)
        is_scanned = (
            image_count > 0
            and has_little_text
            and (image_coverage is None or image_coverage >= 0.2)
        )
        ocr_status = "not_needed"
        extraction_method = "pymupdf_text"
        ocr_used = False
        page_metadata = {
            "width": width,
            "height": height or None,
            "image_count": image_count,
            "image_coverage": image_coverage,
            "text_block_count": len(block_values),
            "top_lines": top_lines,
            "bottom_lines": bottom_lines,
        }
        if table_error:
            page_metadata["table_extraction_error"] = table_error

        if is_scanned:
            if not self.ocr_enabled:
                ocr_status = "disabled"
            elif self.ocr is None:
                ocr_status = "failed"
                page_metadata["ocr_error"] = "OCR is enabled but no provider is configured."
            else:
                try:
                    recognized = (self.ocr.extract_page(page) or "").strip()
                    if recognized:
                        extracted_text = (
                            f"{extracted_text}\n\n{recognized}".strip()
                            if extracted_text
                            else recognized
                        )
                        extraction_method = (
                            "pymupdf_text+tesseract_ocr"
                            if text.strip()
                            else "tesseract_ocr"
                        )
                        ocr_status = "completed"
                        ocr_used = True
                    else:
                        ocr_status = "no_text"
                except Exception as exc:
                    logger.warning(
                        "OCR failed for page %s: %s", page_number, exc, exc_info=True
                    )
                    ocr_status = "failed"
                    page_metadata["ocr_error"] = "OCR failed for this page."

        page_metadata["raw_char_count"] = len(text.strip())
        page_metadata["extracted_char_count"] = len(extracted_text)
        page = ExtractedPage(
            page_number=page_number,
            text=extracted_text,
            extraction_method=extraction_method,
            ocr_status=ocr_status,
            is_empty=not bool(extracted_text.strip()) and not tables and image_count == 0,
            is_scanned=is_scanned,
            has_little_text=len(extracted_text.strip()) < self.ocr_min_text_chars,
            paragraphs=block_values,
            tables=tables,
            page_metadata=page_metadata,
        )
        return page, is_scanned, ocr_used

    @staticmethod
    def _image_coverage(page, images, width, height) -> float | None:
        if not width or not height:
            return None
        get_rects = getattr(page, "get_image_rects", None)
        if get_rects is None:
            return None
        total_area = 0.0
        try:
            for image in images:
                if not image:
                    continue
                for rect in get_rects(image[0]):
                    total_area += max(0, rect.width) * max(0, rect.height)
        except Exception as exc:
            logger.debug("Could not calculate PDF image coverage: %s", exc)
            return None
        return min(1.0, total_area / (width * height))

    @staticmethod
    def _extract_tables(page) -> tuple[list[str], str | None]:
        try:
            finder = getattr(page, "find_tables", None)
            if finder is None:
                return [], None
            table_finder = finder()
            tables = []
            for table in getattr(table_finder, "tables", []):
                rows = table.extract()
                rendered_rows = [
                    " | ".join(str(cell or "").strip() for cell in row)
                    for row in rows
                ]
                rendered = "\n".join(row for row in rendered_rows if row.strip(" |"))
                if rendered:
                    tables.append(rendered)
            return tables, None
        except Exception as exc:
            logger.debug("Could not extract PDF table: %s", exc, exc_info=True)
            return [], "Table extraction failed for this page."

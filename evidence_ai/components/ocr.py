import io

from evidence_ai.errors import ComponentUnavailableError


class TesseractOCR:
    def __init__(self, language: str = "eng", timeout_seconds: float = 30) -> None:
        self.language = language
        self.timeout_seconds = timeout_seconds

    def extract_page(self, page) -> str:
        try:
            import pymupdf
            import pytesseract
            from PIL import Image
        except ImportError as exc:
            raise ComponentUnavailableError(
                "OCR requires the optional PyMuPDF, pytesseract, and Pillow packages."
            ) from exc

        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
        try:
            return pytesseract.image_to_string(
                image, lang=self.language, timeout=self.timeout_seconds
            )
        except pytesseract.TesseractNotFoundError as exc:
            raise ComponentUnavailableError(
                "Tesseract OCR is enabled but the Tesseract executable is not installed."
            ) from exc


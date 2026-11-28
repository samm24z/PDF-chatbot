import re
import unicodedata
from pathlib import Path

from evidence_ai.errors import UploadValidationError


class UploadValidator:
    def __init__(self, max_upload_size_mb: int) -> None:
        self.max_upload_size_mb = max_upload_size_mb

    def validate(
        self, filename: str, content: bytes, content_type: str | None = None
    ) -> str:
        # Treat client supplied names as display metadata only. Strip both
        # Windows and POSIX path components and control/format characters.
        raw_name = unicodedata.normalize("NFKC", str(filename or ""))
        safe_name = raw_name.replace("\\", "/").split("/")[-1].strip()
        safe_name = "".join(
            char for char in safe_name
            if unicodedata.category(char) not in {"Cc", "Cf", "Cs"}
        )
        safe_name = re.sub(r"[<>:\"|?*]", "_", safe_name).strip(" .")
        if not safe_name or Path(safe_name).suffix.casefold() != ".pdf":
            raise UploadValidationError("Only files with a .pdf extension are accepted.")
        if not content:
            raise UploadValidationError("The uploaded PDF is empty.")
        maximum_bytes = self.max_upload_size_mb * 1024 * 1024
        if len(content) > maximum_bytes:
            raise UploadValidationError(
                f"File exceeds the {self.max_upload_size_mb} MB upload limit."
            )
        if not content.startswith(b"%PDF-"):
            raise UploadValidationError(
                "The uploaded file does not have a valid PDF signature."
            )
        if content_type not in (None, "", "application/pdf", "application/octet-stream"):
            raise UploadValidationError(
                "The uploaded content type is not application/pdf."
            )
        return safe_name


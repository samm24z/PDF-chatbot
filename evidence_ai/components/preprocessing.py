import re
import unicodedata

from evidence_ai.schemas import ExtractedPage


def normalize_page(page: ExtractedPage) -> ExtractedPage:
    text = unicodedata.normalize("NFKC", page.text)
    text = text.replace("\x00", "").replace("\f", "\n")
    lines = []
    for line in text.splitlines():
        normalized_line = re.sub(r"[^\S\r\n]+", " ", line).strip()
        lines.append(normalized_line)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return page.model_copy(update={"text": text})


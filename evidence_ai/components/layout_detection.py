import math
import re
from collections import Counter

from evidence_ai.components.section_detection import SectionDetector
from evidence_ai.schemas import ExtractedPage


_LIST_LINE = re.compile(r"^\s*(?:[-*•▪]\s+|\d+[.)]\s+|[A-Za-z][.)]\s+)")


class PageLayoutDetector:
    def __init__(self) -> None:
        self.section_detector = SectionDetector()

    def process(self, pages: list[ExtractedPage]) -> list[ExtractedPage]:
        repeated_headers, repeated_footers = self._repeated_margin_lines(pages)
        processed = []
        current_section = None
        for page in pages:
            lines = page.text.splitlines()
            removed_headers = self._remove_margin_matches(lines, repeated_headers, from_top=True)
            removed_footers = self._remove_margin_matches(
                lines, repeated_footers, from_top=False
            )
            text = "\n".join(lines).strip()
            text = self._include_detected_tables(text, page.tables)
            headings = self.section_detector.detect(text)
            if headings:
                current_section = headings[-1][1]
            list_items = [line.strip() for line in text.splitlines() if _LIST_LINE.match(line)]
            paragraphs = self._paragraphs(text)
            metadata = dict(page.page_metadata)
            metadata.update(
                {
                    "repeated_headers_removed": removed_headers,
                    "repeated_footers_removed": removed_footers,
                    "heading_count": len(headings),
                    "list_item_count": len(list_items),
                    "paragraph_count": len(paragraphs),
                    "table_count": len(page.tables),
                    "cleaned_char_count": len(text),
                }
            )
            processed.append(
                page.model_copy(
                    update={
                        "text": text,
                        "headings": [heading for _, heading in headings],
                        "lists": list_items,
                        "paragraphs": paragraphs,
                        "section_heading": current_section,
                        "page_metadata": metadata,
                        "is_empty": (
                            not bool(text.strip())
                            and not page.tables
                            and not page.page_metadata.get("image_count", 0)
                        ),
                    }
                )
            )
        return processed

    def _repeated_margin_lines(
        self, pages: list[ExtractedPage]
    ) -> tuple[set[str], set[str]]:
        if len(pages) < 2:
            return set(), set()
        headers = Counter()
        footers = Counter()
        for page in pages:
            for value in set(page.page_metadata.get("top_lines", [])):
                headers[self._canonical(value)] += 1
            for value in set(page.page_metadata.get("bottom_lines", [])):
                footers[self._canonical(value)] += 1
        threshold = max(2, math.ceil(len(pages) * 0.5))
        return (
            {line for line, count in headers.items() if count >= threshold},
            {line for line, count in footers.items() if count >= threshold},
        )

    def _remove_margin_matches(
        self, lines: list[str], repeated: set[str], from_top: bool
    ) -> list[str]:
        removed = []
        indexes = range(min(3, len(lines))) if from_top else range(
            max(0, len(lines) - 3), len(lines)
        )
        for index in sorted(indexes, reverse=not from_top):
            line = lines[index]
            if line.strip() and self._canonical(line) in repeated:
                removed.append(line.strip())
                lines[index] = ""
            elif line.strip():
                break
        return removed

    @staticmethod
    def _canonical(value: str) -> str:
        return re.sub(r"\d+", "#", " ".join(value.casefold().split()))

    @staticmethod
    def _paragraphs(text: str) -> list[str]:
        paragraphs = [
            " ".join(line.strip() for line in block.splitlines() if line.strip())
            for block in re.split(r"\n\s*\n", text)
        ]
        paragraphs = [paragraph for paragraph in paragraphs if paragraph]
        if len(paragraphs) > 1:
            return paragraphs
        return [line.strip() for line in text.splitlines() if line.strip()]

    @staticmethod
    def _include_detected_tables(text: str, tables: list[str]) -> str:
        missing_tables = [table for table in tables if table.strip() and table not in text]
        if not missing_tables:
            return text
        table_text = "\n".join(f"[Table]\n{table}" for table in missing_tables)
        return f"{text}\n\n{table_text}".strip()


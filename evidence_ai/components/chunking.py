import math
import re
from collections.abc import Callable
from uuid import uuid4

from evidence_ai.components.section_detection import SectionDetector
from evidence_ai.schemas import ChunkData, ExtractedPage

_TOKEN = re.compile(r"\b[\w'-]+\b", re.UNICODE)
_TYPE_BUDGET_RATIO = {
    "academic_paper": 1.0,
    "research_document": 1.0,
    "report": 1.0,
    "book": 1.0,
    "technical_documentation": 1.1,
    "contract": 0.85,
    "policy": 0.9,
    "resume": 0.75,
    "invoice": 0.65,
    "meeting_notes": 0.8,
}


class TextChunker:
    def __init__(
        self,
        chunk_size: int,
        chunk_overlap: int,
        semantic_similarity: Callable[[str, str], float] | None = None,
        semantic_embedder=None,
        similarity_threshold: float = 0.12,
    ) -> None:
        if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_size must be positive and overlap smaller than size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.section_detector = SectionDetector()
        self.semantic_similarity = semantic_similarity
        self.semantic_embedder = semantic_embedder
        self.similarity_threshold = similarity_threshold

    def split(
        self,
        document_id: str,
        pages: list[ExtractedPage],
        filename: str = "",
        document_type: str = "general_document",
        document_title: str | None = None,
    ) -> list[ChunkData]:
        units = self._units(pages)
        if not units:
            return []
        similarity_scores = self._similarities(units)
        type_ratio = _TYPE_BUDGET_RATIO.get(document_type, 1.0)
        token_budget = max(32, int((self.chunk_size // 4) * type_ratio))
        chunks = []
        current = []
        current_chars = 0
        current_tokens = 0

        def append_chunk() -> None:
            nonlocal current, current_chars, current_tokens
            if not current:
                return
            text = "\n\n".join(unit["text"] for unit in current).strip()
            if text:
                chunk_id = str(uuid4())
                page_start = min(unit["page"] for unit in current)
                page_end = max(unit["page"] for unit in current)
                chunk_section = next(
                    (unit["section"] for unit in current if unit["section"]),
                    None,
                )
                chunks.append(
                    ChunkData(
                        id=chunk_id,
                        embedding_id=chunk_id,
                        document_id=document_id,
                        filename=filename,
                        page_number=page_start,
                        page_start=page_start,
                        page_end=page_end,
                        start_char=current[0]["offset"],
                        end_char=current[-1]["offset"] + len(current[-1]["text"]),
                        section=chunk_section,
                        text=text,
                        document_type=document_type,
                        token_count=self._estimate_tokens(text),
                        metadata={
                            "chunking_strategy": "paragraph_section_semantic",
                            "token_estimate": self._estimate_tokens(text),
                            "document_title": document_title,
                        },
                    )
                )
            current = []
            current_chars = 0
            current_tokens = 0

        previous_unit = None
        for index, unit in enumerate(units):
            similarity = similarity_scores[index - 1] if index else 1.0
            page_changed = bool(current and unit["page"] != current[-1]["page"])
            section_changed = bool(
                current
                and unit["section"]
                and current[-1]["section"]
                and unit["section"] != current[-1]["section"]
            )
            semantic_boundary = bool(
                current
                and previous_unit
                and similarity < self.similarity_threshold
                and not unit["is_heading"]
                and not previous_unit["is_heading"]
            )
            if page_changed or section_changed or semantic_boundary:
                append_chunk()

            parts = self._split_long_unit(unit, token_budget)
            for part_index, part in enumerate(parts):
                part_chars = len(part["text"])
                part_tokens = self._estimate_tokens(part["text"])
                if current and (
                    current_chars + part_chars > self.chunk_size
                    or current_tokens + part_tokens > token_budget
                ):
                    append_chunk()
                current.append(part)
                current_chars += part_chars + (2 if len(current) > 1 else 0)
                current_tokens += part_tokens
                if part_index < len(parts) - 1:
                    append_chunk()
            previous_unit = unit
        append_chunk()
        return chunks

    def _units(self, pages: list[ExtractedPage]) -> list[dict]:
        units = []
        running_section = None
        for page in pages:
            text = page.text.strip()
            if not text:
                continue
            headings = self.section_detector.detect(text)
            page_section = (
                page.section_heading or running_section
                if not page.headings and not headings
                else None
            )
            paragraphs = page.paragraphs or [
                block.strip()
                for block in re.split(r"\n\s*\n", text)
                if block.strip()
            ]
            offset = 0
            for paragraph in paragraphs:
                paragraph = paragraph.strip()
                if not paragraph:
                    continue
                paragraph_offset = text.find(paragraph, offset)
                if paragraph_offset < 0:
                    paragraph_offset = offset
                offset = paragraph_offset + len(paragraph)
                section = self.section_detector.section_at(paragraph_offset, headings)
                if not section and paragraph in page.headings:
                    section = paragraph
                if section:
                    running_section = section
                elif page_section:
                    running_section = page_section
                is_heading = paragraph in page.headings or (
                    len(paragraph.splitlines()) == 1
                    and any(
                        heading == paragraph
                        for _, heading in headings
                    )
                )
                units.append(
                    {
                        "text": paragraph,
                        "page": page.page_number,
                        "section": running_section,
                        "offset": paragraph_offset,
                        "is_heading": is_heading,
                    }
                )
        return units

    def _similarities(self, units: list[dict]) -> list[float]:
        if len(units) < 2:
            return []
        texts = [unit["text"] for unit in units]
        if self.semantic_embedder is not None:
            vectors = self.semantic_embedder.embed_documents(texts)
            return [
                self._cosine(vectors[index - 1], vectors[index])
                for index in range(1, len(vectors))
            ]
        if self.semantic_similarity is not None:
            return [
                self.semantic_similarity(texts[index - 1], texts[index])
                for index in range(1, len(texts))
            ]
        return [
            self._lexical_similarity(texts[index - 1], texts[index])
            for index in range(1, len(texts))
        ]

    def _split_long_unit(self, unit: dict, token_budget: int) -> list[dict]:
        text = unit["text"]
        max_chars = min(self.chunk_size, token_budget * 4)
        if len(text) <= max_chars:
            return [unit]
        parts = []
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                boundary = max(
                    text.rfind(". ", start + max_chars // 2, end),
                    text.rfind(" ", start + max_chars // 2, end),
                )
                if boundary > start:
                    end = boundary + int(text[boundary] == ".")
            part = dict(unit)
            part["text"] = text[start:end].strip()
            part["offset"] = unit["offset"] + start
            if part["text"]:
                parts.append(part)
            if end >= len(text):
                break
            start = max(start + 1, end - self.chunk_overlap)
        return parts

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(1, math.ceil(len(_TOKEN.findall(text)) * 1.2))

    @staticmethod
    def _lexical_similarity(left: str, right: str) -> float:
        left_tokens = {token.casefold() for token in _TOKEN.findall(left) if len(token) > 3}
        right_tokens = {token.casefold() for token in _TOKEN.findall(right) if len(token) > 3}
        union = left_tokens | right_tokens
        return len(left_tokens & right_tokens) / len(union) if union else 1.0

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        if not left or len(left) != len(right):
            return 0.0
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0

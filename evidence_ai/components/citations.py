import re

from evidence_ai.schemas import Citation, RetrievedChunk


class CitationGenerator:
    def sanitize_answer(self, answer: str, sources: dict[str, RetrievedChunk]) -> str:
        allowed = {f"[{source_id}]" for source_id in sources}
        sanitized = re.sub(r"\[([^\]]*)\]", lambda match: match.group(0) if match.group(0) in allowed else "", answer)
        return re.sub(r"[ \t]{2,}", " ", sanitized).strip()

    def generate(
        self,
        sources: dict[str, RetrievedChunk],
        source_ids: list[str] | None = None,
        supporting_terms: dict[str, list[str]] | None = None,
    ) -> list[Citation]:
        citations = []
        selected_ids = source_ids if source_ids is not None else list(sources)
        supporting_terms = supporting_terms or {}
        for source_id in selected_ids:
            chunk = sources.get(source_id)
            if chunk is None:
                continue
            matched_terms = supporting_terms.get(source_id, [])
            reason = (
                "The cited passage contains matching evidence terms: "
                + ", ".join(matched_terms[:8])
                if matched_terms
                else "Selected as relevant evidence for the question."
            )
            citations.append(
                Citation(
                    source_id=source_id,
                    document_id=chunk.document_id,
                    document_title=chunk.metadata.get("document_title")
                    or chunk.filename,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    section=chunk.section,
                    excerpt=chunk.text[:400],
                    relevance_score=chunk.relevance_score or 0.0,
                    support_reason=reason,
                )
            )
        return citations


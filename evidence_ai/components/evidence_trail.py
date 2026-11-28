import re

from evidence_ai.schemas import (
    EvidenceTrail,
    EvidenceTrailItem,
    EvidenceTrailStage,
    GroundedAnswer,
    QueryUnderstanding,
    RetrievedChunk,
)

_SOURCE_MARKER = re.compile(r"\[(S\d+)\]")


class EvidenceTrailBuilder:
    """Builds a user-facing trace from real retrieval and grounding artifacts."""

    def build(
        self,
        question: str,
        understanding: QueryUnderstanding,
        sources: dict[str, RetrievedChunk],
        answer: GroundedAnswer,
        *,
        mode: str = "Ask Anything",
        search_details: list[str] | None = None,
    ) -> EvidenceTrail:
        citations = {item.source_id: item for item in answer.citations}
        document_rows: dict[str, EvidenceTrailItem] = {}
        for source_id, chunk in sources.items():
            document_rows.setdefault(
                chunk.document_id,
                EvidenceTrailItem(
                    title=chunk.metadata.get("document_title") or chunk.filename,
                    detail=f"{chunk.filename} · {len([c for c in sources.values() if c.document_id == chunk.document_id])} passage(s) used in the answer context.",
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                ),
            )

        evidence_items = []
        for source_id, chunk in list(sources.items())[:20]:
            page_start = chunk.page_start or chunk.page_number
            page_end = chunk.page_end or page_start
            page_label = (
                f"page {page_start}"
                if page_start == page_end
                else f"pages {page_start}–{page_end}"
            )
            evidence_items.append(
                EvidenceTrailItem(
                    title=f"[{source_id}] {chunk.metadata.get('document_title') or chunk.filename}",
                    detail=f"{page_label} · retrieval score {chunk.relevance_score if chunk.relevance_score is not None else chunk.score:.2f}",
                    source_id=source_id,
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page_start=page_start,
                    page_end=page_end,
                    excerpt=chunk.text[:1200],
                    score=chunk.relevance_score if chunk.relevance_score is not None else chunk.score,
                )
            )

        relationship_items = []
        for line in re.split(r"\n+|(?<=[.!?])\s+", answer.answer):
            referenced = list(dict.fromkeys(_SOURCE_MARKER.findall(line)))
            valid = [source_id for source_id in referenced if source_id in citations]
            claim = _SOURCE_MARKER.sub("", line).strip(" \t-*|:")
            if claim and valid:
                relationship_items.append(
                    EvidenceTrailItem(
                        title=claim[:180],
                        detail="Validated citation link: " + ", ".join(valid),
                        related_source_ids=valid,
                    )
                )

        claim_result = (
            f" · supported claims: {answer.claims_supported}/{answer.claims_checked}"
            if answer.claims_checked
            else ""
        )
        invalid_result = (
            f" · invalid citations removed: {answer.invalid_citation_count}"
            if answer.invalid_citation_count
            else ""
        )
        validation_summary = (
            f"Grounding status: {'passed' if answer.grounded else 'not passed'}"
            f"{claim_result} · confidence: {answer.confidence_label}"
            f" · evidence coverage: {answer.evidence_coverage}{invalid_result}."
        )
        validation_items = [
            EvidenceTrailItem(title="Citation validation", detail=validation_summary)
        ]
        validation_items.extend(
            EvidenceTrailItem(title="Validation note", detail=note)
            for note in answer.grounding_notes
        )
        validation_items.extend(
            EvidenceTrailItem(
                title=f"[{citation.source_id}] {citation.filename}",
                detail=f"Page {citation.page_start or citation.page_number} · {citation.support_reason}",
                source_id=citation.source_id,
                document_id=citation.document_id,
                filename=citation.filename,
                page_start=citation.page_start or citation.page_number,
                page_end=citation.page_end or citation.page_number,
                excerpt=citation.excerpt,
            )
            for citation in answer.citations
        )
        mode_key = mode.casefold().replace(" ", "_")
        synthesis_summary = (
            "Structured values were identified from retrieved passages using local extraction patterns."
            if mode_key == "data_extraction"
            else "The response was generated from the evidence passages shown above."
            if sources
            else "No evidence context was available for synthesis."
        )
        validation_detail = (
            "No evidence passages were available for citation validation."
            if not sources
            else "Each extracted value references a source passage from which the value was detected."
            if mode_key == "data_extraction" and answer.citations
            else "No extracted values with source citations were returned."
            if mode_key == "data_extraction"
            else validation_summary
        )
        validation_status = (
            "not_found"
            if not sources
            else "completed"
            if answer.grounded
            else "partial"
        )
        processing_method = (
            "Local extraction patterns scanned retrieved passages for supported dates, amounts, requirements, and names."
            if mode_key == "data_extraction" and sources
            else "No passages entered the extraction step."
            if mode_key == "data_extraction"
            else "The application supplied retrieved passages and task instructions to the answer generator; this trace shows outputs and citations, not private model reasoning."
            if sources
            else "The answer generator was not called because no evidence context was available."
        )

        stages = [
            EvidenceTrailStage(
                id="question",
                title="User question",
                status="completed",
                summary="Question received for " + mode.replace("_", " ").title() + ".",
                items=[EvidenceTrailItem(title="Question", detail=question)],
            ),
            EvidenceTrailStage(
                id="interpretation",
                title="Query interpretation",
                status="completed",
                summary=f"Classified as {understanding.intent.replace('_', ' ')}.",
                items=[
                    EvidenceTrailItem(title="Retrieval query", detail=understanding.retrieval_query),
                    *([EvidenceTrailItem(title="Follow-up context", detail="The previous user question was included in retrieval.")] if understanding.rewritten else []),
                    *[
                        EvidenceTrailItem(title="Research operation", detail=detail)
                        for detail in (search_details or [])
                    ],
                ],
            ),
            EvidenceTrailStage(
                id="documents",
                title="Relevant documents",
                status="completed" if document_rows else "not_found",
                summary=f"{len(document_rows)} document(s) contributed passages to the answer context.",
                items=list(document_rows.values()),
            ),
            EvidenceTrailStage(
                id="evidence",
                title="Retrieved evidence",
                status="completed" if evidence_items else "not_found",
                summary=f"{len(sources)} passage(s) were admitted to the answer context.",
                items=evidence_items,
            ),
            EvidenceTrailStage(
                id="relationships",
                title="Evidence relationships",
                status="completed" if relationship_items else "not_found",
                summary=(
                    f"{len(relationship_items)} answer statement(s) link to validated citations."
                    if relationship_items
                    else "No cited answer statements were available to link."
                ),
                items=relationship_items,
            ),
            EvidenceTrailStage(
                id="synthesis",
                title="Answer synthesis",
                status="completed" if sources else "not_found",
                summary=synthesis_summary,
                items=[EvidenceTrailItem(title="Processing method", detail=processing_method)],
            ),
            EvidenceTrailStage(
                id="validation",
                title="Citation validation",
                status=validation_status,
                summary=validation_detail,
                items=validation_items,
            ),
            EvidenceTrailStage(
                id="answer",
                title="Final answer",
                status="completed" if answer.answer else "not_found",
                summary="User-facing answer returned by the application.",
                items=[EvidenceTrailItem(title="Answer", detail=answer.answer)],
            ),
        ]
        return EvidenceTrail(stages=stages)

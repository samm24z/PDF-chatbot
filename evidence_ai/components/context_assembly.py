from evidence_ai.schemas import RetrievedChunk


class ContextAssembler:
    def assemble(
        self, chunks: list[RetrievedChunk], max_chars: int
    ) -> tuple[str, dict[str, RetrievedChunk]]:
        parts = []
        sources = {}
        used = 0
        for position, chunk in enumerate(chunks, start=1):
            source_id = f"S{position}"
            page_start = chunk.page_start or chunk.page_number
            page_end = chunk.page_end or page_start
            page_label = (
                f"page {page_start}"
                if page_start == page_end
                else f"pages {page_start}-{page_end}"
            )
            header = (
                f"[{source_id}] {chunk.filename}, {page_label}"
                f"{', ' + chunk.section if chunk.section else ''}"
            )
            remaining = max_chars - used - len(header) - 1
            if remaining <= 0:
                break
            excerpt = chunk.text[:remaining]
            if not excerpt.strip():
                break
            passage = f"{header}\n{excerpt}"
            parts.append(passage)
            sources[source_id] = chunk.model_copy(update={"text": excerpt})
            used += len(passage)
            if used >= max_chars:
                break
        return "\n\n".join(parts), sources


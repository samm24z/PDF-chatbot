import re

from evidence_ai.schemas import RetrievedChunk


class LexicalReranker:
    _stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "does",
        "for", "from", "how", "in", "is", "it", "of", "on", "or", "that",
        "the", "this", "to", "was", "what", "when", "where", "which", "who",
        "why", "with",
    }

    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        terms = {
            term
            for term in re.findall(r"\w+", query.casefold())
            if len(term) > 2 and term not in self._stop_words
        }
        if not terms:
            return sorted(chunks, key=lambda chunk: chunk.score, reverse=True)

        def rank(chunk: RetrievedChunk) -> tuple[float, float, float]:
            chunk_terms = set(re.findall(r"\w+", chunk.text.casefold()))
            overlap = len(terms & chunk_terms) / len(terms)
            return (
                overlap,
                chunk.semantic_score or 0.0,
                chunk.score,
            )

        return sorted(chunks, key=rank, reverse=True)


import re

from evidence_ai.schemas import RetrievedChunk

_STOP_WORDS = {
    "about", "after", "also", "and", "are", "because", "been", "before",
    "being", "between", "both", "could", "does", "during", "each", "from",
    "have", "into", "more", "most", "other", "over", "should", "that",
    "their", "them", "there", "these", "they", "this", "those", "through",
    "under", "using", "was", "were", "what", "when", "where", "which",
    "while", "with", "would", "your",
}


class EvidenceSelector:
    def __init__(self, minimum_relevance: float = 0.12) -> None:
        self.minimum_relevance = minimum_relevance

    def select(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        limit: int,
    ) -> list[RetrievedChunk]:
        if not chunks or limit <= 0:
            return []
        query_terms = {
            term
            for term in re.findall(r"\w+", question.casefold())
            if (len(term) > 2 or term.isdigit()) and term not in _STOP_WORDS
        }
        ranked = []
        for chunk in chunks:
            chunk_terms = set(re.findall(r"\w+", chunk.text.casefold()))
            lexical = (
                len(query_terms & chunk_terms) / len(query_terms)
                if query_terms
                else 0.0
            )
            semantic = chunk.semantic_score or 0.0
            relevance = max(lexical, semantic)
            if relevance >= self.minimum_relevance:
                ranked.append(
                    chunk.model_copy(update={"relevance_score": min(1.0, relevance)})
                )
        ranked.sort(
            key=lambda chunk: (
                chunk.relevance_score or 0.0,
                chunk.score,
            ),
            reverse=True,
        )
        return ranked[:limit]

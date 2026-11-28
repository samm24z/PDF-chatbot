import re

from evidence_ai.schemas import QueryUnderstanding


_FOLLOW_UP_OPENERS = re.compile(
    r"^(?:and\b|also\b|what about\b|how about\b|why\b|how\b|when\b|where\b|"
    r"who\b|which\b|does\b|did\b|is\b|was\b|can you\b|tell me more\b)",
    re.IGNORECASE,
)
_REFERENCE_WORDS = re.compile(
    r"\b(?:it|its|they|them|their|this|that|these|those|there|same|earlier|above)\b",
    re.IGNORECASE,
)


class QueryUnderstandingService:
    def understand(
        self,
        question: str,
        previous_user_question: str | None = None,
    ) -> QueryUnderstanding:
        normalized = " ".join(question.split())
        is_follow_up = bool(
            previous_user_question
            and (
                _REFERENCE_WORDS.search(normalized)
                or _FOLLOW_UP_OPENERS.search(normalized)
                and len(normalized.split()) <= 12
            )
        )
        retrieval_query = normalized
        if is_follow_up:
            retrieval_query = (
                f"{' '.join(previous_user_question.split())} {normalized}"
            )
        intent = self._classify(normalized, is_follow_up)
        return QueryUnderstanding(
            original_question=normalized,
            retrieval_query=retrieval_query,
            intent=intent,
            rewritten=is_follow_up,
        )

    @staticmethod
    def _classify(question: str, is_follow_up: bool) -> str:
        normalized = question.casefold()
        if is_follow_up:
            return "follow_up"
        if re.search(r"\b(compare|comparison|difference|similar|versus|vs\.?)\b", normalized):
            return "comparison"
        if re.search(r"\b(summarize|summary|overview|main points|key points)\b", normalized):
            return "summary"
        if re.search(r"\b(define|definition|what does .+ mean|meaning of)\b", normalized):
            return "definition"
        if re.search(r"\b(why|how|explain|impact|implication)\b", normalized):
            return "exploratory"
        return "fact_lookup"

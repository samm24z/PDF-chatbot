import re
from collections.abc import Sequence


_STOP_WORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "because",
    "been",
    "before",
    "being",
    "between",
    "both",
    "could",
    "does",
    "during",
    "each",
    "for",
    "from",
    "have",
    "into",
    "is",
    "it",
    "more",
    "most",
    "not",
    "of",
    "on",
    "or",
    "over",
    "should",
    "that",
    "the",
    "their",
    "them",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "under",
    "using",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "with",
    "would",
    "your",
}


def terms(text: str) -> set[str]:
    return {
        term
        for term in re.findall(r"\w+", text.casefold())
        if (len(term) > 2 or term.isdigit()) and term not in _STOP_WORDS
    }


def token_f1(first: str, second: str) -> float:
    first_terms = terms(first)
    second_terms = terms(second)
    if not first_terms or not second_terms:
        return 0.0
    overlap = len(first_terms & second_terms)
    precision = overlap / len(first_terms)
    recall = overlap / len(second_terms)
    if not precision + recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def retrieval_metrics(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> dict[str, float | None]:
    if not relevant_ids:
        return {
            "recall_at_k": None,
            "precision_at_k": None,
            "mean_reciprocal_rank": None,
            "hit_rate_at_k": None,
        }

    top_k = list(retrieved_ids[:k])
    relevant_retrieved = set(top_k) & relevant_ids
    first_relevant_rank = next(
        (
            rank
            for rank, item_id in enumerate(top_k, start=1)
            if item_id in relevant_ids
        ),
        None,
    )
    return {
        "recall_at_k": len(relevant_retrieved) / len(relevant_ids),
        "precision_at_k": len(relevant_retrieved) / k,
        "mean_reciprocal_rank": (
            1.0 / first_relevant_rank if first_relevant_rank else 0.0
        ),
        "hit_rate_at_k": 1.0 if relevant_retrieved else 0.0,
    }


def context_relevance(query: str, passages: Sequence[str]) -> float | None:
    query_terms = terms(query)
    if not query_terms:
        return None
    if not passages:
        return 0.0
    return sum(
        len(query_terms & terms(passage)) / len(query_terms)
        for passage in passages
    ) / len(passages)


def mean(values: Sequence[float | None]) -> float | None:
    available = [value for value in values if value is not None]
    if not available:
        return None
    return sum(available) / len(available)

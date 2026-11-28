import re

from evidence_ai.schemas import RetrievedChunk


class GroundingChecker:
    _stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "during",
        "for", "from", "in", "into", "is", "it", "its", "may", "not", "of",
        "on", "or", "that", "the", "this", "to", "was", "were", "with",
    }

    def __init__(self, minimum_overlap: float = 0.2) -> None:
        self.minimum_overlap = minimum_overlap

    def is_grounded(self, answer: str, chunks: list[RetrievedChunk]) -> bool:
        if not answer.strip() or not chunks:
            return False
        sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
        checked = 0
        for sentence in sentences:
            answer_terms = self._terms(sentence)
            if len(answer_terms) < 3:
                continue
            checked += 1
            supported = False
            for chunk in chunks:
                score, matched_terms = self.claim_support(sentence, chunk.text)
                if score >= self.minimum_overlap and len(matched_terms) >= 2:
                    supported = True
                    break
            if not supported:
                return False
        return checked > 0

    def claim_support(self, claim: str, evidence: str) -> tuple[float, set[str]]:
        claim_terms = self._terms(claim)
        if not claim_terms:
            return 0.0, set()
        evidence_terms = self._terms(evidence)
        matched_terms = claim_terms & evidence_terms
        return len(matched_terms) / len(claim_terms), matched_terms

    def _terms(self, text: str) -> set[str]:
        return {
            term
            for term in re.findall(r"\w+", text.casefold())
            if (len(term) > 2 or term.isdigit())
            and term not in self._stop_words
        }


import re
from collections import defaultdict

from evidence_ai.components.grounding import GroundingChecker
from evidence_ai.schemas import GroundingAssessment, RetrievedChunk

_CITATION = re.compile(r"\[S(\d+)\]")
_BRACKETED_TEXT = re.compile(r"\[([^\]]*)\]")
_MODEL_PAGE_REFERENCE = re.compile(
    r"\b(?:pages?|p\.)\s*\d+(?:\s*[-–]\s*\d+)?\b",
    re.IGNORECASE,
)
_MODEL_FILENAME = re.compile(r"\b[\w.-]+\.pdf\b", re.IGNORECASE)
_HEADING_PREFIX = re.compile(
    r"^\s*(?:#+\s*)?(?:explicit(?:ly stated)? facts?|"
    r"reasonable interpretations?|inferences?|contradictions?|"
    r"missing information)\s*:\s*",
    re.IGNORECASE,
)


class CitationValidator:
    def __init__(self, grounding_checker: GroundingChecker) -> None:
        self.grounding_checker = grounding_checker

    def validate(
        self,
        answer: str,
        sources: dict[str, RetrievedChunk],
        evidence_sufficient: bool = True,
    ) -> GroundingAssessment:
        invalid_citations = []
        used_source_ids = []
        supporting_terms: dict[str, set[str]] = defaultdict(set)
        unsupported_claims = []
        uncited_claims = []
        claims = 0
        supported = 0

        for match in _CITATION.finditer(answer):
            source_id = f"S{match.group(1)}"
            if source_id not in sources:
                invalid_citations.append(source_id)

        sanitized_answer = self._remove_untrusted_bracket_citations(answer, sources)
        for sentence in self._sentences(sanitized_answer):
            claim = _HEADING_PREFIX.sub("", sentence).strip(" -*\t")
            claim = _CITATION.sub("", claim).strip()
            if not self._is_substantive_claim(claim):
                continue
            claims += 1
            cited_ids = [
                f"S{match.group(1)}"
                for match in _CITATION.finditer(sentence)
                if f"S{match.group(1)}" in sources
            ]
            if not cited_ids:
                uncited_claims.append(claim)
                unsupported_claims.append(claim)
                continue

            support = []
            for source_id in cited_ids:
                score, matched_terms = self.grounding_checker.claim_support(
                    claim,
                    sources[source_id].text,
                )
                if (
                    score >= self.grounding_checker.minimum_overlap
                    and len(matched_terms) >= 2
                ):
                    support.append((source_id, score, matched_terms))
            if not support:
                unsupported_claims.append(claim)
                continue
            supported += 1
            for source_id, _, matched_terms in support:
                supporting_terms[source_id].update(matched_terms)
                if source_id not in used_source_ids:
                    used_source_ids.append(source_id)

        complete = bool(claims) and supported == claims and evidence_sufficient
        coverage = (
            "complete"
            if complete
            else "partial"
            if supported
            else "none"
        )
        used_scores = [
            sources[source_id].relevance_score or 0.0
            for source_id in used_source_ids
        ]
        confidence = (
            "high"
            if complete and used_scores and min(used_scores) >= 0.65
            else "medium"
            if complete
            else "low"
        )
        notes = []
        if not evidence_sufficient:
            notes.append("Retrieved evidence did not meet the minimum relevance threshold.")
        if uncited_claims:
            notes.append("At least one factual claim had no valid citation.")
        if invalid_citations:
            notes.append("Unknown citation markers were removed.")
        if unsupported_claims and not uncited_claims:
            notes.append("At least one cited passage did not support its claim.")
        if not claims:
            notes.append("No verifiable factual claims were found in the generated answer.")
        return GroundingAssessment(
            grounded=complete,
            confidence_label=confidence,
            evidence_coverage=coverage,
            claims_checked=claims,
            claims_supported=supported,
            unsupported_claims=unsupported_claims,
            uncited_claims=uncited_claims,
            invalid_citations=list(dict.fromkeys(invalid_citations)),
            used_source_ids=used_source_ids,
            supporting_terms={
                source_id: sorted(terms)
                for source_id, terms in supporting_terms.items()
            },
            sanitized_answer=sanitized_answer,
            notes=notes,
        )

    @staticmethod
    def _sentences(answer: str) -> list[str]:
        sentences = []
        for line in answer.splitlines():
            if line.lstrip().startswith("|"):
                cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
                if cells and re.search(r"\b(dimension|category|aspect)\b", cells[0], re.I):
                    continue
                line_parts = [
                    cell
                    for cell in cells[1:]
                    if cell and not re.fullmatch(r":?-{3,}:?", cell)
                ]
            else:
                line_parts = [line]

            for line_part in line_parts:
                parts = re.split(r"(?<=[.!?])\s+", line_part)
                for part in parts:
                    part = part.strip()
                    if not part:
                        continue
                    leading_citations = re.match(r"^((?:\[S\d+\]\s*)+)(.*)$", part)
                    if leading_citations and sentences:
                        sentences[-1] = (
                            f"{sentences[-1]} {leading_citations.group(1).strip()}"
                        )
                        part = leading_citations.group(2).strip()
                    if not part:
                        continue
                    if re.fullmatch(r"(?:\[S\d+\]\s*)+", part) and sentences:
                        sentences[-1] = f"{sentences[-1]} {part.strip()}"
                    else:
                        sentences.append(part)
        return sentences

    @staticmethod
    def _is_substantive_claim(claim: str) -> bool:
        if not claim or claim.endswith(":"):
            return False
        if re.match(
            r"^(?:not found|not stated|not specified|not addressed|"
            r"no evidence|insufficient evidence|n/?a)\b",
            claim,
            re.IGNORECASE,
        ):
            return False
        terms = re.findall(r"\b[\w'-]+\b", claim.casefold())
        return len([term for term in terms if len(term) > 2]) >= 2

    @staticmethod
    def _remove_untrusted_bracket_citations(
        answer: str,
        sources: dict[str, RetrievedChunk],
    ) -> str:
        allowed = {f"[{source_id}]" for source_id in sources}
        sanitized = _BRACKETED_TEXT.sub(
            lambda match: match.group(0) if match.group(0) in allowed else "",
            answer,
        )
        sanitized = _MODEL_PAGE_REFERENCE.sub("", sanitized)
        sanitized = _MODEL_FILENAME.sub("", sanitized)
        return re.sub(r"[ \t]{2,}", " ", sanitized).strip()

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from itertools import combinations
from evidence_ai.schemas import (
    ConsistencyCitation,
    ConsistencyDocument,
    ConsistencyFinding,
    ConsistencyStatement,
    DocumentRecord,
    ExtractedPage,
    MissingInformationGap,
)

_MONTH = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?"
)
_DATE_PATTERNS = (
    re.compile(
        rf"\b(?:{_MONTH})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b\d{{1,2}}\s+(?:{_MONTH})\s+\d{{4}}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    re.compile(r"\b(?:19|20)\d{2}\b"),
)
_CURRENCY_PATTERN = re.compile(
    r"(?:[$€£¥]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:thousand|million|billion|k|m|b))?"
    r"|\b\d[\d,]*(?:\.\d+)?\s?(?:USD|EUR|GBP|JPY)\b)",
    re.IGNORECASE,
)
_NUMBER_PATTERN = re.compile(
    r"\b\d[\d,]*(?:\.\d+)?\s?(?:%|percent(?:age)?|basis points?|"
    r"days?|weeks?|months?|years?|users?|employees?|customers?|"
    r"units?|items?|points?)?\b",
    re.IGNORECASE,
)
_MODAL_PATTERN = re.compile(
    r"\b(?:must\s+not|shall\s+not|should\s+not|may\s+not|will\s+not|"
    r"is\s+not\s+required\s+to|is\s+required\s+to|must|shall|should|may|will)\b",
    re.IGNORECASE,
)
_ACTION_PATTERN = re.compile(
    r"\b(?:requires?|prohibits?|allows?|recommends?|defines?|means|"
    r"supports?|rejects?|approves?|includes?|excludes?)\b",
    re.IGNORECASE,
)
_TAIL_PATTERN = re.compile(
    r"\b(?P<predicate>is\s+defined\s+as|is\s+called|is\s+named|is\s+led\s+by|"
    r"is\s+owned\s+by|means|refers\s+to|is|are|was|were)\b"
    r"\s+(?P<value>[^.!?]{2,120})$",
    re.IGNORECASE,
)
_GAP_PATTERN = re.compile(
    r"\b(?:TBD|to be determined|not specified|not provided|not available|"
    r"not documented|not included|not addressed|not covered|not reported|"
    r"not measured|not assessed|missing|no evidence|lack of supporting evidence|"
    r"pending(?: approval| confirmation| review)?|unknown|no data|data unavailable|"
    r"needs? (?:further )?verification|not yet (?:defined|determined|available|provided)|"
    r"further research is required|no supporting evidence)\b",
    re.IGNORECASE,
)
_VERSION_PATTERN = re.compile(
    r"\b(?:version|ver\.?|v)\s*[:#]?\s*([0-9]+(?:\.[0-9]+){0,3})\b",
    re.IGNORECASE,
)
_STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "be", "by", "can", "could",
    "do", "does", "document", "documents", "for", "from", "how", "i", "in",
    "info", "information", "is", "it", "me", "of", "on", "or", "please",
    "should", "uploaded", "upload",
    "tell", "that", "the", "these", "this", "to", "was", "what", "which",
    "who", "why", "with", "would",
}
_MISSING_WORDS = {"gap", "gaps", "missing", "unanswered"}


@dataclass(frozen=True)
class _Statement:
    document: DocumentRecord
    page: ExtractedPage
    text: str
    key: str
    value: str
    category: str
    source_date: str | None
    version: str | None


@dataclass(frozen=True)
class _SourcePage:
    document: DocumentRecord
    page: ExtractedPage
    source_date: str | None
    version: str | None


class ConsistencyAnalyzer:
    """Conservative local comparison of statements with page-level provenance."""

    def analyze(
        self,
        documents: list[DocumentRecord],
        pages_by_document: dict[str, list[ExtractedPage]],
        question: str | None = None,
    ) -> tuple[
        list[ConsistencyFinding],
        list[ConsistencyFinding],
        list[MissingInformationGap],
        list[ConsistencyDocument],
    ]:
        sources = self._sources(documents, pages_by_document)
        statements = self._statements(sources)
        contradictions, outdated = self._compare(statements)
        missing = self._find_gaps(sources, question)
        summaries = []
        for document in documents:
            pages = pages_by_document.get(document.id, [])
            version = _metadata_text(document, "version", "revision")
            if not version:
                match = _VERSION_PATTERN.search(
                    f"{document.filename} {' '.join(page.text for page in pages[:2])[:2000]}"
                )
                version = match.group(1) if match else None
            summaries.append(
                ConsistencyDocument(
                    document_id=document.id,
                    filename=document.filename,
                    document_title=(
                        document.extracted_metadata.get("title")
                        or document.filename
                    ),
                    source_date=_metadata_text(
                        document, "date", "publication_date"
                    ),
                    version=version,
                )
            )
        return contradictions, outdated, missing, summaries

    @staticmethod
    def _sources(
        documents: list[DocumentRecord],
        pages_by_document: dict[str, list[ExtractedPage]],
    ) -> list[_SourcePage]:
        sources = []
        for document in documents:
            pages = pages_by_document.get(document.id, [])
            source_date = _metadata_text(document, "date", "publication_date")
            version = _metadata_text(document, "version", "revision")
            if not version:
                first_page_text = " ".join(page.text for page in pages[:2])
                match = _VERSION_PATTERN.search(
                    f"{document.filename} {first_page_text[:2000]}"
                )
                version = match.group(1) if match else None
            for page in pages:
                sources.append(
                    _SourcePage(
                        document=document,
                        page=page,
                        source_date=source_date,
                        version=version,
                    )
                )
        return sources

    @classmethod
    def _statements(cls, sources: list[_SourcePage]) -> list[_Statement]:
        statements = []
        for source in sources:
            for sentence in _split_sentences(source.page.text):
                statements.extend(cls._extract_statements(source, sentence))
        return statements

    @classmethod
    def _extract_statements(
        cls, source: _SourcePage, sentence: str
    ) -> list[_Statement]:
        spans = _value_spans(sentence)
        statements: list[_Statement] = []
        if spans:
            for start, end, value, value_type in spans:
                key = _normalize(
                    f"{sentence[:start]} <value> {sentence[end:]}"
                )
                category = _classify(sentence, value_type)
                statements.append(
                    _Statement(
                        source.document,
                        source.page,
                        sentence,
                        key,
                        value,
                        category,
                        source.source_date,
                        source.version,
                    )
                )
            return _unique_statements(statements)

        modal = _MODAL_PATTERN.search(sentence)
        if modal:
            key = _normalize(
                f"{sentence[:modal.start()]} <modality> {sentence[modal.end():]}"
            )
            return [
                _Statement(
                    source.document,
                    source.page,
                    sentence,
                    key,
                    modal.group(0).casefold(),
                    _classify(sentence, "modality"),
                    source.source_date,
                    source.version,
                )
            ]

        action = _ACTION_PATTERN.search(sentence)
        if action:
            key = _normalize(
                f"{sentence[:action.start()]} <action> {sentence[action.end():]}"
            )
            category = _classify(sentence, "action")
            statements = [
                _Statement(
                    source.document,
                    source.page,
                    sentence,
                    key,
                    action.group(0).casefold(),
                    category,
                    source.source_date,
                    source.version,
                )
            ]
            remainder = sentence[action.end():].strip(" \t,;:")
            if remainder and len(remainder.split()) <= 12:
                statements.append(
                    _Statement(
                        source.document,
                        source.page,
                        sentence,
                        _normalize(
                            f"{sentence[:action.end()]} <value>"
                        ),
                        remainder.rstrip(".!?"),
                        category,
                        source.source_date,
                        source.version,
                    )
                )
            return _unique_statements(statements)

        tail = _TAIL_PATTERN.search(sentence.rstrip(".!?"))
        if tail:
            value = tail.group("value").strip(" \t,;:")
            if value and len(value.split()) <= 12:
                key = _normalize(
                    f"{sentence[:tail.start('predicate')]} "
                    f"{tail.group('predicate')} <value>"
                )
                return [
                    _Statement(
                        source.document,
                        source.page,
                        sentence,
                        key,
                        value,
                        _classify(sentence, "text", value),
                        source.source_date,
                        source.version,
                    )
                ]
        return []

    @classmethod
    def _compare(
        cls, statements: list[_Statement]
    ) -> tuple[list[ConsistencyFinding], list[ConsistencyFinding]]:
        groups: dict[tuple[str, str], dict[str, dict[str, _Statement]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for statement in statements:
            value_key = _canonical_value(statement.value)
            groups[(statement.key, statement.category)][statement.document.id].setdefault(
                value_key, statement
            )

        contradictions: list[ConsistencyFinding] = []
        outdated: list[ConsistencyFinding] = []
        for (_, category), by_document in groups.items():
            document_ids = sorted(by_document)
            for first_id, second_id in combinations(document_ids, 2):
                first_values = by_document[first_id]
                second_values = by_document[second_id]
                for first_value, first in first_values.items():
                    for second_value, second in second_values.items():
                        if first_value == second_value:
                            continue
                        ordered = _chronological_order(first, second)
                        if ordered:
                            older, newer = ordered
                            outdated.append(
                                cls._finding(
                                    older,
                                    newer,
                                    category,
                                    outdated=True,
                                )
                            )
                        else:
                            contradictions.append(
                                cls._finding(first, second, category, outdated=False)
                            )

        return (
            _deduplicate_findings(contradictions)[:100],
            _deduplicate_findings(outdated)[:100],
        )

    @staticmethod
    def _finding(
        first: _Statement,
        second: _Statement,
        category: str,
        outdated: bool,
    ) -> ConsistencyFinding:
        identifier = hashlib.sha1(
            "|".join(
                (
                    first.document.id,
                    first.page.page_number.__str__(),
                    second.document.id,
                    second.page.page_number.__str__(),
                    _normalize(first.text),
                    _normalize(second.text),
                    category,
                )
            ).encode("utf-8")
        ).hexdigest()[:16]
        category_label = category.replace("_", " ")
        title = (
            f"Potentially outdated {category_label}"
            if outdated
            else f"Conflicting {category_label}"
        )
        newer = second
        intentional: str | None = None
        if outdated:
            newer_label = (
                f"version {newer.version}"
                if newer.version
                else f"source date {newer.source_date}"
            )
            explanation = (
                "The statements have matching sentence context but different values. "
                f"The newer source is marked {newer_label}; this may reflect a revision, "
                "but the change is not proof that the older document is obsolete."
            )
            title = f"Potential update to {category_label}"
            newer_text = (
                f"{newer.document.filename} {newer.document.extracted_metadata.get('title', '')}"
            )
            intentional = (
                "likely_intentional"
                if re.search(r"\b(revised|updated|amended|supersed(?:es|ed)?)\b", newer_text, re.I)
                else "unclear"
            )
        else:
            explanation = (
                "The surrounding sentence text matches after substituting the differing "
                "value. Dates, populations, conditions, and other context remain part of "
                "the comparison, so statements with different explicit contexts are not "
                "paired by this check."
            )
        severity = (
            "high"
            if category in {
                "financial_figure",
                "requirement",
                "policy",
                "statistic",
            }
            else "medium"
        )
        return ConsistencyFinding(
            id=identifier,
            title=title,
            statement_a=_statement_output(first),
            statement_b=_statement_output(second),
            explanation=explanation,
            contradiction_type=category,
            severity=severity,
            confidence=0.82,
            suggested_action=(
                "Verify the effective date, scope, assumptions, and authoritative owner "
                "before changing either source."
            ),
            change_appears_intentional=intentional,
        )

    @classmethod
    def _find_gaps(
        cls,
        sources: list[_SourcePage],
        question: str | None,
    ) -> list[MissingInformationGap]:
        entries = [
            (source, sentence)
            for source in sources
            for sentence in _split_sentences(source.page.text)
        ]
        entries_by_document: dict[str, list[tuple[_SourcePage, str, set[str]]]] = defaultdict(list)
        terms_by_document: dict[str, dict[str, list[tuple[_SourcePage, str, set[str]]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for source, sentence in entries:
            entry = (source, sentence, _content_terms(sentence))
            entries_by_document[source.document.id].append(entry)
            for term in entry[2]:
                terms_by_document[source.document.id][term].append(entry)
        gaps: list[MissingInformationGap] = []
        seen: set[tuple[str, str, str]] = set()

        for source, sentence in entries:
            if not _GAP_PATTERN.search(sentence):
                continue
            gap_type = _gap_type(sentence)
            key = (source.document.id, _normalize(sentence), gap_type)
            if key in seen:
                continue
            seen.add(key)
            gaps.append(
                _make_gap(
                    topic=sentence,
                    gap_type=gap_type,
                    explanation=(
                        "The source explicitly marks this item as pending, unknown, "
                        "unavailable, or not yet specified."
                    ),
                    citations=[_citation(source, sentence)],
                    confidence=0.88,
                    key="|".join(key),
                )
            )

        for source, sentence in entries:
            if not sentence.endswith("?"):
                continue
            question_terms = _content_terms(sentence)
            if not question_terms:
                continue
            related_entries = {
                (other_source.page.page_number, other_sentence): (
                    other_source,
                    other_sentence,
                    other_terms,
                )
                for term in question_terms
                for other_source, other_sentence, other_terms in terms_by_document[
                    source.document.id
                ].get(term, [])
            }
            answered = any(
                other_sentence != sentence
                and not other_sentence.endswith("?")
                and len(question_terms & other_terms) / len(question_terms) >= 0.6
                for _, other_sentence, other_terms in related_entries.values()
            )
            if answered:
                continue
            key = (source.document.id, _normalize(sentence), "unanswered_question")
            if key in seen:
                continue
            seen.add(key)
            gaps.append(
                _make_gap(
                    topic=sentence.rstrip("?"),
                    gap_type="unanswered_question",
                    explanation=(
                        "This question appears in the source, but no closely matching "
                        "answer statement was found in the selected document text."
                    ),
                    citations=[_citation(source, sentence)],
                    confidence=0.68,
                    key="|".join(key),
                )
            )

        if question:
            terms = _content_terms(question) - _MISSING_WORDS
            if terms:
                coverage = max(
                    (
                        len(terms & entry_terms) / len(terms)
                        for _, _, entry_terms in (
                            entry
                            for document_entries in entries_by_document.values()
                            for entry in document_entries
                        )
                    ),
                    default=0.0,
                )
                if coverage < 0.6:
                    selected_entries = sorted(
                        (
                            (source, sentence, entry_terms)
                            for document_entries in entries_by_document.values()
                            for source, sentence, entry_terms in document_entries
                        ),
                        key=lambda item: (
                            len(terms & item[2]) / len(terms),
                            len(item[1]),
                        ),
                        reverse=True,
                    )
                    citations = []
                    citation_keys = set()
                    for source, sentence, _ in selected_entries:
                        citation_key = (source.document.id, source.page.page_number)
                        if citation_key in citation_keys:
                            continue
                        citation_keys.add(citation_key)
                        citations.append(
                            _citation(source, sentence, evidence_role="reviewed_context")
                        )
                        if len(citations) == 3:
                            break
                    if citations:
                        topic = _question_topic(question)
                        key = f"query|{topic.casefold()}|{','.join(sorted(terms))}"
                        gaps.append(
                            _make_gap(
                                topic=topic,
                                gap_type=_question_gap_type(question),
                                explanation=(
                                    "No direct answer was located for this topic in the "
                                    "selected document text. The linked excerpts show the "
                                    "closest reviewed context; absence here is not proof "
                                    "that the information does not exist elsewhere."
                                ),
                                citations=citations,
                                confidence=0.48 if coverage else 0.38,
                                key=key,
                            )
                        )
        return _deduplicate_gaps(gaps)[:100]


def _value_spans(sentence: str) -> list[tuple[int, int, str, str]]:
    candidates = []
    for pattern in _DATE_PATTERNS:
        candidates.extend(
            (match.start(), match.end(), match.group(0), "date")
            for match in pattern.finditer(sentence)
        )
    candidates.extend(
        (match.start(), match.end(), match.group(0), "currency")
        for match in _CURRENCY_PATTERN.finditer(sentence)
    )
    candidates.extend(
        (match.start(), match.end(), match.group(0), "number")
        for match in _NUMBER_PATTERN.finditer(sentence)
    )
    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0]), item[3]))
    accepted = []
    occupied: list[tuple[int, int]] = []
    for candidate in candidates:
        start, end, _, _ = candidate
        if any(start < other_end and end > other_start for other_start, other_end in occupied):
            continue
        accepted.append(candidate)
        occupied.append((start, end))
    return accepted


def _classify(sentence: str, value_type: str, value: str = "") -> str:
    text = sentence.casefold()
    if re.search(r"\b(policy|policies|compliance|governance)\b", text):
        return "policy"
    if re.search(
        r"\b(must|shall|required|requires?|mandatory|prohibit|prohibited)\b",
        text,
    ):
        return "requirement"
    if re.search(r"\b(recommend|recommendation|recommends?|should|suggest)\b", text):
        return "recommendation"
    if re.search(r"\b(defined as|definition|defines?|means|refers to)\b", text):
        return "definition"
    if re.search(r"\b(conclude|conclusion|finding|demonstrates)\b", text):
        return "conclusion"
    if value_type == "date":
        return "date"
    if value_type == "currency" or re.search(
        r"\b(budget|cost|price|revenue|salary|payment|fee|funding|financial)\b",
        text,
    ):
        return "financial_figure"
    if value_type == "number":
        return "statistic"
    if value_type == "modality":
        return "requirement"
    if value_type == "text":
        if re.fullmatch(r"[A-Z][A-Za-z.'-]*(?:\s+[A-Z][A-Za-z.'-]*)+", value):
            return "name"
        if re.search(r"\b(project|system|product|service|launch|deployment)\b", text):
            return "project_detail"
    return "statement"


def _chronological_order(
    first: _Statement,
    second: _Statement,
) -> tuple[_Statement, _Statement] | None:
    first_version = first.version
    second_version = second.version
    first_date = _trusted_source_date(first.document)
    second_date = _trusted_source_date(second.document)
    if first_version and second_version:
        left, right = _version_key(first_version), _version_key(second_version)
        if left != right:
            return (first, second) if left < right else (second, first)
    if first_date and second_date and first_date != second_date:
        return (first, second) if first_date < second_date else (second, first)
    return None


def _trusted_source_date(document: DocumentRecord) -> date | None:
    source_date = _metadata_text(document, "date", "publication_date")
    if not source_date:
        return None
    field_confidence = document.extracted_metadata.get("field_confidence")
    confidence = (
        field_confidence.get("date")
        if isinstance(field_confidence, dict)
        else None
    )
    if confidence is not None:
        try:
            if float(confidence) < 0.6:
                return None
        except (TypeError, ValueError):
            return None
    return _parse_date(source_date)


def _metadata_text(document: DocumentRecord, *keys: str) -> str | None:
    for key in keys:
        value = document.extracted_metadata.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _parse_date(value: str) -> date | None:
    normalized = value.strip()
    for pattern in ("%Y-%m-%d", "%Y/%m/%d", "%B %d, %Y", "%b %d, %Y", "%Y"):
        try:
            parsed = date.fromisoformat(normalized) if pattern == "%Y-%m-%d" else None
            if parsed:
                return parsed
            from datetime import datetime

            return datetime.strptime(normalized, pattern).date()
        except ValueError:
            continue
    year = re.search(r"\b(?:19|20)\d{2}\b", normalized)
    return date(int(year.group(0)), 1, 1) if year else None


def _version_key(version: str) -> tuple[int, ...]:
    try:
        match = re.search(r"\d+(?:\.\d+){0,3}", version)
        if not match:
            return ()
        parts = [int(part) for part in match.group(0).split(".")]
        while len(parts) > 1 and parts[-1] == 0:
            parts.pop()
        return tuple(parts)
    except ValueError:
        return ()


def _statement_output(statement: _Statement) -> ConsistencyStatement:
    return ConsistencyStatement(
        text=statement.text,
        citation=_citation(statement),
        source_date=statement.source_date,
        version=statement.version,
    )


def _citation(
    source: _SourcePage | _Statement,
    excerpt: str | None = None,
    evidence_role: str = "statement",
) -> ConsistencyCitation:
    metadata = source.document.extracted_metadata
    citation_excerpt = excerpt if excerpt is not None else getattr(source, "text", "")
    return ConsistencyCitation(
        document_id=source.document.id,
        document_title=metadata.get("title") or source.document.filename,
        filename=source.document.filename,
        page_number=source.page.page_number,
        excerpt=citation_excerpt.strip()[:800],
        evidence_role=evidence_role,
    )


def _split_sentences(text: str) -> list[str]:
    sentences = []
    for paragraph in re.split(r"[\r\n]+", text):
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            normalized = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", sentence).strip()
            normalized = normalized.strip(" \t\"'“”")
            if len(normalized) >= 12:
                sentences.append(normalized)
    return sentences


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _canonical_value(value: str) -> str:
    normalized = value.casefold().replace(",", "").strip()
    match = re.search(r"\d+(?:\.\d+)?", normalized)
    if not match:
        return _normalize(normalized)
    try:
        number = format(Decimal(match.group(0)).normalize(), "f")
    except InvalidOperation:
        number = match.group(0)
    prefix = normalized[:match.start()].strip()
    suffix = normalized[match.end():].strip()
    return " ".join(part for part in (prefix, number, suffix) if part)


def _unique_statements(statements: list[_Statement]) -> list[_Statement]:
    unique = {}
    for statement in statements:
        unique.setdefault(
            (statement.key, _canonical_value(statement.value), statement.category),
            statement,
        )
    return list(unique.values())


def _content_terms(text: str) -> set[str]:
    return {
        term
        for term in re.findall(r"[a-z0-9]+", text.casefold())
        if len(term) > 2 and term not in _STOP_WORDS
    }


def _gap_type(text: str) -> str:
    lowered = text.casefold()
    if re.search(r"\b(requirement|must|shall|mandatory)\b", lowered):
        return "missing_requirement"
    if re.search(r"\b(data|statistic|metric|number|measurement)\b", lowered):
        return "missing_data"
    if re.search(r"\b(evidence|source|citation|support)\b", lowered):
        return "missing_supporting_evidence"
    if re.search(r"\b(topic|topics|section|coverage|covered)\b", lowered):
        return "missing_topic"
    return "documentation_gap"


def _question_gap_type(question: str) -> str:
    lowered = question.casefold()
    if re.search(r"\b(topic|topics|section|coverage)\b", lowered):
        return "missing_topic"
    if re.search(r"\b(requirement|requirements|must|shall)\b", lowered):
        return "missing_requirement"
    if re.search(r"\b(data|statistic|statistics|metric|metrics|number)\b", lowered):
        return "missing_data"
    if re.search(r"\b(evidence|source|citation|supporting)\b", lowered):
        return "missing_supporting_evidence"
    return "unanswered_question"


def _question_topic(question: str) -> str:
    words = [
        word
        for word in re.findall(r"[a-z0-9]+", question, re.IGNORECASE)
        if word.casefold() not in _STOP_WORDS | _MISSING_WORDS
    ]
    return " ".join(words[:12]) or "requested information"


def _make_gap(
    topic: str,
    gap_type: str,
    explanation: str,
    citations: list[ConsistencyCitation],
    confidence: float,
    key: str,
) -> MissingInformationGap:
    identifier = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return MissingInformationGap(
        id=identifier,
        topic=topic,
        gap_type=gap_type,
        explanation=explanation,
        citations=citations,
        confidence=confidence,
    )


def _deduplicate_findings(
    findings: list[ConsistencyFinding],
) -> list[ConsistencyFinding]:
    unique = {}
    for finding in findings:
        key = (
            finding.contradiction_type,
            finding.statement_a.citation.document_id,
            finding.statement_a.citation.page_number,
            _normalize(finding.statement_a.text),
            finding.statement_b.citation.document_id,
            finding.statement_b.citation.page_number,
            _normalize(finding.statement_b.text),
        )
        unique.setdefault(key, finding)
    return sorted(unique.values(), key=lambda finding: finding.confidence, reverse=True)


def _deduplicate_gaps(
    gaps: list[MissingInformationGap],
) -> list[MissingInformationGap]:
    unique = {}
    for gap in gaps:
        key = (gap.gap_type, _normalize(gap.topic))
        existing = unique.get(key)
        if existing is None:
            unique[key] = gap
            continue
        citations = {
            (
                citation.document_id,
                citation.page_number,
                citation.excerpt,
            ): citation
            for citation in [*existing.citations, *gap.citations]
        }
        unique[key] = existing.model_copy(
            update={
                "citations": list(citations.values())[:10],
                "confidence": max(existing.confidence, gap.confidence),
            }
        )
    return list(unique.values())

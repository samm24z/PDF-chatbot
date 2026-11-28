import re
from collections.abc import Iterable

from evidence_ai.schemas import (
    ExtractedPage,
    GraphEntityCandidate,
    GraphRelationshipCandidate,
    KnowledgeGraphExtraction,
)


_DATE = re.compile(
    r"\b(?:"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2}(?:,?\s+\d{4})?"
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|\b(?:19|20)\d{2}\b"
    r")\b",
    re.IGNORECASE,
)
_CAPITALIZED_PHRASE = r"(?:[A-Z][\w&'-]*(?:\s+[A-Z][\w&'-]*){0,5})"
_TECHNOLOGIES = (
    "Python",
    "Streamlit",
    "FastAPI",
    "PyMuPDF",
    "PyPDF2",
    "FAISS",
    "SQLite",
    "LangChain",
    "Hugging Face",
    "HuggingFace",
    "Transformers",
    "Sentence Transformers",
    "OCR",
    "Tesseract",
    "Java",
    "JavaScript",
    "TypeScript",
    "React",
    "TensorFlow",
    "PyTorch",
    "PostgreSQL",
    "Docker",
    "Kubernetes",
    "REST API",
)
_TECHNOLOGY = re.compile(
    r"\b(?:" + "|".join(re.escape(term) for term in _TECHNOLOGIES) + r")\b",
    re.IGNORECASE,
)
_ORGANIZATION = re.compile(
    rf"\b{_CAPITALIZED_PHRASE}\s+"
    r"(?:Inc\.?|Corp\.?|Corporation|LLC|Ltd\.?|Limited|"
    r"University|Institute|Agency|Foundation|Association|"
    r"Company|Department|Organization|Organisation|Labs?)\b"
)
_PERSON = re.compile(
    r"\b(?:Dr\.?|Mr\.?|Ms\.?|Mrs\.?|Prof\.?|Professor)\s+"
    r"([A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?"
    r"(?:\s+[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?){1,3})\b"
)
_PERSON_CUE = re.compile(
    r"\b(?:authored|written|prepared|presented|led|contact|"
    r"according to|by)\s+"
    r"([A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?"
    r"(?:\s+[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?){1,2})\b"
)
_PERSON_ACTION = re.compile(
    r"\b([A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?"
    r"(?:\s+[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?){1,2})\s+"
    r"(?:authored|wrote|led|founded|joined|directed|"
    r"served|works?\s+(?:for|at))\b"
)
_PERSON_ROLE = re.compile(
    r"\b([A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?"
    r"(?:\s+[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?){1,2}),?\s+"
    r"(?:CEO|CFO|CTO|Director|Professor|Researcher|"
    r"President|Manager|Founder|Author)\b"
)
_PROJECT = re.compile(
    rf"\b(?:Project\s+{_CAPITALIZED_PHRASE}|"
    rf"{_CAPITALIZED_PHRASE}\s+Project)\b"
)
_POLICY = re.compile(
    rf"\b{_CAPITALIZED_PHRASE}\s+(?:Policy|Guideline|Standard)\b"
)
_EVENT = re.compile(
    rf"\b{_CAPITALIZED_PHRASE}\s+"
    r"(?:Conference|Summit|Meeting|Workshop|Launch|Trial|"
    r"Exhibition|Hearing|Election|Review)\b"
)
_PRODUCT = re.compile(
    rf"\b(?:Product\s+{_CAPITALIZED_PHRASE}|"
    rf"{_CAPITALIZED_PHRASE}\s+(?:Platform|App|Software|Device|Suite|Service|System))\b"
)
_LOCATION_CUE = re.compile(
    rf"\b(?:in|at|from|to|near|within)\s+({_CAPITALIZED_PHRASE})\b"
)
_DEFINITION = re.compile(
    r"\b([A-Z][\w -]{1,60}?)\s+"
    r"(?:is defined as|refers to|means|is the term for)\b"
)
_QUOTED_TERM = re.compile(r"[\"'“”‘’]([^\"'“”‘’\n]{2,60})[\"'“”‘’]")
_REQUIREMENT = re.compile(
    r"\b(?:must|shall|required to|is required to|are required to)\b[^.!?\n]{0,180}",
    re.IGNORECASE,
)
_RELATIONSHIPS = (
    (
        re.compile(
            rf"(?P<subject>{_CAPITALIZED_PHRASE})\s+"
            r"(?P<verb>works?\s+(?:for|at))\s+"
            rf"(?P<object>{_CAPITALIZED_PHRASE})"
        ),
        "works_for",
        "person",
        "organization",
    ),
    (
        re.compile(
            rf"(?P<subject>{_CAPITALIZED_PHRASE})\s+"
            r"(?P<verb>owns|acquired|founded|created|developed|uses|adopted)\s+"
            rf"(?P<object>{_CAPITALIZED_PHRASE})"
        ),
        "related_to",
        "organization",
        "project",
    ),
    (
        re.compile(
            rf"(?P<subject>{_CAPITALIZED_PHRASE})\s+"
            r"(?P<verb>relates to|is related to|is connected to)\s+"
            rf"(?P<object>{_CAPITALIZED_PHRASE})"
        ),
        "relates_to",
        "concept",
        "concept",
    ),
    (
        re.compile(
            rf"(?P<subject>{_CAPITALIZED_PHRASE})\s+"
            r"(?P<verb>applies to)\s+"
            rf"(?P<object>{_CAPITALIZED_PHRASE})"
        ),
        "applies_to",
        "policy",
        "organization",
    ),
    (
        re.compile(
            rf"(?P<subject>{_CAPITALIZED_PHRASE})\s+"
            r"(?P<verb>occurred on|took place on)\s+"
            r"(?P<object>(?:\w+\s+)?\d{1,2}(?:,\s+\d{4})?|\d{4})"
        ),
        "occurred_on",
        "event",
        "date",
    ),
)
_DOCUMENT_REFERENCE = re.compile(
    r"\b(?:references?|see also|refer(?:s|red)? to)\s+"
    r"(?:the\s+)?(?P<object>[A-Z][\w .'-]{2,70}?)(?=[,.;:\n]|$)",
    re.IGNORECASE,
)


class KnowledgeGraphExtractor:
    """Extract conservative, page-grounded graph candidates without a remote model."""

    def extract(
        self,
        document_id: str,
        pages: Iterable[ExtractedPage],
        filename: str | None = None,
    ) -> KnowledgeGraphExtraction:
        entities: list[GraphEntityCandidate] = []
        relationships: list[GraphRelationshipCandidate] = []
        for page in pages:
            page_filename = page.filename or filename or "unknown.pdf"
            page_entities, page_relationships = self._extract_page(
                document_id,
                page_filename,
                page,
            )
            entities.extend(page_entities)
            relationships.extend(page_relationships)
        return KnowledgeGraphExtraction(
            entities=self._deduplicate_entities(entities),
            relationships=self._deduplicate_relationships(relationships),
        )

    def _extract_page(
        self,
        document_id: str,
        filename: str,
        page: ExtractedPage,
    ) -> tuple[list[GraphEntityCandidate], list[GraphRelationshipCandidate]]:
        text = page.text
        candidates: list[tuple[int, int, str, str, float]] = []
        for match in _DATE.finditer(text):
            candidates.append((match.start(), match.end(), match.group(), "date", 0.96))
        for match in _TECHNOLOGY.finditer(text):
            candidates.append(
                (match.start(), match.end(), match.group(), "technology", 0.94)
            )
        for pattern, entity_type, confidence in (
            (_ORGANIZATION, "organization", 0.88),
            (_PERSON, "person", 0.84),
            (_PERSON_CUE, "person", 0.8),
            (_PERSON_ACTION, "person", 0.8),
            (_PERSON_ROLE, "person", 0.82),
            (_PROJECT, "project", 0.82),
            (_POLICY, "policy", 0.82),
            (_EVENT, "event", 0.78),
            (_PRODUCT, "product", 0.8),
            (_LOCATION_CUE, "location", 0.72),
            (_DEFINITION, "important_terminology", 0.78),
            (_QUOTED_TERM, "important_terminology", 0.62),
        ):
            for match in pattern.finditer(text):
                group = 1 if match.lastindex else 0
                start, end = match.span(group)
                candidates.append(
                    (start, end, match.group(group), entity_type, confidence)
                )
        for match in _REQUIREMENT.finditer(text):
            name = self._clean_name(match.group())
            if name:
                candidates.append(
                    (match.start(), match.end(), name, "requirement", 0.78)
                )

        # Proper-name phrases are useful as concepts when no stronger type rule fits.
        for match in re.finditer(rf"\b{_CAPITALIZED_PHRASE}\b", text):
            name = self._clean_name(match.group())
            if len(name.split()) < 2 or name.casefold().startswith(
                ("the ", "this ", "that ", "these ", "those ")
            ):
                continue
            candidates.append(
                (match.start(), match.end(), name, "concept", 0.54)
            )

        entity_records: list[GraphEntityCandidate] = []
        used_spans: list[tuple[int, int]] = []
        seen_names: set[tuple[str, str]] = set()
        for start, end, raw_name, entity_type, confidence in sorted(
            candidates,
            key=lambda item: (-item[4], -(item[1] - item[0]), item[0]),
        ):
            name = self._clean_name(raw_name)
            normalized = self._normalize(name)
            if not normalized or (normalized, entity_type) in seen_names:
                continue
            if any(start < old_end and end > old_start for old_start, old_end in used_spans):
                continue
            evidence = self._sentence_excerpt(text, start, end)
            if not evidence:
                continue
            seen_names.add((normalized, entity_type))
            used_spans.append((start, end))
            entity_records.append(
                GraphEntityCandidate(
                    name=name,
                    entity_type=entity_type,
                    confidence=confidence,
                    evidence=evidence,
                    document_id=document_id,
                    filename=filename,
                    page_number=page.page_number,
                )
            )

        relationship_records: list[GraphRelationshipCandidate] = []
        for pattern, predicate, subject_type, object_type in _RELATIONSHIPS:
            for match in pattern.finditer(text):
                actual_verb = match.group("verb").casefold()
                relation_predicate = predicate
                if relation_predicate == "related_to":
                    relation_predicate = (
                        "acquired"
                        if actual_verb == "acquired"
                        else "owns"
                        if actual_verb == "owns"
                        else "founded"
                        if actual_verb == "founded"
                        else "created"
                        if actual_verb == "created"
                        else "developed"
                        if actual_verb == "developed"
                        else "uses"
                    )
                relationship_records.append(
                    self._relationship(
                        match,
                        match.group("subject"),
                        match.group("object"),
                        relation_predicate,
                        subject_type,
                        object_type,
                        0.7,
                        document_id,
                        filename,
                        page,
                        text,
                    )
                )

        section = page.section_heading or (page.headings[0] if page.headings else None)
        for match in _REQUIREMENT.finditer(text):
            if section:
                requirement = self._clean_name(match.group())
                relationship_records.append(
                    GraphRelationshipCandidate(
                        subject=requirement,
                        subject_type="requirement",
                        predicate="belongs_to",
                        object=self._clean_name(section),
                        object_type="section",
                        confidence=0.76,
                        evidence=self._sentence_excerpt(text, match.start(), match.end()),
                        document_id=document_id,
                        filename=filename,
                        page_number=page.page_number,
                    )
                )

        document_name = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        for match in _DOCUMENT_REFERENCE.finditer(text):
            target = self._clean_name(match.group("object"))
            if not target or target.casefold() == document_name.casefold():
                continue
            relationship_records.append(
                GraphRelationshipCandidate(
                    subject=document_name,
                    subject_type="document",
                    predicate="references",
                    object=target,
                    object_type="document",
                    confidence=0.64,
                    evidence=self._sentence_excerpt(text, match.start(), match.end()),
                    document_id=document_id,
                    filename=filename,
                    page_number=page.page_number,
                )
            )

        inferred_types = {}
        for relationship in relationship_records:
            inferred_types.setdefault(
            self._normalize(relationship.subject), relationship.subject_type
            )
            inferred_types.setdefault(
            self._normalize(relationship.object), relationship.object_type
            )
        entity_records = [
            entity.model_copy(
            update={
                "entity_type": inferred_types.get(
                    self._normalize(entity.name), entity.entity_type
                )
            }
            )
            if entity.confidence < 0.65
            else entity
            for entity in entity_records
        ]
        seen_names = {
            (self._normalize(entity.name), entity.entity_type)
            for entity in entity_records
        }
        known_types = {
            self._normalize(entity.name): entity.entity_type
            for entity in entity_records
            if entity.confidence >= 0.65
        }
        relationship_records = [
            relationship.model_copy(
                update={
                    "subject_type": known_types.get(
                        self._normalize(relationship.subject),
                        relationship.subject_type,
                    ),
                    "object_type": known_types.get(
                        self._normalize(relationship.object),
                        relationship.object_type,
                    ),
                }
            )
            for relationship in relationship_records
        ]
        for relationship in relationship_records:
            for name, entity_type in (
                (relationship.subject, relationship.subject_type),
                (relationship.object, relationship.object_type),
            ):
                key = (self._normalize(name), entity_type)
                if key not in seen_names:
                    entity_records.append(
                        GraphEntityCandidate(
                            name=name,
                            entity_type=entity_type,
                            confidence=max(0.5, relationship.confidence - 0.05),
                            evidence=relationship.evidence,
                            document_id=document_id,
                            filename=filename,
                            page_number=page.page_number,
                        )
                    )
                    seen_names.add(key)
        return entity_records, relationship_records

    def _relationship(
        self,
        match: re.Match,
        subject: str,
        object_name: str,
        predicate: str,
        subject_type: str,
        object_type: str,
        confidence: float,
        document_id: str,
        filename: str,
        page: ExtractedPage,
        text: str,
    ) -> GraphRelationshipCandidate:
        return GraphRelationshipCandidate(
            subject=self._clean_name(subject),
            subject_type=subject_type,
            predicate=predicate,
            object=self._clean_name(object_name),
            object_type=object_type,
            confidence=confidence,
            evidence=self._sentence_excerpt(text, match.start(), match.end()),
            document_id=document_id,
            filename=filename,
            page_number=page.page_number,
        )

    @staticmethod
    def _sentence_excerpt(text: str, start: int, end: int) -> str:
        left = max(text.rfind(mark, 0, start) for mark in (".", "!", "?", "\n")) + 1
        stops = [position for mark in (".", "!", "?", "\n") if (position := text.find(mark, end)) >= 0]
        right = min(stops) + 1 if stops else len(text)
        return text[left:right].strip()[:800]

    @staticmethod
    def _clean_name(name: str) -> str:
        cleaned = re.sub(r"\s+", " ", name).strip(" \t\r\n\"'“”‘’.,:;()[]{}")
        cleaned = re.sub(
            r"^(?:the|this|that|dr|mr|ms|mrs|prof|professor)\.?\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        return cleaned

    @staticmethod
    def _normalize(name: str) -> str:
        return re.sub(r"[^\w]+", " ", name.casefold()).strip()

    @staticmethod
    def _deduplicate_entities(
        entities: list[GraphEntityCandidate],
    ) -> list[GraphEntityCandidate]:
        unique: dict[tuple[str, str, int, str], GraphEntityCandidate] = {}
        for entity in entities:
            key = (
                KnowledgeGraphExtractor._normalize(entity.name),
                entity.entity_type,
                entity.page_number,
                entity.evidence,
            )
            current = unique.get(key)
            if current is None or entity.confidence > current.confidence:
                unique[key] = entity
        return list(unique.values())

    @staticmethod
    def _deduplicate_relationships(
        relationships: list[GraphRelationshipCandidate],
    ) -> list[GraphRelationshipCandidate]:
        unique: dict[tuple[str, str, str, int, str], GraphRelationshipCandidate] = {}
        for relation in relationships:
            key = (
                KnowledgeGraphExtractor._normalize(relation.subject),
                relation.predicate,
                KnowledgeGraphExtractor._normalize(relation.object),
                relation.page_number,
                relation.evidence,
            )
            unique[key] = relation
        return list(unique.values())

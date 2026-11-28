import csv
import io
import json
import re
from uuid import uuid4

from evidence_ai.errors import DocumentNotFoundError
from evidence_ai.schemas import (
    ChatRequest,
    ExtractedDataItem,
    GroundedAnswer,
    QuizAttemptRequest,
    QuizAttemptResponse,
    ResearchMode,
    ResearchModeRequest,
    ResearchModeResponse,
    ResearchStep,
    StudyNote,
    StudyPack,
    StudyQuestion,
)
from evidence_ai.services.chat import ChatService
from evidence_ai.services.conversations import ConversationManager

_DATE = re.compile(
    r"\b(?:"
    r"\d{4}-\d{1,2}-\d{1,2}|"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}"
    r")\b",
    re.IGNORECASE,
)
_AMOUNT = re.compile(
    r"(?<!\w)(?:[$€£]\s?\d[\d,]*(?:\.\d{1,2})?"
    r"|\d[\d,]*(?:\.\d{1,2})?\s?(?:USD|EUR|GBP|dollars?|euros?|pounds?))\b",
    re.IGNORECASE,
)
_LABELED_NAME = re.compile(
    r"\b(?:author|prepared by|contact|name|organization|company)\s*:\s*"
    r"([A-Z][\w&' -]{1,60})",
    re.IGNORECASE,
)
_PROPER_NAME = re.compile(
    r"\b(?:[A-Z][a-z]+(?:['’-][A-Z]?[a-z]+)?\s+){1,2}"
    r"[A-Z][a-z]+(?:['’-][A-Z]?[a-z]+)?\b"
)
_NON_NAME_PREFIXES = {
    "chapter",
    "figure",
    "page",
    "section",
    "table",
    "the",
    "these",
    "this",
    "those",
}
_REQUIREMENT = re.compile(
    r"\b(?:must|shall|required to|is required to|are required to|"
    r"needs to|need to|should|obligated to)\b",
    re.IGNORECASE,
)


class ResearchModeService:
    """Orchestrates specialized outputs through the shared grounded chat pipeline."""

    _COMPARISON_DIMENSIONS = (
        "Key arguments",
        "Definitions",
        "Dates",
        "Requirements",
        "Methodologies",
        "Conclusions",
        "Recommendations",
        "Data and important numbers",
        "Contradictions and missing information",
    )

    def __init__(
        self,
        conversations: ConversationManager,
        chat: ChatService,
        database,
    ) -> None:
        self.conversations = conversations
        self.chat = chat
        self.database = database

    def run(self, request: ResearchModeRequest) -> ResearchModeResponse:
        if request.mode == ResearchMode.ASK_ANYTHING:
            response = self.chat.answer(
                ChatRequest(
                    question=request.question,
                    conversation_id=request.conversation_id,
                    document_ids=request.document_ids,
                )
            )
            return ResearchModeResponse(
                **response.model_dump(),
                mode=request.mode,
            )

        documents = self._validated_documents(request.document_ids)
        conversation_id = request.conversation_id or self.conversations.create()
        self.conversations.ensure_exists(conversation_id)
        history = self.conversations.get_messages(conversation_id)
        previous_user_question = next(
            (item.content for item in reversed(history) if item.role == "user"),
            None,
        )
        understanding = self.chat.query_understanding.understand(
            request.question,
            previous_user_question,
        )
        retrieval_query = understanding.retrieval_query
        self.conversations.add_message(
            conversation_id,
            "user",
            request.question,
            mode=request.mode.value,
        )

        if request.mode == ResearchMode.DEEP_RESEARCH:
            answer, sources, extras = self._deep_research(
                request,
                documents,
                retrieval_query,
                previous_user_question,
            )
        elif request.mode == ResearchMode.COMPARE_DOCUMENTS:
            answer, sources, extras = self._compare_documents(
                request,
                documents,
                retrieval_query,
                previous_user_question,
            )
        elif request.mode == ResearchMode.STUDY_MODE:
            answer, sources, extras = self._study_mode(
                request,
                retrieval_query,
                previous_user_question,
            )
        elif request.mode == ResearchMode.EXECUTIVE_BRIEF:
            answer, sources, extras = self._text_mode(
                request,
                instruction=(
                    "Write a professional executive brief with headings for Purpose, "
                    "Main findings, Key facts and important numbers, Risks, "
                    "Recommendations, and Open questions. Every factual statement "
                    "needs a valid evidence marker."
                ),
                intent="summary",
                retrieval_query=retrieval_query,
                previous_question=previous_user_question,
                max_new_tokens=768,
            )
        elif request.mode == ResearchMode.EXPLAIN_SIMPLY:
            answer, sources, extras = self._text_mode(
                request,
                instruction=(
                    "Explain the requested concepts for a beginner using plain "
                    "language, a short step-by-step explanation, and an analogy or "
                    "example only when supported by the documents. Mark any analogy "
                    "as illustrative and cite factual claims."
                ),
                intent="definition",
                retrieval_query=retrieval_query,
                previous_question=previous_user_question,
                max_new_tokens=512,
            )
        elif request.mode == ResearchMode.DATA_EXTRACTION:
            answer, sources, extras = self._extract_data(
                request,
                retrieval_query,
            )
        else:
            raise ValueError(f"Unsupported research mode: {request.mode.value}")

        evidence_trail = self.chat.evidence_trail_builder.build(
            request.question,
            understanding,
            sources,
            answer,
            mode=request.mode.value,
            search_details=extras.get("trail_operations", []),
        )

        payload = {
            "research_steps": [
                step.model_dump(mode="json")
                for step in extras.get("research_steps", [])
            ],
            "questions_investigated": extras.get("questions_investigated", []),
            "documents_searched": extras.get("documents_searched", []),
            "missing_questions": extras.get("missing_questions", []),
            "study_pack": (
                extras["study_pack"].model_dump(mode="json")
                if extras.get("study_pack")
                else None
            ),
            "extracted_items": [
                item.model_dump(mode="json")
                for item in extras.get("extracted_items", [])
            ],
            "evidence_trail": evidence_trail.model_dump(mode="json"),
        }
        assistant_message = self.conversations.add_message(
            conversation_id,
            "assistant",
            answer.answer,
            mode=request.mode.value,
            mode_payload=payload,
        )
        if answer.citations:
            self.conversations.add_citations(
                assistant_message.id,
                answer.citations,
                sources,
            )
        return ResearchModeResponse(
            **answer.model_dump(),
            conversation_id=conversation_id,
            mode=request.mode,
            research_steps=extras.get("research_steps", []),
            questions_investigated=extras.get("questions_investigated", []),
            documents_searched=extras.get("documents_searched", []),
            missing_questions=extras.get("missing_questions", []),
            study_pack=extras.get("study_pack"),
            extracted_items=extras.get("extracted_items", []),
            evidence_trail=evidence_trail,
        )

    def record_quiz_attempt(
        self,
        message_id: str,
        request: QuizAttemptRequest,
    ) -> QuizAttemptResponse:
        result = self.database.record_quiz_attempt(
            message_id,
            request.question_id,
            request.selected_option,
        )
        return QuizAttemptResponse(**result)

    def _deep_research(
        self,
        request,
        documents,
        retrieval_query: str,
        previous_user_question: str | None,
    ):
        questions = self._research_questions(retrieval_query)
        collected = {}
        missing = []
        searched_ids = set(request.document_ids)
        for question in questions:
            hits = self.chat.retrieve_evidence(
                question,
                request.document_ids,
                evidence_question=question,
            )
            if not hits:
                missing.append(question)
                continue
            for hit in hits:
                collected.setdefault(hit.chunk_id, hit)
                searched_ids.add(hit.document_id)

        evidence = list(collected.values())
        document_names = self._document_names(documents, searched_ids)
        steps = [
            ResearchStep(
                title="Questions investigated",
                detail=f"Prepared {len(questions)} focused research questions.",
                status="completed",
            ),
            ResearchStep(
                title="Documents searched",
                detail=", ".join(document_names) or "No matching document passages found.",
                status="completed" if evidence else "not_found",
            ),
            ResearchStep(
                title="Evidence gathered",
                detail=f"Retrieved {len(evidence)} distinct evidence passages.",
                status="completed" if evidence else "not_found",
            ),
        ]
        if evidence:
            instruction = (
                "Produce a structured research report with sections: Questions "
                "investigated, Findings, Conflicting information, and Missing "
                "information. Synthesize only the supplied passages, cite each "
                "factual finding, clearly label interpretations, and explicitly "
                "state when the sources disagree. Do not expose hidden reasoning."
            )
            answer, sources = self.chat.generate_from_evidence(
                request.question,
                evidence,
                instruction=instruction,
                intent="exploratory",
                retrieval_query=retrieval_query,
                previous_question=previous_user_question or "(none)",
                max_new_tokens=900,
            )
        else:
            answer, sources = self.chat._abstaining_answer(), {}

        if missing and answer.grounded:
            answer = answer.model_copy(
                update={
                    "answer": answer.answer
                    + "\n\n### Not enough retrieved evidence\n"
                    + "\n".join(f"- {question}" for question in missing)
                }
            )
        steps.append(
            ResearchStep(
                title="Evidence gaps",
                detail=(
                    f"{len(missing)} investigated question(s) had no retrieved "
                    "passages."
                    if missing
                    else "All investigated questions returned at least one passage."
                ),
                status="partial" if missing else "completed",
            )
        )
        return answer, sources, {
            "research_steps": steps,
            "questions_investigated": questions,
            "documents_searched": document_names,
            "missing_questions": missing,
            "trail_operations": [
                f"Focused retrieval question: {item}" for item in questions
            ],
        }

    def _compare_documents(
        self,
        request,
        documents,
        retrieval_query: str,
        previous_user_question: str | None,
    ):
        if len(documents) < 2:
            raise ValueError("Compare Documents requires at least two selected documents.")

        collected = {}
        searched_ids = {document.id for document in documents}
        trail_operations = []
        for document in documents:
            for dimension in self._COMPARISON_DIMENSIONS:
                query = f"{dimension} described in this document"
                trail_operations.append(
                    f"{document.filename}: {query}"
                )
                for hit in self.chat.retrieve_evidence(
                    query,
                    [document.id],
                    evidence_question=query,
                ):
                    collected.setdefault(hit.chunk_id, hit)
                    searched_ids.add(hit.document_id)

        evidence = list(collected.values())
        labels = self._document_names(documents, searched_ids)
        if evidence:
            columns = ", ".join(
                document.extracted_metadata.get("title") or document.filename
                for document in documents
            )
            dimensions = "; ".join(self._COMPARISON_DIMENSIONS)
            instruction = (
                "Return a Markdown comparison table with columns Dimension, "
                f"{columns}, and Cross-document notes. Include one row for each of "
                f"these dimensions: {dimensions}. Each factual cell must contain "
                "one or more valid evidence markers. Cite each document's own "
                "finding in its corresponding column. If evidence for a cell is "
                "missing, write 'Not found in retrieved evidence' rather than "
                "guessing. Include contradictions and gaps in the final column."
            )
            answer, sources = self.chat.generate_from_evidence(
                request.question,
                evidence,
                instruction=instruction,
                intent="comparison",
                retrieval_query=retrieval_query,
                previous_question=previous_user_question or "(none)",
                max_new_tokens=1100,
            )
            cited_documents = {citation.document_id for citation in answer.citations}
            if len(cited_documents) < 2 and answer.grounded:
                answer = self.chat._abstaining_answer(
                    "A comparison requires validated evidence from at least two documents."
                )
                sources = {}
        else:
            answer, sources = self.chat._abstaining_answer(), {}

        return answer, sources, {
            "documents_searched": labels,
            "trail_operations": trail_operations,
            "research_steps": [
                ResearchStep(
                    title="Documents searched",
                    detail=", ".join(labels) or "No document passages were retrieved.",
                    status="completed" if evidence else "not_found",
                ),
                ResearchStep(
                    title="Comparison evidence",
                    detail=f"Retrieved {len(evidence)} passages across the selected documents.",
                    status="completed" if evidence else "not_found",
                ),
            ],
        }

    def _text_mode(
        self,
        request,
        *,
        instruction: str,
        intent: str,
        retrieval_query: str,
        previous_question: str | None,
        max_new_tokens: int,
    ):
        evidence = self.chat.retrieve_evidence(
            retrieval_query,
            request.document_ids,
            evidence_question=retrieval_query,
        )
        answer, sources = self.chat.generate_from_evidence(
            request.question,
            evidence,
            instruction=instruction,
            intent=intent,
            retrieval_query=retrieval_query,
            previous_question=previous_question or "(none)",
            max_new_tokens=max_new_tokens,
        )
        documents = self._validated_documents(request.document_ids)
        names = self._document_names(documents, set(request.document_ids))
        return answer, sources, {
            "documents_searched": names,
            "trail_operations": [f"Retrieved passages using: {retrieval_query}"],
            "research_steps": [
                ResearchStep(
                    title="Evidence retrieved",
                    detail=f"Retrieved {len(evidence)} passages for the requested output.",
                    status="completed" if evidence else "not_found",
                ),
                ResearchStep(
                    title="Grounding check",
                    detail=(
                        "Generated claims were checked against cited passages."
                        if answer.grounded
                        else "No sufficiently supported answer could be generated."
                    ),
                    status="completed" if answer.grounded else "not_found",
                ),
            ],
        }

    def _study_mode(
        self,
        request,
        retrieval_query: str,
        previous_user_question: str | None,
    ):
        evidence = self.chat.retrieve_evidence(
            retrieval_query,
            request.document_ids,
            top_k=12,
            evidence_question=retrieval_query,
        )
        if not evidence:
            return self.chat._abstaining_answer(), {}, {
                "study_pack": None,
                "trail_operations": [f"Retrieved study evidence using: {retrieval_query}"],
                "research_steps": [
                    ResearchStep(
                        title="Study material",
                        detail="No relevant passages were found in the selected documents.",
                        status="not_found",
                    )
                ],
            }

        context, sources = self.chat.context_assembler.assemble(
            evidence,
            self.chat.context_max_chars,
        )
        prompt = self.chat._build_prompt(
            question=request.question,
            retrieval_query=retrieval_query,
            intent="exploratory",
            previous_question=previous_user_question or "(none)",
            context=context,
            mode_instruction=(
                "Return valid JSON only, matching this shape: "
                '{"flashcards":[{"id":"f1","question":"...","answer":"...",'
                '"source_ids":["S1"]}],"quiz_questions":[{"id":"q1",'
                '"question":"...","options":{"A":"...","B":"...","C":"..."},'
                '"correct_option":"A","explanation":"...","source_ids":["S1"]}],'
                '"short_answer_questions":[{"id":"s1","question":"...",'
                '"answer":"...","source_ids":["S1"]}],'
                '"long_answer_questions":[{"id":"l1","question":"...",'
                '"answer":"...","source_ids":["S1"]}],'
                '"important_topics":[{"text":"...","source_ids":["S1"]}],'
                '"revision_notes":[{"text":"...","source_ids":["S1"]}],'
                '"glossary":[{"term":"...","definition":"...","source_ids":["S1"]}],'
                '"chapter_summaries":[{"text":"...","source_ids":["S1"]}]}. '
                "Include a small useful set in each category. Every answer, "
                "explanation, note, definition, and summary must be directly "
                "supported by the evidence and cite only source IDs shown. "
                "Questions and distractor options are prompts, not facts. Do not "
                "invent chapter names or details."
            ),
        )
        raw = self.chat.generator.generate(prompt, max_new_tokens=1400)
        pack = StudyPack.model_validate(json.loads(self._json_object(raw)))
        pack, used_source_ids = self._validate_study_pack(pack, sources)
        if not used_source_ids:
            return self.chat._abstaining_answer(
                "The generated study material did not pass evidence validation."
            ), {}, {
                "study_pack": None,
                "research_steps": [
                    ResearchStep(
                        title="Grounding check",
                        detail="Generated study claims were not supported by citations.",
                        status="not_found",
                    )
                ],
            }

        citations = self.chat.citation_generator.generate(
            sources,
            source_ids=used_source_ids,
        )
        answer_text = self._study_markdown(pack)
        result = GroundedAnswer(
            answer=answer_text,
            citations=citations,
            grounded=True,
            confidence_label="medium",
            evidence_coverage="complete",
            grounding_notes=[
                "Study material was checked against retrieved evidence using a lexical grounding heuristic."
            ],
        )
        return result, sources, {
            "study_pack": pack,
            "trail_operations": [f"Retrieved study evidence using: {retrieval_query}"],
            "research_steps": [
                ResearchStep(
                    title="Evidence retrieved",
                    detail=f"Prepared material from {len(evidence)} passages.",
                    status="completed",
                ),
                ResearchStep(
                    title="Grounding check",
                    detail="Unsupported answers and explanations were omitted.",
                    status="completed",
                ),
            ],
        }

    def _extract_data(self, request, retrieval_query: str):
        query = (
            retrieval_query
            + " dates deadlines names requirements monetary amounts currency"
        )
        evidence = self.chat.retrieve_evidence(
            query,
            request.document_ids,
            top_k=20,
            evidence_question=retrieval_query,
        )
        context, sources = self.chat.context_assembler.assemble(
            evidence,
            self.chat.context_max_chars,
        )
        if not context or not sources:
            return self.chat._abstaining_answer(), {}, {
                "study_pack": None,
                "trail_operations": [f"Retrieved extraction evidence using: {query}"],
                "research_steps": [
                    ResearchStep(
                        title="Study material",
                        detail="Retrieved passages did not fit the configured context budget.",
                        status="not_found",
                    )
                ],
            }
        items = []
        seen = set()
        for source_id, chunk in sources.items():
            lines = re.split(r"(?<=[.!?])\s+|\n+", chunk.text)
            for line in lines:
                normalized = " ".join(line.split())
                if not normalized:
                    continue
                deadline = bool(
                    re.search(r"\b(?:deadline|due|no later than|by)\b", normalized, re.I)
                )
                for match in _DATE.finditer(normalized):
                    category = "deadline" if deadline else "date"
                    self._append_extracted(
                        items, seen, category, match.group(0), source_id
                    )
                for match in _AMOUNT.finditer(normalized):
                    self._append_extracted(
                        items, seen, "amount", match.group(0), source_id
                    )
                if _REQUIREMENT.search(normalized):
                    self._append_extracted(
                        items, seen, "requirement", normalized, source_id
                    )
                for match in _LABELED_NAME.finditer(normalized):
                    value = match.group(1).strip(" .,:;")
                    self._append_extracted(items, seen, "name", value, source_id)
                for match in _PROPER_NAME.finditer(normalized):
                    value = match.group(0)
                    if value.split()[0].casefold() not in _NON_NAME_PREFIXES:
                        self._append_extracted(items, seen, "name", value, source_id)
            document = self.database.get_document(chunk.document_id)
            if document:
                for field in ("author", "organization"):
                    value = document.extracted_metadata.get(field)
                    if value:
                        self._append_extracted(
                            items,
                            seen,
                            "name",
                            str(value),
                            source_id,
                        )

        if items:
            used_ids = list(dict.fromkeys(item.source_id for item in items))
            citations = self.chat.citation_generator.generate(
                sources,
                source_ids=used_ids,
            )
            result = GroundedAnswer(
                answer=self._extraction_markdown(items),
                citations=citations,
                grounded=bool(citations),
                confidence_label="medium" if citations else "low",
                evidence_coverage="complete" if citations else "none",
                grounding_notes=[
                    "Values were extracted with local patterns from cited passages; this is not a guarantee of exhaustive extraction."
                ],
            )
        else:
            result = self.chat._abstaining_answer(
                "No supported dates, deadlines, labeled names, requirements, or monetary amounts were detected."
            )
        documents = self._validated_documents(request.document_ids)
        names = self._document_names(documents, set(request.document_ids))
        return result, sources if result.citations else {}, {
            "extracted_items": items if result.citations else [],
            "documents_searched": names,
            "trail_operations": [f"Retrieved extraction candidates using: {query}"],
            "research_steps": [
                ResearchStep(
                    title="Extraction",
                    detail=(
                        f"Detected {len(items)} structured values in retrieved passages."
                        if items
                        else "No supported values matched the local extraction patterns."
                    ),
                    status="completed" if items else "not_found",
                )
            ],
        }

    def _validate_study_pack(self, pack: StudyPack, sources):
        used_source_ids = []

        def verify(text: str, source_ids: list[str]) -> list[str]:
            valid_ids = list(
                dict.fromkeys(source_id for source_id in source_ids if source_id in sources)
            )
            if not text.strip() or not valid_ids:
                return []
            markers = " ".join(f"[{item}]" for item in valid_ids)
            marked_text = "\n".join(
                f"{sentence.strip()} {markers}"
                for sentence in re.split(r"(?<=[.!?])\s+", text)
                if sentence.strip()
            )
            assessment = self.chat.citation_validator.validate(
                marked_text,
                sources,
                evidence_sufficient=True,
            )
            if not assessment.grounded:
                return []
            for source_id in assessment.used_source_ids:
                if source_id not in used_source_ids:
                    used_source_ids.append(source_id)
            return assessment.used_source_ids

        flashcards = []
        for item in pack.flashcards:
            ids = verify(item.answer, item.source_ids)
            if ids:
                flashcards.append(item.model_copy(update={"source_ids": ids}))

        quiz_questions = []
        for item in pack.quiz_questions:
            correct_option = next(
                (
                    key
                    for key in item.options
                    if key.upper() == item.correct_option.upper()
                ),
                None,
            )
            if correct_option is None:
                continue
            option = item.options[correct_option]
            ids = verify(
                f"{option or ''} {item.explanation}",
                item.source_ids,
            )
            if ids:
                quiz_questions.append(
                    item.model_copy(
                        update={
                            "correct_option": correct_option,
                            "source_ids": ids,
                        }
                    )
                )

        def validate_questions(items: list[StudyQuestion]) -> list[StudyQuestion]:
            valid = []
            for item in items:
                ids = verify(item.answer, item.source_ids)
                if ids:
                    valid.append(item.model_copy(update={"source_ids": ids}))
            return valid

        def validate_notes(items: list[StudyNote]) -> list[StudyNote]:
            valid = []
            for item in items:
                ids = verify(item.text, item.source_ids)
                if ids:
                    valid.append(item.model_copy(update={"source_ids": ids}))
            return valid

        glossary = []
        for item in pack.glossary:
            ids = verify(f"{item.term} {item.definition}", item.source_ids)
            if ids:
                glossary.append(item.model_copy(update={"source_ids": ids}))
        return (
            StudyPack(
                flashcards=flashcards,
                quiz_questions=quiz_questions,
                short_answer_questions=validate_questions(
                    pack.short_answer_questions
                ),
                long_answer_questions=validate_questions(
                    pack.long_answer_questions
                ),
                important_topics=validate_notes(pack.important_topics),
                revision_notes=validate_notes(pack.revision_notes),
                glossary=glossary,
                chapter_summaries=validate_notes(pack.chapter_summaries),
            ),
            used_source_ids,
        )

    def _validated_documents(self, document_ids: list[str]):
        documents = []
        for document_id in document_ids:
            document = self.database.get_document(document_id)
            if document is None:
                raise DocumentNotFoundError(
                    f"Document {document_id} was not found."
                )
            if document.status.value != "ready":
                raise ValueError(
                    f"Document {document.filename} is not ready for research."
                )
            documents.append(document)
        return documents

    @staticmethod
    def _research_questions(question: str) -> list[str]:
        return [
            question,
            f"What key facts and findings in the documents address: {question}",
            f"What evidence, methods, or numbers support findings about: {question}",
            f"Do the documents disagree or leave important aspects of this question unanswered: {question}",
        ]

    @staticmethod
    def _document_names(documents, searched_ids: set[str]) -> list[str]:
        return list(
            dict.fromkeys(
                document.extracted_metadata.get("title") or document.filename
                for document in documents
                if document.id in searched_ids
            )
        )

    @staticmethod
    def _append_extracted(items, seen, category, value, source_id) -> None:
        value = " ".join(value.split()).strip(" \t\r\n.,;:")
        key = (category, value.casefold())
        if not value or key in seen:
            return
        seen.add(key)
        items.append(
            ExtractedDataItem(
                id=str(uuid4()),
                category=category,
                value=value,
                source_id=source_id,
            )
        )

    @staticmethod
    def _extraction_markdown(items: list[ExtractedDataItem]) -> str:
        lines = ["| Type | Extracted value | Evidence |", "| --- | --- | --- |"]
        lines.extend(
            f"| {item.category.title()} | {item.value.replace('|', '&#124;')} | "
            f"[{item.source_id}] |"
            for item in items
        )
        return "\n".join(lines)

    @staticmethod
    def _study_markdown(pack: StudyPack) -> str:
        sections = []
        if pack.flashcards:
            sections.extend(["### Flashcards", ""])
            sections.extend(
                f"- **Q:** {item.question}  \n"
                f"  **A:** {item.answer} "
                + " ".join(f"[{source_id}]" for source_id in item.source_ids)
                for item in pack.flashcards
            )
        if pack.quiz_questions:
            sections.extend(["", "### Quiz", ""])
            sections.extend(
                f"- **{item.question}**"
                for item in pack.quiz_questions
            )
        if pack.short_answer_questions:
            sections.extend(["", "### Short-answer practice", ""])
            sections.extend(f"- {item.question}" for item in pack.short_answer_questions)
        if pack.long_answer_questions:
            sections.extend(["", "### Long-answer practice", ""])
            sections.extend(f"- {item.question}" for item in pack.long_answer_questions)
        if pack.important_topics:
            sections.extend(["", "### Important topics", ""])
            sections.extend(
                f"- {item.text} "
                + " ".join(f"[{source_id}]" for source_id in item.source_ids)
                for item in pack.important_topics
            )
        if pack.revision_notes:
            sections.extend(["", "### Revision notes", ""])
            sections.extend(
                f"- {item.text} "
                + " ".join(f"[{source_id}]" for source_id in item.source_ids)
                for item in pack.revision_notes
            )
        if pack.glossary:
            sections.extend(["", "### Glossary", ""])
            sections.extend(
                f"- **{item.term}:** {item.definition} "
                + " ".join(f"[{source_id}]" for source_id in item.source_ids)
                for item in pack.glossary
            )
        if pack.chapter_summaries:
            sections.extend(["", "### Chapter summaries", ""])
            sections.extend(
                f"- {item.text} "
                + " ".join(f"[{source_id}]" for source_id in item.source_ids)
                for item in pack.chapter_summaries
            )
        return "\n".join(sections).strip()

    @staticmethod
    def _json_object(raw: str) -> str:
        content = raw.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.I | re.S)
        if fenced:
            return fenced.group(1)
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end < start:
            raise ValueError("The study generator did not return a JSON object.")
        return content[start : end + 1]

    @staticmethod
    def extraction_csv(items: list[dict], citations: list[dict]) -> str:
        citation_by_id = {citation["source_id"]: citation for citation in citations}
        output = io.StringIO(newline="")
        writer = csv.DictWriter(
            output,
            fieldnames=["category", "value", "document", "page", "section"],
        )
        writer.writeheader()
        for item in items:
            citation = citation_by_id.get(item["source_id"], {})
            writer.writerow(
                {
                    "category": item["category"],
                    "value": item["value"],
                    "document": citation.get("document_title")
                    or citation.get("filename", ""),
                    "page": citation.get("page_start")
                    or citation.get("page_number", ""),
                    "section": citation.get("section") or "",
                }
            )
        return output.getvalue()

import logging
import re

from evidence_ai.components.knowledge_graph import KnowledgeGraphExtractor
from evidence_ai.database import SQLiteDatabase
from evidence_ai.schemas import (
    GraphRetrievalResult,
    KnowledgeGraphExtraction,
    KnowledgeGraphSnapshot,
)

logger = logging.getLogger(__name__)


class KnowledgeGraphService:
    def __init__(
        self,
        database: SQLiteDatabase,
        extractor: KnowledgeGraphExtractor | None = None,
    ) -> None:
        self.database = database
        self.extractor = extractor or KnowledgeGraphExtractor()

    def index_existing_documents(self) -> None:
        for document in self.database.list_documents_without_knowledge_graph():
            try:
                extraction = self.extractor.extract(
                    document.id,
                    self.database.get_pages(document.id),
                    document.filename,
                )
                self.database.save_knowledge_graph(document.id, extraction)
            except Exception:
                logger.exception(
                    "Could not backfill knowledge graph for document %s",
                    document.id,
                )

    def extract(
        self,
        document_id: str,
        pages,
        filename: str | None = None,
    ) -> KnowledgeGraphExtraction:
        return self.extractor.extract(document_id, pages, filename)

    def get_graph(
        self,
        *,
        document_ids: list[str] | None = None,
        entity_type: str | None = None,
        query: str | None = None,
        center_entity_id: str | None = None,
        limit: int = 200,
    ) -> KnowledgeGraphSnapshot:
        return self.database.get_knowledge_graph(
            document_ids=document_ids,
            entity_type=entity_type,
            query=query,
            center_entity_id=center_entity_id,
            limit=limit,
        )

    def retrieve(
        self,
        query: str,
        document_ids: list[str] | None = None,
        *,
        page_filters=None,
        source_filters: list[str] | None = None,
        limit: int = 12,
    ) -> GraphRetrievalResult:
        snapshot = self.get_graph(
            document_ids=document_ids,
            query=query,
            limit=max(limit * 3, 30),
        )
        query_terms = set(re.findall(r"[\w]{2,}", query.casefold()))
        entities = [
            entity.model_copy(update={"evidence": evidence})
            for entity in snapshot.entities
            if (
                evidence := [
                    item
                    for item in entity.evidence
                    if self._matches_filters(
                        item.document_id,
                        item.filename,
                        item.page_number,
                        page_filters,
                        source_filters,
                    )
                ]
            )
        ]
        entity_ids = {entity.id for entity in entities}
        relationships = [
            relation.model_copy(update={"evidence": evidence})
            for relation in snapshot.relationships
            if relation.source_entity_id in entity_ids
            and relation.target_entity_id in entity_ids
            and (
                evidence := [
                    item
                    for item in relation.evidence
                    if self._matches_filters(
                        item.document_id,
                        item.filename,
                        item.page_number,
                        page_filters,
                        source_filters,
                    )
                ]
            )
        ]
        matched = [
            entity
            for entity in entities
            if query_terms.intersection(
                re.findall(
                    r"[\w]{2,}",
                    " ".join([entity.name, *entity.aliases]).casefold(),
                )
            )
        ]
        if not matched:
            return GraphRetrievalResult()
        matched_ids = {entity.id for entity in matched}
        related_terms = list(dict.fromkeys(entity.name for entity in matched))
        for relation in relationships:
            if (
                relation.source_entity_id in matched_ids
                or relation.target_entity_id in matched_ids
            ):
                related_terms.extend(
                    [relation.source_name, relation.target_name]
                )
        related_terms = list(dict.fromkeys(related_terms))
        return GraphRetrievalResult(
            related_terms=related_terms[:limit],
            entities=entities[:limit],
            relationships=relationships[: limit * 2],
        )

    def related_terms(
        self,
        query: str,
        document_ids: list[str] | None = None,
        *,
        page_filters=None,
        source_filters: list[str] | None = None,
        limit: int = 8,
    ) -> list[str]:
        return self.retrieve(
            query,
            document_ids,
            page_filters=page_filters,
            source_filters=source_filters,
            limit=limit,
        ).related_terms

    @staticmethod
    def _matches_filters(
        document_id: str,
        filename: str,
        page_number: int,
        page_filters,
        source_filters: list[str] | None,
    ) -> bool:
        if source_filters is not None and not (
            {document_id, filename} & set(source_filters)
        ):
            return False
        if page_filters and not any(
            (not page_filter.document_id or page_filter.document_id == document_id)
            and page_filter.page_start <= page_number <= (
                page_filter.page_end or page_filter.page_start
            )
            for page_filter in page_filters
        ):
            return False
        return True

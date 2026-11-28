from collections import Counter

from evidence_ai.errors import DocumentNotFoundError


class DocumentComparisonService:
    def __init__(self, database) -> None:
        self.database = database

    def compare(self, first_document_id: str, second_document_id: str) -> dict:
        first = self.database.get_document(first_document_id)
        second = self.database.get_document(second_document_id)
        if first is None or second is None:
            raise DocumentNotFoundError("Both documents must exist before comparison.")
        first_terms = self._terms(" ".join(page.text for page in self.database.get_pages(first_document_id)))
        second_terms = self._terms(" ".join(page.text for page in self.database.get_pages(second_document_id)))
        shared = first_terms & second_terms
        return {
            "documents": [first.model_dump(), second.model_dump()],
            "shared_terms": [term for term, _ in shared.most_common(20)],
            "unique_to_first": [term for term, _ in (first_terms - second_terms).most_common(20)],
            "unique_to_second": [term for term, _ in (second_terms - first_terms).most_common(20)],
        }

    @staticmethod
    def _terms(text: str) -> Counter:
        import re

        return Counter(
            term for term in re.findall(r"\b[a-zA-Z]{4,}\b", text.casefold())
        )


import re
from collections import Counter

from evidence_ai.schemas import DocumentMetadata, ExtractedPage

_TOPIC_STOPWORDS = {
    "about", "after", "also", "and", "are", "because", "been", "before",
    "between", "both", "could", "does", "during", "each", "from", "have",
    "into", "more", "most", "other", "over", "such", "than", "that", "their",
    "there", "these", "they", "this", "through", "under", "using", "very",
    "were", "what", "when", "where", "which", "while", "with", "would",
    "will", "your", "them", "then", "some", "only", "should", "must",
}


class DocumentMetadataExtractor:
    def extract(
        self,
        pages: list[ExtractedPage],
        pdf_metadata: dict | None = None,
    ) -> DocumentMetadata:
        pdf_metadata = pdf_metadata or {}
        text = "\n".join(page.text for page in pages)
        first_page = pages[0].text if pages else ""
        title, title_source, title_confidence = self._title(first_page, pdf_metadata)
        author, author_source, author_confidence = self._author(first_page, pdf_metadata)
        date, date_source, date_confidence = self._date(text, pdf_metadata)
        organization, organization_source, organization_confidence = self._organization(text)
        abstract = self._abstract(text)
        keywords = self._keywords(text, pdf_metadata)
        sections = list(
            dict.fromkeys(
                heading.strip()
                for page in pages
                for heading in page.headings
                if heading.strip()
            )
        )
        return DocumentMetadata(
            title=title,
            author=author,
            date=date,
            organization=organization,
            abstract=abstract,
            keywords=keywords,
            major_sections=sections[:100],
            main_topics=self._topics(text, title),
            field_confidence={
                "title": title_confidence,
                "author": author_confidence,
                "date": date_confidence,
                "organization": organization_confidence,
                "abstract": 0.8 if abstract else 0.0,
                "keywords": 0.85 if keywords else 0.0,
                "major_sections": 0.8 if sections else 0.0,
            },
            sources={
                key: value
                for key, value in {
                    "title": title_source,
                    "author": author_source,
                    "date": date_source,
                    "organization": organization_source,
                }.items()
                if value
            },
        )

    @staticmethod
    def _pdf_value(metadata: dict, *keys: str) -> str | None:
        for key in keys:
            value = metadata.get(key)
            if value and str(value).strip() and str(value).strip().casefold() not in {
                "untitled", "unknown", "none",
            }:
                return str(value).strip()
        return None

    def _title(self, first_page: str, metadata: dict) -> tuple[str | None, str | None, float]:
        value = self._pdf_value(metadata, "title", "Title")
        if value:
            return value[:500], "pdf_metadata", 0.95
        for line in first_page.splitlines():
            candidate = line.strip()
            if candidate and len(candidate) <= 180 and len(candidate.split()) <= 24:
                return candidate, "first_page", 0.65
        return None, None, 0.0

    def _author(self, first_page: str, metadata: dict) -> tuple[str | None, str | None, float]:
        value = self._pdf_value(metadata, "author", "Author")
        if value:
            return value[:300], "pdf_metadata", 0.9
        match = re.search(r"(?im)^\s*(?:by|author(?:s)?)\s*:\s*(.{2,120})$", first_page)
        if match:
            return match.group(1).strip(), "first_page_label", 0.75
        return None, None, 0.0

    def _date(self, text: str, metadata: dict) -> tuple[str | None, str | None, float]:
        value = self._pdf_value(metadata, "creationDate", "modDate", "CreationDate")
        if value:
            match = re.search(r"(?:D:)?(\d{4})(\d{2})(\d{2})", value)
            if match:
                return "-".join(match.groups()), "pdf_metadata", 0.85
        match = re.search(
            r"\b(20\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01]))\b",
            text,
        )
        if match:
            return match.group(1).replace("/", "-"), "document_text", 0.65
        match = re.search(r"\b(?:19|20)\d{2}\b", text[:5000])
        if match:
            return match.group(0), "document_text", 0.4
        return None, None, 0.0

    @staticmethod
    def _organization(text: str) -> tuple[str | None, str | None, float]:
        match = re.search(
            r"(?im)^\s*(?:organization|organisation|company|institution)\s*:\s*(.{2,120})$",
            text[:20000],
        )
        if match:
            return match.group(1).strip(), "labeled_document_text", 0.8
        match = re.search(
            r"(?im)^\s*([A-Z][A-Za-z0-9&.,' -]{2,80}\s"
            r"(?:Inc\.?|LLC|Ltd\.?|Corporation|University|Institute))\s*$",
            text[:10000],
        )
        if match:
            return match.group(1).strip(), "organization_name_pattern", 0.55
        return None, None, 0.0

    @staticmethod
    def _abstract(text: str) -> str | None:
        match = re.search(
            r"(?is)\babstract\b\s*[:\n-]?\s*(.{80,5000}?)"
            r"(?=\n\s*(?:[A-Z][A-Z0-9 &/-]{2,}|keywords?\b|introduction\b)|\Z)",
            text,
        )
        if match:
            return " ".join(match.group(1).split())[:3000]
        return None

    @staticmethod
    def _keywords(text: str, metadata: dict) -> list[str]:
        value = DocumentMetadataExtractor._pdf_value(metadata, "keywords", "Keywords")
        if not value:
            match = re.search(r"(?im)^\s*keywords?\s*:\s*(.{2,500})$", text[:20000])
            value = match.group(1) if match else None
        if not value:
            return []
        return list(
            dict.fromkeys(
                item.strip(" .;")
                for item in re.split(r"[,;]", value)
                if item.strip(" .;")
            )
        )[:30]

    @staticmethod
    def _topics(text: str, title: str | None) -> list[str]:
        source = text[:100000]
        words = re.findall(r"\b[A-Za-z][A-Za-z0-9-]{3,}\b", source.casefold())
        counts = Counter(
            word for word in words if word not in _TOPIC_STOPWORDS and not word.isdigit()
        )
        if title:
            title_words = set(re.findall(r"\b[A-Za-z][A-Za-z0-9-]{3,}\b", title.casefold()))
            for word in title_words:
                if word not in _TOPIC_STOPWORDS:
                    counts[word] += 3
        return [word for word, _ in counts.most_common(10)]

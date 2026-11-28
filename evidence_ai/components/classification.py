from evidence_ai.schemas import DocumentClassification


class DocumentClassifier:
    _rules = {
        "academic_paper": (
            "abstract",
            "methodology",
            "references",
            "literature review",
            "peer-reviewed",
            "doi:",
        ),
        "research_document": (
            "research objectives",
            "research findings",
            "research question",
            "data collection",
            "study participants",
        ),
        "report": (
            "executive summary",
            "findings",
            "recommendations",
            "annual report",
            "quarterly report",
        ),
        "book": ("chapter 1", "chapter one", "isbn", "table of contents"),
        "technical_documentation": (
            "api reference",
            "installation",
            "configuration",
            "developer guide",
            "code example",
        ),
        "resume": (
            "work experience",
            "professional experience",
            "education",
            "skills",
            "resume",
        ),
        "contract": (
            "whereas",
            "agreement",
            "party hereto",
            "governing law",
            "effective date",
        ),
        "policy": (
            "policy statement",
            "scope and applicability",
            "policy owner",
            "compliance requirements",
            "policy",
        ),
        "invoice": (
            "invoice number",
            "bill to",
            "amount due",
            "payment terms",
            "subtotal",
        ),
        "meeting_notes": (
            "meeting minutes",
            "attendees",
            "action items",
            "next steps",
            "agenda",
        ),
        "financial": (
            "balance sheet",
            "income statement",
            "cash flow",
            "revenue",
        ),
        "legal": ("court", "plaintiff", "defendant", "statute"),
    }

    def classify(self, text: str) -> DocumentClassification:
        normalized = text.casefold()
        scores = {
            label: sum(normalized.count(term) for term in terms)
            for label, terms in self._rules.items()
        }
        best_label = max(scores, key=scores.get)
        best_score = scores[best_label]
        if not best_score:
            return DocumentClassification(
                document_type="general_document",
                confidence=0.35,
            )
        ordered = sorted(scores.values(), reverse=True)
        margin = best_score - (ordered[1] if len(ordered) > 1 else 0)
        confidence = min(0.95, 0.45 + min(best_score, 5) * 0.08 + min(margin, 3) * 0.04)
        return DocumentClassification(
            document_type=best_label,
            confidence=round(confidence, 2),
            matched_signals=[
                term
                for term in self._rules[best_label]
                if term in normalized
            ],
        )

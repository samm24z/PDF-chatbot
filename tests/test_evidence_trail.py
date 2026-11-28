import unittest

from evidence_ai.components.evidence_trail import EvidenceTrailBuilder
from evidence_ai.schemas import (
    Citation,
    GroundedAnswer,
    QueryUnderstanding,
    RetrievedChunk,
)


class EvidenceTrailTests(unittest.TestCase):
    def test_trace_contains_real_retrieval_and_validated_citation_artifacts(self):
        source = RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            filename="internship.pdf",
            page_number=2,
            page_start=2,
            page_end=2,
            text="Applicants must know Python and SQL.",
            score=0.82,
            relevance_score=0.82,
            metadata={"document_title": "AI Internship"},
        )
        answer = GroundedAnswer(
            answer="Python is required [S1].",
            citations=[
                Citation(
                    source_id="S1",
                    document_id="doc-1",
                    document_title="AI Internship",
                    filename="internship.pdf",
                    page_number=2,
                    page_start=2,
                    page_end=2,
                    excerpt=source.text,
                    relevance_score=0.82,
                    support_reason="The cited passage contains matching evidence terms: Python, required",
                )
            ],
            grounded=True,
            confidence_label="high",
            evidence_coverage="complete",
            grounding_notes=["All factual claims have supporting evidence."],
        )
        trail = EvidenceTrailBuilder().build(
            "What skills are required?",
            QueryUnderstanding(
                original_question="What skills are required?",
                retrieval_query="What skills are required?",
                intent="fact_lookup",
            ),
            {"S1": source},
            answer,
        )

        self.assertEqual(
            [stage.id for stage in trail.stages],
            [
                "question",
                "interpretation",
                "documents",
                "evidence",
                "relationships",
                "synthesis",
                "validation",
                "answer",
            ],
        )
        evidence = next(stage for stage in trail.stages if stage.id == "evidence")
        self.assertEqual(evidence.items[0].excerpt, source.text)
        self.assertEqual(evidence.items[0].page_start, 2)
        relationships = next(
            stage for stage in trail.stages if stage.id == "relationships"
        )
        self.assertEqual(relationships.items[0].related_source_ids, ["S1"])
        validation = next(stage for stage in trail.stages if stage.id == "validation")
        self.assertIn("passed", validation.summary)

    def test_missing_evidence_is_shown_as_not_found_not_fabricated(self):
        trail = EvidenceTrailBuilder().build(
            "What does the PDF say?",
            QueryUnderstanding(
                original_question="What does the PDF say?",
                retrieval_query="What does the PDF say?",
                intent="fact_lookup",
            ),
            {},
            GroundedAnswer(answer="Insufficient evidence.", grounded=False),
        )
        self.assertEqual(trail.stages[2].status, "not_found")
        self.assertEqual(trail.stages[3].status, "not_found")
        self.assertEqual(trail.stages[4].status, "not_found")
        self.assertEqual(trail.stages[6].status, "not_found")


if __name__ == "__main__":
    unittest.main()

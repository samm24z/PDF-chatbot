import unittest

from evidence_ai.components.retrieval import HybridRetriever
from evidence_ai.schemas import PageRangeFilter, RetrievedChunk


def _chunk(chunk_id: str, page: int = 2) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        filename="report.pdf",
        page_number=page,
        page_start=page,
        page_end=page,
        text=f"evidence text for {chunk_id}",
        score=0.0,
    )


class FakeDatabase:
    def __init__(self):
        self.chunks = {
            chunk.chunk_id: chunk
            for chunk in [
                _chunk("hybrid"),
                _chunk("semantic"),
                _chunk("weak"),
            ]
        }
        self.filters = None

    def filter_chunk_ids(self, **filters):
        self.filters = filters
        return {"hybrid", "semantic", "weak"}

    def search_keyword(self, query, limit, document_ids, **filters):
        self.keyword_args = (query, limit, document_ids, filters)
        return [self.chunks["hybrid"]]

    def get_chunks_by_ids(self, chunk_ids):
        return [self.chunks[chunk_id] for chunk_id in chunk_ids]


class FakeEmbedder:
    def embed_query(self, query):
        return [1.0, 0.0]


class FakeVectorIndex:
    has_index = True
    size = 3

    def search(self, vector, limit):
        self.limit = limit
        return [
            ("semantic", 0.91),
            ("hybrid", 0.80),
            ("weak", 0.40),
        ][:limit]


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.database = FakeDatabase()
        self.vector_index = FakeVectorIndex()
        self.retriever = HybridRetriever(
            self.database,
            FakeEmbedder(),
            self.vector_index,
            reranker=None,
            top_k=2,
            candidate_multiplier=4,
            similarity_threshold=0.75,
            rrf_constant=60,
            reranking_enabled=False,
        )

    def test_rrf_combines_semantic_and_bm25_and_applies_filters(self):
        page_filter = PageRangeFilter(
            document_id="doc-1",
            page_start=2,
            page_end=3,
        )

        results = self.retriever.retrieve(
            "evidence query",
            document_ids=["doc-1"],
            page_filters=[page_filter],
            source_filters=["report.pdf"],
            document_types=["report"],
            sections=["Overview"],
            top_k=2,
            rerank=False,
        )

        self.assertEqual([chunk.chunk_id for chunk in results], ["hybrid", "semantic"])
        self.assertEqual(results[0].semantic_score, 0.80)
        self.assertEqual(results[0].keyword_score, 1.0)
        self.assertEqual(self.database.filters["source_filters"], ["report.pdf"])
        self.assertEqual(
            self.database.keyword_args[3]["page_filters"],
            [page_filter],
        )
        self.assertEqual(self.vector_index.limit, 3)

    def test_similarity_threshold_filters_vectors_but_preserves_keyword_hits(self):
        results = self.retriever.retrieve(
            "evidence query",
            similarity_threshold=0.85,
            rerank=False,
        )

        self.assertNotIn("weak", [chunk.chunk_id for chunk in results])
        hybrid = next(chunk for chunk in results if chunk.chunk_id == "hybrid")
        self.assertIsNone(hybrid.semantic_score)
        self.assertEqual(hybrid.keyword_score, 1.0)


if __name__ == "__main__":
    unittest.main()

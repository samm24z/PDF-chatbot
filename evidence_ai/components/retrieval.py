from evidence_ai.schemas import PageRangeFilter, RetrievedChunk


class HybridRetriever:
    def __init__(
        self,
        database,
        embedder,
        vector_index,
        reranker,
        top_k: int,
        candidate_multiplier: int = 4,
        similarity_threshold: float | None = None,
        rrf_constant: int = 60,
        semantic_enabled: bool = True,
        keyword_enabled: bool = True,
        reranking_enabled: bool = True,
    ) -> None:
        self.database = database
        self.embedder = embedder
        self.vector_index = vector_index
        self.reranker = reranker
        self.top_k = top_k
        self.candidate_multiplier = candidate_multiplier
        self.similarity_threshold = similarity_threshold
        self.rrf_constant = rrf_constant
        self.semantic_enabled = semantic_enabled
        self.keyword_enabled = keyword_enabled
        self.reranking_enabled = reranking_enabled

    def retrieve(
        self,
        query: str,
        document_ids: list[str] | None = None,
        *,
        page_filters: list[PageRangeFilter] | None = None,
        source_filters: list[str] | None = None,
        document_types: list[str] | None = None,
        sections: list[str] | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        rerank: bool | None = None,
    ) -> list[RetrievedChunk]:
        if (
            not query.strip()
            or document_ids == []
            or source_filters == []
            or document_types == []
            or sections == []
        ):
            return []

        result_limit = top_k or self.top_k
        candidate_limit = max(
            result_limit,
            result_limit * self.candidate_multiplier,
        )
        has_filters = any(
            value is not None
            for value in (
                document_ids,
                page_filters,
                source_filters,
                document_types,
                sections,
            )
        )
        allowed_chunk_ids = None
        if has_filters:
            allowed_chunk_ids = self.database.filter_chunk_ids(
                document_ids=document_ids,
                page_filters=page_filters,
                source_filters=source_filters,
                document_types=document_types,
                sections=sections,
            )
            if not allowed_chunk_ids:
                return []

        keyword_hits = []
        if self.keyword_enabled:
            keyword_hits = self.database.search_keyword(
                query,
                candidate_limit,
                document_ids,
                page_filters=page_filters,
                source_filters=source_filters,
                document_types=document_types,
                sections=sections,
            )
            if allowed_chunk_ids is not None:
                keyword_hits = [
                    chunk
                    for chunk in keyword_hits
                    if chunk.chunk_id in allowed_chunk_ids
                ]

        vector_hits = []
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.similarity_threshold
        )
        if self.semantic_enabled and self.vector_index.has_index:
            vector_limit = (
                self.vector_index.size
                if has_filters
                else min(self.vector_index.size, candidate_limit)
            )
            vector_hits = self.vector_index.search(
                self.embedder.embed_query(query),
                vector_limit,
            )
            vector_hits = [
                (chunk_id, similarity)
                for chunk_id, similarity in vector_hits
                if (threshold is None or similarity >= threshold)
                and (
                    allowed_chunk_ids is None
                    or chunk_id in allowed_chunk_ids
                )
            ]

        vector_chunks = self.database.get_chunks_by_ids(
            [chunk_id for chunk_id, _ in vector_hits]
        )
        chunk_by_id = {chunk.chunk_id: chunk for chunk in vector_chunks}
        semantic_scores = dict(vector_hits)
        keyword_ranks = {
            chunk.chunk_id: rank
            for rank, chunk in enumerate(keyword_hits, start=1)
        }
        for chunk in keyword_hits:
            chunk_by_id[chunk.chunk_id] = chunk

        rrf_scores = {}
        for rank, chunk in enumerate(keyword_hits, start=1):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (
                1.0 / (self.rrf_constant + rank)
            )
        for rank, (chunk_id, _) in enumerate(vector_hits, start=1):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + (
                1.0 / (self.rrf_constant + rank)
            )

        merged = []
        for chunk_id, score in rrf_scores.items():
            chunk = chunk_by_id.get(chunk_id)
            if chunk is None:
                continue
            keyword_rank = keyword_ranks.get(chunk_id)
            merged.append(
                chunk.model_copy(
                    update={
                        "score": score,
                        "semantic_score": semantic_scores.get(chunk_id),
                        "keyword_score": (
                            1.0 / keyword_rank if keyword_rank is not None else None
                        ),
                    }
                )
            )

        should_rerank = (
            self.reranking_enabled if rerank is None else rerank
        )
        if should_rerank and self.reranker is not None:
            merged = self.reranker.rerank(query, merged)
        else:
            merged.sort(key=lambda chunk: chunk.score, reverse=True)
        return merged[:result_limit]

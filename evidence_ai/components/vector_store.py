import threading
from contextlib import contextmanager

from evidence_ai.errors import ComponentUnavailableError


class FaissVectorIndex:
    def __init__(self) -> None:
        self._index = None
        self._chunk_ids: list[str] = []
        self._faiss = None
        self._lock = threading.RLock()

    @property
    def has_index(self) -> bool:
        with self._lock:
            return self._index is not None

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._chunk_ids)

    @contextmanager
    def locked(self):
        with self._lock:
            yield

    def _load_faiss(self):
        if self._faiss is None:
            try:
                import faiss
            except ImportError as exc:
                raise ComponentUnavailableError(
                    "Vector search requires the faiss-cpu package."
                ) from exc
            self._faiss = faiss
        return self._faiss

    def rebuild(self, entries: list[tuple[str, list[float]]]) -> None:
        with self._lock:
            if not entries:
                self._index = None
                self._chunk_ids = []
                return
            import numpy as np

            faiss = self._load_faiss()
            ids = [chunk_id for chunk_id, _ in entries]
            vectors = np.asarray([vector for _, vector in entries], dtype="float32")
            if vectors.ndim != 2 or vectors.shape[1] == 0:
                raise ValueError(
                    "Embedding vectors must have a consistent non-zero dimension"
                )
            faiss.normalize_L2(vectors)
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            self._index = index
            self._chunk_ids = ids

    def search(self, vector: list[float], limit: int) -> list[tuple[str, float]]:
        with self._lock:
            if self._index is None or limit <= 0:
                return []
            import numpy as np

            query = np.asarray([vector], dtype="float32")
            if query.shape[1] != self._index.d:
                raise ValueError(
                    "Query embedding dimension does not match the stored index"
                )
            self._load_faiss().normalize_L2(query)
            scores, indexes = self._index.search(
                query, min(limit, len(self._chunk_ids))
            )
            return [
                (self._chunk_ids[index], float(score))
                for index, score in zip(indexes[0], scores[0])
                if index >= 0
            ]


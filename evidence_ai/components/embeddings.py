import logging

from evidence_ai.errors import ComponentUnavailableError
from evidence_ai.components.retry import retry_transient

logger = logging.getLogger(__name__)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, max_retries: int = 2, retry_backoff_seconds: float = 0.25) -> None:
        self.model_name = model_name
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ComponentUnavailableError(
                    "Embedding requires the sentence-transformers package."
                ) from exc
            logger.info("Loading local embedding model %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = retry_transient(
                lambda: self._load_model().encode(
                    texts,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ),
                max_retries=self.max_retries,
                backoff_seconds=self.retry_backoff_seconds,
            )
            return vectors.tolist()
        except ComponentUnavailableError:
            raise
        except Exception as exc:
            logger.exception("Local embedding inference failed")
            raise ComponentUnavailableError(
                "Local embedding inference failed. Check model availability and retry."
            ) from exc

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


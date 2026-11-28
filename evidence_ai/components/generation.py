import logging

from evidence_ai.errors import ComponentUnavailableError
from evidence_ai.components.retry import retry_transient

logger = logging.getLogger(__name__)


class LocalHuggingFaceGenerator:
    def __init__(self, model_name: str, timeout_seconds: float = 120, max_retries: int = 2, retry_backoff_seconds: float = 0.25) -> None:
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self._pipeline = None

    def _load_pipeline(self):
        if self._pipeline is None:
            try:
                from transformers import pipeline
            except ImportError as exc:
                raise ComponentUnavailableError(
                    "Local generation requires the transformers package."
                ) from exc
            logger.info("Loading local text-generation model %s", self.model_name)
            self._pipeline = pipeline(
                "text2text-generation",
                model=self.model_name,
                device=-1,
            )
        return self._pipeline

    def generate(self, prompt: str, max_new_tokens: int = 384) -> str:
        try:
            result = retry_transient(
                lambda: self._load_pipeline()(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    truncation=True,
                    max_time=self.timeout_seconds,
                ),
                max_retries=self.max_retries,
                backoff_seconds=self.retry_backoff_seconds,
            )
        except ComponentUnavailableError:
            raise
        except Exception as exc:
            logger.exception("Local generation failed")
            raise ComponentUnavailableError(
                "Local generation failed. Check model availability and retry."
            ) from exc
        if not result or not result[0].get("generated_text"):
            raise RuntimeError("The local language model returned an empty answer.")
        return str(result[0]["generated_text"]).strip()


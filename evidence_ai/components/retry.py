import logging
import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")
logger = logging.getLogger(__name__)


def retry_transient(
    operation: Callable[[], T], *, max_retries: int = 2, backoff_seconds: float = 0.25
) -> T:
    """Retry only common transient transport/time-limit failures, with a cap."""
    attempt = 0
    while True:
        try:
            return operation()
        except (TimeoutError, ConnectionError) as exc:
            if attempt >= max_retries:
                raise
            delay = backoff_seconds * (2**attempt)
            attempt += 1
            logger.warning(
                "Transient model operation failure; retry=%d/%d delay=%.2fs",
                attempt,
                max_retries,
                delay,
            )
            time.sleep(delay)

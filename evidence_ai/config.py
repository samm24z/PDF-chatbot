import os
from typing import Literal
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data_dir: Path = Path("data")
    max_upload_size_mb: int = Field(default=50, ge=1, le=2048)
    max_pdf_pages: int = Field(default=500, ge=1, le=10000)
    max_pdf_embedded_files: int = Field(default=0, ge=0, le=100)
    max_pdf_page_area_points: float = Field(default=5000000, gt=0, le=100000000)
    model_timeout_seconds: float = Field(default=120, gt=0, le=3600)
    model_max_retries: int = Field(default=2, ge=0, le=5)
    model_retry_backoff_seconds: float = Field(default=0.25, ge=0, le=30)
    ocr_timeout_seconds: float = Field(default=30, gt=0, le=600)
    ocr_enabled: bool = False
    ocr_language: str = "eng"
    generation_provider: Literal["local", "openai_compatible"] = "local"
    embedding_provider: Literal["local", "openai_compatible"] = "local"
    generation_api_key: SecretStr | None = None
    api_access_token: SecretStr | None = Field(default=None, min_length=32)
    generation_base_url: str | None = None
    generation_model_api: str = "gpt-4.1-mini"
    embedding_model_api: str = "text-embedding-3-small"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    generation_model: str = "google/flan-t5-base"
    chunk_size: int = Field(default=1200, ge=200, le=10000)
    chunk_overlap: int = Field(default=200, ge=0, le=5000)
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    retrieval_candidate_multiplier: int = Field(default=4, ge=1, le=20)
    retrieval_similarity_threshold: float | None = Field(default=0.15, ge=-1, le=1)
    retrieval_rrf_constant: int = Field(default=60, ge=1, le=1000)
    retrieval_semantic_enabled: bool = True
    retrieval_keyword_enabled: bool = True
    retrieval_reranking_enabled: bool = True
    evidence_minimum_relevance: float = Field(default=0.12, ge=0, le=1)
    grounding_minimum_overlap: float = Field(default=0.2, ge=0, le=1)
    context_max_chars: int = Field(default=12000, ge=1000, le=100000)

    @model_validator(mode="after")
    def validate_chunk_overlap(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if (
            self.generation_provider == "openai_compatible"
            or self.embedding_provider == "openai_compatible"
        ) and not self.generation_api_key:
            raise ValueError(
                "EVIDENCE_AI_GENERATION_API_KEY is required for the configured hosted provider."
            )
        return self

    @property
    def database_path(self) -> Path:
        return self.data_dir / "evidence_ai.sqlite3"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @classmethod
    def from_env(cls) -> "Settings":
        # Environment variables are authoritative. A local .env file is
        # optional and is never committed; don't override injected secrets.
        load_dotenv(override=False)
        values = {}
        for field_name in cls.model_fields:
            env_name = f"EVIDENCE_AI_{field_name.upper()}"
            value = os.getenv(env_name)
            if value is not None and value.strip():
                values[field_name] = value
        return cls.model_validate(values)


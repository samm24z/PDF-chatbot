import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data_dir: Path = Path("data")
    max_upload_size_mb: int = Field(default=50, ge=1, le=2048)
    max_pdf_pages: int = Field(default=500, ge=1, le=10000)
    max_pdf_embedded_files: int = Field(default=0, ge=0, le=100)
    model_timeout_seconds: float = Field(default=120, gt=0, le=3600)
    model_max_retries: int = Field(default=2, ge=0, le=5)
    model_retry_backoff_seconds: float = Field(default=0.25, ge=0, le=30)
    ocr_timeout_seconds: float = Field(default=30, gt=0, le=600)
    ocr_enabled: bool = False
    ocr_language: str = "eng"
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


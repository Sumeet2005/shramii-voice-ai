"""Local multilingual embedding configuration and cached loader for Shramii RAG."""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from pathlib import Path

from langchain_core.embeddings import Embeddings
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_EMBEDDING_CACHE_DIR = ".cache/huggingface"

_EMBEDDING_LOAD_LOCK = threading.Lock()
_WEIGHT_FILE_PATTERNS: tuple[str, ...] = (
    "*.safetensors",
    "*.bin",
    "*.onnx",
)


class EmbeddingInitializationError(RuntimeError):
    """Raised when the local multilingual embedding model cannot be initialized."""


class EmbeddingSettings(BaseSettings):
    """Environment-backed settings for local multilingual embeddings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    embedding_model_name: str = Field(
        default=DEFAULT_EMBEDDING_MODEL,
        alias="EMBEDDING_MODEL_NAME",
    )
    embedding_cache_dir: str = Field(
        default=DEFAULT_EMBEDDING_CACHE_DIR,
        alias="EMBEDDING_CACHE_DIR",
    )
    embedding_device: str = Field(
        default="cpu",
        alias="EMBEDDING_DEVICE",
    )


@lru_cache(maxsize=1)
def get_embedding_settings() -> EmbeddingSettings:
    """Return cached embedding settings."""
    return EmbeddingSettings()


def _snapshot_has_required_files(snapshot_dir: Path) -> bool:
    """Return True when a Hugging Face snapshot folder has config and model weights."""
    if not snapshot_dir.is_dir():
        return False
    if not (snapshot_dir / "config.json").is_file():
        return False
    return any(
        any(snapshot_dir.glob(pattern))
        for pattern in _WEIGHT_FILE_PATTERNS
    )


def has_local_model_snapshot(
    model_name: str,
    cache_dir: str | Path,
) -> bool:
    """Detect whether a usable local snapshot for `model_name` exists in `cache_dir`.

    Supports both direct local model paths and standard Hugging Face Hub cache
    layout (`<cache_dir>/models--<org>--<repo>/snapshots/<rev>/`).
    """
    cleaned_model = model_name.strip()
    if not cleaned_model:
        return False

    direct_path = Path(cleaned_model)
    if direct_path.is_dir() and _snapshot_has_required_files(direct_path):
        return True

    cache_path = Path(cache_dir).resolve()
    repo_folder = cache_path / f"models--{cleaned_model.replace('/', '--')}"
    snapshots_dir = repo_folder / "snapshots"
    if not snapshots_dir.is_dir():
        return False

    # Prefer the snapshot referenced by refs/main if present.
    ref_main = repo_folder / "refs" / "main"
    if ref_main.is_file():
        revision = ref_main.read_text(encoding="utf-8").strip()
        if revision and _snapshot_has_required_files(snapshots_dir / revision):
            return True

    # Otherwise check any non-empty snapshot directory.
    for candidate in snapshots_dir.iterdir():
        if _snapshot_has_required_files(candidate):
            return True
    return False


@lru_cache(maxsize=2)
def _load_cached_huggingface_embeddings(
    model_name: str,
    cache_dir: str,
    device: str,
) -> Embeddings:
    """Load and cache `HuggingFaceEmbeddings` locally with normalized vectors.

    Loads strictly from the local Hugging Face cache (`local_files_only=True`)
    when a complete local snapshot is detected so cold starts make zero
    blocking network calls. Falls back safely to online loading if the local
    snapshot is missing or incomplete.
    """
    with _EMBEDDING_LOAD_LOCK:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise EmbeddingInitializationError(
                "Local multilingual embeddings require `langchain-huggingface` and "
                "`sentence-transformers`. Install them in .venv before running RAG."
            ) from exc

        cache_path = Path(cache_dir).resolve()
        cache_path.mkdir(parents=True, exist_ok=True)

        if has_local_model_snapshot(model_name, cache_path):
            try:
                return HuggingFaceEmbeddings(
                    model_name=model_name,
                    cache_folder=str(cache_path),
                    model_kwargs={"device": device, "local_files_only": True},
                    encode_kwargs={"normalize_embeddings": True},
                )
            except Exception as exc:
                logger.warning(
                    "Local-only load of embedding model '%s' failed (%s); "
                    "falling back to online Hugging Face Hub load.",
                    model_name,
                    type(exc).__name__,
                )

        try:
            return HuggingFaceEmbeddings(
                model_name=model_name,
                cache_folder=str(cache_path),
                model_kwargs={"device": device},
                encode_kwargs={"normalize_embeddings": True},
            )
        except Exception as exc:
            logger.error(
                "Failed to initialize multilingual embeddings '%s': %s",
                model_name,
                type(exc).__name__,
            )
            raise EmbeddingInitializationError(
                f"Could not initialize local multilingual embedding model '{model_name}' "
                f"({type(exc).__name__}). Verify network access for initial download or "
                f"local cache at '{cache_path}'."
            ) from exc


def get_embeddings(
    *,
    model_name: str | None = None,
    cache_dir: str | None = None,
    device: str | None = None,
) -> Embeddings:
    """Return a cached local multilingual `Embeddings` instance.

    Never silently falls back to an English-only model.
    """
    settings = get_embedding_settings()
    resolved_model = (model_name or settings.embedding_model_name).strip()
    resolved_cache = (cache_dir or settings.embedding_cache_dir).strip()
    resolved_device = (device or settings.embedding_device).strip()

    if not resolved_model:
        raise EmbeddingInitializationError("EMBEDDING_MODEL_NAME cannot be empty.")

    return _load_cached_huggingface_embeddings(
        resolved_model,
        resolved_cache,
        resolved_device,
    )

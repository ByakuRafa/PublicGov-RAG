import gc
import logging
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional

from langchain_core.embeddings import Embeddings

from app.core.config import settings

logger = logging.getLogger(__name__)

FALLBACK_OPEN_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GATED_EMBEDDING_PATTERNS = ("google/embeddinggemma", "embeddinggemma-2")


def is_gated_embedding_model(model_name: Optional[str]) -> bool:
    """Identifica modelos HuggingFace gated que exigem aceite de licença e HF_TOKEN."""
    normalized = (model_name or "").strip().lower()
    return any(pattern in normalized for pattern in GATED_EMBEDDING_PATTERNS)


def _resolve_hf_token(hf_token: Optional[str] = None) -> Optional[str]:
    token = (
        (hf_token or "").strip()
        or (settings.HF_TOKEN or "").strip()
        or os.getenv("HF_TOKEN", "").strip()
        or os.getenv("HUGGING_FACE_HUB_TOKEN", "").strip()
    )
    return token or None


def validate_embedding_config(
    model_name: Optional[str] = None,
    hf_token: Optional[str] = None,
    raise_on_missing_token: bool = False,
) -> Optional[str]:
    """Valida se um modelo gated possui HF_TOKEN configurado e emite orientação acionável."""
    resolved_model = (model_name or settings.EMBEDDING_MODEL).strip()
    resolved_token = _resolve_hf_token(hf_token)

    if is_gated_embedding_model(resolved_model) and not resolved_token:
        message = (
            f"O modelo de embeddings '{resolved_model}' é um repositório gated no HuggingFace e "
            "HF_TOKEN não está configurado. Para utilizá-lo:\n"
            f"  1) Aceite os termos de licença em https://huggingface.co/{resolved_model} e defina "
            "HF_TOKEN=hf_... no arquivo .env (mantenha EMBEDDING_DIM vazio para usar 768d completos); ou\n"
            f"  2) Faça fallback para o modelo aberto definindo EMBEDDING_MODEL={FALLBACK_OPEN_EMBEDDING_MODEL}."
        )
        logger.warning(message)
        if raise_on_missing_token:
            raise RuntimeError(message)
        return message
    return None


def _resolve_torch_dtype() -> Any:
    """Resolve o dtype ideal para reduzir uso de memória sem perder precisão numérica."""
    import torch

    configured = (settings.EMBEDDING_DTYPE or "auto").strip().lower()
    if configured == "float32":
        return torch.float32
    if configured == "float16":
        return torch.float16
    if configured == "bfloat16":
        return torch.bfloat16

    if torch.backends.mps.is_available():
        return torch.bfloat16
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return None


class EmbeddingGemma2Embeddings(Embeddings):
    """Wrapper LangChain para google/embeddinggemma-2 com Task-Steered Prompts e Matryoshka."""

    def __init__(
        self,
        model_name: str = "google/embeddinggemma-2",
        truncate_dim: Optional[int] = None,
        hf_token: Optional[str] = None,
    ) -> None:
        if truncate_dim is not None and truncate_dim not in (128, 256, 512, 768):
            raise ValueError(
                f"EMBEDDING_DIM={truncate_dim} inválido para EmbeddingGemma 2. "
                "Valores suportados (Matryoshka): 128, 256, 512 ou 768."
            )

        resolved_token = _resolve_hf_token(hf_token)
        warning_msg = validate_embedding_config(
            model_name=model_name,
            hf_token=resolved_token,
            raise_on_missing_token=False,
        )

        kwargs: Dict[str, Any] = {}
        if truncate_dim is not None:
            kwargs["truncate_dim"] = truncate_dim
        if resolved_token:
            kwargs["token"] = resolved_token

        torch_dtype = _resolve_torch_dtype()
        if torch_dtype is not None:
            kwargs["model_kwargs"] = {"dtype": torch_dtype}

        from sentence_transformers import SentenceTransformer

        try:
            self.model = SentenceTransformer(model_name, **kwargs)
        except Exception as exc:
            if warning_msg:
                raise RuntimeError(f"{warning_msg}\nDetalhe original: {exc}") from exc
            raise
        self.truncate_dim = truncate_dim

    def _encode(self, texts: List[str], prompt_name: str) -> List[List[float]]:
        encode_kwargs: Dict[str, Any] = {
            "normalize_embeddings": True,
            "batch_size": max(1, int(settings.EMBEDDING_BATCH_SIZE)),
            "show_progress_bar": len(texts) > 32,
        }
        if self.truncate_dim is not None:
            encode_kwargs["truncate_dim"] = self.truncate_dim

        # Usa prompt_name se o modelo expuser prompts configurados; caso contrário faz fallback limpo
        available_prompts = getattr(self.model, "prompts", None) or {}
        if prompt_name in available_prompts:
            encode_kwargs["prompt_name"] = prompt_name

        vectors = self.model.encode(texts, **encode_kwargs)
        return [vec.tolist() for vec in vectors]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return self._encode(texts, prompt_name="Document")

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text], prompt_name="SearchQuery")[0]


def _resolve_embedding_dim(
    model_name: Optional[str],
    embedding_dim: Optional[int],
) -> Optional[int]:
    if embedding_dim is not None:
        return embedding_dim
    if model_name is None or model_name == settings.EMBEDDING_MODEL:
        return settings.EMBEDDING_DIM
    return None


def sanitize_collection_name(
    model_name: Optional[str] = None,
    embedding_dim: Optional[int] = None,
) -> str:
    """Gera nome de coleção isolado por modelo e dimensão no pgvector."""
    resolved_model = (model_name or settings.EMBEDDING_MODEL).split("/")[-1].lower()
    slug = re.sub(r"[^a-z0-9]+", "_", resolved_model).strip("_")
    resolved_dim = _resolve_embedding_dim(model_name, embedding_dim)
    if resolved_dim is not None:
        return f"publicgov_{slug}_d{resolved_dim}"
    return f"publicgov_{slug}"


@lru_cache(maxsize=2)
def _cached_embeddings(model_name: str, embedding_dim: Optional[int]) -> Embeddings:
    hf_token = _resolve_hf_token()
    if hf_token:
        os.environ.setdefault("HF_TOKEN", hf_token)

    if "embeddinggemma-2" in model_name.lower():
        return EmbeddingGemma2Embeddings(
            model_name=model_name,
            truncate_dim=embedding_dim,
            hf_token=hf_token,
        )

    validate_embedding_config(model_name=model_name, hf_token=hf_token, raise_on_missing_token=False)

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": max(1, int(settings.EMBEDDING_BATCH_SIZE)),
        },
    )


def get_embeddings(
    model_name: Optional[str] = None,
    embedding_dim: Optional[int] = None,
) -> Embeddings:
    """Retorna instância singleton (em cache) do modelo de embeddings configurado."""
    resolved_model = model_name or settings.EMBEDDING_MODEL
    resolved_dim = _resolve_embedding_dim(model_name, embedding_dim)
    return _cached_embeddings(resolved_model, resolved_dim)


def clear_embeddings_cache() -> None:
    """Libera modelos de embeddings em cache e memória de GPU/MPS."""
    _cached_embeddings.cache_clear()
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

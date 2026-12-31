from collections import OrderedDict
import gc
import logging
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.embeddings import Embeddings

from app.core.config import settings
from app.core.hardware import (
    EmbeddingRuntimeConfig,
    HardwareCapabilities,
    collect_runtime_fingerprint,
    configure_cpu_runtime,
    detect_hardware_capabilities,
    is_multimodal_embedding_model,
    resolve_embedding_runtime,
)

logger = logging.getLogger(__name__)

FALLBACK_OPEN_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GATED_EMBEDDING_PATTERNS = ("google/embeddinggemma", "embeddinggemma-2")

_CACHE_LOCK = threading.Lock()
_EMBEDDINGS_CACHE: "OrderedDict[Tuple[Any, ...], Embeddings]" = OrderedDict()
_EMBEDDINGS_DIAGNOSTICS: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_LAST_DIAGNOSTICS: Optional[Dict[str, Any]] = None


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


def _resolve_torch_dtype(model_name: Optional[str] = None) -> Any:
    """Wrapper compatível que delega a resolução de dtype ao módulo centralizado app.core.hardware."""
    runtime = resolve_embedding_runtime(
        model_name=model_name or settings.EMBEDDING_MODEL,
        requested_device=settings.EMBEDDING_DEVICE,
        requested_dtype=settings.EMBEDDING_DTYPE,
        configured_batch_size=settings.EMBEDDING_BATCH_SIZE,
        text_only=settings.EMBEDDING_TEXT_ONLY,
        configured_cpu_threads=settings.CPU_NUM_THREADS,
        configured_interop_threads=settings.CPU_NUM_INTEROP_THREADS,
    )
    return runtime.torch_dtype


def _inspect_model_param_dtype(model: Any) -> str:
    """Inspeciona o dtype efetivo carregado nos parâmetros do modelo PyTorch."""
    try:
        params_fn = getattr(model, "parameters", None)
        if callable(params_fn):
            first_param = next(iter(params_fn()), None)
            if first_param is not None and hasattr(first_param, "dtype"):
                return str(first_param.dtype)
    except Exception:
        pass

    dtype_attr = getattr(model, "dtype", None)
    if dtype_attr is not None:
        return str(dtype_attr)
    return "unknown"


def _flush_accelerator_memory() -> None:
    gc.collect()
    try:
        import torch

        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


class EmbeddingGemma2Embeddings(Embeddings):
    """Wrapper LangChain para google/embeddinggemma-2 com Task-Steered Prompts e Matryoshka."""

    def __init__(
        self,
        model_name: str = "google/embeddinggemma-2",
        truncate_dim: Optional[int] = None,
        hf_token: Optional[str] = None,
        runtime: Optional[EmbeddingRuntimeConfig] = None,
        capabilities: Optional[HardwareCapabilities] = None,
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

        resolved_runtime = runtime or resolve_embedding_runtime(
            model_name=model_name,
            requested_device=settings.EMBEDDING_DEVICE,
            requested_dtype=settings.EMBEDDING_DTYPE,
            configured_batch_size=settings.EMBEDDING_BATCH_SIZE,
            text_only=settings.EMBEDDING_TEXT_ONLY,
            configured_cpu_threads=settings.CPU_NUM_THREADS,
            configured_interop_threads=settings.CPU_NUM_INTEROP_THREADS,
            capabilities=capabilities,
        )

        kwargs: Dict[str, Any] = {
            "device": resolved_runtime.device,
            "model_kwargs": {"dtype": resolved_runtime.torch_dtype},
        }
        if truncate_dim is not None:
            kwargs["truncate_dim"] = truncate_dim
        if resolved_token:
            kwargs["token"] = resolved_token

        from sentence_transformers import SentenceTransformer

        text_only_effective = False
        if resolved_runtime.text_only_requested:
            text_only_kwargs = dict(kwargs)
            text_only_kwargs["config_kwargs"] = {
                "vision_config": None,
                "audio_config": None,
            }
            try:
                self.model = SentenceTransformer(model_name, **text_only_kwargs)
                text_only_effective = True
            except (TypeError, ValueError, AttributeError, KeyError) as exc:
                logger.warning(
                    "Carregamento text-only (vision_config=None, audio_config=None) falhou para '%s' (%s); "
                    "fazendo fallback para pesos multimodais completos.",
                    model_name,
                    exc,
                )
                try:
                    self.model = SentenceTransformer(model_name, **kwargs)
                except Exception as fallback_exc:
                    if warning_msg:
                        raise RuntimeError(f"{warning_msg}\nDetalhe original: {fallback_exc}") from fallback_exc
                    raise
            except Exception as exc:
                if warning_msg:
                    raise RuntimeError(f"{warning_msg}\nDetalhe original: {exc}") from exc
                raise
        else:
            try:
                self.model = SentenceTransformer(model_name, **kwargs)
            except Exception as exc:
                if warning_msg:
                    raise RuntimeError(f"{warning_msg}\nDetalhe original: {exc}") from exc
                raise

        self.model_name = model_name
        self.truncate_dim = truncate_dim
        self.runtime_config = resolved_runtime
        self.text_only_effective = text_only_effective
        self.actual_param_dtype = _inspect_model_param_dtype(self.model)

    def _encode(self, texts: List[str], prompt_name: str) -> List[List[float]]:
        encode_kwargs: Dict[str, Any] = {
            "normalize_embeddings": True,
            "batch_size": max(1, int(self.runtime_config.batch_size)),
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


def _build_embeddings_instance(
    model_name: str,
    embedding_dim: Optional[int],
    runtime: EmbeddingRuntimeConfig,
    caps: HardwareCapabilities,
) -> Tuple[Embeddings, str, bool]:
    hf_token = _resolve_hf_token()
    if hf_token:
        os.environ.setdefault("HF_TOKEN", hf_token)

    if runtime.device == "cpu":
        configure_cpu_runtime(
            num_threads=runtime.cpu_num_threads,
            num_interop_threads=runtime.cpu_num_interop_threads or 1,
            tokenizers_parallelism=settings.TOKENIZERS_PARALLELISM,
            capabilities=caps,
        )
    else:
        os.environ["TOKENIZERS_PARALLELISM"] = "true" if settings.TOKENIZERS_PARALLELISM else "false"

    if "embeddinggemma-2" in model_name.lower():
        emb = EmbeddingGemma2Embeddings(
            model_name=model_name,
            truncate_dim=embedding_dim,
            hf_token=hf_token,
            runtime=runtime,
            capabilities=caps,
        )
        return emb, emb.actual_param_dtype, emb.text_only_effective

    validate_embedding_config(model_name=model_name, hf_token=hf_token, raise_on_missing_token=False)

    from langchain_huggingface import HuggingFaceEmbeddings

    hf_model_kwargs: Dict[str, Any] = {
        "device": runtime.device,
        "model_kwargs": {"dtype": runtime.torch_dtype},
    }
    if hf_token:
        hf_model_kwargs["token"] = hf_token

    emb = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=hf_model_kwargs,
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": max(1, int(runtime.batch_size)),
        },
    )
    actual_dtype = _inspect_model_param_dtype(getattr(emb, "_client", None))
    text_only_effective = not is_multimodal_embedding_model(model_name)
    return emb, actual_dtype, text_only_effective


def get_embeddings(
    model_name: Optional[str] = None,
    embedding_dim: Optional[int] = None,
    device: Optional[str] = None,
    dtype: Optional[str] = None,
    batch_size: Optional[int] = None,
    text_only: Optional[bool] = None,
) -> Embeddings:
    """Retorna instância em cache (thread-safe e limitada em memória) do modelo de embeddings."""
    global _LAST_DIAGNOSTICS

    resolved_model = model_name or settings.EMBEDDING_MODEL
    resolved_dim = _resolve_embedding_dim(model_name, embedding_dim)
    requested_device = device if device is not None else settings.EMBEDDING_DEVICE
    requested_dtype = dtype if dtype is not None else settings.EMBEDDING_DTYPE
    configured_batch = batch_size if batch_size is not None else settings.EMBEDDING_BATCH_SIZE
    configured_text_only = settings.EMBEDDING_TEXT_ONLY if text_only is None else text_only

    caps = detect_hardware_capabilities()
    runtime = resolve_embedding_runtime(
        model_name=resolved_model,
        requested_device=requested_device,
        requested_dtype=requested_dtype,
        configured_batch_size=configured_batch,
        text_only=configured_text_only,
        configured_cpu_threads=settings.CPU_NUM_THREADS,
        configured_interop_threads=settings.CPU_NUM_INTEROP_THREADS,
        capabilities=caps,
    )

    cache_key = (
        resolved_model,
        resolved_dim,
        runtime.device,
        runtime.effective_dtype_name,
        runtime.batch_size,
        runtime.text_only_requested,
    )
    max_entries = max(1, int(settings.EMBEDDING_CACHE_MAXSIZE))

    with _CACHE_LOCK:
        cached = _EMBEDDINGS_CACHE.get(cache_key)
        if cached is not None:
            _EMBEDDINGS_CACHE.move_to_end(cache_key)
            _LAST_DIAGNOSTICS = _EMBEDDINGS_DIAGNOSTICS.get(cache_key)
            return cached

        # Evicta modelos antigos ANTES de alocar o novo modelo para conter pico de RAM em hosts 16 GiB
        evicted = False
        while len(_EMBEDDINGS_CACHE) >= max_entries:
            old_key, old_model = _EMBEDDINGS_CACHE.popitem(last=False)
            _EMBEDDINGS_DIAGNOSTICS.pop(old_key, None)
            del old_model
            evicted = True
        if evicted:
            _flush_accelerator_memory()

        emb, actual_dtype, text_only_effective = _build_embeddings_instance(
            model_name=resolved_model,
            embedding_dim=resolved_dim,
            runtime=runtime,
            caps=caps,
        )

        diagnostics = collect_runtime_fingerprint(
            runtime=runtime,
            capabilities=caps,
            actual_param_dtype=actual_dtype,
            text_only_effective=text_only_effective,
        )
        diagnostics["model_name"] = resolved_model
        diagnostics["embedding_dim"] = resolved_dim

        _EMBEDDINGS_CACHE[cache_key] = emb
        _EMBEDDINGS_DIAGNOSTICS[cache_key] = diagnostics
        _LAST_DIAGNOSTICS = diagnostics

        logger.info(
            "Embedding carregado | model=%s dim=%s profile=%s device=%s "
            "dtype_req=%s dtype_eff=%s param_dtype=%s batch_size=%d "
            "text_only_req=%s text_only_eff=%s cpu_threads=%s",
            resolved_model,
            resolved_dim,
            runtime.profile.value,
            runtime.device,
            runtime.requested_dtype,
            runtime.effective_dtype_name,
            actual_dtype,
            runtime.batch_size,
            runtime.text_only_requested,
            text_only_effective,
            runtime.cpu_num_threads,
        )
        return emb


def get_loaded_embedding_diagnostics() -> Optional[Dict[str, Any]]:
    """Retorna o diagnóstico estruturado do último modelo de embeddings carregado."""
    with _CACHE_LOCK:
        return dict(_LAST_DIAGNOSTICS) if _LAST_DIAGNOSTICS is not None else None


def clear_embeddings_cache() -> None:
    """Libera modelos de embeddings em cache (thread-safe) e memória de GPU/MPS/RAM."""
    global _LAST_DIAGNOSTICS
    with _CACHE_LOCK:
        _EMBEDDINGS_CACHE.clear()
        _EMBEDDINGS_DIAGNOSTICS.clear()
        _LAST_DIAGNOSTICS = None
    _flush_accelerator_memory()

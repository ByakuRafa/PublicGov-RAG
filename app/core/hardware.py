import logging
import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

VALID_DTYPES = ("auto", "float32", "bfloat16", "float16")
FP16_INCOMPATIBLE_MODEL_PATTERNS = ("google/embeddinggemma", "embeddinggemma-2")
MULTIMODAL_EMBEDDING_PATTERNS = ("google/embeddinggemma", "embeddinggemma-2")
_CUDA_DEVICE_RE = re.compile(r"^cuda(?::(\d+))?$")


class HardwareProfile(str, Enum):
    CUDA_AMPERE_PLUS = "cuda_ampere_plus"
    CUDA_PRE_AMPERE = "cuda_pre_ampere"
    MPS = "mps"
    CPU_BF16 = "cpu_bf16"
    CPU_AVX2_OR_GENERIC = "cpu_avx2_or_generic"


@dataclass(frozen=True)
class HardwareCapabilities:
    os_name: str
    os_release: str
    arch: str
    cpu_model: str
    physical_cores: int
    logical_cores: int
    ram_total_gb: Optional[float]
    ram_available_gb: Optional[float]
    cpu_isa: str
    cpu_native_bf16: bool
    mkldnn_available: bool
    cuda_available: bool
    cuda_device_count: int
    cuda_device_name: Optional[str]
    cuda_compute_capability: Optional[Tuple[int, int]]
    cuda_native_bf16: bool
    mps_available: bool
    mps_bf16_supported: bool
    torch_version: str
    transformers_version: str
    sentence_transformers_version: str


@dataclass(frozen=True)
class EmbeddingRuntimeConfig:
    profile: HardwareProfile
    device: str
    requested_device: str
    requested_dtype: str
    effective_dtype_name: str
    torch_dtype: Any
    batch_size: int
    text_only_requested: bool
    cpu_num_threads: Optional[int]
    cpu_num_interop_threads: Optional[int]


def apply_early_process_env(tokenizers_parallelism: bool = False) -> None:
    """Configura variáveis de ambiente de processo antes da inicialização de tokenizers/OpenMP."""
    value = "true" if tokenizers_parallelism else "false"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", value)


def model_forbids_fp16(model_name: Optional[str]) -> bool:
    """Retorna True para modelos cujas ativações sofrem overflow/NaN em float16."""
    normalized = (model_name or "").strip().lower()
    return any(pattern in normalized for pattern in FP16_INCOMPATIBLE_MODEL_PATTERNS)


def is_multimodal_embedding_model(model_name: Optional[str]) -> bool:
    """Retorna True para checkpoints multimodais que suportam carregamento text-only."""
    normalized = (model_name or "").strip().lower()
    return any(pattern in normalized for pattern in MULTIMODAL_EMBEDDING_PATTERNS)


def _detect_linux_physical_cores() -> Optional[int]:
    """Conta núcleos físicos reais via sysfs/procfs (evita erro de SMT em CPUs AMD/Intel)."""
    try:
        cpu_root = Path("/sys/devices/system/cpu")
        if cpu_root.exists():
            core_pairs = set()
            for entry in cpu_root.iterdir():
                if not re.match(r"^cpu\d+$", entry.name):
                    continue
                topo = entry / "topology"
                core_id_file = topo / "core_id"
                pkg_id_file = topo / "physical_package_id"
                if core_id_file.exists() and pkg_id_file.exists():
                    core_id = core_id_file.read_text(encoding="utf-8").strip()
                    pkg_id = pkg_id_file.read_text(encoding="utf-8").strip()
                    core_pairs.add((pkg_id, core_id))
            if core_pairs:
                return len(core_pairs)
    except OSError:
        pass

    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            pairs = set()
            phys_id = None
            core_id = None
            cpu_cores_fallback = None
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped:
                    if phys_id is not None and core_id is not None:
                        pairs.add((phys_id, core_id))
                    phys_id = None
                    core_id = None
                    continue
                if ":" not in stripped:
                    continue
                key, val = [part.strip() for part in stripped.split(":", 1)]
                if key == "physical id":
                    phys_id = val
                elif key == "core id":
                    core_id = val
                elif key == "cpu cores" and cpu_cores_fallback is None:
                    try:
                        cpu_cores_fallback = int(val)
                    except ValueError:
                        pass
            if phys_id is not None and core_id is not None:
                pairs.add((phys_id, core_id))
            if pairs:
                return len(pairs)
            if cpu_cores_fallback and cpu_cores_fallback > 0:
                return cpu_cores_fallback
    except OSError:
        pass
    return None


def _detect_physical_cores(logical_cores: int) -> int:
    if sys.platform.startswith("linux"):
        detected = _detect_linux_physical_cores()
        if detected and detected > 0:
            return detected
    elif sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.physicalcpu"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            val = int(out)
            if val > 0:
                return val
        except Exception:
            pass
    if logical_cores >= 4:
        return max(1, logical_cores // 2)
    return max(1, logical_cores)


def _detect_cpu_model_and_flags() -> Tuple[str, set[str]]:
    cpu_model = platform.processor() or platform.machine() or "unknown"
    flags: set[str] = set()
    if sys.platform.startswith("linux"):
        try:
            cpuinfo = Path("/proc/cpuinfo")
            if cpuinfo.exists():
                for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ":" not in line:
                        continue
                    key, val = [part.strip() for part in line.split(":", 1)]
                    key_lower = key.lower()
                    if key_lower in ("model name", "hardware", "model") and val and cpu_model in (
                        "",
                        "unknown",
                        platform.machine(),
                        platform.processor(),
                    ):
                        cpu_model = val
                    elif key_lower in ("flags", "features") and not flags:
                        flags = {tok.strip().lower() for tok in val.split() if tok.strip()}
                    if cpu_model not in ("", "unknown") and flags:
                        break
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            if brand:
                cpu_model = brand
        except Exception:
            pass
    return cpu_model, flags


def _detect_ram_gb() -> Tuple[Optional[float], Optional[float]]:
    if sys.platform.startswith("linux"):
        try:
            meminfo = Path("/proc/meminfo")
            if meminfo.exists():
                total_kb = None
                avail_kb = None
                for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("MemTotal:"):
                        total_kb = int(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        avail_kb = int(line.split()[1])
                total_gb = round(total_kb / (1024 * 1024), 2) if total_kb is not None else None
                avail_gb = round(avail_kb / (1024 * 1024), 2) if avail_kb is not None else None
                return total_gb, avail_gb
        except Exception:
            pass

    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024**3), 2), None
    except (OSError, ValueError):
        pass
    return None, None


def _get_package_version(module_name: str) -> str:
    try:
        mod = __import__(module_name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return "not-installed"


def _probe_mps_bf16_support(torch_mod: Any) -> bool:
    """Testa suporte operacional mínimo a bfloat16 em MPS com fallback seguro."""
    try:
        x = torch_mod.ones((2, 2), device="mps", dtype=torch_mod.bfloat16)
        _ = (x @ x).sum().item()
        return True
    except Exception as exc:
        logger.warning(
            "Probe bfloat16 em MPS falhou (%s); fazendo fallback para float32.",
            exc,
        )
        return False


def detect_hardware_capabilities() -> HardwareCapabilities:
    """Inspeciona hardware e capacidades PyTorch usando APIs estáveis com fallbacks seguros."""
    import torch

    logical_cores = os.cpu_count() or 1
    physical_cores = _detect_physical_cores(logical_cores)
    cpu_model, proc_flags = _detect_cpu_model_and_flags()
    ram_total_gb, ram_available_gb = _detect_ram_gb()

    # Capacidades de CPU
    cpu_isa = platform.machine() or "unknown"
    cpu_backend = getattr(torch.backends, "cpu", None)
    if cpu_backend is not None and hasattr(cpu_backend, "get_cpu_capability"):
        try:
            cpu_isa = str(cpu_backend.get_cpu_capability())
        except Exception:
            pass

    torch_cpu_caps: Dict[str, Any] = {}
    torch_cpu = getattr(torch, "cpu", None)
    if torch_cpu is not None and hasattr(torch_cpu, "get_capabilities"):
        try:
            raw_caps = torch_cpu.get_capabilities()
            if isinstance(raw_caps, dict):
                torch_cpu_caps = raw_caps
        except Exception:
            pass

    cpu_native_bf16 = bool(
        torch_cpu_caps.get("avx512_bf16")
        or torch_cpu_caps.get("amx_bf16")
        or torch_cpu_caps.get("bf16")
        or torch_cpu_caps.get("asimdbf16")
        or bool(proc_flags.intersection({"avx512_bf16", "amx_bf16", "bf16", "asimdbf16"}))
    )

    mkldnn_backend = getattr(torch.backends, "mkldnn", None)
    mkldnn_available = bool(mkldnn_backend is not None and mkldnn_backend.is_available())

    # Capacidades CUDA
    cuda_available = bool(torch.cuda.is_available())
    cuda_device_count = 0
    cuda_device_name: Optional[str] = None
    cuda_compute_capability: Optional[Tuple[int, int]] = None
    cuda_native_bf16 = False

    if cuda_available:
        try:
            cuda_device_count = int(torch.cuda.device_count())
        except Exception:
            cuda_device_count = 1
        try:
            cuda_device_name = str(torch.cuda.get_device_name(0))
        except Exception:
            cuda_device_name = None
        try:
            cap = torch.cuda.get_device_capability(0)
            cuda_compute_capability = (int(cap[0]), int(cap[1]))
        except Exception:
            cuda_compute_capability = None
        try:
            cuda_native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            cuda_native_bf16 = bool(
                cuda_compute_capability is not None and cuda_compute_capability[0] >= 8
            )
        except Exception:
            cuda_native_bf16 = bool(
                cuda_compute_capability is not None and cuda_compute_capability[0] >= 8
            )

    # Capacidades Apple Silicon MPS
    mps_backend = getattr(torch.backends, "mps", None)
    mps_available = bool(mps_backend is not None and mps_backend.is_available())
    mps_bf16_supported = _probe_mps_bf16_support(torch) if mps_available else False

    return HardwareCapabilities(
        os_name=platform.system(),
        os_release=platform.release(),
        arch=platform.machine(),
        cpu_model=cpu_model,
        physical_cores=physical_cores,
        logical_cores=logical_cores,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        cpu_isa=cpu_isa,
        cpu_native_bf16=cpu_native_bf16,
        mkldnn_available=mkldnn_available,
        cuda_available=cuda_available,
        cuda_device_count=cuda_device_count,
        cuda_device_name=cuda_device_name,
        cuda_compute_capability=cuda_compute_capability,
        cuda_native_bf16=cuda_native_bf16,
        mps_available=mps_available,
        mps_bf16_supported=mps_bf16_supported,
        torch_version=str(getattr(torch, "__version__", "unknown")),
        transformers_version=_get_package_version("transformers"),
        sentence_transformers_version=_get_package_version("sentence_transformers"),
    )


def recommend_cpu_num_threads(
    physical_cores: int,
    configured_threads: Optional[int] = None,
) -> int:
    """Calcula contagem segura de threads intra-op para evitar oversubscription com PostgreSQL/FastAPI."""
    if configured_threads is not None:
        if configured_threads < 1:
            raise ValueError(f"CPU_NUM_THREADS inválido: {configured_threads}. Deve ser >= 1.")
        return int(configured_threads)

    cores = max(1, int(physical_cores))
    if cores >= 4:
        return max(1, min(6, cores - 2))
    if cores >= 2:
        return cores - 1
    return 1


def _resolve_device(requested_device: str, caps: HardwareCapabilities) -> str:
    req = (requested_device or "auto").strip().lower()
    if req == "auto":
        if caps.cuda_available:
            return "cuda"
        if caps.mps_available:
            return "mps"
        return "cpu"

    if req == "cpu":
        return "cpu"

    if req == "mps":
        if not caps.mps_available:
            raise RuntimeError(
                "EMBEDDING_DEVICE='mps' foi solicitado, mas Apple Silicon MPS não está disponível neste host."
            )
        return "mps"

    cuda_match = _CUDA_DEVICE_RE.match(req)
    if cuda_match:
        if not caps.cuda_available:
            raise RuntimeError(
                f"EMBEDDING_DEVICE='{req}' foi solicitado, mas CUDA não está disponível neste host "
                f"(torch={caps.torch_version}). Defina EMBEDDING_DEVICE=auto ou cpu."
            )
        idx_str = cuda_match.group(1)
        if idx_str is not None:
            idx = int(idx_str)
            if caps.cuda_device_count > 0 and idx >= caps.cuda_device_count:
                raise ValueError(
                    f"EMBEDDING_DEVICE='{req}' excede o número de GPUs CUDA disponíveis ({caps.cuda_device_count})."
                )
        return req

    raise ValueError(
        f"EMBEDDING_DEVICE='{requested_device}' inválido. "
        "Valores suportados: auto, cuda, cuda:<idx>, mps ou cpu."
    )


def _select_profile(effective_device: str, caps: HardwareCapabilities) -> HardwareProfile:
    if effective_device.startswith("cuda"):
        return (
            HardwareProfile.CUDA_AMPERE_PLUS
            if caps.cuda_native_bf16
            else HardwareProfile.CUDA_PRE_AMPERE
        )
    if effective_device == "mps":
        return HardwareProfile.MPS
    if caps.cpu_native_bf16 and caps.mkldnn_available:
        return HardwareProfile.CPU_BF16
    return HardwareProfile.CPU_AVX2_OR_GENERIC


def _dtype_name_to_torch(dtype_name: str) -> Any:
    import torch

    mapping = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    return mapping[dtype_name]


def _default_batch_size(
    profile: HardwareProfile,
    effective_dtype_name: str,
    model_name: str,
) -> int:
    if profile == HardwareProfile.CUDA_AMPERE_PLUS:
        return 32
    if profile == HardwareProfile.CUDA_PRE_AMPERE:
        return 16 if effective_dtype_name == "float32" else 32
    if profile == HardwareProfile.MPS:
        return 16
    if profile == HardwareProfile.CPU_BF16:
        return 8
    # CPU AVX2 / genérica (ex.: 16 GiB RAM)
    return 4 if is_multimodal_embedding_model(model_name) else 8


def resolve_embedding_runtime(
    model_name: str,
    requested_device: str = "auto",
    requested_dtype: str = "auto",
    configured_batch_size: Optional[int] = None,
    text_only: bool = True,
    configured_cpu_threads: Optional[int] = None,
    configured_interop_threads: int = 1,
    capabilities: Optional[HardwareCapabilities] = None,
) -> EmbeddingRuntimeConfig:
    """Resolve perfil de hardware, device, dtype concreto e batch_size de forma determinística."""
    caps = capabilities or detect_hardware_capabilities()

    req_device = (requested_device or "auto").strip().lower()
    req_dtype = (requested_dtype or "auto").strip().lower()

    if req_dtype not in VALID_DTYPES:
        raise ValueError(
            f"EMBEDDING_DTYPE='{requested_dtype}' inválido. "
            f"Valores suportados: {', '.join(VALID_DTYPES)}."
        )

    effective_device = _resolve_device(req_device, caps)
    profile = _select_profile(effective_device, caps)
    forbids_fp16 = model_forbids_fp16(model_name)

    if req_dtype == "float16" and forbids_fp16:
        raise ValueError(
            f"EMBEDDING_DTYPE='float16' é incompatível com o modelo '{model_name}' "
            "(ativações sofrem overflow/NaN em fp16). Use 'bfloat16', 'float32' ou 'auto'."
        )

    if req_dtype == "auto":
        if profile == HardwareProfile.CUDA_AMPERE_PLUS:
            effective_dtype_name = "bfloat16"
        elif profile == HardwareProfile.CUDA_PRE_AMPERE:
            effective_dtype_name = "float32" if forbids_fp16 else "float16"
        elif profile == HardwareProfile.MPS:
            effective_dtype_name = "bfloat16" if caps.mps_bf16_supported else "float32"
        elif profile == HardwareProfile.CPU_BF16:
            effective_dtype_name = "bfloat16"
        else:
            effective_dtype_name = "float32"
    else:
        effective_dtype_name = req_dtype
        if effective_dtype_name == "bfloat16" and profile == HardwareProfile.CPU_AVX2_OR_GENERIC:
            logger.warning(
                "EMBEDDING_DTYPE='bfloat16' forçado em CPU sem suporte nativo a BF16 "
                "(ISA=%s, mkldnn=%s). Pode causar lentidão severa por emulação em software.",
                caps.cpu_isa,
                caps.mkldnn_available,
            )

    if configured_batch_size is not None:
        if configured_batch_size < 1:
            raise ValueError(
                f"EMBEDDING_BATCH_SIZE inválido: {configured_batch_size}. Deve ser >= 1."
            )
        batch_size = int(configured_batch_size)
    else:
        batch_size = _default_batch_size(profile, effective_dtype_name, model_name)

    cpu_threads: Optional[int] = None
    cpu_interop: Optional[int] = None
    if effective_device == "cpu":
        cpu_threads = recommend_cpu_num_threads(caps.physical_cores, configured_cpu_threads)
        if configured_interop_threads < 1:
            raise ValueError(
                f"CPU_NUM_INTEROP_THREADS inválido: {configured_interop_threads}. Deve ser >= 1."
            )
        cpu_interop = int(configured_interop_threads)

    return EmbeddingRuntimeConfig(
        profile=profile,
        device=effective_device,
        requested_device=req_device,
        requested_dtype=req_dtype,
        effective_dtype_name=effective_dtype_name,
        torch_dtype=_dtype_name_to_torch(effective_dtype_name),
        batch_size=batch_size,
        text_only_requested=bool(text_only and is_multimodal_embedding_model(model_name)),
        cpu_num_threads=cpu_threads,
        cpu_num_interop_threads=cpu_interop,
    )


def configure_cpu_runtime(
    num_threads: Optional[int] = None,
    num_interop_threads: int = 1,
    tokenizers_parallelism: bool = False,
    capabilities: Optional[HardwareCapabilities] = None,
) -> Dict[str, Any]:
    """Aplica política de paralelismo de tokenizers e threads PyTorch de forma segura."""
    os.environ["TOKENIZERS_PARALLELISM"] = "true" if tokenizers_parallelism else "false"

    import torch

    caps = capabilities or detect_hardware_capabilities()
    target_threads = recommend_cpu_num_threads(caps.physical_cores, num_threads)
    if num_interop_threads < 1:
        raise ValueError(
            f"CPU_NUM_INTEROP_THREADS inválido: {num_interop_threads}. Deve ser >= 1."
        )

    torch.set_num_threads(target_threads)

    interop_applied = True
    try:
        if torch.get_num_interop_threads() != num_interop_threads:
            torch.set_num_interop_threads(int(num_interop_threads))
    except RuntimeError:
        interop_applied = False

    return {
        "tokenizers_parallelism": os.environ["TOKENIZERS_PARALLELISM"],
        "physical_cores": caps.physical_cores,
        "logical_cores": caps.logical_cores,
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "interop_applied": interop_applied,
    }


def collect_runtime_fingerprint(
    runtime: EmbeddingRuntimeConfig,
    capabilities: Optional[HardwareCapabilities] = None,
    actual_param_dtype: Optional[str] = None,
    text_only_effective: Optional[bool] = None,
) -> Dict[str, Any]:
    """Gera snapshot estruturado de hardware e runtime para logs, /health e benchmarks."""
    caps = capabilities or detect_hardware_capabilities()
    caps_dict = asdict(caps)
    if caps_dict.get("cuda_compute_capability") is not None:
        caps_dict["cuda_compute_capability"] = list(caps_dict["cuda_compute_capability"])

    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware_profile": runtime.profile.value,
        "device": runtime.device,
        "requested_device": runtime.requested_device,
        "requested_dtype": runtime.requested_dtype,
        "effective_dtype": runtime.effective_dtype_name,
        "actual_param_dtype": actual_param_dtype,
        "batch_size": runtime.batch_size,
        "text_only_requested": runtime.text_only_requested,
        "text_only_effective": text_only_effective,
        "cpu_num_threads": runtime.cpu_num_threads,
        "cpu_num_interop_threads": runtime.cpu_num_interop_threads,
        "tokenizers_parallelism": os.environ.get("TOKENIZERS_PARALLELISM", "unset"),
        "hardware": caps_dict,
    }

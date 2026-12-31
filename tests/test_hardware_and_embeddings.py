import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import torch
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import Settings, settings
from app.core.hardware import (
    HardwareCapabilities,
    HardwareProfile,
    collect_runtime_fingerprint,
    recommend_cpu_num_threads,
    resolve_embedding_runtime,
)
from app.db.vector_store import clear_vector_store_cache, verify_collection_compatibility
from app.main import health_check
from app.services import embedding_factory
from evals.benchmark_embeddings import render_benchmark_markdown, run_benchmark

MINILM_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GEMMA2_MODEL = "google/embeddinggemma-2"


def _make_caps(**overrides) -> HardwareCapabilities:
    base = dict(
        os_name="Linux",
        os_release="6.12.0",
        arch="x86_64",
        cpu_model="AMD Ryzen 7 5825U",
        physical_cores=8,
        logical_cores=16,
        ram_total_gb=15.0,
        ram_available_gb=6.0,
        cpu_isa="AVX2",
        cpu_native_bf16=False,
        mkldnn_available=True,
        cuda_available=False,
        cuda_device_count=0,
        cuda_device_name=None,
        cuda_compute_capability=None,
        cuda_native_bf16=False,
        mps_available=False,
        mps_bf16_supported=False,
        torch_version="2.15.0+cpu",
        transformers_version="5.23.0",
        sentence_transformers_version="6.3.0",
    )
    base.update(overrides)
    return HardwareCapabilities(**base)


class FakeParam:
    def __init__(self, dtype):
        self.dtype = dtype


class HardwareProfileResolutionTests(unittest.TestCase):
    def test_profile_1a_cuda_ampere_plus_selects_cuda_bfloat16(self):
        caps = _make_caps(
            cuda_available=True,
            cuda_device_count=1,
            cuda_device_name="NVIDIA L4",
            cuda_compute_capability=(8, 9),
            cuda_native_bf16=True,
        )
        rt_minilm = resolve_embedding_runtime(MINILM_MODEL, capabilities=caps)
        rt_gemma = resolve_embedding_runtime(GEMMA2_MODEL, capabilities=caps)

        self.assertEqual(rt_minilm.profile, HardwareProfile.CUDA_AMPERE_PLUS)
        self.assertEqual(rt_minilm.device, "cuda")
        self.assertEqual(rt_minilm.torch_dtype, torch.bfloat16)
        self.assertEqual(rt_minilm.batch_size, 32)
        self.assertFalse(rt_minilm.text_only_requested)

        self.assertEqual(rt_gemma.profile, HardwareProfile.CUDA_AMPERE_PLUS)
        self.assertEqual(rt_gemma.device, "cuda")
        self.assertEqual(rt_gemma.torch_dtype, torch.bfloat16)
        self.assertEqual(rt_gemma.batch_size, 32)
        self.assertTrue(rt_gemma.text_only_requested)

    def test_profile_1b_cuda_pre_ampere_uses_fp16_for_minilm_and_fp32_for_gemma2(self):
        caps = _make_caps(
            cuda_available=True,
            cuda_device_count=1,
            cuda_device_name="Tesla T4",
            cuda_compute_capability=(7, 5),
            cuda_native_bf16=False,
        )
        rt_minilm = resolve_embedding_runtime(MINILM_MODEL, capabilities=caps)
        rt_gemma = resolve_embedding_runtime(GEMMA2_MODEL, capabilities=caps)

        self.assertEqual(rt_minilm.profile, HardwareProfile.CUDA_PRE_AMPERE)
        self.assertEqual(rt_minilm.device, "cuda")
        self.assertEqual(rt_minilm.torch_dtype, torch.float16)
        self.assertEqual(rt_minilm.batch_size, 32)

        self.assertEqual(rt_gemma.profile, HardwareProfile.CUDA_PRE_AMPERE)
        self.assertEqual(rt_gemma.device, "cuda")
        self.assertEqual(rt_gemma.torch_dtype, torch.float32)
        self.assertEqual(rt_gemma.batch_size, 16)

    def test_profile_2_apple_silicon_mps_bf16_and_probe_fallback(self):
        caps_ok = _make_caps(
            os_name="Darwin",
            arch="arm64",
            cpu_model="Apple M1 Pro",
            mps_available=True,
            mps_bf16_supported=True,
        )
        rt_ok = resolve_embedding_runtime(GEMMA2_MODEL, capabilities=caps_ok)
        self.assertEqual(rt_ok.profile, HardwareProfile.MPS)
        self.assertEqual(rt_ok.device, "mps")
        self.assertEqual(rt_ok.torch_dtype, torch.bfloat16)
        self.assertEqual(rt_ok.batch_size, 16)

        caps_fallback = _make_caps(
            os_name="Darwin",
            arch="arm64",
            mps_available=True,
            mps_bf16_supported=False,
        )
        rt_fb = resolve_embedding_runtime(GEMMA2_MODEL, capabilities=caps_fallback)
        self.assertEqual(rt_fb.profile, HardwareProfile.MPS)
        self.assertEqual(rt_fb.torch_dtype, torch.float32)

    def test_profile_3_server_cpu_native_bf16_requires_mkldnn(self):
        caps_bf16 = _make_caps(
            cpu_model="Intel Xeon Sapphire Rapids",
            physical_cores=16,
            logical_cores=32,
            cpu_isa="AVX512",
            cpu_native_bf16=True,
            mkldnn_available=True,
        )
        rt_bf16 = resolve_embedding_runtime(GEMMA2_MODEL, capabilities=caps_bf16)
        self.assertEqual(rt_bf16.profile, HardwareProfile.CPU_BF16)
        self.assertEqual(rt_bf16.device, "cpu")
        self.assertEqual(rt_bf16.torch_dtype, torch.bfloat16)
        self.assertEqual(rt_bf16.batch_size, 8)
        self.assertEqual(rt_bf16.cpu_num_threads, 6)

        # Sem oneDNN/mkldnn, deve fazer downgrade seguro para float32
        caps_no_mkldnn = _make_caps(cpu_native_bf16=True, mkldnn_available=False)
        rt_no_mkldnn = resolve_embedding_runtime(GEMMA2_MODEL, capabilities=caps_no_mkldnn)
        self.assertEqual(rt_no_mkldnn.profile, HardwareProfile.CPU_AVX2_OR_GENERIC)
        self.assertEqual(rt_no_mkldnn.torch_dtype, torch.float32)

    def test_profile_4_avx2_only_cpu_forces_explicit_float32(self):
        caps = _make_caps()
        rt_minilm = resolve_embedding_runtime(MINILM_MODEL, capabilities=caps)
        rt_gemma = resolve_embedding_runtime(GEMMA2_MODEL, capabilities=caps)

        self.assertEqual(rt_minilm.profile, HardwareProfile.CPU_AVX2_OR_GENERIC)
        self.assertEqual(rt_minilm.device, "cpu")
        self.assertIs(rt_minilm.torch_dtype, torch.float32)
        self.assertEqual(rt_minilm.batch_size, 8)
        self.assertEqual(rt_minilm.cpu_num_threads, 6)
        self.assertEqual(rt_minilm.cpu_num_interop_threads, 1)

        self.assertEqual(rt_gemma.profile, HardwareProfile.CPU_AVX2_OR_GENERIC)
        self.assertIs(rt_gemma.torch_dtype, torch.float32)
        self.assertEqual(rt_gemma.batch_size, 4)
        self.assertTrue(rt_gemma.text_only_requested)

    def test_explicit_overrides_and_fail_fast_validation(self):
        caps_cuda = _make_caps(
            cuda_available=True,
            cuda_device_count=1,
            cuda_native_bf16=True,
        )
        # Override explícito para CPU mesmo com CUDA disponível
        rt_override = resolve_embedding_runtime(
            MINILM_MODEL,
            requested_device="cpu",
            requested_dtype="float32",
            configured_batch_size=12,
            configured_cpu_threads=4,
            capabilities=caps_cuda,
        )
        self.assertEqual(rt_override.device, "cpu")
        self.assertEqual(rt_override.profile, HardwareProfile.CPU_AVX2_OR_GENERIC)
        self.assertIs(rt_override.torch_dtype, torch.float32)
        self.assertEqual(rt_override.batch_size, 12)
        self.assertEqual(rt_override.cpu_num_threads, 4)

        caps_cpu = _make_caps()
        # CUDA solicitado sem GPU -> RuntimeError
        with self.assertRaises(RuntimeError):
            resolve_embedding_runtime(MINILM_MODEL, requested_device="cuda", capabilities=caps_cpu)
        # MPS solicitado sem Apple Silicon -> RuntimeError
        with self.assertRaises(RuntimeError):
            resolve_embedding_runtime(MINILM_MODEL, requested_device="mps", capabilities=caps_cpu)
        # Device inválido -> ValueError
        with self.assertRaises(ValueError):
            resolve_embedding_runtime(MINILM_MODEL, requested_device="tpu", capabilities=caps_cpu)
        # Dtype inválido -> ValueError
        with self.assertRaises(ValueError):
            resolve_embedding_runtime(MINILM_MODEL, requested_dtype="fp8", capabilities=caps_cpu)
        # Hard ValueError: float16 com EmbeddingGemma-2
        with self.assertRaises(ValueError) as ctx:
            resolve_embedding_runtime(GEMMA2_MODEL, requested_dtype="float16", capabilities=caps_cuda)
        self.assertIn("float16", str(ctx.exception))
        # Batch inválido -> ValueError
        with self.assertRaises(ValueError):
            resolve_embedding_runtime(MINILM_MODEL, configured_batch_size=0, capabilities=caps_cpu)

    def test_settings_defaults_and_empty_string_validators(self):
        with patch.dict(
            os.environ,
            {
                "EMBEDDING_DIM": "",
                "EMBEDDING_BATCH_SIZE": "",
                "CPU_NUM_THREADS": "   ",
            },
            clear=True,
        ):
            fresh = Settings(_env_file=None)
        self.assertEqual(fresh.EMBEDDING_DEVICE, "auto")
        self.assertEqual(fresh.EMBEDDING_DTYPE, "auto")
        self.assertIsNone(fresh.EMBEDDING_BATCH_SIZE)
        self.assertIsNone(fresh.EMBEDDING_DIM)
        self.assertIsNone(fresh.CPU_NUM_THREADS)
        self.assertTrue(fresh.EMBEDDING_TEXT_ONLY)
        self.assertEqual(fresh.EMBEDDING_CACHE_MAXSIZE, 1)
        self.assertFalse(fresh.TOKENIZERS_PARALLELISM)
        self.assertEqual(recommend_cpu_num_threads(8), 6)
        self.assertEqual(recommend_cpu_num_threads(2), 1)


class EmbeddingFactoryPropagationAndCacheTests(unittest.TestCase):
    def setUp(self):
        embedding_factory.clear_embeddings_cache()

    def tearDown(self):
        embedding_factory.clear_embeddings_cache()

    def test_minilm_propagates_device_dtype_and_batch_size_to_huggingface_embeddings(self):
        captured = {}

        class FakeHFEmbeddings(Embeddings):
            def __init__(self, **kwargs):
                captured.update(kwargs)
                self._client = MagicMock()
                self._client.parameters.return_value = iter([FakeParam(torch.float32)])

            def embed_documents(self, texts):
                return [[0.0] * 384 for _ in texts]

            def embed_query(self, text):
                return [0.0] * 384

        fake_mod = types.ModuleType("langchain_huggingface")
        fake_mod.HuggingFaceEmbeddings = FakeHFEmbeddings

        caps = _make_caps()
        with patch.dict(sys.modules, {"langchain_huggingface": fake_mod}), patch(
            "app.services.embedding_factory.detect_hardware_capabilities", return_value=caps
        ), patch("app.services.embedding_factory.configure_cpu_runtime") as mock_cpu_cfg:
            emb = embedding_factory.get_embeddings(
                model_name=MINILM_MODEL,
                device="auto",
                dtype="auto",
                batch_size=None,
            )
            diag = embedding_factory.get_loaded_embedding_diagnostics()

        self.assertIsInstance(emb, FakeHFEmbeddings)
        mock_cpu_cfg.assert_called_once()
        self.assertEqual(captured["model_name"], MINILM_MODEL)
        self.assertEqual(captured["model_kwargs"]["device"], "cpu")
        self.assertIs(captured["model_kwargs"]["model_kwargs"]["dtype"], torch.float32)
        self.assertEqual(captured["encode_kwargs"]["batch_size"], 8)
        self.assertEqual(diag["effective_dtype"], "float32")
        self.assertEqual(diag["actual_param_dtype"], "torch.float32")
        self.assertTrue(diag["text_only_effective"])

    def test_gemma2_text_only_success_and_fallback_telemetry(self):
        calls = []

        class FakeSTSuccess:
            def __init__(self, model_name, **kwargs):
                calls.append((model_name, kwargs))

            def parameters(self):
                return iter([FakeParam(torch.float32)])

        fake_st_mod = types.ModuleType("sentence_transformers")
        fake_st_mod.SentenceTransformer = FakeSTSuccess
        caps = _make_caps()

        with patch.dict(sys.modules, {"sentence_transformers": fake_st_mod}), patch(
            "app.services.embedding_factory.detect_hardware_capabilities", return_value=caps
        ), patch("app.services.embedding_factory.configure_cpu_runtime"), patch.object(
            settings, "HF_TOKEN", "hf_test_token"
        ):
            emb = embedding_factory.get_embeddings(model_name=GEMMA2_MODEL, embedding_dim=768)
            diag = embedding_factory.get_loaded_embedding_diagnostics()

        self.assertTrue(emb.text_only_effective)
        self.assertTrue(diag["text_only_requested"])
        self.assertTrue(diag["text_only_effective"])
        self.assertEqual(calls[0][1]["device"], "cpu")
        self.assertIs(calls[0][1]["model_kwargs"]["dtype"], torch.float32)
        self.assertEqual(
            calls[0][1]["config_kwargs"],
            {"vision_config": None, "audio_config": None},
        )

        # Agora simula checkpoint que rejeita config_kwargs com ValueError -> fallback multimodal + warning
        embedding_factory.clear_embeddings_cache()
        fallback_calls = []

        class FakeSTFallback:
            def __init__(self, model_name, **kwargs):
                fallback_calls.append(kwargs)
                if "config_kwargs" in kwargs:
                    raise ValueError("vision_config cannot be None")

            def parameters(self):
                return iter([FakeParam(torch.float32)])

        fake_st_mod.SentenceTransformer = FakeSTFallback
        with patch.dict(sys.modules, {"sentence_transformers": fake_st_mod}), patch(
            "app.services.embedding_factory.detect_hardware_capabilities", return_value=caps
        ), patch("app.services.embedding_factory.configure_cpu_runtime"), patch.object(
            settings, "HF_TOKEN", "hf_test_token"
        ):
            emb_fb = embedding_factory.get_embeddings(model_name=GEMMA2_MODEL, embedding_dim=768)
            diag_fb = embedding_factory.get_loaded_embedding_diagnostics()

        self.assertEqual(len(fallback_calls), 2)
        self.assertIn("config_kwargs", fallback_calls[0])
        self.assertNotIn("config_kwargs", fallback_calls[1])
        self.assertFalse(emb_fb.text_only_effective)
        self.assertTrue(diag_fb["text_only_requested"])
        self.assertFalse(diag_fb["text_only_effective"])

    def test_thread_safe_bounded_cache_evicts_and_prevents_duplicate_builds(self):
        build_count = 0
        build_lock = threading.Lock()

        class FakeHFEmbeddings(Embeddings):
            def __init__(self, **kwargs):
                nonlocal build_count
                with build_lock:
                    build_count += 1
                self.model_name = kwargs["model_name"]
                self._client = MagicMock()
                self._client.parameters.return_value = iter([FakeParam(torch.float32)])

            def embed_documents(self, texts):
                return [[0.0] for _ in texts]

            def embed_query(self, text):
                return [0.0]

        fake_mod = types.ModuleType("langchain_huggingface")
        fake_mod.HuggingFaceEmbeddings = FakeHFEmbeddings
        caps = _make_caps()

        results = []
        errors = []

        def worker():
            try:
                results.append(embedding_factory.get_embeddings(model_name=MINILM_MODEL))
            except Exception as exc:
                errors.append(exc)

        with patch.dict(sys.modules, {"langchain_huggingface": fake_mod}), patch(
            "app.services.embedding_factory.detect_hardware_capabilities", return_value=caps
        ), patch("app.services.embedding_factory.configure_cpu_runtime"), patch.object(
            settings, "EMBEDDING_CACHE_MAXSIZE", 1
        ):
            threads = [threading.Thread(target=worker) for _ in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            self.assertEqual(build_count, 1)
            self.assertEqual(len({id(r) for r in results}), 1)

            # Carregar um segundo modelo deve evictar o anterior mantendo maxsize=1
            _ = embedding_factory.get_embeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            self.assertEqual(len(embedding_factory._EMBEDDINGS_CACHE), 1)
            self.assertEqual(build_count, 2)


class CleanupHealthAndBenchmarkTests(unittest.TestCase):
    def test_clear_vector_store_cache_clears_embeddings_and_reranker(self):
        with patch("app.db.vector_store.clear_embeddings_cache") as mock_emb_clear, patch(
            "app.services.retrieval_service.clear_reranker_cache"
        ) as mock_rerank_clear:
            clear_vector_store_cache()
            mock_emb_clear.assert_called_once()
            mock_rerank_clear.assert_called_once()

    def test_verify_collection_compatibility_raises_on_dimension_mismatch(self):
        with patch("app.db.vector_store.get_collection_vector_dim", return_value=384):
            verify_collection_compatibility("publicgov_minilm", expected_dim=384)
            with self.assertRaises(ValueError) as ctx:
                verify_collection_compatibility("publicgov_minilm", expected_dim=768)
            self.assertIn("384d", str(ctx.exception))
            self.assertIn("768d", str(ctx.exception))

    def test_health_check_exposes_hardware_profile_without_loading_models(self):
        embedding_factory.clear_embeddings_cache()
        caps = _make_caps()
        with patch("app.main.detect_hardware_capabilities", return_value=caps), patch.object(
            settings, "EMBEDDING_DEVICE", "auto"
        ), patch.object(settings, "EMBEDDING_DTYPE", "auto"):
            payload = health_check(db=None)

        self.assertEqual(payload["status"], "healthy")
        self.assertEqual(payload["hardware_profile"], HardwareProfile.CPU_AVX2_OR_GENERIC.value)
        self.assertEqual(payload["embedding_device"], "cpu")
        self.assertEqual(payload["embedding_dtype_effective"], "float32")
        self.assertIsNone(payload["embedding_param_dtype"])

    def test_benchmark_skips_reranker_by_default_and_writes_runtime_fingerprint(self):
        caps = _make_caps()
        fake_store = MagicMock()
        fake_store.similarity_search.return_value = [
            Document(page_content="Art. 1o", metadata={"source_file": "doc1.pdf"})
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset_file = tmp_path / "dataset.json"
            corpus_file = tmp_path / "corpus.json"
            results_dir = tmp_path / "results"
            dataset_file.write_text(
                json.dumps([{"question": "Teste?", "in_scope": True, "expected_source": "doc1.pdf"}]),
                encoding="utf-8",
            )
            corpus_file.write_text(
                json.dumps([{"page_content": "Art. 1o", "metadata": {"source_file": "doc1.pdf"}}]),
                encoding="utf-8",
            )

            with patch("evals.benchmark_embeddings.DATASET_PATH", dataset_file), patch(
                "evals.benchmark_embeddings.CORPUS_PATH", corpus_file
            ), patch("evals.benchmark_embeddings.RESULTS_DIR", results_dir), patch(
                "evals.benchmark_embeddings.detect_hardware_capabilities", return_value=caps
            ), patch("evals.benchmark_embeddings.configure_cpu_runtime"), patch(
                "evals.benchmark_embeddings._collection_count", return_value=1
            ), patch("evals.benchmark_embeddings.verify_collection_compatibility"), patch(
                "evals.benchmark_embeddings.get_vector_store", return_value=fake_store
            ), patch(
                "evals.benchmark_embeddings.get_loaded_embedding_diagnostics",
                return_value={
                    "device": "cpu",
                    "requested_dtype": "auto",
                    "effective_dtype": "float32",
                    "actual_param_dtype": "torch.float32",
                    "batch_size": 8,
                    "text_only_requested": False,
                    "text_only_effective": True,
                },
            ), patch(
                "evals.benchmark_embeddings.hybrid_retrieve_and_rerank",
                return_value=[Document(page_content="Art. 1o", metadata={"source_file": "doc1.pdf"})],
            ), patch("evals.benchmark_embeddings.clear_vector_store_cache") as mock_clear_vs, patch(
                "evals.benchmark_embeddings.clear_reranker_cache"
            ) as mock_clear_rr, patch.object(settings, "ENABLE_RERANKER", False):
                payload = run_benchmark(
                    selected_keys=["minilm"],
                    include_reranker=False,
                    output_suffix="cpu_avx2",
                )

            modes_run = [r["mode"] for r in payload["results"]]
            self.assertEqual(modes_run, ["vector_only", "hybrid_rrf"])
            self.assertEqual(len(payload["skipped_modes"]), 1)
            self.assertEqual(payload["skipped_modes"][0]["mode"], "hybrid_rrf_rerank")
            self.assertIn("runtime_fingerprint", payload)
            self.assertEqual(payload["runtime_fingerprint"]["hardware_profile"], "cpu_avx2_or_generic")
            self.assertEqual(payload["results"][0]["actual_param_dtype"], "torch.float32")
            self.assertTrue(payload["results"][0]["index_cached"])
            mock_clear_vs.assert_called_once()
            mock_clear_rr.assert_called_once()

            md_file = results_dir / "benchmark_embeddings_cpu_avx2.md"
            self.assertTrue(md_file.exists())
            md_text = md_file.read_text(encoding="utf-8")
            self.assertIn("Runtime Fingerprint", md_text)
            self.assertIn("cpu_avx2_or_generic", md_text)
            self.assertIn("Modos Pulados", md_text)
            self.assertIn("hybrid_rrf_rerank", md_text)
            self.assertIn("AMD Ryzen 7 5825U", md_text)

    def test_render_benchmark_markdown_handles_minimal_payload(self):
        caps = _make_caps()
        rt = resolve_embedding_runtime(MINILM_MODEL, capabilities=caps)
        fp = collect_runtime_fingerprint(rt, capabilities=caps, actual_param_dtype="torch.float32", text_only_effective=True)
        md = render_benchmark_markdown({"runtime_fingerprint": fp, "results": [], "skipped": []})
        self.assertIn("cpu_avx2_or_generic", md)
        self.assertIn("Não compare latências entre hosts distintos", md)


if __name__ == "__main__":
    unittest.main()

<p align="center">
  <img src="assets/logo.jpg" alt="nadia-compute Pixel-Art Shiba Inu Logo" width="180" />
</p>

# nadia-compute

**N.A.D.I.A. Layer 3 (Services 1 & 3) — Native Backend Adapters & Prebuilt Installer**

Unified Python adapter layer for native local LLM runtimes (`ik_llama.cpp`/`llama.cpp`, Qualcomm Hexagon NPU `QNN HTP`, `microsoft/BitNet`, `openset-llm`, `BeeBit`), automated `ggml-org/llama.cpp` prebuilt downloader (CPU, OpenCL Adreno, Vulkan), and speculation contracts.

Part of the [N.A.D.I.A.](https://github.com/betosalvestrini/NADIA) ecosystem — **decoupled from `nadia-router`, `nadia-memory`, and the `NADIA` orchestrator**.

## Supported Backends

| Adapter Key | Runtime | Notes |
| :--- | :--- | :--- |
| `ik_llama` | `ik_llama.cpp` / `ggml-org/llama.cpp` | Automated `--prebuilt` installer (`cpu`, `opencl-adreno`, `vulkan`); caps default `-t <= 4`, emits `-fa on` and `-np 1` |
| `qnn` | `onnxruntime-qnn` + `onnxruntime-genai` | In-process **Qualcomm Hexagon NPU (`QNN HTP`)** via plugin EP registration (`onnxruntime_providers_qnn.dll`) |
| `bitnet` | `microsoft/BitNet` | Ternary 1.58-bit CPU SIMD kernels (`--recursive` clone + `setup_env.py`) |
| `openset` | `openset-llm` | Experimental adapter (honest capability probing) |
| `beebit` | `BeeBit` | Experimental adapter (honest capability probing) |

## Install

```bash
# Core adapters + prebuilt llama.cpp installer
pip install git+https://github.com/betosalvestrini/nadia-compute.git

# With Qualcomm Hexagon NPU support (Windows ARM64)
pip install "nadia-compute[qnn] @ git+https://github.com/betosalvestrini/nadia-compute.git"

# Or for local development:
pip install -e ".[dev]"
```

## Quickstart (Embed in Your Own Project)

### 1. Download Prebuilt `llama.cpp` (CPU or OpenCL Adreno GPU)
```python
from nadia_compute import BackendManager
from nadia_profiler import probe_hardware

profile = probe_hardware()
mgr = BackendManager()

# On Windows ARM64 Snapdragon X, prefer "opencl-adreno" (Vulkan hung on X1-45 shader init)
info = mgr.install_prebuilt_llama_cpp(profile, gpu_variant="opencl-adreno", dry_run=True)
print(info)
```

### 2. Verify & Run on Qualcomm Hexagon NPU (`QNN HTP`)
```python
from nadia_compute import run_qnn_prompt, verify_qnn_htp_ep

status = verify_qnn_htp_ep()
print("HTP ready:", status["htp_ready"], status["qnn_library_path"])

if status["htp_ready"]:
    result = run_qnn_prompt(
        model_dir="path/to/qwen2.5-1.5b-qnn",
        prompt="Explain memory bandwidth in two concise sentences.",
        max_tokens=64,
    )
    print(result["text"])
    print(f"Prompt: {result['prompt_tok_s']} tok/s | Decode: {result['decode_tok_s']} tok/s")
```

### 3. Discover Registered Binaries
```python
from nadia_compute import BackendManager

mgr = BackendManager()
for st in mgr.status_all():
    print(st.name, st.available, st.server_binary_path or st.cli_binary_path)
```

## Speculative Decoding (Phase 2)

```python
from pathlib import Path
from nadia_compute import SpeculationConfig, build_llama_spec_args

# Zero-RAM n-gram cache speculation (no draft model needed)
print(build_llama_spec_args(SpeculationConfig(strategy="ngram-cache")))

# Draft-model speculation (llama.cpp b13721+ flags)
print(
    build_llama_spec_args(
        SpeculationConfig(
            strategy="draft-simple",
            draft_model_path=Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf"),
            draft_n_max=8,
        )
    )
)
```

## Dependencies
- Core: `pydantic>=2.7`, `httpx>=0.27`, `nadia-profiler`.
- Optional `[qnn]`: `onnxruntime-qnn>=2.0`, `onnxruntime-genai>=0.10`.

## Ecosystem

| Layer | Repository | Role |
| :--- | :--- | :--- |
| Layer 1 | [nadia-profiler](https://github.com/betosalvestrini/nadia-profiler) | Hardware probe & memory governor |
| Layer 2 | [nadia-router](https://github.com/betosalvestrini/nadia-router) | CPU/GPU/NPU execution dispatcher |
| Layer 3 | **nadia-compute** (this repo) | Backend adapters & prebuilt installer |
| Layer 4 | [nadia-memory](https://github.com/betosalvestrini/nadia-memory) | `mmap`/`mlock`/MoE residency & reservations |
| Layer 5 | [nadia-vision](https://github.com/betosalvestrini/nadia-vision) | Zero-residency optical OCR recall |
| Layer 6 | [nadia-voice](https://github.com/betosalvestrini/nadia-voice) | On-demand VAD/STT/TTS voice contracts |
| Orchestrator | [NADIA](https://github.com/betosalvestrini/NADIA) | CLI, catalogs, web search, gateway |

## Test

```bash
ruff check src tests
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).

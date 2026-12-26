# AGENTS.md — nadia-compute

**Layer 3 (Services 1 & 3)** of [N.A.D.I.A.](https://github.com/betosalvestrini/NADIA): native inference backend adapters (`ik_llama`, `qnn`, `bitnet`, `openset`, `beebit`), prebuilt `ggml-org/llama.cpp` installer, and speculation contracts.

- **Dependencies**: `pydantic>=2.7`, `httpx>=0.27`, `nadia-profiler`. Optional extra: `[qnn]` (`onnxruntime-qnn`, `onnxruntime-genai`).
- **Key exports**: `BackendManager`, `IkLlamaAdapter`, `QnnNpuAdapter`, `BitNetAdapter`, `OpensetAdapter`, `BeeBitAdapter`, `is_qnn_runtime_ready`, `verify_qnn_htp_ep`, `run_qnn_prompt`.

## Commands
```bash
pip install -e ".[dev]"
ruff check src tests
pytest -v
```

## Invariants
- For `onnxruntime-qnn >= 2.9` + `onnxruntime-genai >= 0.20`, register `onnxruntime_providers_qnn.dll` (NOT `QnnHtp.dll`) via `og.register_execution_provider_library(...)`.
- `qnn.py` caches `(model, tokenizer, max_ctx, window_size)` handles in-process (`clear_qnn_cache()` to release), auto-detects Llama-3/Phi-3/ChatML templates, supports multi-turn `messages`, and honors `sliding_window.window_size` from `genai_config.json`.
- On Windows ARM64 Snapdragon hosts, prefer `gpu_variant="opencl-adreno"` over `"vulkan"` (Adreno Vulkan driver hung on shader init).
- Cap default CPU threads to `<= 6` in `IkLlamaAdapter` (measured sweet spot on 8-core Snapdragon X Plus with `q8_0` KV).
- Keep `nadia-compute` decoupled from `nadia-router` and `nadia-memory` via `DispatchLike` and `ResidencyLike` protocols.

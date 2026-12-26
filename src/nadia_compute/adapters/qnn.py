"""Qualcomm Hexagon NPU (QNN / ONNX Runtime GenAI) backend adapter."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import psutil
from nadia_memory import ResidencyPlan
from nadia_profiler import HardwareProfile
from nadia_router import DispatchDecision

from nadia_compute.adapters.base import BackendAdapter, BackendCapabilities, BackendLaunchSpec


def is_qnn_runtime_ready() -> tuple[bool, str]:
    """Check whether onnxruntime-genai and/or onnxruntime-qnn are importable."""
    has_genai = False
    has_qnn_ep = False
    details: list[str] = []
    try:
        import onnxruntime_genai  # noqa: F401

        has_genai = True
        details.append("onnxruntime-genai")
    except Exception:
        pass
    try:
        import onnxruntime_qnn  # noqa: F401

        has_qnn_ep = True
        details.append("onnxruntime-qnn")
    except Exception:
        pass
    if has_genai or has_qnn_ep:
        return True, "+".join(details)
    return False, "Install onnxruntime-qnn and onnxruntime-genai on Windows ARM64."


def verify_qnn_htp_ep() -> dict[str, Any]:
    """Verify the Qualcomm Hexagon HTP NPU execution provider via onnxruntime."""
    import onnxruntime as ort

    info: dict[str, Any] = {
        "ort_version": ort.__version__,
        "available_providers": list(ort.get_available_providers()),
        "qnn_htp_path": None,
        "ep_devices": [],
        "htp_ready": False,
    }
    try:
        import onnxruntime_qnn as qnn_ep

        lib_path = qnn_ep.get_library_path()
        htp_path = qnn_ep.get_qnn_htp_path()
        info["qnn_library_path"] = str(lib_path)
        info["qnn_htp_path"] = str(htp_path)
        if hasattr(ort, "register_execution_provider_library"):
            try:
                ort.register_execution_provider_library(qnn_ep.get_ep_name(), str(lib_path))
            except Exception as reg_exc:
                info["register_note"] = str(reg_exc)
        if hasattr(ort, "get_ep_devices"):
            devices = []
            for d in ort.get_ep_devices():
                name = getattr(d, "ep_name", str(d))
                vendor = getattr(d, "ep_vendor", "")
                devices.append({"ep_name": name, "ep_vendor": vendor})
                if "qnn" in name.lower():
                    info["htp_ready"] = True
            info["ep_devices"] = devices
        info["htp_ready"] = info["htp_ready"] or Path(str(htp_path)).exists()
    except Exception as exc:
        info["error"] = str(exc)
    return info


_QNN_EP_REGISTERED = False


def _ensure_qnn_registered_for_genai() -> None:
    global _QNN_EP_REGISTERED
    if _QNN_EP_REGISTERED:
        return
    import onnxruntime_genai as og

    try:
        import onnxruntime_qnn as qnn_ep

        if hasattr(og, "register_execution_provider_library"):
            og.register_execution_provider_library(
                qnn_ep.get_ep_name(), qnn_ep.get_library_path()
            )
            _QNN_EP_REGISTERED = True
    except Exception:
        pass


def run_qnn_prompt(
    model_dir: Path,
    prompt: str,
    max_tokens: int = 128,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    """Execute a single prompt on an ONNX/QNN model directory via onnxruntime-genai."""
    import onnxruntime_genai as og

    _ensure_qnn_registered_for_genai()

    t_load0 = time.perf_counter()
    config = og.Config(str(model_dir))
    model = og.Model(config)
    tokenizer = og.Tokenizer(model)
    load_s = time.perf_counter() - t_load0

    full_prompt = prompt
    if system_prompt:
        full_prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        )
    else:
        full_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

    input_tokens = tokenizer.encode(full_prompt)
    prompt_len = len(input_tokens)

    params = og.GeneratorParams(model)
    params.set_search_options(max_length=min(prompt_len + max_tokens, 2048))
    generator = og.Generator(model, params)

    t0 = time.perf_counter()
    generator.append_tokens(input_tokens)
    t_first = time.perf_counter()
    prompt_elapsed = max(t_first - t0, 1e-6)

    out_tokens: list[int] = []
    stream = tokenizer.create_stream()
    chunks: list[str] = []
    while not generator.is_done() and len(out_tokens) < max_tokens:
        generator.generate_next_token()
        tok = int(generator.get_next_tokens()[0])
        out_tokens.append(tok)
        chunks.append(stream.decode(tok))

    t_end = time.perf_counter()
    decode_elapsed = max(t_end - t_first, 1e-6)
    rss_gb = round(psutil.Process(os.getpid()).memory_info().rss / (1024**3), 3)

    return {
        "text": "".join(chunks).strip(),
        "prompt_tokens": prompt_len,
        "completion_tokens": len(out_tokens),
        "load_s": round(load_s, 2),
        "prompt_tok_s": round(prompt_len / prompt_elapsed, 2),
        "decode_tok_s": round(len(out_tokens) / decode_elapsed, 2),
        "device": "npu_qnn_htp",
        "rss_gb": rss_gb,
    }


class QnnNpuAdapter(BackendAdapter):
    """Adapter for Qualcomm Hexagon NPU via ONNX Runtime GenAI + QNN HTP."""

    name = "qnn"
    upstream_repo = "https://github.com/microsoft/onnxruntime-genai"
    server_binary_names = ()
    cli_binary_names = ()
    description = (
        "Qualcomm Hexagon NPU backend via onnxruntime-qnn + onnxruntime-genai "
        "(in-process Python execution for QNN/ONNX context-binary models)."
    )
    build_requires = ("python",)
    capabilities = BackendCapabilities(
        supports_gguf=False,
        supports_ternary=False,
        supports_gpu_layers=False,
        supports_npu_prefill=True,
        supports_moe_gpu_cache=False,
        supports_openai_server=True,
        supports_prebuilt_download=False,
    )

    def find_binary(
        self,
        mode: str = "serve",
        override_path: str | None = None,
        extra_dirs: list[Path] | None = None,
    ) -> str | None:
        ready, _ = is_qnn_runtime_ready()
        return "in-process:onnxruntime-genai" if ready else None

    def build_commands(self, profile: HardwareProfile, source_dir: Path) -> list[list[str]]:
        return [
            [
                "python",
                "-m",
                "pip",
                "install",
                "onnxruntime",
                "onnxruntime-qnn",
                "onnxruntime-genai",
            ]
        ]

    def build_server_cmd(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchDecision,
        residency: ResidencyPlan,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> tuple[list[str], dict[str, str]]:
        return ["in-process:qnn", "--model-dir", str(spec.model_path)], {}

    def build_chat_cmd(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchDecision,
        residency: ResidencyPlan,
    ) -> tuple[list[str], dict[str, str]]:
        return ["in-process:qnn", "--model-dir", str(spec.model_path)], {}

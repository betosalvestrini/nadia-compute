"""Qualcomm Hexagon NPU (QNN / ONNX Runtime GenAI) backend adapter."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psutil
from nadia_profiler import HardwareProfile

from nadia_compute.adapters.base import (
    BackendAdapter,
    BackendCapabilities,
    BackendLaunchSpec,
    DispatchLike,
    ResidencyLike,
)

# Persistent in-process cache: resolved model_dir -> (model, tokenizer, max_ctx, win_size).
_QNN_CACHE: dict[str, tuple[Any, Any, int, int]] = {}
_QNN_EP_REGISTERED = False


def clear_qnn_cache() -> None:
    """Release cached ONNX Runtime GenAI model/tokenizer handles."""
    _QNN_CACHE.clear()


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
    """Verify the Qualcomm Hexagon HTP NPU execution provider via onnxruntime.

    NOTE: `htp_ready` is True ONLY when a QNN execution provider is actually
    registered/reported by ONNX Runtime — never merely because QnnHtp.dll exists.
    """
    import onnxruntime as ort

    info: dict[str, Any] = {
        "ort_version": ort.__version__,
        "available_providers": list(ort.get_available_providers()),
        "qnn_htp_path": None,
        "htp_dll_present": False,
        "ep_devices": [],
        "htp_ready": False,
    }
    if any("qnn" in p.lower() for p in info["available_providers"]):
        info["htp_ready"] = True
    try:
        import onnxruntime_qnn as qnn_ep

        lib_path = qnn_ep.get_library_path()
        htp_path = qnn_ep.get_qnn_htp_path()
        info["qnn_library_path"] = str(lib_path)
        info["qnn_htp_path"] = str(htp_path)
        info["htp_dll_present"] = Path(str(htp_path)).exists()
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
    except Exception as exc:
        info["error"] = str(exc)
    return info


def inspect_qnn_model_providers(model_dir: Path) -> list[str]:
    """Inspect genai_config.json to report providers actually configured for a model."""
    cfg_path = Path(model_dir) / "genai_config.json"
    if not cfg_path.exists():
        return []
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []

    found: list[str] = []

    def _collect(opts: Any) -> None:
        if isinstance(opts, list):
            for entry in opts:
                if isinstance(entry, dict):
                    for key in entry:
                        name = str(key).strip()
                        if name and name not in found:
                            found.append(name)

    decoder = data.get("model", {}).get("decoder", {})
    _collect(decoder.get("session_options", {}).get("provider_options"))
    for stage in decoder.get("pipeline") or []:
        if isinstance(stage, dict):
            for stage_cfg in stage.values():
                if isinstance(stage_cfg, dict):
                    _collect(stage_cfg.get("session_options", {}).get("provider_options"))
    return found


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


def detect_chat_template(model_dir: Path) -> str:
    """Detect prompt template style ('llama3', 'phi3', or 'chatml') from model metadata."""
    name_l = model_dir.name.lower()
    tok_cfg_path = model_dir / "tokenizer_config.json"
    tok_text = ""
    if tok_cfg_path.exists():
        try:
            tok_text = tok_cfg_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            pass
    if "<|start_header_id|>" in tok_text or "llama-3" in name_l or "llama3" in name_l:
        return "llama3"
    if "phi-3" in name_l or "phi3" in name_l or '"<|user|>"' in tok_text:
        return "phi3"
    return "chatml"


def format_qnn_messages(
    messages: list[dict[str, Any]],
    template: str = "chatml",
) -> str:
    """Format single- or multi-turn chat messages according to the detected template."""
    if template == "llama3":
        parts = ["<|begin_of_text|>"]
        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower()
            content = str(msg.get("content", ""))
            parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts)

    if template == "phi3":
        parts = []
        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower()
            content = str(msg.get("content", ""))
            tag = role if role in {"system", "user", "assistant"} else "user"
            parts.append(f"<|{tag}|>\n{content}<|end|>\n")
        parts.append("<|assistant|>\n")
        return "".join(parts)

    # Default: Qwen / ChatML
    parts = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _read_model_genai_meta(model_dir: Path, default_ctx: int = 4096) -> tuple[int, int]:
    """Read (max_ctx, sliding_window_size) from genai_config.json."""
    cfg_path = model_dir / "genai_config.json"
    if not cfg_path.exists():
        return default_ctx, 0
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        ctx = data.get("search", {}).get("max_length")
        if not (isinstance(ctx, int) and ctx > 0):
            ctx = data.get("model", {}).get("context_length")
        max_ctx = ctx if (isinstance(ctx, int) and ctx > 0) else default_ctx
        win = (
            data.get("model", {})
            .get("decoder", {})
            .get("sliding_window", {})
            .get("window_size", 0)
        )
        win_size = win if (isinstance(win, int) and win > 0) else 0
        return max_ctx, win_size
    except (json.JSONDecodeError, OSError):
        return default_ctx, 0


def get_or_load_qnn_model(model_dir: Path) -> tuple[Any, Any, int, int, float, bool]:
    """Return cached (model, tokenizer, max_ctx, window_size, load_s, cached)."""
    import onnxruntime_genai as og

    key = str(Path(model_dir).resolve())
    if key in _QNN_CACHE:
        model, tokenizer, max_ctx, win_size = _QNN_CACHE[key]
        return model, tokenizer, max_ctx, win_size, 0.0, True

    _ensure_qnn_registered_for_genai()
    t_load0 = time.perf_counter()
    config = og.Config(key)
    model = og.Model(config)
    tokenizer = og.Tokenizer(model)
    max_ctx, win_size = _read_model_genai_meta(Path(key))
    load_s = time.perf_counter() - t_load0
    _QNN_CACHE[key] = (model, tokenizer, max_ctx, win_size)
    return model, tokenizer, max_ctx, win_size, load_s, False


def stream_qnn_prompt(
    model_dir: Path,
    prompt: str | None = None,
    max_tokens: int = 128,
    system_prompt: str | None = None,
    messages: list[dict[str, Any]] | None = None,
    do_sample: bool = False,
) -> Iterator[dict[str, Any]]:
    """Stream token deltas from an ONNX/QNN model directory, ending with a 'done' event."""
    import onnxruntime_genai as og

    model, tokenizer, max_ctx, win_size, load_s, cached = get_or_load_qnn_model(Path(model_dir))

    if messages:
        chat_messages = list(messages)
    else:
        chat_messages = []
        if system_prompt:
            chat_messages.append({"role": "system", "content": system_prompt})
        chat_messages.append({"role": "user", "content": prompt or ""})

    template = detect_chat_template(Path(model_dir))
    full_prompt = format_qnn_messages(chat_messages, template=template)

    # Guard legacy Qualcomm AI Hub QNN exports (onnxruntime-genai 0.6.x schema) before calling
    # append_tokens(), preventing an opaque 500 dim-mismatch crash on newer onnxruntime-genai.
    cfg_path = Path(model_dir) / "genai_config.json"
    if cfg_path.is_file():
        try:
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            past_key_fmt = (
                cfg_data.get("model", {}).get("decoder", {}).get("inputs", {}).get("past_key_names")
            )
            if past_key_fmt == "past_key_%d_in":
                raise ValueError(
                    "Legacy Qualcomm QNN export ('past_key_%d_in') is incompatible with "
                    f"onnxruntime-genai {getattr(og, '__version__', 'installed')}. "
                    "Use 'qwen2.5-1.5b-qnn' for Hexagon NPU or 'llama-3.2-3b-q4' on CPU."
                )
        except json.JSONDecodeError:
            pass

    input_tokens = tokenizer.encode(full_prompt)
    prompt_len = len(input_tokens)
    effective_prompt = max(prompt_len, win_size) if win_size > 0 else prompt_len
    target_max_len = min(effective_prompt + max_tokens, max_ctx)

    params = og.GeneratorParams(model)
    params.set_search_options(max_length=target_max_len, do_sample=do_sample)
    generator = og.Generator(model, params)

    t0 = time.perf_counter()
    generator.append_tokens(input_tokens)
    t_first = time.perf_counter()
    prompt_elapsed = max(t_first - t0, 1e-6)
    ttft_ms: float | None = None

    out_tokens: list[int] = []
    stream = tokenizer.create_stream()
    chunks: list[str] = []
    while not generator.is_done() and len(out_tokens) < max_tokens:
        generator.generate_next_token()
        if ttft_ms is None:
            ttft_ms = round((time.perf_counter() - t0) * 1000, 1)
        tok = int(generator.get_next_tokens()[0])
        out_tokens.append(tok)
        delta = stream.decode(tok)
        chunks.append(delta)
        if delta:
            yield {"event": "token", "delta": delta}

    t_end = time.perf_counter()
    decode_elapsed = max(t_end - t_first, 1e-6)
    rss_gb = round(psutil.Process(os.getpid()).memory_info().rss / (1024**3), 3)
    providers = inspect_qnn_model_providers(Path(model_dir))
    yield {
        "event": "done",
        "metrics": {
            "text": "".join(chunks).strip(),
            "prompt_tokens": prompt_len,
            "completion_tokens": len(out_tokens),
            "load_s": round(load_s, 2),
            "cached": cached,
            "template": template,
            "max_ctx": max_ctx,
            "ttft_ms": ttft_ms if ttft_ms is not None else round(prompt_elapsed * 1000, 1),
            "prompt_tok_s": round(prompt_len / prompt_elapsed, 2),
            "decode_tok_s": round(len(out_tokens) / decode_elapsed, 2),
            "provider_configured": providers or ["default_registered_ep"],
            "device": (
                "qnn_ep_configured"
                if any("qnn" in p.lower() for p in providers)
                else "onnxruntime_genai"
            ),
            "rss_gb": rss_gb,
        },
    }


def run_qnn_prompt(
    model_dir: Path,
    prompt: str | None = None,
    max_tokens: int = 128,
    system_prompt: str | None = None,
    messages: list[dict[str, Any]] | None = None,
    do_sample: bool = False,
) -> dict[str, Any]:
    """Execute a single- or multi-turn prompt on an ONNX/QNN model directory."""
    final_metrics: dict[str, Any] = {}
    for ev in stream_qnn_prompt(
        model_dir=model_dir,
        prompt=prompt,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
        messages=messages,
        do_sample=do_sample,
    ):
        if ev["event"] == "done":
            final_metrics = ev["metrics"]
    return final_metrics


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
        dispatch: DispatchLike,
        residency: ResidencyLike,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> tuple[list[str], dict[str, str]]:
        return ["in-process:qnn", "--model-dir", str(spec.model_path)], {}

    def build_chat_cmd(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchLike,
        residency: ResidencyLike,
    ) -> tuple[list[str], dict[str, str]]:
        return ["in-process:qnn", "--model-dir", str(spec.model_path)], {}

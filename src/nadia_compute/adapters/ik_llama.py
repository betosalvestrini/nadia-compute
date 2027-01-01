"""ik_llama.cpp / llama.cpp backend adapter with explicit -fa on and honest flags."""

from __future__ import annotations

import subprocess
from pathlib import Path

from nadia_profiler import AcceleratorKind, HardwareProfile

from nadia_compute.adapters.base import (
    BackendAdapter,
    BackendCapabilities,
    BackendLaunchSpec,
    DispatchLike,
    ResidencyLike,
)
from nadia_compute.speculation import SpeculationConfig, build_llama_spec_args

_BINARY_HELP_CACHE: dict[str, str] = {}


def _binary_supports_flag(binary_path: str | None, flag: str) -> bool:
    """Return True if the llama.cpp binary exposes ``flag`` in ``--help``."""
    if not binary_path or not flag:
        return False
    key = str(binary_path)
    help_text = _BINARY_HELP_CACHE.get(key)
    if help_text is None:
        p = Path(key)
        if not p.is_file():
            return False
        try:
            proc = subprocess.run(
                [str(p), "--help"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            help_text = proc.stdout + proc.stderr
        except (OSError, subprocess.SubprocessError):
            help_text = ""
        _BINARY_HELP_CACHE[key] = help_text
    return flag in help_text


class IkLlamaAdapter(BackendAdapter):
    """Adapter for llama.cpp and ik_llama.cpp GGUF runtimes."""

    name = "ik_llama"
    upstream_repo = "https://github.com/ikawrakow/ik_llama.cpp"
    server_binary_names = ("ik-llama-server", "llama-server")
    cli_binary_names = ("ik-llama-cli", "llama-cli")
    description = (
        "Primary generic GGUF runtime (llama.cpp / ik_llama.cpp compatible) with "
        "Flash Attention, quantized KV, mmap residency, and optional Vulkan/SYCL GPU layers."
    )
    build_requires = ("git", "cmake")
    capabilities = BackendCapabilities(
        supports_gguf=True,
        supports_ternary=False,
        supports_gpu_layers=True,
        supports_npu_prefill=False,
        supports_moe_gpu_cache=True,
        supports_openai_server=True,
        supports_prebuilt_download=True,
    )

    def build_commands(
        self,
        profile: HardwareProfile,
        source_dir: Path,
    ) -> list[list[str]]:
        build_dir = source_dir / "build"
        configure = [
            "cmake",
            "-S",
            str(source_dir),
            "-B",
            str(build_dir),
            "-DGGML_NATIVE=ON",
        ]
        if profile.simd.avx512f:
            configure.append("-DHAVE_FANCY_SIMD=ON")
            configure.append("-DGGML_AVX512=ON")

        kinds = {acc.kind for acc in profile.accelerators}
        if profile.os_name == "macos":
            configure.append("-DGGML_METAL=ON")
        elif AcceleratorKind.VULKAN_IGPU in kinds or AcceleratorKind.DISCRETE_GPU in kinds:
            configure.append("-DGGML_VULKAN=ON")
        elif AcceleratorKind.INTEL_SYCL in kinds:
            configure.append("-DGGML_SYCL=ON")

        build = [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "-j",
            str(max(profile.physical_cores, 1)),
        ]
        return [configure, build]

    def _common_args(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchLike,
        residency: ResidencyLike,
    ) -> list[str]:
        # Measured sweet spot on 8-core Snapdragon X Plus: -t 6 beats -t 4 (+35% pp / +9.5% tg)
        # and avoids the decode dip seen at -t 8 with quantized KV.
        thread_count = spec.threads or min(max(profile.physical_cores, 1), 6)
        batch_threads = min(max(profile.logical_cores, thread_count), 12)
        args = [
            "-m",
            str(spec.model_path),
            "-t",
            str(thread_count),
            "-c",
            str(spec.ctx_tokens),
            "-fa",
            "on",
            "-ctk",
            spec.kv_quant,
            "-ctv",
            spec.kv_quant,
            "-ngl",
            str(dispatch.gpu_layers),
        ]
        if spec.threads is None and batch_threads > thread_count:
            args.extend(["-tb", str(batch_threads)])
        if residency.use_mlock:
            # llama.cpp >= b13852 replaced --mlock with --load-mode mmap+mlock.
            # Probe --help when a binary path is known so older builds keep --mlock.
            if _binary_supports_flag(spec.binary_path, "--load-mode"):
                args.extend(["--load-mode", "mmap+mlock"])
            else:
                args.append("--mlock")
        elif spec.load_mode and _binary_supports_flag(spec.binary_path, "--load-mode"):
            args.extend(["--load-mode", spec.load_mode])

        if spec.disable_repack:
            args.append("--no-repack")

        if spec.lazy_ple_tensors and _binary_supports_flag(spec.binary_path, "--lazy-mode"):
            args.extend(["--lazy-mode", "on"])

        if getattr(residency, "cpu_moe", False):
            args.append("--cpu-moe")
        elif getattr(residency, "n_cpu_moe", None) is not None:
            args.extend(["--n-cpu-moe", str(residency.n_cpu_moe)])

        if getattr(residency, "ubatch_size", None) is not None:
            args.extend(["-ub", str(residency.ubatch_size)])

        is_opencl = bool(spec.binary_path and "opencl" in Path(spec.binary_path).as_posix().lower())
        if residency.moe_cache_mib is not None and not is_opencl:
            args.extend(["--moe-cache-mib", str(residency.moe_cache_mib)])
            if residency.moe_cache_cpu_share is not None:
                args.extend(["--moe-cache-cpu-share", str(residency.moe_cache_cpu_share)])

        if spec.mmproj_path is not None:
            args.extend(["--mmproj", str(spec.mmproj_path)])

        if spec.lora_path is not None:
            args.extend(["--lora", str(spec.lora_path)])

        if spec.supports_thinking_toggle and spec.thinking_disabled:
            args.extend(["--reasoning-budget", "0"])
        return args

    def _env(self) -> dict[str, str]:
        return {
            "OMP_PROC_BIND": "spread",
            "OMP_WAIT_POLICY": "ACTIVE",
        }

    def build_server_cmd(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchLike,
        residency: ResidencyLike,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> tuple[list[str], dict[str, str]]:
        binary = spec.binary_path or self.server_binary_names[1]
        cmd = [
            binary,
            *self._common_args(spec, profile, dispatch, residency),
            "-np",
            "1",
            "--cache-prompt" if spec.cache_prompt else "--no-cache-prompt",
            "-cram",
            str(spec.cache_ram_mib),
            "--host",
            host,
            "--port",
            str(port),
        ]
        if spec.cache_prompt and spec.cache_reuse_min > 0:
            cmd.extend(["--cache-reuse", str(spec.cache_reuse_min)])
        if spec.no_warmup:
            cmd.append("--no-warmup")
        if spec.batch_size is not None:
            cmd.extend(["-b", str(spec.batch_size)])
        if isinstance(spec.speculation, SpeculationConfig):
            cmd.extend(build_llama_spec_args(spec.speculation))
        if spec.slot_save_path is not None:
            cmd.extend(["--slot-save-path", str(spec.slot_save_path)])
        if spec.rpc_peers:
            cmd.extend(["--rpc", ",".join(spec.rpc_peers)])
        return cmd, self._env()

    def build_chat_cmd(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchLike,
        residency: ResidencyLike,
    ) -> tuple[list[str], dict[str, str]]:
        binary = spec.binary_path or self.cli_binary_names[1]
        cmd = [binary, *self._common_args(spec, profile, dispatch, residency)]
        if spec.prompt:
            cmd.extend(["-p", spec.prompt, "--single-turn", "--simple-io"])
            if spec.max_tokens is not None:
                cmd.extend(["-n", str(spec.max_tokens)])
        else:
            cmd.append("-cnv")
        return cmd, self._env()

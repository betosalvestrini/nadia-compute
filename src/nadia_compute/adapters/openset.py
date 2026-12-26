"""openset-llm and BeeBit backend adapters aligned to upstream CLI realities."""

from __future__ import annotations

from pathlib import Path

from nadia_memory import ResidencyPlan
from nadia_profiler import HardwareProfile
from nadia_router import DispatchDecision

from nadia_compute.adapters.base import BackendAdapter, BackendCapabilities, BackendLaunchSpec


class OpensetAdapter(BackendAdapter):
    """Adapter for openset-llm launcher (model IDs; no root CMake project)."""

    name = "openset"
    upstream_repo = "https://github.com/opensetlabs/openset-llm"
    server_binary_names = ("openset-llm",)
    cli_binary_names = ("openset-llm",)
    description = (
        "Ternary Bonsai engine launcher (upstream has no root CMake project and selects "
        "models by ID; register an installed launcher binary manually)."
    )
    build_requires = ("git",)
    capabilities = BackendCapabilities(
        supports_gguf=False,
        supports_ternary=True,
        supports_gpu_layers=False,
        supports_npu_prefill=False,
        supports_moe_gpu_cache=False,
        supports_openai_server=True,
        supports_prebuilt_download=False,
    )

    def build_commands(
        self,
        profile: HardwareProfile,
        source_dir: Path,
    ) -> list[list[str]]:
        raise RuntimeError(
            "openset-llm does not provide a root CMake build project. Follow upstream setup "
            "instructions at https://github.com/opensetlabs/openset-llm and register the "
            "launcher binary via 'nadia backend register openset <path>'."
        )

    def _kv_flag(self, kv_quant: str) -> str:
        val = kv_quant.strip().lower().lstrip("-")
        return f"--{val}" if val in {"kv8", "kv6", "kv5"} else "--kv8"

    def build_server_cmd(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchDecision,
        residency: ResidencyPlan,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> tuple[list[str], dict[str, str]]:
        binary = spec.binary_path or self.server_binary_names[0]
        cmd = [
            binary,
            spec.model_id,
            "--ctx",
            str(spec.ctx_tokens),
            self._kv_flag(spec.kv_quant),
            "--host",
            host,
            "--port",
            str(port),
        ]
        return cmd, {"OMP_PROC_BIND": "spread"}

    def build_chat_cmd(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchDecision,
        residency: ResidencyPlan,
    ) -> tuple[list[str], dict[str, str]]:
        binary = spec.binary_path or self.cli_binary_names[0]
        cmd = [
            binary,
            spec.model_id,
            "--ctx",
            str(spec.ctx_tokens),
            self._kv_flag(spec.kv_quant),
        ]
        return cmd, {"OMP_PROC_BIND": "spread"}


class BeeBitAdapter(BackendAdapter):
    """Adapter for BeeBit single-binary Rust GGUF engine (without unsupported flags)."""

    name = "beebit"
    upstream_repo = "https://github.com/layer8labs8/beebit"
    server_binary_names = ("beebit",)
    cli_binary_names = ("beebit",)
    description = (
        "Single-file Rust GGUF engine supporting BitNet 1.58-bit and dense/MoE models "
        "(requires Cargo to build from source)."
    )
    build_requires = ("git", "cargo")
    capabilities = BackendCapabilities(
        supports_gguf=True,
        supports_ternary=True,
        supports_gpu_layers=False,
        supports_npu_prefill=False,
        supports_moe_gpu_cache=False,
        supports_openai_server=True,
        supports_prebuilt_download=False,
    )

    def build_commands(
        self,
        profile: HardwareProfile,
        source_dir: Path,
    ) -> list[list[str]]:
        return [
            ["cargo", "build", "--release", "--manifest-path", str(source_dir / "Cargo.toml")]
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
        binary = spec.binary_path or self.server_binary_names[0]
        cmd = [
            binary,
            "serve",
            "--model",
            str(spec.model_path),
            "--threads",
            str(max(profile.physical_cores, 1)),
            "--ctx",
            str(spec.ctx_tokens),
            "--host",
            host,
            "--port",
            str(port),
        ]
        return cmd, {}

    def build_chat_cmd(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchDecision,
        residency: ResidencyPlan,
    ) -> tuple[list[str], dict[str, str]]:
        binary = spec.binary_path or self.cli_binary_names[0]
        cmd = [
            binary,
            "run",
            "--model",
            str(spec.model_path),
            "--threads",
            str(max(profile.physical_cores, 1)),
            "--ctx",
            str(spec.ctx_tokens),
        ]
        return cmd, {}

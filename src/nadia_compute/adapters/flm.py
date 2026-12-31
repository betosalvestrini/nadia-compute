"""FastFlowLM (flm) adapter for AMD Ryzen AI XDNA 2 NPUs (1022:17f0)."""

from __future__ import annotations

from pathlib import Path

from nadia_profiler import HardwareProfile

from nadia_compute.adapters.base import (
    BackendAdapter,
    BackendCapabilities,
    BackendLaunchSpec,
    DispatchLike,
    ResidencyLike,
)


class FastFlowLmAdapter(BackendAdapter):
    """Adapter for FastFlowLM (flm) targeting AMD XDNA 2 NPUs + XRT."""

    name = "flm"
    upstream_repo = "https://github.com/FastFlowLM/FastFlowLM"
    server_binary_names = ("flm",)
    cli_binary_names = ("flm",)
    description = (
        "FastFlowLM (flm) OpenAI-compatible runtime for AMD Ryzen AI XDNA 2 NPUs "
        "(Strix/Krackan/Halo, PCI 1022:17f0). Requires AMD XRT + amdxdna kernel driver; "
        "XDNA 1 (Phoenix/Hawk Point, 1022:1502) is unsupported."
    )
    build_requires = ()
    capabilities = BackendCapabilities(
        supports_gguf=False,
        supports_ternary=False,
        supports_gpu_layers=False,
        supports_npu_prefill=True,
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
            "FastFlowLM (flm) requires AMD XDNA 2 (PCI 1022:17f0) with XRT and the upstream "
            "amdxdna driver. Install the FastFlowLM/Lemonade package for your OS rather than "
            "building via CMake here."
        )

    def build_server_cmd(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchLike,
        residency: ResidencyLike,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> tuple[list[str], dict[str, str]]:
        binary = spec.binary_path or self.find_binary(mode="serve") or "flm"
        return [binary, "serve", spec.model_id, "--port", str(port)], {}

    def build_chat_cmd(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchLike,
        residency: ResidencyLike,
    ) -> tuple[list[str], dict[str, str]]:
        binary = spec.binary_path or self.find_binary(mode="chat") or "flm"
        return [binary, "run", spec.model_id], {}

"""microsoft/BitNet (bitnet.cpp) adapter with isolated binary names and setup_env.py build."""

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


class BitNetAdapter(BackendAdapter):
    """Adapter for bitnet.cpp 1.58-bit ternary models."""

    name = "bitnet"
    upstream_repo = "https://github.com/microsoft/BitNet"
    # Isolated from llama-server / llama-cli so BitNet and ik_llama never collide.
    server_binary_names = ("bitnet-server",)
    cli_binary_names = ("llama-bitnet-cli",)
    description = (
        "Official 1.58-bit ternary stack (requires --recursive submodule clone and "
        "setup_env.py build; distinct binaries from ik_llama)."
    )
    build_requires = ("git", "cmake", "python")
    capabilities = BackendCapabilities(
        supports_gguf=True,
        supports_ternary=True,
        supports_gpu_layers=False,
        supports_npu_prefill=False,
        supports_moe_gpu_cache=False,
        supports_openai_server=False,
        supports_prebuilt_download=False,
    )

    def source_clone_command(self, target_dir: Path) -> list[str]:
        return [
            "git",
            "clone",
            "--recursive",
            "--depth",
            "1",
            self.upstream_repo,
            str(target_dir),
        ]

    def build_commands(
        self,
        profile: HardwareProfile,
        source_dir: Path,
    ) -> list[list[str]]:
        quant_type = "i2_s" if profile.arch.lower() in {"x86_64", "amd64"} else "tl1"
        return [
            [
                "python",
                str(source_dir / "setup_env.py"),
                "--hf-repo",
                "microsoft/BitNet-b1.58-2B-4T-gguf",
                "-q",
                quant_type,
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
        binary = spec.binary_path or self.server_binary_names[0]
        cmd = [
            binary,
            "-m",
            str(spec.model_path),
            "-t",
            str(max(profile.physical_cores, 1)),
            "-c",
            str(spec.ctx_tokens),
            "--host",
            host,
            "--port",
            str(port),
        ]
        env = {"OMP_PROC_BIND": "spread"}
        if profile.os_name == "macos":
            env["GGML_ACCELERATE"] = "1"
        return cmd, env

    def build_chat_cmd(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchLike,
        residency: ResidencyLike,
    ) -> tuple[list[str], dict[str, str]]:
        binary = spec.binary_path or self.cli_binary_names[0]
        cmd = [
            binary,
            "-m",
            str(spec.model_path),
            "-t",
            str(max(profile.physical_cores, 1)),
            "-c",
            str(spec.ctx_tokens),
        ]
        if spec.prompt:
            cmd.extend(["-p", spec.prompt])
            if spec.max_tokens is not None:
                cmd.extend(["-n", str(spec.max_tokens)])
        else:
            cmd.append("-cnv")
        env = {"OMP_PROC_BIND": "spread"}
        if profile.os_name == "macos":
            env["GGML_ACCELERATE"] = "1"
        return cmd, env

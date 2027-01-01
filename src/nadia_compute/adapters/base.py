"""Abstract interface for N.A.D.I.A. native inference backend adapters."""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal, Protocol

from nadia_profiler import HardwareProfile
from pydantic import BaseModel, Field

RunMode = Literal["serve", "chat"]


class DispatchLike(Protocol):
    """Structural contract for routing decisions (decouples nadia-compute from nadia-router)."""

    device: str
    gpu_layers: int


class ResidencyLike(Protocol):
    """Structural contract for residency plans (decouples nadia-compute from nadia-memory)."""

    use_mmap: bool
    use_mlock: bool
    moe_cache_mib: int | None
    moe_cache_cpu_share: float | None


class BackendCapabilities(BaseModel):
    """Explicit runtime capabilities declared by an adapter."""

    supports_gguf: bool = True
    supports_ternary: bool = False
    supports_gpu_layers: bool = False
    supports_npu_prefill: bool = False
    supports_moe_gpu_cache: bool = False
    supports_openai_server: bool = True
    supports_prebuilt_download: bool = False


class BackendStatus(BaseModel):
    """Availability report for a registered backend adapter."""

    name: str
    upstream_repo: str
    server_binary_path: str | None = None
    cli_binary_path: str | None = None
    binary_path: str | None = None
    available: bool = False
    description: str = ""
    build_requires: list[str] = Field(default_factory=list)
    capabilities: BackendCapabilities = Field(default_factory=BackendCapabilities)


class BackendLaunchSpec(BaseModel):
    """Engine-agnostic launch specification passed to adapters."""

    model_id: str
    model_path: Path
    binary_path: str | None = None
    ctx_tokens: int
    kv_quant: str = "q8_0"
    supports_thinking_toggle: bool = False
    thinking_disabled: bool = True
    is_moe: bool = False
    disable_repack: bool = False
    load_mode: str | None = None
    lazy_ple_tensors: bool = False
    cache_prompt: bool = True
    cache_ram_mib: int = 512
    cache_reuse_min: int = 256
    no_warmup: bool = True
    batch_size: int | None = None
    speculation: object | None = None
    slot_save_path: Path | None = None
    mmproj_path: Path | None = None
    lora_path: Path | None = None
    rpc_peers: list[str] = Field(default_factory=list)
    threads: int | None = None
    prompt: str | None = None
    max_tokens: int | None = None


class BackendAdapter(ABC):
    """Adapter encapsulating build flags, capabilities, and runtime CLI arguments."""

    name: str
    upstream_repo: str
    server_binary_names: tuple[str, ...]
    cli_binary_names: tuple[str, ...]
    description: str = ""
    build_requires: tuple[str, ...] = ("git", "cmake")
    capabilities: BackendCapabilities = BackendCapabilities()

    def _binary_candidates(self, mode: RunMode = "serve") -> tuple[str, ...]:
        return self.server_binary_names if mode == "serve" else self.cli_binary_names

    def find_binary(
        self,
        mode: RunMode = "serve",
        override_path: str | None = None,
        extra_dirs: list[Path] | None = None,
    ) -> str | None:
        """Locate the mode-appropriate executable across overrides, local dirs, and PATH."""
        if override_path:
            candidate = Path(override_path)
            if candidate.is_file():
                return str(candidate)
            if candidate.is_dir():
                for name in self._binary_candidates(mode):
                    for suffix in ("", ".exe"):
                        nested = candidate / f"{name}{suffix}"
                        if nested.is_file():
                            return str(nested)

        # Check NADIA-managed directories BEFORE global PATH to avoid colliding with unrelated apps.
        for folder in extra_dirs or []:
            if not folder.exists():
                continue
            for name in self._binary_candidates(mode):
                for suffix in ("", ".exe"):
                    candidate = folder / f"{name}{suffix}"
                    if candidate.is_file():
                        return str(candidate)

        for name in self._binary_candidates(mode):
            found = shutil.which(name)
            if found:
                return found
        return None

    def probe_capabilities(self) -> BackendCapabilities:
        return self.capabilities

    def source_clone_command(self, target_dir: Path) -> list[str]:
        return ["git", "clone", "--depth", "1", self.upstream_repo, str(target_dir)]

    @abstractmethod
    def build_commands(
        self,
        profile: HardwareProfile,
        source_dir: Path,
    ) -> list[list[str]]: ...

    @abstractmethod
    def build_server_cmd(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchLike,
        residency: ResidencyLike,
        host: str = "127.0.0.1",
        port: int = 8080,
    ) -> tuple[list[str], dict[str, str]]: ...

    @abstractmethod
    def build_chat_cmd(
        self,
        spec: BackendLaunchSpec,
        profile: HardwareProfile,
        dispatch: DispatchLike,
        residency: ResidencyLike,
    ) -> tuple[list[str], dict[str, str]]: ...

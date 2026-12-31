"""Registry, discovery, source build, and prebuilt release manager for backends."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

import httpx
from nadia_profiler import HardwareProfile

from nadia_compute.adapters.base import BackendAdapter, BackendStatus, RunMode
from nadia_compute.adapters.bitnet import BitNetAdapter
from nadia_compute.adapters.flm import FastFlowLmAdapter
from nadia_compute.adapters.ik_llama import IkLlamaAdapter
from nadia_compute.adapters.openset import BeeBitAdapter, OpensetAdapter
from nadia_compute.adapters.qnn import QnnNpuAdapter


def default_nadia_home() -> Path:
    return Path(os.environ.get("NADIA_HOME", Path.home() / ".nadia"))


ACCELERATOR_BACKEND_MATRIX: dict[str, dict[str, str]] = {
    "amd": {
        "cpu": "verified (AVX-512/AVX2 via ik_llama)",
        "gpu": "verified (Vulkan RADV/AMDVLK on Linux/Win; Windows ROCm prebuilt available)",
        "npu": (
            "XDNA 2 (1022:17f0): FastFlowLM (flm) adapter implemented (HW verification pending); "
            "XDNA 1 (1022:1502): detected honestly, unsupported for Linux LLM offload"
        ),
    },
    "intel": {
        "cpu": "supported (AVX2/AVX-512 via ik_llama)",
        "gpu": "prebuilt_available (SYCL, OpenVINO, Vulkan on Linux/Windows x64)",
        "npu": "prebuilt_available (OpenVINO prebuilt on Linux/Windows x64)",
    },
    "apple": {
        "cpu": "implemented (Accelerate flags; physical macOS HW verification pending)",
        "gpu": "implemented (Metal via bin-macos-arm64; physical macOS HW verification pending)",
        "npu": "planned (Apple Neural Engine; no native llama.cpp ANE path)",
    },
    "qualcomm": {
        "cpu": "verified (NEON via ik_llama)",
        "gpu": "verified (OpenCL Adreno on Windows ARM64; Snapdragon Linux/Android prebuilts)",
        "npu": "verified (Hexagon QNN HTP via onnxruntime-qnn on Windows ARM64)",
    },
    "nvidia": {
        "cpu": "supported",
        "gpu": "prebuilt_available (CUDA 12.x/13.x & Vulkan on Linux/Windows)",
        "npu": "n/a",
    },
}

_GPU_SUBDIRS: tuple[str, ...] = (
    "ik_llama_opencl_adreno",
    "ik_llama_vulkan",
    "ik_llama_rocm",
    "ik_llama_sycl",
    "ik_llama_openvino",
    "ik_llama_cuda",
    "ik_llama_snapdragon",
)


def _select_llama_cpp_asset(
    assets: list[dict],
    profile: HardwareProfile,
    prefer_vulkan: bool = False,
    gpu_variant: str = "cpu",
) -> dict | None:
    arch = profile.arch.lower()
    is_arm64 = arch in {"arm64", "aarch64"}
    variant = gpu_variant.strip().lower()
    if prefer_vulkan and variant == "cpu":
        variant = "vulkan"

    if profile.os_name == "windows":
        if is_arm64:
            if variant == "opencl-adreno":
                patterns = ["bin-win-opencl-adreno-arm64.zip", "bin-win-vulkan-arm64.zip"]
            elif variant == "cuda":
                patterns = ["bin-win-cuda-13", "bin-win-cuda-12", "bin-win-cpu-arm64.zip"]
            elif variant == "vulkan":
                patterns = ["bin-win-vulkan-arm64.zip", "bin-win-cpu-arm64.zip"]
            else:
                patterns = ["bin-win-cpu-arm64.zip", "bin-win-vulkan-arm64.zip"]
        else:
            if variant == "rocm":
                patterns = ["bin-win-rocm-", "bin-win-vulkan-x64.zip", "bin-win-cpu-x64.zip"]
            elif variant == "sycl":
                patterns = ["bin-win-sycl-x64.zip", "bin-win-vulkan-x64.zip", "bin-win-cpu-x64.zip"]
            elif variant == "openvino":
                patterns = ["bin-win-openvino-", "bin-win-vulkan-x64.zip", "bin-win-cpu-x64.zip"]
            elif variant == "cuda":
                patterns = ["bin-win-cuda-13", "bin-win-cuda-12", "bin-win-cpu-x64.zip"]
            elif variant == "vulkan":
                patterns = ["bin-win-vulkan-x64.zip", "bin-win-cpu-x64.zip"]
            else:
                patterns = ["bin-win-cpu-x64.zip", "bin-win-avx2-x64.zip", "bin-win-noavx-x64.zip"]
    elif profile.os_name == "linux":
        if is_arm64:
            if variant == "snapdragon":
                patterns = ["bin-linux-arm64-snapdragon.tar.gz", "bin-ubuntu-arm64.tar.gz"]
            elif variant == "cuda":
                patterns = ["bin-ubuntu-cuda-13", "bin-ubuntu-arm64.tar.gz"]
            elif variant == "vulkan":
                patterns = ["bin-ubuntu-vulkan-arm64.tar.gz", "bin-ubuntu-arm64.tar.gz"]
            else:
                patterns = ["bin-ubuntu-arm64.tar.gz"]
        else:
            if variant == "sycl":
                patterns = [
                    "bin-ubuntu-sycl-x64.tar.gz",
                    "bin-ubuntu-vulkan-x64.tar.gz",
                    "bin-ubuntu-x64.tar.gz",
                ]
            elif variant == "openvino":
                patterns = [
                    "bin-ubuntu-openvino-",
                    "bin-ubuntu-vulkan-x64.tar.gz",
                    "bin-ubuntu-x64.tar.gz",
                ]
            elif variant == "cuda":
                patterns = [
                    "bin-ubuntu-cuda-12",
                    "bin-ubuntu-cuda-13",
                    "bin-ubuntu-x64.tar.gz",
                ]
            elif variant == "vulkan":
                patterns = [
                    "bin-ubuntu-vulkan-x64.tar.gz",
                    "bin-ubuntu-x64.tar.gz",
                    "bin-ubuntu-x64.zip",
                ]
            else:
                patterns = ["bin-ubuntu-x64.tar.gz", "bin-ubuntu-x64.zip"]
    elif profile.os_name == "macos":
        patterns = (
            ["bin-macos-arm64.tar.gz", "bin-macos-arm64.zip"]
            if is_arm64
            else ["bin-macos-x64.tar.gz", "bin-macos-x64.zip"]
        )
    else:
        return None

    for pat in patterns:
        for asset in assets:
            name = str(asset.get("name", ""))
            low = name.lower()
            if pat in low:
                # Avoid matching CUDA runtime sidecars ("cudart-...") instead of llama binaries.
                if low.startswith("cudart-"):
                    continue
                # Ensure x64/arm64 arch matches when pattern omits suffix (e.g. bin-ubuntu-cuda-12).
                if is_arm64 and "x64" in low and "arm64" not in low:
                    continue
                if not is_arm64 and "arm64" in low and "x64" not in low:
                    continue
                return asset
    return None


def _extract_archive_flat(archive_path: Path, install_dir: Path) -> None:
    """Extract a zip/tar archive into install_dir, flattening a single top-level dir."""
    staging = install_dir / ".extract_tmp"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        if archive_path.suffix == ".zip":
            with zipfile.ZipFile(archive_path) as zf:
                zf.extractall(staging)
        else:
            with tarfile.open(archive_path) as tf:
                tf.extractall(staging)

        entries = list(staging.iterdir())
        src_root = entries[0] if len(entries) == 1 and entries[0].is_dir() else staging
        for child in src_root.iterdir():
            dest = install_dir / child.name
            if dest.is_symlink() or dest.is_file():
                dest.unlink()
            elif dest.is_dir():
                shutil.rmtree(dest)
            shutil.move(str(child), str(dest))
    finally:
        shutil.rmtree(staging, ignore_errors=True)


class BackendManager:
    """Discovers, registers, builds, and installs native inference runtimes."""

    def __init__(self, nadia_home: Path | None = None) -> None:
        self.home = nadia_home if nadia_home is not None else default_nadia_home()
        self.bin_dir = self.home / "bin"
        self.src_dir = self.home / "backends"
        self.registry_file = self.home / "backends.json"
        self._adapters: dict[str, BackendAdapter] = {
            "ik_llama": IkLlamaAdapter(),
            "qnn": QnnNpuAdapter(),
            "flm": FastFlowLmAdapter(),
            "bitnet": BitNetAdapter(),
            "openset": OpensetAdapter(),
            "beebit": BeeBitAdapter(),
        }

    def list_adapters(self) -> list[BackendAdapter]:
        return list(self._adapters.values())

    def get(self, name: str) -> BackendAdapter:
        key = name.strip().lower()
        if key not in self._adapters:
            valid = ", ".join(sorted(self._adapters))
            raise KeyError(f"Unknown backend '{name}'. Available backends: {valid}")
        return self._adapters[key]

    def _search_dirs_for(self, name: str, prefer_gpu: bool = False) -> list[Path]:
        """Include managed per-backend bin dirs and CMake/Cargo build outputs."""
        if name == "ik_llama":
            gpu_dirs = [self.bin_dir / sub for sub in _GPU_SUBDIRS]
            cpu_dirs = [self.bin_dir / "ik_llama"]
            ordered = [*gpu_dirs, *cpu_dirs] if prefer_gpu else [*cpu_dirs, *gpu_dirs]
        else:
            ordered = [self.bin_dir / name]
        return [
            *ordered,
            self.bin_dir,
            self.src_dir / name / "build" / "bin" / "Release",
            self.src_dir / name / "build" / "bin",
            self.src_dir / name / "target" / "release",
        ]

    def _load_overrides(self) -> dict[str, str]:
        if not self.registry_file.exists():
            return {}
        try:
            data = json.loads(self.registry_file.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items()}
        except (json.JSONDecodeError, OSError):
            return {}

    def register_binary(self, name: str, binary_path: str) -> BackendStatus:
        adapter = self.get(name)
        resolved = Path(binary_path).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Binary not found: {resolved}")

        self.home.mkdir(parents=True, exist_ok=True)
        overrides = self._load_overrides()
        overrides[adapter.name] = str(resolved)
        self.registry_file.write_text(json.dumps(overrides, indent=2), encoding="utf-8")

        return self._build_status(adapter, overrides)

    def resolve_binary(
        self,
        name: str,
        mode: RunMode = "serve",
        prefer_gpu: bool = False,
    ) -> str | None:
        adapter = self.get(name)
        overrides = self._load_overrides()
        override = overrides.get(adapter.name)
        extra_dirs = self._search_dirs_for(adapter.name, prefer_gpu=prefer_gpu)
        # When GPU offload is requested for ik_llama, check GPU subdirs before a CPU override.
        if prefer_gpu and adapter.name == "ik_llama":
            gpu_only = [
                self.bin_dir / "ik_llama_opencl_adreno",
                self.bin_dir / "ik_llama_vulkan",
            ]
            found_gpu = adapter.find_binary(mode=mode, override_path=None, extra_dirs=gpu_only)
            if found_gpu:
                return found_gpu
        return adapter.find_binary(
            mode=mode,
            override_path=override,
            extra_dirs=extra_dirs,
        )

    def _build_status(self, adapter: BackendAdapter, overrides: dict[str, str]) -> BackendStatus:
        extra = self._search_dirs_for(adapter.name)
        srv = adapter.find_binary(
            mode="serve", override_path=overrides.get(adapter.name), extra_dirs=extra
        )
        cli = adapter.find_binary(
            mode="chat", override_path=overrides.get(adapter.name), extra_dirs=extra
        )
        return BackendStatus(
            name=adapter.name,
            upstream_repo=adapter.upstream_repo,
            server_binary_path=srv,
            cli_binary_path=cli,
            binary_path=srv or cli,
            available=(srv is not None or cli is not None),
            description=adapter.description,
            build_requires=list(adapter.build_requires),
            capabilities=adapter.probe_capabilities(),
        )

    def status_all(self) -> list[BackendStatus]:
        overrides = self._load_overrides()
        return [self._build_status(a, overrides) for a in self._adapters.values()]

    def select_backend(
        self,
        preferred: str,
        fallbacks: list[str] | None = None,
        override: str = "auto",
        mode: RunMode = "serve",
        prefer_gpu: bool = False,
    ) -> tuple[BackendAdapter, str | None]:
        if override and override.lower() != "auto":
            adapter = self.get(override)
            return adapter, self.resolve_binary(adapter.name, mode=mode, prefer_gpu=prefer_gpu)

        candidates = [preferred, *(fallbacks or [])]
        for name in candidates:
            if name not in self._adapters:
                continue
            binary = self.resolve_binary(name, mode=mode, prefer_gpu=prefer_gpu)
            if binary is not None:
                return self._adapters[name], binary

        fallback_adapter = (
            self.get(preferred) if preferred in self._adapters else self.get("ik_llama")
        )
        return fallback_adapter, None

    def plan_source_install(
        self,
        name: str,
        profile: HardwareProfile,
    ) -> tuple[list[list[str]], list[str]]:
        adapter = self.get(name)
        target_dir = self.src_dir / adapter.name
        missing = [tool for tool in adapter.build_requires if shutil.which(tool) is None]
        cmds: list[list[str]] = []
        if not target_dir.exists():
            cmds.append(adapter.source_clone_command(target_dir))
        cmds.extend(adapter.build_commands(profile, target_dir))
        return cmds, missing

    def install_from_source(
        self,
        name: str,
        profile: HardwareProfile,
        dry_run: bool = False,
    ) -> list[str]:
        cmds, missing = self.plan_source_install(name, profile)
        if dry_run:
            return [" ".join(cmd) for cmd in cmds]
        if missing:
            tools_str = ", ".join(missing)
            raise RuntimeError(
                f"Cannot build '{name}' from source because required tools are missing: "
                f"{tools_str}. Install them or register a prebuilt binary with "
                f"'nadia backend register {name} <path>'."
            )

        self.src_dir.mkdir(parents=True, exist_ok=True)
        executed: list[str] = []
        for cmd in cmds:
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
            executed.append(" ".join(cmd))
        return executed

    def install_prebuilt_llama_cpp(
        self,
        profile: HardwareProfile,
        prefer_vulkan: bool = False,
        gpu_variant: str = "cpu",
        dry_run: bool = False,
    ) -> dict[str, str]:
        """Download and extract the newest matching ggml-org/llama.cpp prebuilt archive."""
        variant = gpu_variant.strip().lower()
        if prefer_vulkan and variant == "cpu":
            variant = "vulkan"
        subdir = "ik_llama" if variant == "cpu" else f"ik_llama_{variant.replace('-', '_')}"
        install_dir = self.bin_dir / subdir
        api_url = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "nadia-compute"}

        with httpx.Client(timeout=60.0, follow_redirects=True, headers=headers) as client:
            resp = client.get(api_url)
            resp.raise_for_status()
            releases = resp.json()

            chosen_tag: str | None = None
            chosen_asset: dict | None = None
            for rel in releases:
                asset = _select_llama_cpp_asset(
                    rel.get("assets", []),
                    profile,
                    prefer_vulkan=prefer_vulkan,
                    gpu_variant=variant,
                )
                if asset is not None:
                    chosen_tag = str(rel.get("tag_name"))
                    chosen_asset = asset
                    break

            if chosen_asset is None or chosen_tag is None:
                raise RuntimeError(
                    f"No matching prebuilt llama.cpp release asset found for "
                    f"{profile.os_name}/{profile.arch}."
                )

            asset_name = str(chosen_asset["name"])
            download_url = str(chosen_asset["browser_download_url"])
            if dry_run:
                return {
                    "tag": chosen_tag,
                    "asset": asset_name,
                    "url": download_url,
                    "install_dir": str(install_dir),
                }

            install_dir.mkdir(parents=True, exist_ok=True)
            archive_path = install_dir / asset_name
            with client.stream("GET", download_url) as stream:
                stream.raise_for_status()
                with archive_path.open("wb") as fh:
                    for chunk in stream.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)

        _extract_archive_flat(archive_path, install_dir)
        archive_path.unlink(missing_ok=True)

        # Only register the default override for CPU installs so GPU variants
        # (ik_llama_vulkan, ik_llama_opencl_adreno, etc.) never hijack CPU runs.
        if variant == "cpu":
            self.register_binary("ik_llama", str(install_dir))
        prefer_gpu = variant != "cpu"
        return {
            "tag": chosen_tag,
            "asset": asset_name,
            "install_dir": str(install_dir),
            "server": self.resolve_binary("ik_llama", mode="serve", prefer_gpu=prefer_gpu) or "",
            "cli": self.resolve_binary("ik_llama", mode="chat", prefer_gpu=prefer_gpu) or "",
        }

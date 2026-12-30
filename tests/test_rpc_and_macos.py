"""Tests for Mode 2 --rpc peer flag and macOS Metal/Accelerate compute support."""

from __future__ import annotations

from pathlib import Path

from nadia_profiler import StorageClass, simulate_profile
from nadia_router import DispatchDecision

from nadia_compute import BackendLaunchSpec, BitNetAdapter, IkLlamaAdapter
from nadia_compute.manager import _select_llama_cpp_asset


def test_ik_llama_rpc_and_macos_metal_flags(tmp_path: Path) -> None:
    mac = simulate_profile(16.0, storage=StorageClass.NVME, os_name="macos", simd_level="neon")
    adapter = IkLlamaAdapter()
    cmds = adapter.build_commands(mac, tmp_path / "src")
    assert "-DGGML_METAL=ON" in cmds[0]

    spec = BackendLaunchSpec(
        model_id="demo",
        model_path=tmp_path / "model.gguf",
        ctx_tokens=4096,
        rpc_peers=["192.168.1.50:50052", "192.168.1.51:50052"],
    )

    class _Res:
        use_mmap = True
        use_mlock = False
        moe_cache_mib = None
        moe_cache_cpu_share = None

    cmd, _ = adapter.build_server_cmd(
        spec, mac, DispatchDecision(device="cpu", gpu_layers=0, reason="test"), _Res()
    )
    assert "--rpc" in cmd
    assert cmd[cmd.index("--rpc") + 1] == "192.168.1.50:50052,192.168.1.51:50052"

    assets = [{"name": "llama-b123-bin-macos-arm64.tar.gz"}, {"name": "llama-b123-bin-win.zip"}]
    picked = _select_llama_cpp_asset(assets, mac)
    assert picked is not None
    assert "macos-arm64" in picked["name"]


def test_bitnet_macos_accelerate_env(tmp_path: Path) -> None:
    mac = simulate_profile(16.0, storage=StorageClass.NVME, os_name="macos", simd_level="neon")
    spec = BackendLaunchSpec(model_id="b", model_path=tmp_path / "b.gguf", ctx_tokens=2048)

    class _Res:
        use_mmap = True
        use_mlock = False
        moe_cache_mib = None
        moe_cache_cpu_share = None

    _, env = BitNetAdapter().build_server_cmd(
        spec, mac, DispatchDecision(device="cpu", gpu_layers=0, reason="test"), _Res()
    )
    assert env.get("GGML_ACCELERATE") == "1"

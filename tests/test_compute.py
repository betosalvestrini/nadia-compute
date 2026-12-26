"""Unit tests for nadia-compute adapters and BackendManager."""

from __future__ import annotations

from pathlib import Path

import pytest
from nadia_memory import plan_residency
from nadia_profiler import StorageClass, compute_memory_budget, simulate_profile
from nadia_router import plan_dispatch

from nadia_compute import (
    BackendLaunchSpec,
    BackendManager,
    BeeBitAdapter,
    BitNetAdapter,
    IkLlamaAdapter,
    OpensetAdapter,
)


def test_ik_llama_explicit_fa_on_and_distinct_chat_cli() -> None:
    profile = simulate_profile(16, StorageClass.NVME, channels=2, os_name="linux")
    budget = compute_memory_budget(profile)
    dispatch = plan_dispatch(profile, "ik_llama")
    residency = plan_residency(profile, budget, disk_gb=2.0, active_ram_gb=2.5, is_moe=False)
    adapter = IkLlamaAdapter()
    spec = BackendLaunchSpec(
        model_id="llama-3.2-3b-q4",
        model_path=Path("/models/llama.gguf"),
        ctx_tokens=2048,
        disable_repack=True,
        prompt="hi",
        max_tokens=32,
    )
    srv_cmd, _ = adapter.build_server_cmd(spec, profile, dispatch, residency)
    cli_cmd, _ = adapter.build_chat_cmd(spec, profile, dispatch, residency)
    assert srv_cmd[srv_cmd.index("-fa") + 1] == "on"
    assert srv_cmd[srv_cmd.index("-np") + 1] == "1"
    assert "--no-repack" in srv_cmd
    assert "llama-server" in srv_cmd[0]
    assert "llama-cli" in cli_cmd[0]
    assert "--single-turn" in cli_cmd
    assert "-p" in cli_cmd


def test_bitnet_isolated_and_recursive_setup_env() -> None:
    adapter = BitNetAdapter()
    assert "llama-server" not in adapter.server_binary_names
    clone_cmd = adapter.source_clone_command(Path("/src/bitnet"))
    assert "--recursive" in clone_cmd
    profile = simulate_profile(4, StorageClass.SATA_SSD, channels=2)
    build_cmds = adapter.build_commands(profile, Path("/src/bitnet"))
    assert any("setup_env.py" in part for part in build_cmds[0])


def test_openset_and_beebit_honest_adapters() -> None:
    profile = simulate_profile(4, StorageClass.NVME, channels=2)
    budget = compute_memory_budget(profile)
    dispatch = plan_dispatch(profile, "openset", is_ternary=True)
    residency = plan_residency(profile, budget, disk_gb=2.0, active_ram_gb=2.0, is_moe=True)

    openset = OpensetAdapter()
    with pytest.raises(RuntimeError):
        openset.build_commands(profile, Path("/src/openset"))
    spec = BackendLaunchSpec(
        model_id="bonsai-2-4b",
        model_path=Path("/models/bonsai.gguf"),
        ctx_tokens=2048,
        kv_quant="kv6",
    )
    cmd, _ = openset.build_server_cmd(spec, profile, dispatch, residency)
    assert "--ram-floor-gb" not in cmd
    assert "bonsai-2-4b" in cmd

    beebit = BeeBitAdapter()
    b_cmd, _ = beebit.build_server_cmd(spec, profile, dispatch, residency)
    assert "--stream-experts" not in b_cmd


def test_manager_finds_built_and_managed_binaries(tmp_path: Path) -> None:
    mgr = BackendManager(nadia_home=tmp_path)
    build_bin = tmp_path / "backends" / "ik_llama" / "build" / "bin"
    build_bin.mkdir(parents=True)
    (build_bin / "llama-server.exe").write_bytes(b"")
    (build_bin / "llama-cli.exe").write_bytes(b"")
    assert mgr.resolve_binary("ik_llama", mode="serve") is not None
    assert "llama-server" in (mgr.resolve_binary("ik_llama", mode="serve") or "")
    assert "llama-cli" in (mgr.resolve_binary("ik_llama", mode="chat") or "")


def test_qnn_adapter_and_opencl_asset_selection() -> None:
    from nadia_compute import QnnNpuAdapter
    from nadia_compute.manager import _select_llama_cpp_asset

    qnn = QnnNpuAdapter()
    assert qnn.capabilities.supports_npu_prefill is True
    assert qnn.capabilities.supports_gguf is False

    arm_profile = simulate_profile(16, StorageClass.NVME, channels=2, simd_level="neon")
    assets = [
        {"name": "llama-b13721-bin-win-cpu-arm64.zip", "browser_download_url": "https://x/cpu"},
        {
            "name": "llama-b13721-bin-win-opencl-adreno-arm64.zip",
            "browser_download_url": "https://x/ocl",
        },
    ]
    # Simulate windows arch name check
    arm_win = arm_profile.model_copy(update={"os_name": "windows", "arch": "ARM64"})
    chosen = _select_llama_cpp_asset(assets, arm_win, gpu_variant="opencl-adreno")
    assert chosen is not None and "opencl-adreno" in chosen["name"]

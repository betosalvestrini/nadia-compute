"""Tests for optional --mmproj vision projector forwarding in IkLlamaAdapter."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from nadia_profiler import StorageClass, simulate_profile

from nadia_compute.adapters.base import BackendLaunchSpec
from nadia_compute.adapters.ik_llama import IkLlamaAdapter


def _make_spec(mmproj_path: Path | None) -> BackendLaunchSpec:
    return BackendLaunchSpec(
        model_id="gemma-4-e2b",
        model_path=Path("model.gguf"),
        ctx_tokens=4096,
        kv_quant="q4_0",
        mmproj_path=mmproj_path,
    )


def test_mmproj_flag_emitted_only_when_provided() -> None:
    adapter = IkLlamaAdapter()
    prof = simulate_profile(16.0, StorageClass.NVME)
    dispatch = SimpleNamespace(device="cpu", gpu_layers=0)
    residency = SimpleNamespace(
        use_mmap=True,
        use_mlock=False,
        moe_cache_mib=None,
        moe_cache_cpu_share=None,
    )

    cmd_none, _ = adapter.build_server_cmd(_make_spec(None), prof, dispatch, residency)
    assert "--mmproj" not in cmd_none

    proj = Path("mmproj-gemma-4-e2b-f16.gguf")
    cmd_vis, _ = adapter.build_server_cmd(_make_spec(proj), prof, dispatch, residency)
    assert "--mmproj" in cmd_vis
    assert cmd_vis[cmd_vis.index("--mmproj") + 1] == str(proj)

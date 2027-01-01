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


def test_lora_flag_emitted_only_when_provided() -> None:
    adapter = IkLlamaAdapter()
    prof = simulate_profile(16.0, StorageClass.NVME)
    dispatch = SimpleNamespace(device="cpu", gpu_layers=0)
    residency = SimpleNamespace(
        use_mmap=True,
        use_mlock=False,
        moe_cache_mib=None,
        moe_cache_cpu_share=None,
    )

    spec_none = BackendLaunchSpec(
        model_id="ajax-9b-q4",
        model_path=Path("ajax-base-Q4_K_M.gguf"),
        ctx_tokens=4096,
        kv_quant="q8_0",
        lora_path=None,
    )
    srv_none, _ = adapter.build_server_cmd(spec_none, prof, dispatch, residency)
    cli_none, _ = adapter.build_chat_cmd(spec_none, prof, dispatch, residency)
    assert "--lora" not in srv_none
    assert "--lora" not in cli_none

    lora = Path("ajax-adapter-f32.gguf")
    spec_lora = spec_none.model_copy(update={"lora_path": lora})
    srv_lora, _ = adapter.build_server_cmd(spec_lora, prof, dispatch, residency)
    cli_lora, _ = adapter.build_chat_cmd(spec_lora, prof, dispatch, residency)
    assert srv_lora[srv_lora.index("--lora") + 1] == str(lora)
    assert cli_lora[cli_lora.index("--lora") + 1] == str(lora)

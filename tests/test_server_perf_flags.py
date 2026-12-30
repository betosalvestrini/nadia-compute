"""Unit tests for IkLlama server-only perf flags (--cache-reuse, --no-warmup, -b)."""

from __future__ import annotations

from pathlib import Path

from nadia_profiler import StorageClass, simulate_profile
from nadia_router import DispatchDecision

from nadia_compute import BackendLaunchSpec, IkLlamaAdapter


def test_server_perf_flags_only_in_server_mode(tmp_path: Path) -> None:
    profile = simulate_profile(4.0, storage=StorageClass.NVME)
    spec = BackendLaunchSpec(
        model_id="small",
        model_path=tmp_path / "m.gguf",
        ctx_tokens=2048,
        cache_prompt=True,
        cache_reuse_min=256,
        no_warmup=True,
        batch_size=512,
    )

    class _Res:
        use_mmap = True
        use_mlock = False
        moe_cache_mib = None
        moe_cache_cpu_share = None

    adapter = IkLlamaAdapter()
    dispatch = DispatchDecision(device="cpu", gpu_layers=0, reason="test")
    srv_cmd, _ = adapter.build_server_cmd(spec, profile, dispatch, _Res())
    assert "--cache-reuse" in srv_cmd
    assert srv_cmd[srv_cmd.index("--cache-reuse") + 1] == "256"
    assert "--no-warmup" in srv_cmd
    assert "-b" in srv_cmd
    assert srv_cmd[srv_cmd.index("-b") + 1] == "512"

    cli_cmd, _ = adapter.build_chat_cmd(spec, profile, dispatch, _Res())
    assert "--cache-reuse" not in cli_cmd
    assert "--no-warmup" not in cli_cmd

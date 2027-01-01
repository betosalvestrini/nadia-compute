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
    assert "--cache-prompt" in srv_cmd
    assert srv_cmd[srv_cmd.index("-cram") + 1] == "512"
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


def test_manager_prefer_gpu_vs_cpu_binary_selection(tmp_path: Path) -> None:
    mgr = BackendManager(nadia_home=tmp_path)
    cpu_dir = tmp_path / "bin" / "ik_llama"
    gpu_dir = tmp_path / "bin" / "ik_llama_opencl_adreno"
    cpu_dir.mkdir(parents=True)
    gpu_dir.mkdir(parents=True)
    (cpu_dir / "llama-cli.exe").write_bytes(b"")
    (gpu_dir / "llama-cli.exe").write_bytes(b"")
    mgr.register_binary("ik_llama", str(cpu_dir))

    cpu_bin = mgr.resolve_binary("ik_llama", mode="chat", prefer_gpu=False)
    gpu_bin = mgr.resolve_binary("ik_llama", mode="chat", prefer_gpu=True)
    assert cpu_bin is not None and "ik_llama_opencl_adreno" not in cpu_bin
    assert gpu_bin is not None and "ik_llama_opencl_adreno" in gpu_bin


def test_qnn_chat_template_detection_and_formatting(tmp_path: Path) -> None:
    from nadia_compute import detect_chat_template, format_qnn_messages

    llama_dir = tmp_path / "llama-3.2-3b-qnn"
    llama_dir.mkdir()
    assert detect_chat_template(llama_dir) == "llama3"
    rendered_l = format_qnn_messages([{"role": "user", "content": "Hello"}], template="llama3")
    assert "<|begin_of_text|>" in rendered_l
    assert "<|start_header_id|>assistant<|end_header_id|>" in rendered_l

    phi_dir = tmp_path / "phi-3.5-qnn"
    phi_dir.mkdir()
    assert detect_chat_template(phi_dir) == "phi3"
    rendered_p = format_qnn_messages([{"role": "user", "content": "Hi"}], template="phi3")
    assert "<|user|>\nHi<|end|>" in rendered_p

    qwen_dir = tmp_path / "qwen2.5-1.5b-qnn"
    qwen_dir.mkdir()
    assert detect_chat_template(qwen_dir) == "chatml"
    rendered_q = format_qnn_messages(
        [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}],
        template="chatml",
    )
    assert "<|im_start|>system\nS<|im_end|>" in rendered_q
    assert "<|im_start|>assistant\n" in rendered_q


def test_decoupled_import_without_router_or_memory() -> None:
    import subprocess
    import sys

    code = (
        "import sys; "
        "sys.modules['nadia_router'] = None; "
        "sys.modules['nadia_memory'] = None; "
        "import nadia_compute; "
        "print('OK', nadia_compute.__version__)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_inspect_qnn_model_providers_and_honest_htp_ready(tmp_path: Path) -> None:
    import json
    import sys
    from types import SimpleNamespace
    from unittest.mock import patch

    from nadia_compute import inspect_qnn_model_providers, verify_qnn_htp_ep

    qnn_dir = tmp_path / "m_qnn"
    qnn_dir.mkdir()
    (qnn_dir / "genai_config.json").write_text(
        json.dumps(
            {
                "model": {
                    "decoder": {
                        "session_options": {"provider_options": [{"qnn": {"backend": "htp"}}]},
                        "pipeline": [],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert inspect_qnn_model_providers(qnn_dir) == ["qnn"]

    cpu_dir = tmp_path / "m_cpu"
    cpu_dir.mkdir()
    (cpu_dir / "genai_config.json").write_text(
        json.dumps({"model": {"decoder": {"session_options": {"provider_options": []}}}}),
        encoding="utf-8",
    )
    assert inspect_qnn_model_providers(cpu_dir) == []

    fake_dll = tmp_path / "QnnHtp.dll"
    fake_dll.write_bytes(b"")
    fake_ort = SimpleNamespace(
        __version__="1.0.0",
        get_available_providers=lambda: ["CPUExecutionProvider"],
        get_ep_devices=lambda: [SimpleNamespace(ep_name="CPUExecutionProvider", ep_vendor="MS")],
    )
    fake_qnn = SimpleNamespace(
        get_library_path=lambda: str(tmp_path / "onnxruntime_providers_qnn.dll"),
        get_qnn_htp_path=lambda: str(fake_dll),
        get_ep_name=lambda: "QNNExecutionProvider",
    )
    with patch.dict(sys.modules, {"onnxruntime": fake_ort, "onnxruntime_qnn": fake_qnn}):
        res = verify_qnn_htp_ep()
    assert res["htp_dll_present"] is True
    assert res["htp_ready"] is False


def test_speculation_args_and_slot_save_path() -> None:
    from nadia_compute import SpeculationConfig, build_llama_spec_args

    assert build_llama_spec_args(None) == []
    assert build_llama_spec_args(SpeculationConfig(strategy="none")) == []
    assert build_llama_spec_args(SpeculationConfig(strategy="ngram-cache")) == [
        "--spec-type",
        "ngram-cache",
    ]
    assert build_llama_spec_args(
        SpeculationConfig(strategy="draft-mtp", draft_n_max=4, draft_n_min=1)
    ) == [
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "4",
        "--spec-draft-n-min",
        "1",
    ]
    eagle_args = build_llama_spec_args(
        SpeculationConfig(
            strategy="draft-eagle3",
            draft_model_path=Path("/models/eagle3.gguf"),
            draft_n_max=4,
            draft_p_min=0.5,
        )
    )
    assert "--spec-type" in eagle_args and "draft-eagle3" in eagle_args
    assert "--spec-draft-model" in eagle_args
    assert "--spec-draft-n-max" in eagle_args

    with pytest.raises(ValueError, match="draft_model_path"):
        build_llama_spec_args(SpeculationConfig(strategy="draft-simple"))

    draft_args = build_llama_spec_args(
        SpeculationConfig(
            strategy="draft-simple",
            draft_model_path=Path("/models/draft.gguf"),
            draft_n_max=6,
            draft_p_min=0.4,
        )
    )
    assert "--spec-draft-model" in draft_args
    assert draft_args[draft_args.index("--spec-draft-n-max") + 1] == "6"

    profile = simulate_profile(16, StorageClass.NVME, channels=2, os_name="linux")
    budget = compute_memory_budget(profile)
    dispatch = plan_dispatch(profile, "ik_llama")
    residency = plan_residency(profile, budget, disk_gb=2.0, active_ram_gb=2.5, is_moe=False)
    spec = BackendLaunchSpec(
        model_id="llama-3.2-3b-q4",
        model_path=Path("/models/llama.gguf"),
        ctx_tokens=2048,
        speculation=SpeculationConfig(strategy="ngram-cache"),
        slot_save_path=Path("/tmp/slots"),
    )
    srv_cmd, _ = IkLlamaAdapter().build_server_cmd(spec, profile, dispatch, residency)
    assert "--spec-type" in srv_cmd and "ngram-cache" in srv_cmd
    assert "--slot-save-path" in srv_cmd


def test_ik_llama_moe_hybrid_cpu_moe_and_ubatch() -> None:
    from types import SimpleNamespace

    from nadia_profiler import StorageClass, simulate_profile

    from nadia_compute import BackendLaunchSpec, IkLlamaAdapter

    profile = simulate_profile(16, StorageClass.SATA_SSD, channels=2, os_name="windows")
    adapter = IkLlamaAdapter()
    spec = BackendLaunchSpec(
        model_id="qwen3-30b-a3b-q2",
        model_path=Path("/models/qwen3-30b.gguf"),
        binary_path="llama-server",
        ctx_tokens=2048,
        kv_quant="q8_0",
        is_moe=True,
    )
    dispatch = SimpleNamespace(gpu_layers=99)
    residency = SimpleNamespace(
        use_mlock=False,
        cpu_moe=True,
        n_cpu_moe=None,
        ubatch_size=256,
        moe_cache_mib=1024,
        moe_cache_cpu_share=0.75,
    )
    cmd, _ = adapter.build_server_cmd(spec, profile, dispatch, residency)
    assert "--cpu-moe" in cmd
    assert "-ub" in cmd and "256" in cmd
    assert "--moe-cache-mib" in cmd and "1024" in cmd
    assert "--moe-cache-cpu-share" in cmd and "0.75" in cmd


def test_ik_llama_opencl_moe_omits_moe_cache_mib_keeps_cpu_moe() -> None:
    from types import SimpleNamespace

    profile = simulate_profile(16, StorageClass.SATA_SSD, channels=2, os_name="windows")
    adapter = IkLlamaAdapter()
    dispatch = SimpleNamespace(gpu_layers=99)
    residency = SimpleNamespace(
        use_mlock=False,
        cpu_moe=True,
        n_cpu_moe=None,
        ubatch_size=256,
        moe_cache_mib=1024,
        moe_cache_cpu_share=0.75,
    )

    ocl_spec = BackendLaunchSpec(
        model_id="olmoe-1b-7b-q4",
        model_path=Path("/models/olmoe.gguf"),
        binary_path="C:/x/ik_llama_opencl_adreno/llama-server.exe",
        ctx_tokens=4096,
        kv_quant="f16",
        is_moe=True,
    )
    ocl_cmd, _ = adapter.build_server_cmd(ocl_spec, profile, dispatch, residency)
    assert "--cpu-moe" in ocl_cmd
    assert "--moe-cache-mib" not in ocl_cmd
    assert "--moe-cache-cpu-share" not in ocl_cmd

    vk_spec = BackendLaunchSpec(
        model_id="olmoe-1b-7b-q4",
        model_path=Path("/models/olmoe.gguf"),
        binary_path="C:/x/ik_llama_vulkan/llama-server.exe",
        ctx_tokens=4096,
        kv_quant="q8_0",
        is_moe=True,
    )
    vk_cmd, _ = adapter.build_server_cmd(vk_spec, profile, dispatch, residency)
    assert "--cpu-moe" in vk_cmd
    assert "--moe-cache-mib" in vk_cmd


def test_extract_archive_flat_nested_tarball_and_flat_zip(tmp_path: Path) -> None:
    import io
    import tarfile
    import zipfile

    from nadia_compute.manager import _extract_archive_flat

    # Nested single top-level directory (like llama-b13852-bin-ubuntu-x64.tar.gz)
    tar_path = tmp_path / "llama-b13852-bin-ubuntu-x64.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for name, data in [
            ("llama-b13852/llama-server", b"srv"),
            ("llama-b13852/llama-cli", b"cli"),
            ("llama-b13852/libggml.so.1", b"lib"),
        ]:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(data))

    install_dir = tmp_path / "bin" / "ik_llama"
    install_dir.mkdir(parents=True)
    _extract_archive_flat(tar_path, install_dir)

    assert (install_dir / "llama-server").read_bytes() == b"srv"
    assert (install_dir / "llama-cli").read_bytes() == b"cli"
    assert (install_dir / "libggml.so.1").read_bytes() == b"lib"
    assert not (install_dir / "llama-b13852").exists()
    assert not (install_dir / ".extract_tmp").exists()

    # Flat zip (Windows release style) should still extract directly
    zip_path = tmp_path / "llama-b13852-bin-win-cpu-x64.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("llama-server.exe", b"win-srv")
        zf.writestr("llama-cli.exe", b"win-cli")

    win_dir = tmp_path / "bin" / "ik_llama_win"
    win_dir.mkdir(parents=True)
    _extract_archive_flat(zip_path, win_dir)

    assert (win_dir / "llama-server.exe").read_bytes() == b"win-srv"
    assert (win_dir / "llama-cli.exe").read_bytes() == b"win-cli"
    assert not (win_dir / ".extract_tmp").exists()


def test_linux_vulkan_asset_selection() -> None:
    from nadia_compute.manager import _select_llama_cpp_asset

    assets = [
        {"name": "llama-b13858-bin-ubuntu-x64.tar.gz", "browser_download_url": "https://x/cpu"},
        {
            "name": "llama-b13858-bin-ubuntu-vulkan-x64.tar.gz",
            "browser_download_url": "https://x/vk",
        },
        {
            "name": "llama-b13858-bin-ubuntu-vulkan-arm64.tar.gz",
            "browser_download_url": "https://x/vk-arm",
        },
    ]
    x64_linux = simulate_profile(16, StorageClass.NVME, channels=2, os_name="linux").model_copy(
        update={"arch": "x86_64"}
    )
    chosen_vk = _select_llama_cpp_asset(assets, x64_linux, gpu_variant="vulkan")
    assert chosen_vk is not None
    assert chosen_vk["name"] == "llama-b13858-bin-ubuntu-vulkan-x64.tar.gz"
    chosen_cpu = _select_llama_cpp_asset(assets, x64_linux, gpu_variant="cpu")
    assert chosen_cpu is not None and chosen_cpu["name"] == "llama-b13858-bin-ubuntu-x64.tar.gz"

    arm_linux = x64_linux.model_copy(update={"arch": "aarch64"})
    chosen_arm_vk = _select_llama_cpp_asset(assets, arm_linux, prefer_vulkan=True)
    assert (
        chosen_arm_vk is not None
        and chosen_arm_vk["name"] == "llama-b13858-bin-ubuntu-vulkan-arm64.tar.gz"
    )


def test_cross_vendor_asset_selection_amd_intel_apple_qualcomm_nvidia() -> None:
    from nadia_compute import ACCELERATOR_BACKEND_MATRIX
    from nadia_compute.manager import _select_llama_cpp_asset

    assets = [
        {"name": "cudart-llama-b13858-bin-ubuntu-cuda-12.8-x64.tar.gz"},
        {"name": "llama-b13858-bin-ubuntu-cuda-12.8-x64.tar.gz"},
        {"name": "llama-b13858-bin-ubuntu-sycl-x64.tar.gz"},
        {"name": "llama-b13858-bin-ubuntu-openvino-2026.5.1-x64.tar.gz"},
        {"name": "llama-b13858-bin-linux-arm64-snapdragon.tar.gz"},
        {"name": "llama-b13858-bin-win-rocm-10.0-x64.zip"},
        {"name": "llama-b13858-bin-win-sycl-x64.zip"},
        {"name": "llama-b13858-bin-win-openvino-2026.5.1-x64.zip"},
        {"name": "llama-b13858-bin-macos-arm64.tar.gz"},
    ]
    base = simulate_profile(16, StorageClass.NVME, channels=2, os_name="linux")
    lin_x64 = base.model_copy(update={"os_name": "linux", "arch": "x86_64"})
    lin_arm = base.model_copy(update={"os_name": "linux", "arch": "aarch64"})
    win_x64 = base.model_copy(update={"os_name": "windows", "arch": "AMD64"})
    mac_arm = base.model_copy(update={"os_name": "macos", "arch": "arm64"})

    assert _select_llama_cpp_asset(assets, lin_x64, gpu_variant="cuda")["name"] == (
        "llama-b13858-bin-ubuntu-cuda-12.8-x64.tar.gz"
    )
    assert _select_llama_cpp_asset(assets, lin_x64, gpu_variant="sycl")["name"] == (
        "llama-b13858-bin-ubuntu-sycl-x64.tar.gz"
    )
    assert _select_llama_cpp_asset(assets, lin_x64, gpu_variant="openvino")["name"] == (
        "llama-b13858-bin-ubuntu-openvino-2026.5.1-x64.tar.gz"
    )
    assert _select_llama_cpp_asset(assets, lin_arm, gpu_variant="snapdragon")["name"] == (
        "llama-b13858-bin-linux-arm64-snapdragon.tar.gz"
    )
    assert _select_llama_cpp_asset(assets, win_x64, gpu_variant="rocm")["name"] == (
        "llama-b13858-bin-win-rocm-10.0-x64.zip"
    )
    assert _select_llama_cpp_asset(assets, win_x64, gpu_variant="sycl")["name"] == (
        "llama-b13858-bin-win-sycl-x64.zip"
    )
    assert _select_llama_cpp_asset(assets, win_x64, gpu_variant="openvino")["name"] == (
        "llama-b13858-bin-win-openvino-2026.5.1-x64.zip"
    )
    assert _select_llama_cpp_asset(assets, mac_arm, gpu_variant="metal")["name"] == (
        "llama-b13858-bin-macos-arm64.tar.gz"
    )
    assert set(ACCELERATOR_BACKEND_MATRIX) >= {"amd", "intel", "apple", "qualcomm", "nvidia"}


def test_fastflowlm_adapter_and_registry(tmp_path: Path) -> None:
    from nadia_compute import FastFlowLmAdapter

    adapter = FastFlowLmAdapter()
    assert adapter.name == "flm"
    assert adapter.capabilities.supports_npu_prefill is True
    assert adapter.capabilities.supports_gguf is False

    mgr = BackendManager(nadia_home=tmp_path)
    assert isinstance(mgr.get("flm"), FastFlowLmAdapter)

    profile = simulate_profile(32, StorageClass.NVME, channels=2, os_name="linux")
    budget = compute_memory_budget(profile)
    dispatch = plan_dispatch(profile, "flm")
    residency = plan_residency(profile, budget, disk_gb=2.5, active_ram_gb=3.0, is_moe=False)
    spec = BackendLaunchSpec(
        model_id="qwen3.5:4b",
        model_path=Path("/models/qwen3.5"),
        binary_path="/usr/bin/flm",
        ctx_tokens=4096,
    )
    srv_cmd, srv_env = adapter.build_server_cmd(spec, profile, dispatch, residency, port=8081)
    chat_cmd, chat_env = adapter.build_chat_cmd(spec, profile, dispatch, residency)
    assert srv_cmd == ["/usr/bin/flm", "serve", "qwen3.5:4b", "--port", "8081"]
    assert srv_env == {}
    assert chat_cmd == ["/usr/bin/flm", "run", "qwen3.5:4b"]
    assert chat_env == {}
    with pytest.raises(RuntimeError, match="XDNA 2"):
        adapter.build_commands(profile, tmp_path)


def test_ik_llama_batch_threads_and_lazy_mode_gating() -> None:
    from nadia_compute.adapters import ik_llama as ik_mod

    adapter = IkLlamaAdapter()
    smt_profile = simulate_profile(16, StorageClass.NVME, channels=2, os_name="linux").model_copy(
        update={"physical_cores": 6, "logical_cores": 12}
    )
    budget = compute_memory_budget(smt_profile)
    dispatch = plan_dispatch(smt_profile, "ik_llama")
    residency = plan_residency(smt_profile, budget, disk_gb=2.5, active_ram_gb=3.0, is_moe=False)

    fake_bin = "/fake/llama-server-lazy"
    ik_mod._BINARY_HELP_CACHE[fake_bin] = "--lazy-mode --load-mode"
    try:
        spec = BackendLaunchSpec(
            model_id="gemma-4-e2b",
            model_path=Path("/models/gemma-4-e2b.gguf"),
            binary_path=fake_bin,
            ctx_tokens=4096,
            lazy_ple_tensors=True,
        )
        cmd, _ = adapter.build_server_cmd(spec, smt_profile, dispatch, residency)
        assert cmd[cmd.index("-t") + 1] == "6"
        assert cmd[cmd.index("-tb") + 1] == "12"
        assert cmd[cmd.index("--lazy-mode") + 1] == "on"

        # Explicit threads disables automatic -tb split
        spec_explicit = spec.model_copy(update={"threads": 4})
        cmd_explicit, _ = adapter.build_server_cmd(spec_explicit, smt_profile, dispatch, residency)
        assert cmd_explicit[cmd_explicit.index("-t") + 1] == "4"
        assert "-tb" not in cmd_explicit

        # No SMT (logical == physical) omits -tb
        nosmt_profile = smt_profile.model_copy(update={"logical_cores": 6})
        cmd_nosmt, _ = adapter.build_server_cmd(spec, nosmt_profile, dispatch, residency)
        assert "-tb" not in cmd_nosmt

        # Binary without --lazy-mode omits the flag
        fake_old = "/fake/llama-server-old"
        ik_mod._BINARY_HELP_CACHE[fake_old] = "--mlock"
        try:
            spec_old = spec.model_copy(update={"binary_path": fake_old})
            cmd_old, _ = adapter.build_server_cmd(spec_old, smt_profile, dispatch, residency)
            assert "--lazy-mode" not in cmd_old
        finally:
            ik_mod._BINARY_HELP_CACHE.pop(fake_old, None)
    finally:
        ik_mod._BINARY_HELP_CACHE.pop(fake_bin, None)


def test_ik_llama_load_mode_gating() -> None:
    from nadia_compute.adapters import ik_llama as ik_mod

    adapter = IkLlamaAdapter()
    profile = simulate_profile(16, StorageClass.NVME, channels=2, os_name="windows")
    dispatch = plan_dispatch(profile, "ik_llama")
    budget = compute_memory_budget(profile)
    residency = plan_residency(profile, budget, disk_gb=5.0, active_ram_gb=6.0, is_moe=False)
    res_no_mlock = residency.model_copy(update={"use_mlock": False})
    res_mlock = residency.model_copy(update={"use_mlock": True})

    fake_new = "/fake/llama-server-lm"
    fake_old = "/fake/llama-server-nolm"
    ik_mod._BINARY_HELP_CACHE[fake_new] = "--load-mode --lazy-mode"
    ik_mod._BINARY_HELP_CACHE[fake_old] = "--mlock"
    try:
        spec_none = BackendLaunchSpec(
            model_id="ajax-9b-q4",
            model_path=Path("/models/ajax.gguf"),
            binary_path=fake_new,
            ctx_tokens=4096,
            load_mode="none",
        )
        cmd_new, _ = adapter.build_server_cmd(spec_none, profile, dispatch, res_no_mlock)
        assert cmd_new[cmd_new.index("--load-mode") + 1] == "none"

        # Older binary without --load-mode omits the flag
        cmd_old, _ = adapter.build_server_cmd(
            spec_none.model_copy(update={"binary_path": fake_old}),
            profile,
            dispatch,
            res_no_mlock,
        )
        assert "--load-mode" not in cmd_old

        # use_mlock=True wins over spec.load_mode
        cmd_mlock, _ = adapter.build_server_cmd(spec_none, profile, dispatch, res_mlock)
        assert cmd_mlock[cmd_mlock.index("--load-mode") + 1] == "mmap+mlock"
    finally:
        ik_mod._BINARY_HELP_CACHE.pop(fake_new, None)
        ik_mod._BINARY_HELP_CACHE.pop(fake_old, None)

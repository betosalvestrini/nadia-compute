"""N.A.D.I.A. Layer 3 (Services 1 & 3): Compute Adapters & Speculation Contracts."""

from nadia_compute.adapters.base import (
    BackendAdapter,
    BackendCapabilities,
    BackendLaunchSpec,
    BackendStatus,
)
from nadia_compute.adapters.bitnet import BitNetAdapter
from nadia_compute.adapters.flm import FastFlowLmAdapter
from nadia_compute.adapters.ik_llama import IkLlamaAdapter
from nadia_compute.adapters.openset import BeeBitAdapter, OpensetAdapter
from nadia_compute.adapters.qnn import (
    QnnNpuAdapter,
    clear_qnn_cache,
    detect_chat_template,
    format_qnn_messages,
    inspect_qnn_model_providers,
    is_qnn_runtime_ready,
    run_qnn_prompt,
    stream_qnn_prompt,
    verify_qnn_htp_ep,
)
from nadia_compute.manager import ACCELERATOR_BACKEND_MATRIX, BackendManager
from nadia_compute.speculation import (
    SpeculationConfig,
    SpeculationEngine,
    TransactionalKvCheckpoint,
    build_llama_spec_args,
)

__version__ = "0.5.6"

__all__ = [
    "ACCELERATOR_BACKEND_MATRIX",
    "BackendAdapter",
    "BackendCapabilities",
    "BackendLaunchSpec",
    "BackendManager",
    "BackendStatus",
    "BeeBitAdapter",
    "BitNetAdapter",
    "FastFlowLmAdapter",
    "IkLlamaAdapter",
    "OpensetAdapter",
    "QnnNpuAdapter",
    "SpeculationConfig",
    "SpeculationEngine",
    "TransactionalKvCheckpoint",
    "build_llama_spec_args",
    "clear_qnn_cache",
    "detect_chat_template",
    "format_qnn_messages",
    "inspect_qnn_model_providers",
    "is_qnn_runtime_ready",
    "run_qnn_prompt",
    "stream_qnn_prompt",
    "verify_qnn_htp_ep",
]

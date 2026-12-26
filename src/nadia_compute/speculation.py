"""Backend-local speculative decoding and transactional KV checkpoint contracts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

SpecStrategy = Literal[
    "none",
    "draft-simple",
    "draft-eagle3",
    "ngram-cache",
    "ngram-mod",
    "ngram-simple",
    "ngram-map-k",
    "ngram-map-k4v",
    "draft-mtp",
]


@dataclass(frozen=True)
class SpeculationConfig:
    """Speculative decoding config kept backend-local to avoid cross-process KV copies."""

    strategy: SpecStrategy = "none"
    draft_model_id: str | None = None
    draft_model_path: Path | None = None
    draft_n_max: int = 8
    draft_n_min: int = 1
    draft_p_min: float = 0.5
    draft_kv_quant: str = "q8_0"
    draft_gpu_layers: int = 0
    use_mtp_head: bool = False
    draft_tokens: int = 4
    transactional_kv_scratchpad: bool = True


@dataclass(frozen=True)
class TransactionalKvCheckpoint:
    checkpoint_id: str
    sequence_id: str
    committed_pos: int
    draft_tokens: int = 0


def build_llama_spec_args(config: SpeculationConfig | None) -> list[str]:
    """Translate a SpeculationConfig into llama-server b13721+ CLI flags."""
    if config is None or config.strategy == "none":
        if config is not None and config.use_mtp_head:
            return [
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                str(config.draft_n_max),
                "--spec-draft-n-min",
                str(config.draft_n_min),
            ]
        return []

    if config.strategy == "draft-simple":
        if config.draft_model_path is None:
            raise ValueError("strategy='draft-simple' requires draft_model_path to be set.")
        return [
            "--spec-type",
            "draft-simple",
            "--spec-draft-model",
            str(config.draft_model_path),
            "--spec-draft-n-max",
            str(config.draft_n_max),
            "--spec-draft-n-min",
            str(config.draft_n_min),
            "--spec-draft-p-min",
            str(config.draft_p_min),
            "--spec-draft-type-k",
            config.draft_kv_quant,
            "--spec-draft-type-v",
            config.draft_kv_quant,
            "--spec-draft-ngl",
            str(config.draft_gpu_layers),
        ]

    if config.strategy == "draft-eagle3":
        if config.draft_model_path is None:
            raise ValueError("strategy='draft-eagle3' requires draft_model_path to be set.")
        return [
            "--spec-type",
            "draft-eagle3",
            "--spec-draft-model",
            str(config.draft_model_path),
            "--spec-draft-n-max",
            str(config.draft_n_max),
            "--spec-draft-p-min",
            str(config.draft_p_min),
            "--spec-draft-ngl",
            str(config.draft_gpu_layers),
        ]

    if config.strategy == "draft-mtp":
        return [
            "--spec-type",
            "draft-mtp",
            "--spec-draft-n-max",
            str(config.draft_n_max),
            "--spec-draft-n-min",
            str(config.draft_n_min),
        ]

    if config.strategy in {
        "ngram-cache",
        "ngram-mod",
        "ngram-simple",
        "ngram-map-k",
        "ngram-map-k4v",
    }:
        return ["--spec-type", config.strategy]

    raise ValueError(f"Unsupported speculation strategy: {config.strategy}")


class SpeculationEngine(Protocol):
    """Kept backend-local to avoid copying KV tensors across process boundaries."""

    def configure(self, config: SpeculationConfig) -> dict[str, str]: ...

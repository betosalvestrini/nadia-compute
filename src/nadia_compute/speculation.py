"""Backend-local speculative decoding and transactional KV checkpoint contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class SpeculationConfig:
    draft_model_id: str | None = None
    use_mtp_head: bool = False
    draft_tokens: int = 4
    transactional_kv_scratchpad: bool = True


@dataclass(frozen=True)
class TransactionalKvCheckpoint:
    checkpoint_id: str
    sequence_id: str
    committed_pos: int
    draft_tokens: int = 0


class SpeculationEngine(Protocol):
    """Kept backend-local to avoid copying KV tensors across process boundaries."""

    def configure(self, config: SpeculationConfig) -> dict[str, str]: ...

"""Measured safe-stage costs used by the formal D2D clock."""

from dataclasses import dataclass


@dataclass(frozen=True)
class StageCost:
    stage_id: int
    name: str
    forward_cycles: float
    backward_cycles: float
    activation_bytes: float
    gradient_bytes: float
    parameter_bytes: float
    buffer_bytes: float = 0.0

"""Causal context for independently scored utterances in segmented conversations."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Sequence

import torch


@dataclass(frozen=True)
class Turn:
    """Opaque grouping IDs and time boundaries in seconds. No targets or text."""
    session: int
    dialogue: str
    speaker: str
    start: float
    end: float

    def __post_init__(self):
        if (not self.dialogue or not self.speaker or self.session is None
                or not math.isfinite(self.start) or not math.isfinite(self.end)
                or not 0 <= self.start < self.end):
            raise ValueError("missing group or invalid utterance interval")


@torch.no_grad()
def context_scores(logits: torch.Tensor, turns: Sequence[Turn], *, same_speaker: bool,
                   half_life_s: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Add log prior evidence and return the number of available turns per row.

    Only independent predictions completed by the target's start are used.
    Maintain one exponentially decayed probability sum per group. A single
    uniform pseudo-observation stabilizes the prior when context is sparse.
    Output order matches the input even when the input is unsorted.
    """
    if (logits.ndim != 2 or len(turns) != len(logits) or not turns or logits.size(1) < 2
            or not logits.is_floating_point() or not torch.isfinite(logits).all()
            or not math.isfinite(half_life_s) or half_life_s <= 0):
        raise ValueError("invalid scores, alignment or half-life")
    groups = defaultdict(list)
    for i, turn in enumerate(turns):
        groups[turn.session, turn.dialogue, turn.speaker if same_speaker else None].append(i)
    raw = logits.double().softmax(dim=-1)
    output = logits.clone()
    counts = torch.zeros(len(turns), dtype=torch.long)
    for ids in groups.values():
        endings = sorted(ids, key=lambda j: turns[j].end)
        evidence = raw.new_zeros(logits.size(1))
        previous = 0.
        cursor = 0
        for i in sorted(ids, key=lambda j: turns[j].start):
            start = turns[i].start
            while cursor < len(endings) and turns[endings[cursor]].end <= start:
                j = endings[cursor]
                evidence *= 2. ** ((previous - turns[j].end) / half_life_s)
                evidence.add_(raw[j])
                previous = turns[j].end
                cursor += 1
            counts[i] = cursor
            if cursor:
                # Center against a uniform prior. Normalization is class-independent.
                decay = 2. ** ((previous - start) / half_life_s)
                output[i] += torch.log1p(logits.size(1) * decay * evidence).to(output.dtype)
    return output, counts

"""Group-wise temperature calibration and conservative disagreement handling."""
from __future__ import annotations

import math
import torch

RULES = ("entropy", "temperature", "quality", "guard")
# Keep the original selection grid fixed. The optional correction requires
# a training histogram that is not part of the calibration holdout.
INFERENCE_RULES = (*RULES, "training_prior")


@torch.no_grad()
def fit_calibration(scores, labels):
    """Fit each slot separately on labeled calibration data, never on test rows.

    Inverse temperature minimizes class-balanced validation NLL. The objective
    is convex in inverse temperature, so its derivative locates the optimum.
    """
    if (scores.ndim != 3 or scores.size(2) < 2 or scores.size(1) < 1 or labels.shape != scores.shape[:1]
            or labels.dtype != torch.long or not torch.isfinite(scores).all() or (labels < 0).any()
            or (labels >= scores.size(2)).any()):
        raise ValueError("invalid calibration tensors")
    n, slots, classes = scores.shape
    counts = torch.bincount(labels, minlength=classes)
    if len(counts) != classes or not counts.all():
        raise ValueError("calibration requires all classes")
    x = scores.double()
    y = labels[:, None, None].expand(n, slots, 1)
    true_score = x.gather(-1, y).squeeze(-1)
    weights = 1. / (counts[labels, None].double() * classes)
    lo, hi = x.new_full((slots,), .05), x.new_full((slots,), 4.)
    for _ in range(32):
        beta = (lo + hi) / 2
        probs = (x * beta[:, None]).softmax(-1)
        derivative = (weights * ((probs * x).sum(-1) - true_score)).sum(0)
        lo, hi = torch.where(derivative < 0, beta, lo), torch.where(derivative < 0, hi, beta)
    beta = (lo + hi) / 2
    losses = -(x * beta[:, None]).log_softmax(-1).gather(-1, y).squeeze(-1)
    skill = (1 - (weights * losses).sum(0) / math.log(classes)).clamp(0., 1.)
    return dict(beta=beta.tolist(), skill=skill.tolist())


def disagreement_mask(scores, present, skill):
    """Return the weaker dissenting slot when both stronger slots agree."""
    if scores.size(1) != 3:
        raise ValueError("the disagreement guard requires three groups")
    top = scores.argmax(-1)
    a, b = top.roll(1, 1), top.roll(-1, 1)
    weaker = (skill < skill.roll(1)) & (skill < skill.roll(-1))
    return present.all(1, keepdim=True) & weaker & (a == b) & (top != a)


def fuse(scores, present, rule, calibration=None):
    """Fuse raw [example, predicted group, class] logits without using labels."""
    if (scores.ndim != 3 or scores.size(2) < 2 or not scores.is_floating_point()
            or present.shape != scores.shape[:2] or present.dtype != torch.bool
            or not present.any(1).all() or rule not in INFERENCE_RULES):
        raise ValueError("invalid fusion rule, logits or presence mask")
    scores = scores.masked_fill(~present.unsqueeze(-1), 0.)
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite scores in a present group")
    if rule == "entropy":
        logp = scores.log_softmax(-1)
        entropy = -(logp.exp() * logp).sum(-1) / math.log(scores.size(-1))
        w = present * (2 - entropy).clamp(1., 2.)
        return (scores * (w / w.norm(dim=1, keepdim=True)).unsqueeze(-1)).sum(1)
    if not isinstance(calibration, dict) or not {"beta", "skill"} <= calibration.keys():
        raise ValueError("missing group calibration")
    beta, skill = (scores.new_tensor(calibration[k]) for k in ("beta", "skill"))
    if (beta.shape != scores.shape[1:2] or skill.shape != beta.shape or not torch.isfinite(beta).all()
            or not torch.isfinite(skill).all() or (beta <= 0).any() or (skill < 0).any() or (skill > 1).any()):
        raise ValueError("invalid group calibration")
    w = present * beta
    if rule in ("quality", "guard"):
        w = w * skill.clamp_min(.02).sqrt()
    if rule == "guard":
        veto = disagreement_mask(scores, present, skill)
        w = torch.where(veto, .25 * w, w)
    fused = (scores * w.unsqueeze(-1)).sum(1)
    if rule == "training_prior":
        counts = scores.new_tensor(calibration.get("training_class_counts", []))
        if (counts.shape != scores.shape[2:] or not torch.isfinite(counts.sum())
                or (counts <= 0).any()):
            raise ValueError("expected positive training class counts in classifier order")
        fused = fused + (counts / counts.sum()).log()
    return fused

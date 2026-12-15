"""Regularized, single-utterance correction of a temperature-scaled score sum."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import torch

from msl.split_learning.reliability import fit_calibration

FORMS = ("temperature", "diagonal", "matrix", "lengths")


def _validate(x):
    if (x.ndim != 3 or not x.shape[0] or not x.shape[1] or x.shape[2] < 2
            or not x.is_floating_point() or not torch.isfinite(x).all()):
        raise ValueError("expected finite, aligned sample by group by class scores")


def _log_lengths(x, lengths):
    if (not torch.is_tensor(lengths) or lengths.shape != x.shape[:2] or
            lengths.dtype not in (torch.int32, torch.int64) or (lengths < 1).any()):
        raise ValueError("expected positive integer sequence lengths aligned with groups")
    return lengths.to(device=x.device, dtype=x.dtype).log()


def _features(x, params, lengths):
    scale = x.new_tensor(params["beta"])
    if scale.shape != (x.size(1),) or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("invalid inverse temperatures")
    centered = (x - x.mean(-1, keepdim=True)) * scale[None, :, None]
    design = centered.flatten(1)
    if params["form"] == "lengths":
        mu, sd = (x.new_tensor(params[k]) for k in ("length_mean", "length_scale"))
        if (mu.shape != scale.shape or sd.shape != scale.shape or (sd <= 0).any()
                or not torch.isfinite(mu).all() or not torch.isfinite(sd).all()):
            raise ValueError("invalid length scaling")
        z = (_log_lengths(x, lengths) - mu) / sd
        design = torch.cat((design, z), 1)
    return centered.sum(1), design


@torch.no_grad()
def fit_correction(scores, labels, form="matrix", *, penalty=.1, lengths=None):
    """Fit an additive correction with a balanced log loss on the calibration partition.

    The all-zero correction recovers the original temperature sum up to a
    sample-specific scalar. Each class has the same total weight even when
    the same validation labels occur once for each training seed.
    """
    _validate(scores)
    if form not in FORMS or not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("invalid correction family or regularization")
    x, y = scores.cpu().double(), labels.cpu()
    if y.dtype != torch.int64:
        raise ValueError("expected integer calibration labels")
    base = fit_calibration(x, y)
    params = dict(form=form, beta=base["beta"], classes=x.size(-1))
    if form == "temperature":
        return params
    if form == "lengths":
        z = _log_lengths(x, lengths)
        scale = z.std(0, unbiased=False)
        params.update(length_mean=z.mean(0).tolist(),
                      length_scale=scale.masked_fill(scale < 1.e-8, 1.).tolist())
    ref, design = _features(x, params, lengths)
    features = torch.cat([design, torch.ones_like(design[:, :1])], dim=1).numpy()
    target = y.numpy()
    classes = x.size(-1)
    weights = 1. / (classes * np.bincount(target)[target])
    intercept = ref.numpy()
    free = np.ones((features.shape[1], classes), dtype=bool)
    bounds = None
    if form == "diagonal":
        free[:-1] = np.tile(np.eye(classes, dtype=bool), (x.size(1), 1))
        # Nonnegative total slope for each group and class.
        bounds = [(-1., None)] * design.size(1) + [(None, None)] * classes

    def objective(delta):
        matrix = np.zeros(free.shape)
        matrix[free] = delta
        scores = intercept + features @ matrix
        logp = scores - logsumexp(scores, axis=1, keepdims=True)
        loss = -(logp[np.arange(len(target)), target] @ weights) + .5 * penalty * (delta @ delta)
        err = np.exp(logp)
        err[np.arange(len(target)), target] -= 1.
        grad = (features.T @ (err * weights[:, None]))[free] + penalty * delta
        return loss, grad

    result = minimize(objective, np.zeros(free.sum()), method="L-BFGS-B", jac=True, bounds=bounds,
                      options=dict(ftol=1.e-12, gtol=1.e-8, maxiter=250))
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"calibration failed: {result.message}")
    matrix = np.zeros(free.shape)
    matrix[free] = result.x
    return dict(params, correction=matrix[:-1].tolist(), bias=matrix[-1].tolist(), penalty=penalty)


def calibrated_logits(scores, params, *, lengths=None, train_counts=None, prior_power=0.):
    """Predict from complete group scores only. No batch, dialogue or test-label statistics."""
    _validate(scores)
    if (params["form"] not in FORMS or params["classes"] != scores.size(-1)
            or not math.isfinite(prior_power)):
        raise ValueError("incompatible calibration")
    base, features = _features(scores, params, lengths)
    if params["form"] == "temperature":
        # Retain the prior experiment's native arithmetic for an exact replay.
        base = (scores * scores.new_tensor(params["beta"])[None, :, None]).sum(1)
    else:
        weights, bias = (scores.new_tensor(params[k]) for k in ("correction", "bias"))
        if (weights.shape != (features.size(1), base.size(1)) or bias.shape != (base.size(1),)
                or not torch.isfinite(weights).all() or not torch.isfinite(bias).all()):
            raise ValueError("invalid correction")
        base = base + features @ weights + bias
    if prior_power:
        if train_counts is None:
            raise ValueError("training counts required")
        counts = torch.as_tensor(train_counts, dtype=scores.dtype, device=scores.device)
        if (counts.shape != (scores.size(-1),) or not torch.isfinite(counts.sum()) or (counts <= 0).any()):
            raise ValueError("invalid training counts")
        base = base + prior_power * (counts / counts.sum()).log()
    return base

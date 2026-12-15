"""Aggregate per-group calibration and leave-one-group-out diagnostics on CPU."""
from __future__ import annotations

import torch


def _macro_f1(pred, labels, classes):
    table = torch.bincount(labels * classes + pred, minlength=classes**2).view(classes, classes)
    total = table.sum(0) + table.sum(1)
    # Match sklearn's default macro average over classes observed in either vector.
    seen = total > 0
    return float((2 * table.diag()[seen].double() / total[seen]).mean())


def _ece10(confidence, correct):
    """Ten equal-width top-label bins, each right-closed."""
    bins = torch.bucketize(confidence, torch.arange(1, 10, dtype=torch.double) / 10)
    gaps = torch.bincount(bins, weights=confidence - correct.double(), minlength=10)
    return float(gaps.abs().sum() / len(correct))


@torch.no_grad()
def diagnostics(scores, labels, names, fuse):
    """Return one aggregate row per group, in the supplied column order.

    scores holds raw [sample, group, class] logits. fuse(scores, present)
    takes a boolean [sample, group] mask and returns [sample, class] scores.
    Corrected and harmed count changes when adding the group back. Conflict
    compares that group alone with the prediction from the remaining groups.
    High confidence means a top class probability of at least 0.8.
    """
    scores, labels = torch.as_tensor(scores), torch.as_tensor(labels)
    if scores.device.type != "cpu" or labels.device.type != "cpu":
        raise ValueError("diagnostics require CPU inputs")
    if scores.ndim != 3 or not scores.is_floating_point() or not torch.isfinite(scores).all():
        raise ValueError("expected finite floating-point logits [N, K, C]")
    n, groups, classes = scores.shape
    if not n or min(groups, classes) < 2:
        raise ValueError("need samples, at least two groups and at least two classes")
    if (len(names) != groups or not all(isinstance(s, str) and s for s in names)
            or len(set(names)) != groups):
        raise ValueError("expected one distinct name per group")
    if (labels.shape != (n,) or labels.dtype == torch.bool or labels.is_floating_point()
            or labels.is_complex() or (labels < 0).any() or (labels >= classes).any()):
        raise ValueError("expected one valid integer label per sample")
    labels = labels.long()

    def predict(exclude=None):
        present = torch.ones(n, groups, dtype=torch.bool)
        if exclude is not None:
            present[:, exclude] = False
        output = fuse(scores, present)
        if (output.shape != (n, classes) or output.device.type != "cpu"
                or not torch.isfinite(output).all()):
            raise ValueError("fusion must return finite CPU scores [N, C]")
        return output.argmax(-1)

    full = predict()
    correct = full == labels
    accuracy = float(correct.double().mean())
    macro = _macro_f1(full, labels, classes)
    rows = []
    for i, name in enumerate(names):
        logp = scores[:, i].double().log_softmax(-1)
        single = logp.argmax(-1)
        confidence = logp.amax(-1).exp()
        high = confidence >= .8
        high_count = int(high.sum())
        high_errors = int((high & (single != labels)).sum())
        masked = predict(i)
        conflict = single != masked
        masked_correct = masked == labels
        fixed, broken = correct & ~masked_correct, ~correct & masked_correct
        net = int(fixed.sum() - broken.sum())
        rows.append(dict(
            group=name, samples=n, single_accuracy=float((single == labels).double().mean()),
            single_nll=float(torch.nn.functional.nll_loss(logp, labels)),
            mean_confidence=float(confidence.mean()), ece10=_ece10(confidence, single == labels),
            full_accuracy=accuracy, full_macro_f1=macro,
            masked_accuracy=float(masked_correct.double().mean()),
            masked_macro_f1=_macro_f1(masked, labels, classes),
            corrected=int(fixed.sum()), harmed=int(broken.sum()), net=net, delta_pp=100 * net / n,
            high_conf_count=high_count, high_conf_errors=high_errors,
            high_conf_error_rate=high_errors / high_count if high_count else None,
            conflict_count=int(conflict.sum()), conflict_corrected=int((conflict & fixed).sum()),
            conflict_harmed=int((conflict & broken).sum())))
    return rows

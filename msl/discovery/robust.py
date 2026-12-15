"""Label-conditioned fingerprints for clients with incomplete class support.

Only the client computes window features. The server receives a fixed-width table
of label counts and centroids, never modality names, channel counts or samples.
The label vocabulary must agree across clients.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.sparse.csgraph import csgraph_from_dense, shortest_path
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

from msl.protocol import Q_MAX


FEATURES = 18
UNASSIGNED = -1


@dataclass(frozen=True)
class ActivitySignature:
    counts: np.ndarray
    centroids: np.ndarray

    @property
    def nbytes(self) -> int:
        """Dense payload, excluding IDs and transport headers."""
        return self.counts.nbytes + self.centroids.nbytes


@torch.no_grad()
def window_features(samples: torch.Tensor) -> np.ndarray:
    """Extract a channel-permutation-invariant vector per [channel, time] window."""
    if samples.ndim != 3 or samples.size(1) < 1 or samples.size(2) < 4:
        raise ValueError("expected sensor windows [batch, channels, time>=4]")
    result = np.empty((len(samples), FEATURES), dtype=np.float32)
    for start in range(0, len(samples), 256):
        x = samples[start:start+256].float()
        if not torch.isfinite(x).all():
            raise ValueError("sensor windows contain NaN or Inf")
        # Suppress drift and constant offsets before measuring fluctuations.
        change = x.diff(n=2, dim=-1)
        change -= change.mean(dim=-1, keepdim=True)
        norm = change.square().sum(-1).clamp_min(1e-12).sqrt()
        log_rms = (norm / change.size(-1)**0.5).log()
        normalized = change / norm.unsqueeze(-1)
        if x.size(1) > 1:
            i, j = torch.triu_indices(x.size(1), x.size(1), 1, device=x.device)
            corr = (normalized @ normalized.transpose(1, 2))[:, i, j].abs()
        else:
            corr = torch.zeros_like(log_rms)
        q = torch.linspace(0, 1, FEATURES // 2, device=x.device)
        features = torch.cat([torch.quantile(v, q, dim=1).T for v in (log_rms, corr)], dim=1)
        result[start:start+len(x)] = features.cpu().numpy()
    return result


def activity_signature(features: np.ndarray, labels: np.ndarray, num_classes: int) -> ActivitySignature:
    """Compute dense class means. Counts mask absent activities during matching."""
    x, y = np.asarray(features), np.asarray(labels)
    if num_classes <= 0 or x.shape != (y.size, FEATURES) or not np.isfinite(x).all():
        raise ValueError("invalid activity feature matrix or class count")
    if y.ndim != 1 or not np.issubdtype(y.dtype, np.integer) or (y < 0).any() or (y >= num_classes).any():
        raise ValueError("labels must be integer activity indices in the declared vocabulary")
    counts = np.bincount(y, minlength=num_classes).astype(np.int64)
    sums = np.zeros((num_classes, FEATURES), dtype=np.float64)
    np.add.at(sums, y, x)
    return ActivitySignature(counts, (sums / counts.clip(min=1)[:, None]).astype(np.float32))


def _graph_distances(centroids: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Compare shared activities and bridge missing overlaps by shortest paths."""
    pooled = (centroids * counts[..., None]).sum(axis=0) / counts.sum(axis=0).clip(min=1)[:, None]
    radii = np.linalg.norm(centroids - pooled, axis=-1)
    n = len(counts)
    edges = np.full((n, n), np.inf)
    for i in range(n):
        # Normalize within each activity, so its units and spread do not dominate.
        separation = np.linalg.norm(centroids - centroids[i], axis=-1)
        relative = separation / np.maximum(radii + radii[i], 1e-6)
        weights = np.minimum(counts, counts[i])
        np.divide((relative * weights).sum(axis=1), weights.sum(axis=1),
                  where=weights.sum(axis=1) > 0, out=edges[i])
    # Preserve real zero-distance edges between identical signatures.
    graph = csgraph_from_dense(edges, null_value=np.inf)
    distances = shortest_path(graph, directed=False)
    if not np.isfinite(distances).all():
        raise ValueError("disconnected activity overlap graph, insufficient evidence for grouping")
    return (distances + distances.T) / 2


def group_signatures(signatures: Sequence[ActivitySignature], q_max: int = Q_MAX) -> np.ndarray:
    """Infer groups by average linkage and silhouette, marking empty clients -1.

    At least three nonempty clients are required to estimate K by silhouette.
    A disconnected graph cannot support a comparison and fails explicitly.
    """
    if not len(signatures) or q_max < 2:
        raise ValueError("expected client signatures and q_max >= 2")
    counts = np.stack([s.counts for s in signatures])
    centroids = np.stack([s.centroids for s in signatures]).astype(np.float64)
    if (counts.ndim != 2 or not np.issubdtype(counts.dtype, np.integer) or (counts < 0).any()
            or centroids.shape != (*counts.shape, FEATURES) or not np.isfinite(centroids).all()):
        raise ValueError("invalid activity counts or centroids")
    active = counts.sum(axis=1) > 0
    if active.sum() < 3:
        raise ValueError("at least three nonempty clients required for silhouette")
    distances = _graph_distances(centroids[active], counts[active])
    if not np.any(distances):
        raise ValueError("all active clients have indistinguishable signatures")
    tree = linkage(squareform(distances), method="average")
    ks = range(2, min(q_max + 1, len(distances)))
    candidates = cut_tree(tree, n_clusters=ks).T
    scores = [silhouette_score(distances, labels, metric="precomputed") for labels in candidates]
    groups = np.full(len(signatures), UNASSIGNED, dtype=np.int64)
    groups[active] = candidates[np.argmax(scores)]
    return groups


@torch.no_grad()
def sequence_features(samples: torch.Tensor, lengths: torch.Tensor) -> np.ndarray:
    """Summarize [utterance, time, feature] sequences, excluding padding.

    Each utterance contributes nine quantiles of the per-feature RMS temporal
    difference and nine quantiles of adjacent frame cosine similarity. Neither
    the shape nor a length statistic is appended to this representation.
    """
    if samples.ndim != 3 or samples.shape[2] == 0 or lengths.shape != (len(samples),):
        raise ValueError("expected [utterances, time, features] and one length per utterance")
    if lengths.dtype not in (torch.int32, torch.int64) or (lengths < 2).any() or (lengths > samples.shape[1]).any():
        raise ValueError("sequence lengths must be integers in [2, padded time]")
    result = np.empty((len(samples), FEATURES), dtype=np.float32)
    q = torch.linspace(0, 1, FEATURES // 2, device=samples.device)
    for start in range(0, len(samples), 64):
        size = lengths[start:start+64].to(samples.device)
        x = samples[start:start+64].float()
        valid = torch.arange(x.shape[1], device=x.device)[None, :] < size[:, None]
        x = x.masked_fill(~valid[..., None], 0.)
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite feature in a valid sequence")
        pairs = valid[:, 1:]
        diff = x.diff(dim=1).masked_fill_(~pairs[..., None], 0.)
        rms = (diff.square().sum(1) / (size - 1)[:, None]).sqrt()
        similarity = torch.nn.functional.cosine_similarity(x[:, :-1], x[:, 1:], dim=-1)
        quantiles = torch.cat((torch.quantile(rms, q, dim=1),
                               torch.nanquantile(similarity.masked_fill(~pairs, torch.nan), q, dim=1)))
        result[start:start+len(x)] = quantiles.T.cpu().numpy()
    return result


def discover_sensor_groups(clients: Sequence[dict], num_classes: int) -> dict[str, int]:
    """Group training clients. Use one common representation throughout a cohort."""
    ids = [str(c["client_id"]) for c in clients]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate client IDs")
    if len({c.get("sequence_lengths") is not None for c in clients}) > 1:
        raise ValueError("inconsistent length metadata across clients")
    signatures = []
    for client in clients:
        lengths = client.get("sequence_lengths")
        features = (window_features(client["samples"]) if lengths is None else
                    sequence_features(client["samples"], lengths))
        signatures.append(activity_signature(features, client["labels"].cpu().numpy(), num_classes))
    return dict(zip(ids, map(int, group_signatures(signatures))))

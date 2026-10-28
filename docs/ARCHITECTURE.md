# Formal experiment architecture

`FORMAL_PROTOCOL.md` defines the experiment.  This document maps that frozen
protocol to code ownership; it does not introduce an alternative algorithm.

## Artifact boundary

```text
data/raw/ ── prepare_data ──> <run>/source_build/runs/scheduling/
                                  │
                                  ├─ discovery: pretraining, fingerprints, clusters
                                  ├─ profiles: Client/Server/HDC v2 manifest
                                  ├─ metrics: six SL + LB + HDC CSVs
                                  └─ timing: four policy timed CSVs
```

Each run is rooted at a newly created `runs/<run-id>/`.  Its manifest snapshots
the protocol, configuration, commit, commands, and statuses.  A downstream
stage rejects missing or foreign upstream artifacts.  `local/` is deliberately
not part of this graph.

## Source modules

| Module | Frozen responsibility |
| --- | --- |
| `msl.data` | Four raw-data loaders and fixed holdout/client partition construction. |
| `msl.discovery` | Client encoder pretraining, modality fingerprints, and ISODATA/KMeans/GMM discovery. |
| `msl.train` | Clustered and Random SL, D reference initialization, aggregation, fusion, complete-pair evaluation, and metric CSV validation. |
| `msl.hdc` | Static HDC encoder and its real server-side training/update path. |
| `msl.d2d` | Profile provenance, PHY/event clock, owner-helper suffix protocol, and CSV-native timed-curve joining. |
| `msl.workflows` | Small units invoked by the formal orchestrator; legacy units are marked in their module documentation. |
| `msl.results` | Archived JSON/XLSX exporters only; not a formal publication dependency. |

## Formal execution order

1. `data`: prepare each dataset inside the new run root.
2. `discovery`: pretrain, fingerprint, and cache each permitted cluster method.
3. `profiles`: generate the all-dataset v2 Client/Server/HDC manifest.
4. `sl`: generate 4 × 6 × 3 real main-SL CSVs.
5. `baselines`: generate LB and HDC CSVs under the same ISODATA organization.
6. `timing`: consume only this run's ISODATA/LB/HDC CSVs and approved Profile
   manifest to generate the four timed strategies.
7. `audit` and `plots`: validate CSV completeness, aggregate seeds, and render
   figures.

## Compatibility boundary

Old JSON scheduling, centralized reference, quality-target, and JSON D2D
reporting code is deliberately retained behind explicit legacy commands because
it has unique historical regression coverage.  It is not imported by the fresh
formal orchestration path and is forbidden as a fallback for missing formal
inputs.  Removing it safely requires separately retiring its tests and old
artifact-reproduction promise; that is outside normal paper runs.

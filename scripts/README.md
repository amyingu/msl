# Command-line entrypoints

The repository uses a small number of stable public commands.  New paper
experiments should normally call only the first command below.

## Formal reproduction

| Command | Responsibility |
| --- | --- |
| `run_reproduction.py` | Restart-safe orchestrator for a fresh, isolated run root. |
| `prepare_data.py` | Frozen holdouts and client partitions from `data/raw/`. |
| `run_formal.py` | One main-SL CSV (ISODATA, KMeans, GMM+BIC, or Random). |
| `run_formal_baseline.py` | One LB or HDC CSV. |
| `run_d2d_profile_batch.py` | Traceable Client/Server/HDC v2 Profile manifest. |
| `run_formal_d2d_timing.py` | CSV-native four-policy D2D timing output. |
| `check_formal_results.py` | Strict main-SL CSV validation. |
| `summarize_formal_results.py` | Cross-seed summary and figures. |

The orchestrator is the only command that wires stages together.  It records
every delegated command below `runs/<run-id>/logs/`, refuses non-run roots, and
never reads historical snapshots or JSON learning curves.

## Development-only checks

`diagnose_d2d_offload_equivalence.py`, `diagnose_d2d_protocol_trace.py`,
`diagnose_equivalent_partition_fairness.py`, and
`validate_d2d_timed_csv.py` are narrowly scoped diagnostics.  They must write
outside a formal run root unless they are being used by an explicit test.

## Historical compatibility only

`run_scheduling.py` and `run_d2d.py` reproduce pre-freeze JSON workflows.
Both require `--legacy-json-workflow`; they cannot publish formal paper CSVs
and are never called by `run_reproduction.py`.

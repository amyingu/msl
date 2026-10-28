# Command-line entrypoints

The repository uses a small number of stable public commands.  New paper
experiments should normally call only the first command below.

## Formal reproduction

| Command | Responsibility |
| --- | --- |
| `python -m msl.experiment` | Restart-safe orchestrator for a fresh, isolated run root. |
| `prepare_data.py` | Frozen holdouts and client partitions from `data/raw/`. |
| `run_formal.py` | One main-SL CSV (ISODATA, KMeans, GMM+BIC, or Random). |
| `run_formal_baseline.py` | One LB or HDC CSV. |
| `python -m msl.d2d.profile` | Traceable Client/Server/HDC v2 Profile manifest. |
| `python -m msl.d2d.publish` | CSV-native four-policy D2D timing output. |
| `check_formal_results.py` | Strict main-SL CSV validation. |
| `python -m msl.evaluation.summary` | Cross-seed summary and figures. |

The orchestrator is the only command that wires stages together.  It records
every delegated command below `runs/<run-id>/logs/`, refuses non-run roots, and
never reads historical snapshots or JSON learning curves.

Protocol and numerical-equivalence checks belong under `tests/`; there are no
supported historical JSON or development publication CLIs.

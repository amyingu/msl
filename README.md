# MSL formal reproduction

The frozen paper protocol is [`FORMAL_PROTOCOL.md`](FORMAL_PROTOCOL.md). It is the only normative definition of algorithms, datasets, seeds, and physics. Historical snapshots, old JSON workflows, and development smoke results are not formal inputs.

Repository ownership and the boundary between formal, development, and
historical compatibility code are documented in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).  The CLI catalogue is in
[`scripts/README.md`](scripts/README.md).

## Environment and raw data

```bash
conda env create -f environment.yml
conda activate msl
pip install -e .
```

Place licensed/raw data under `data/raw/UCI-HAR/`, `MHEALTH/`, `PAMAP2/`, and `IEMOCAP/`. IEMOCAP requires official access. `prepare_data.py` generates cached IEMOCAP features when absent.

## Fresh formal run

Choose an unused directory. The orchestrator records commit/protocol provenance and only consumes artifacts created beneath that root.

```bash
RUN=runs/$(date +%Y%m%d_%H%M%S)
conda run -n msl python scripts/run_reproduction.py \
  --run-root "$RUN" --stage all --device cuda --workers 1
```

```text
data → discovery (pretraining + fingerprints + clustering) ─┬→ profiles
                                                              ├→ SL
                                                              └→ LB/HDC
profiles + ISODATA/LB/HDC CSVs → D2D timing → audit → plots
```

The complete matrix is 4 datasets × 6 SL methods × 3 seeds, plus 4 × 3 LB and HDC runs. Every run uses 200 rounds and R0/R10/…/R200 evaluation. The command above is intentionally not run by repository tests.

Recover a single dataset/seed without overwriting valid CSVs:

```bash
conda run -n msl python scripts/run_reproduction.py --run-root "$RUN" --stage sl --dataset pamap2 --seed 101 --device cuda
conda run -n msl python scripts/run_reproduction.py --run-root "$RUN" --stage baselines --dataset pamap2 --seed 101 --device cuda
conda run -n msl python scripts/run_reproduction.py --run-root "$RUN" --stage timing --dataset pamap2 --seed 101
```

Each task writes its command and log below `$RUN/logs/`; inspect or resume with:

```bash
cat "$RUN/state.json"
tail -100 "$RUN/logs/<stage>.log"
```

For unattended operation:

```bash
nohup conda run -n msl python scripts/run_reproduction.py \
  --run-root "$RUN" --stage all --device cuda --workers 1 \
  > "$RUN/orchestrator.log" 2>&1 < /dev/null &
echo $!
```

Use `setsid` too when host process management kills ordinary child process groups. `RUNNING`, `SUCCESS`, `FAILED`, and `BLOCKED` appear in `$RUN/state.json`; completion means all CSVs validate and audit/plots succeed.

## Run layout

```text
$RUN/
├── manifest.json, protocol_snapshot.md, state.json, logs/
├── source_build/runs/scheduling/    # fresh data, partitions, checkpoints, fingerprints, clustering
├── profiles/                        # Client/Server/HDC v2 Profiles + manifest
├── metrics/<dataset>/<method>/seed_<seed>.csv
├── baseline_artifacts/
├── timing/<dataset>/seed_<seed>/    # four timed CSVs and event trace
└── reports/cross_seed_summary.csv, *_macro_f1.png
```

`run_formal_d2d_timing.py` only reads this run's successful Profile manifest and real ISODATA/LB/HDC CSVs. It cannot fall back to legacy JSON or development results.

## Repository layout

```text
configs/       frozen scheduling and PHY configuration
data/raw/      licensed raw datasets (ignored by Git)
docs/          module ownership and maintenance boundaries
scripts/       explicit formal, development, and historical CLI entrypoints
src/msl/       implementation: data, discovery, train, hdc, d2d, workflows
tests/         unit and protocol-regression tests
runs/<id>/     isolated, ignored outputs of one fresh reproduction
```

## Direct official CLIs

```bash
python scripts/prepare_data.py --results-root "$RUN/source_build" --device cuda
python -m msl.workflows.discovery --run-root "$RUN/source_build/runs/scheduling" --from-prepared --workers 1
python scripts/run_d2d_profile_batch.py --source-root "$RUN/source_build/runs/scheduling" --output-root "$RUN/profiles"
python scripts/run_formal.py --dataset uci_har --method isodata --seed 101 --source-root "$RUN/source_build/runs/scheduling" --results-root "$RUN/metrics" --device cuda
python scripts/run_formal_baseline.py --baseline load_balance --dataset uci_har --seed 101 --source-root "$RUN/source_build/runs/scheduling" --results-root "$RUN/metrics" --run-root "$RUN/baseline_artifacts" --device cuda
python scripts/run_formal_d2d_timing.py --dataset uci_har --seed 101 --source-root "$RUN/source_build/runs/scheduling" --performance-root "$RUN/metrics" --profile-manifest "$RUN/profiles/profile_manifest.json" --output-root "$RUN/timing/uci_har/seed_101"
python scripts/summarize_formal_results.py --results-root "$RUN/metrics" --output-root "$RUN/reports" --require-complete
```

## Validation and historical artifacts

```bash
conda run -n msl pytest -q
conda run -n msl python scripts/run_reproduction.py --run-root /tmp/msl_dry --stage data --dry-run
```

The second command checks orchestration only. `run_scheduling.py` and `run_d2d.py --legacy-json-workflow` are archival tools, not formal-paper entrypoints.

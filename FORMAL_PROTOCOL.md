# Frozen formal MSL protocol

This is the sole normative protocol for the `exp/formal-msl` branch. Historical
snapshots and development diagnostics are read-only evidence, not experiment
inputs unless an entrypoint explicitly accepts them.

## Data and discovery

- Datasets: UCI-HAR (2 modalities/20 clients), PAMAP2 (3/30), IEMOCAP
  (3/30), MHEALTH (4/40). Every real modality has ten clients.
- Cached fingerprints and assignments are reused. Methods are ISODATA, KMeans-2,
  KMeans-3, KMeans-4, GMM+BIC, and Random.
- The server never receives real modality identity or count. Real modality is
  used only to construct paired test inputs, choose the fixed lowest-ID test
  representative, and development auditing.

## Split learning

- Formal runs use seeds 101/202/303, 200 rounds, and tests at R0, R10, …, R200.
  Each result is one atomic CSV with
  `round,accuracy,macro_f1,weighted_f1`.
- Clustered methods choose one client from every predicted cluster per round.
  Canonical slot indices may relabel cluster numbers but never memberships.
  Slots are stable; multiple inputs in a slot use the established mean fusion.
- Before R1, D initialization copies the complete state dict of the lowest-ID
  predicted-cluster member to structurally compatible members. Every ten rounds,
  compatible floating encoder tensors are averaged within predicted clusters and
  synchronized. No true modality is used for either operation.
- Clustered server initialization and global training randomness depend only on
  dataset, seed, and slot count, not the clustering-method label.
- Random uses the ISODATA cluster count only as its uniform scheduling budget.
  It has no predicted assignment map, D initialization, aggregation, or modality
  slots: projected inputs use a single slot-free mean in training and testing.
- Testing always uses the fixed lowest-ID client per real modality solely to
  encode that paired input. Clustered representations enter their trained
  predicted slot; Random uses the slot-free mean. No validation split exists.

## D2D comparison

All policies use ISODATA assignments, the same round-robin selected clients,
and the same complete paired test protocol.

- **Ours-no-D2D / Ours-D2D:** share exactly one ISODATA metric CSV; only their
  event-clock durations differ.
- **LB:** retains the neural SL chain, ISODATA slots, D initialization and
  ten-round aggregation, while `assign_n_k` changes the actual ragged training
  batch and its matching event clock. It never offloads computation.
- **HDC:** retains static packed-HDC client encoders, ISODATA slots, the shared
  schedule, and its own trainable server projection/classifier. D neural
  initialization and neural encoder aggregation are not applicable because the
  client HDC encoders have no parameters.
- **D2D:** a scheduled helper first completes its own forward/upload, then
  receives owner suffix state, metadata, and a cut activation. It runs the
  owner suffix forward/backward and returns cut gradient, suffix parameter
  gradients and changed buffers. The owner alone retains AdamW state and takes
  the sole update. All bytes use the event clock; help is accepted only when
  complete-round time strictly decreases. CPU frequencies remain 0.3–2.0 GHz
  and the checked-in PHY configuration is unchanged.

Timed CSVs add `cumulative_time_s`. They are emitted only by
`msl.d2d.formal_results.write_four_policy_timed_curves`, which rejects missing
formal metric CSVs and nonidentical Ours rows. HDC R0 includes required offline
encoding time; the summary must distinguish it from online time.

## Official entrypoints

1. `scripts/run_formal.py` / `scripts/run_formal_batch.py`: main six-method SL
   metric CSVs.
2. `scripts/run_formal_baseline.py`: LB or HDC metric CSVs.
3. `scripts/run_d2d_profile_batch.py`: restart-safe, CPU-only builder of all
   traceable v2 Client, Server and HDC profiles. It writes a digest-checked
   `profile_manifest.json` and is the sole profile-preparation entrypoint for
   formal timing publication.
4. `scripts/run_formal_d2d_timing.py`: CSV-native four-policy timing publisher.
   It requires the successful profile manifest and validated real metric CSVs;
   it never reads historical convergence JSON. `--development` is required for
   a short smoke and cannot be mistaken for a formal 200-round result.
   The timing publisher consumes opaque client-reported compute-profile IDs,
   not true modality names; the offline Profile builder removes modality labels
   when materializing this client-ID-to-cost report.
   `scripts/validate_d2d_timed_csv.py` remains a development compatibility
   validator only.
5. `scripts/check_formal_results.py`: strict main-SL CSV validation.
6. `scripts/run_reproduction.py`: the fresh-run orchestrator. It creates a
   run-local manifest and source tree, calls only the entrypoints above, and
   refuses snapshots, development outputs, legacy JSON, and silent overwrites.

Every command must use a distinct result root and preserves a complete valid CSV
on safe retry. No model checkpoints are required by the formal protocol.

## Historical compatibility

`scripts/run_scheduling.py`, `scripts/run_d2d.py`,
`msl.d2d.formal.simulate_dataset`, and
`msl.workflows.d2d_simulation` consume historical JSON convergence files. They
are retained solely to reproduce old artifacts and are **not formal result
publication entrypoints**. They must never fill a missing CSV or be mixed with
the frozen CSV path.

## Blocking requirements before a formal D2D matrix

New traceable profiles are required for all four datasets. They must record
single-thread/affinity settings, frequency sampling, source/checkpoint digest,
model/version metadata, tensor bytes including buffers, and must be stored
outside historical snapshots. Existing legacy profiles are development-only.

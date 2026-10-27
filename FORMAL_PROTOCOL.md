# Formal MSL experiment protocol

Base: `feat/dynamic-cluster-slots` at `044e33a`. The exploratory branches remain untouched.

## Objective
Train multimodal models from unimodal edge clients without providing the proposed clustering/scheduling method with true modality identity or count. Discovery -> one client per predicted group per round -> common-label split learning -> predicted-cluster encoder aggregation every ten rounds -> paired held-out evaluation. Computational D2D is evaluated separately on this learning trajectory.

## Main training
- Data: UCI-HAR, PAMAP2, IEMOCAP, MHEALTH. Keep existing preprocessing and ten clients per modality.
- Methods: isodata (ours), random, kmeans_2/3/4, gmm_bic.
- Seeds: 101, 202, 303; rounds: 200; multiplier: 1; test at rounds 0, 10, ..., 200.
- Cluster methods: one client per predicted cluster per round; slot count = predicted cluster count; within-slot averaging for multiple inputs.
- Every ten rounds: average each floating state tensor only among clients in its predicted cluster that share its name, shape and dtype, then write it back to those clients. Modal-specific/incompatible tensors and integer buffers remain local; affected optimizer state is cleared. Do not correct membership using ground truth.
- Clustered methods: before round 1, select the lexicographically first client in each predicted cluster as a reference and copy its complete, structurally compatible encoder state (parameters and buffers) to compatible cluster members. Incompatible encoders remain local. This rule uses only predicted membership and state-dict compatibility; it never reads a true modality label.
- Random: random client selection, with B equal to ISODATA's discovered-cluster count but without consuming the ISODATA client assignments. It has no reference initialization and no encoder aggregation. Projected client representations use a single slot-free masked mean in both training and paired testing.
- Paired held-out evaluation: choose the lexicographically first client of each real modality solely to obtain each paired test-input branch. Clustered methods route each representation to its trained predicted slot. Random uses the same slot-free mean as training. No clustering or round-robin resampling occurs during evaluation. Clustered-method empty slots use the existing zero-fill behavior; merged input branches use within-slot mean.
- Encode model weights only in live memory. Each dataset/method/seed writes one CSV with round, accuracy, macro_f1, weighted_f1. Final performance can be reported as best observed test Macro-F1, labeled as such rather than independently selected generalization performance.
- Persist only source preprocessing, client partition, fingerprints, assignments, necessary profiling/configuration, and CSV results.

## D2D
- Keep the physical-link communication model; prefer high-capacity links so computational heterogeneity (0.3–2.0 GHz) is salient. Retain realistic transfer bytes/rates.
- Compare no D2D, continuation by eligible fast clients, load balancing and HDC. D2D and no-D2D should share a learning trajectory.
- D2D output requires an additional cumulative simulated time field per evaluated round; implementation alignment with new formal results is a distinct pending task.

## Implementation constraints
- No branch merges from exploratory exp branches.
- New training path: `src/msl/train/formal_trainer.py`, CLI `scripts/run_formal.py`.
- No model checkpoints, extra validation split or required charts.

## Known caveats before full runs
- Different encoder shapes within a predicted cluster are handled by compatible-tensor aggregation; no universal encoder redesign or true-modality consultation is used.
- The complete paired test selects only one representative client per true modality; split clusters can consequently leave empty slots.
- Random does not receive true-modality labels, true-modality grouping, or a true-modality fusion routing map.
- The new formal training path requires smoke testing with local datasets and dependencies before 72 full training runs.

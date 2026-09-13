# Paper Reference and D2D Experimental Plan

> Branch: \`v4ex/nod2d-stage3\`  
> Purpose: paper-writing reference + Innovation-3 experimental/code plan.  
> Scope: Innovation 1/2 are already implemented and their formal raw results / paper summaries are under \`results/training/\`. This document freezes the remaining D2D study around **forward synchronization before server-side multimodal fusion**.  
> Writing target: IEEE Transactions style. The organization is intentionally aligned with the paper *Client Scheduling and Resource Management for Efficient Training in Heterogeneous IoT-Edge Federated Learning* (IEEE TCAD, 2022), while adapting the section structure to the three innovations of this paper.

---

## 0. Frozen paper story

The paper studies **multimodal Split Learning with unimodal clients**. Each physical client owns one modality-specific encoder and produces an intermediate representation for the server. A training round schedules a set of clients, and the server can start multimodal fusion only after all required client representations have arrived.

The three contributions form a sequential system pipeline:

\`\`\`text
unknown physical modality identity
        |
        v
(1) latent modality discovery
        |
        v
(2) modality-aware scheduling + group-aware fusion
        |
        v
selected heterogeneous clients execute forward encoders
        |
        v
(3) D2D-assisted forward synchronization acceleration
        |
        v
server-side multimodal fusion
\`\`\`

Innovation 3 does **not** optimize generic end-to-end training time. Its system objective is narrowly defined as:

\[
T_t^{fusion} = \max_{i\in S_t} T_{i,t}^{arrival},
\]

where \(S_t\) is the scheduled client set in round \(t\), and \(T_{i,t}^{arrival}\) is the time at which client \(i\)'s final representation required by the server fusion becomes available at the server.

The paper claim must therefore use wording such as:

> We reduce the forward synchronization latency before server-side multimodal fusion under heterogeneous client execution speeds.

Do **not** replace this with an unsupported claim such as “we minimize total training latency.”

---

# Part I. Code plan for Innovation 3

## 1. Design constraints

The D2D implementation must satisfy the following constraints.

1. **Do not modify Stage 1 or Stage 2 semantics.**
2. **Do not invalidate Innovation 1/2 formal results.**
3. D2D experiments use **Ours + ISODATA** as the fixed discovery/scheduling path. Random, Oracle, K-Means variants and GMM are not repeated in the D2D study.
4. All four D2D-system methods use the **same scheduled-client trace** for a given dataset/unit/B/round.
5. The D2D simulator ends at the **fusion-ready event**. Backward computation is not part of the optimization target.
6. Ours-D2D does not transmit raw samples. A helper receives an **intermediate activation** at a legal encoder stage and executes the recipient's remaining encoder stages.
7. A helper is an execution resource. Logical representation ownership remains with the original client.
8. All comparison methods must account for activation transfer and uplink cost. No baseline gets free workload migration.

---

## 2. Proposed repository layout

Keep the existing modules intact and add an isolated D2D package:

\`\`\`text
src/MSL/
├── partition/                    # Stage 1: unchanged
├── discovery/                    # Stage 2: unchanged
├── training/                     # Stage 3 No-D2D: frozen
└── d2d/
    ├── __init__.py
    ├── config.py                 # formal D2D protocol/config schema
    ├── encoder_stages.py         # legal stage/cut abstraction
    ├── profiles.py               # device/layer/network empirical profiles
    ├── latency_model.py          # forward arrival-time model
    ├── events.py                 # discrete-event definitions
    ├── simulator.py              # event-driven forward simulator
    ├── strategies/
    │   ├── __init__.py
    │   ├── no_d2d.py
    │   ├── lightweight.py
    │   ├── static_lb.py
    │   └── ours_d2d.py
    └── logging.py

experiments/
└── d2d/
    ├── profile_encoder.py        # real-board stage profiling
    ├── profile_network.py        # uplink/D2D profiling
    ├── simulate.py               # trace-driven simulation
    ├── validate_hardware.py      # simulator-vs-board validation
    └── summarize.py              # system result aggregation

tests/
└── d2d/
    ├── test_encoder_stages.py
    ├── test_latency_model.py
    ├── test_no_d2d_replay.py
    ├── test_static_lb.py
    ├── test_ours_d2d.py
    └── test_simulator.py

mytools/
└── runs/
    └── d2d/
        ├── 1-profile-boards.sh
        ├── 2-profile-network.sh
        ├── 3-simulate.sh
        ├── 4-hardware-validation.sh
        └── 5-paper-results.sh

results/
├── training/                     # Innovation 1/2 existing formal results
└── d2d/
    ├── profiles/
    ├── simulation/
    ├── hardware/
    └── paper-results/
\`\`\`

The D2D code may **read** \`results/training/\`; it must not overwrite it.

---

## 3. Partitionable encoder interface

The new D2D study requires each current modality-specific encoder to expose legal forward stages.

Recommended interface:

\`\`\`python
class PartitionableEncoder:
    def num_stages(self) -> int: ...
    def forward_stage(self, stage_idx, x, lengths=None): ...
    def forward_until(self, x, end_stage, lengths=None): ...
    def forward_from(self, h, start_stage): ...
    def activation_nbytes(self, stage_idx, batch_shape): ...
\`\`\`

The implementation must wrap the current encoder rather than redesign the learning model.

For an encoder

\[
E_i = L_i^1 \circ L_i^2 \circ \cdots \circ L_i^{K_i},
\]

a legal handoff after stage \(k\) is

\[
a_i^k = L_i^{1:k}(x_i),
\]

followed by execution of

\[
L_i^{k+1:K_i}(a_i^k).
\]

Only semantically valid boundaries are legal cut points. Do not split an indivisible RNN/CNN operator internally merely to obtain more candidate cuts.

---

## 4. Common empirical profile

### 4.1 Device-stage profile

For each real board \(d\), dataset/modality encoder \(m\), and legal stage \(l\), record an empirical latency distribution:

\`\`\`text
device_id
dataset
modality_or_encoder_type
stage_id
input_shape
output_shape
output_bytes
forward_seconds_mean
forward_seconds_std
forward_seconds_p50
forward_seconds_p95
num_measurements
\`\`\`

The simulator should sample from the measured distribution or empirical observations rather than invent a fixed “fast/slow coefficient.”

### 4.2 Network profile

Measure separately:

\`\`\`text
device -> server uplink
device_i -> device_j D2D link
\`\`\`

Schema:

\`\`\`text
src_device
dst_device
payload_bytes
latency_seconds_mean
latency_seconds_p50
latency_seconds_p95
throughput_mbps
num_measurements
\`\`\`

Transfer time for activation \(a_i^k\) can then be interpolated from empirical payload-size measurements or modeled as

\[
T_{i\rightarrow j}^{act}(k)
=
L_{ij} + \frac{|a_i^k|}{R_{ij}},
\]

with \(L_{ij}\) and \(R_{ij}\) calibrated from the real boards.

### 4.3 Recommended board measurement protocol

The following is a proposed protocol and should be frozen after a pilot:

- fixed software/runtime versions;
- fixed batch size matching the formal dataset setting;
- warm-up before timed measurements;
- at least 100 timed forward measurements per stage/device condition;
- record mean/std/P50/P95 rather than only mean;
- record device temperature and CPU frequency if throttling is possible;
- measure network performance for several payload sizes spanning the observed activation sizes.

---

## 5. Trace source

The D2D system study does not reschedule clients. It reuses the formal Innovation-1/2 scheduling outcome.

For each formal unit and B, read the Ours-ISODATA Stage 3 trace from \`results/training/original-results/\` (or the actual current formal root) and recover:

\`\`\`text
round
selected_client_ids
participating_client_ids
dataset
unit/fold
B
\`\`\`

The simulation then assigns measured/sampled hardware profiles to these already selected clients.

This keeps the causal question clean:

> Given the clients already selected by our modality-aware scheduler, how should their heterogeneous forward execution be completed so that server fusion can start earlier?

---

# Part II. Four-method D2D experiment

## 6. Method A — No-D2D

This is the current \`v4ex/nod2d-stage3\` system baseline.

For selected client \(i\),

\[
T_i^{ND}
=
T_i^{enc}
+
T_i^{up},
\]

and

\[
T_t^{ND}
=
\max_{i\in S_t} T_i^{ND}.
\]

No workload is migrated and D2D traffic is zero.

The simulator must first demonstrate that replaying No-D2D from the profile model gives reasonable agreement with measured hardware latency. This is the basic validation of the simulator itself.

---

## 7. Method B — Lightweight encoder baseline

### 7.1 Literature mechanism

The main recent references are:

- **HeteroSFL (IEEE IoT Journal, 2025)**: uses heterogeneous narrow/wide bottleneck layers and different compression factors for heterogeneous clients.
- **Ladon (WACV 2025)**: learns compressed representations for split computing and evaluates predictive performance, latency, and energy.
- **MultimodalHD (DATE 2024)**: replaces conventional costly modality feature extraction with hyperdimensional encoding for heterogeneous sensor modalities; the authors provide public reference code.

### 7.2 Adaptation in this paper

The main four-method comparison should use a **uniform lightweight-encoder mechanism that works on all four datasets**, instead of replacing the entire server/fusion pipeline.

Recommended main implementation:

\[
E_i \rightarrow E_i^{LW},
\]

where the hidden/channel width of the current modality-specific encoder is reduced while preserving the same final 128-D server interface.

Keep unchanged:

\`\`\`text
Stage1 partition
ISODATA discovery protocol
Ours scheduling trace
B
server-side group-aware fusion interface
downstream classification task
evaluation protocol
\`\`\`

Because the encoder changes, this baseline requires its own training/evaluation and must report Macro-F1 together with system latency.

### 7.3 MultimodalHD role

The official reference implementation is:

\`https://github.com/QuanlingZhao/DATE-24-MultimodalHD\`

Its HDC encoder performs quantization, level-HV and ID-HV binding, permutation/sequential binding, and bipolarization. Its published HAR configuration uses a 1000-D hypervector.

Because the published implementation is explicitly sensor/HAR-oriented, it should **not be silently claimed as a directly reproducible encoder for IEMOCAP audio/video/text**.

Recommended use:

1. use HeteroSFL/Ladon-style lightweight compression as the **main all-dataset lightweight baseline**;
2. optionally add a MultimodalHD/HDC variant for UCI-HAR, MHEALTH and PAMAP2 as supplementary evidence;
3. do not label a width-reduced neural encoder as “MultimodalHD.”

---

## 8. Method C — Static load-balancing baseline

### 8.1 Literature mechanism

Recent SFL work provides a defensible mechanism basis:

- Xie et al., **IEEE TWC 2025**, jointly optimizes client selection, model splitting, and bandwidth allocation for heterogeneous SFL.
- Chen et al., **INFOCOM Workshops 2025**, assigns different lower-layer workloads according to heterogeneous mobile-device capacities.
- These works support the use of **capability-aware model partitioning/work allocation** as a contemporary system baseline.

### 8.2 Adaptation to our scenario

Our baseline should not copy a foreign FL/SFL training loop verbatim. It should import the mechanism into our forward-fusion problem.

At the beginning of each round, before runtime observations are available, Static-LB uses nominal device/stage/network profiles to choose:

- recipient \(i\),
- helper \(j\),
- fixed handoff stage \(k\),

to minimize predicted fusion-ready time:

\[
\min_{\mathcal H_{static}}
\max_{i\in S_t}
\widehat T_i^{arrival}(\mathcal H_{static}).
\]

If client \(i\) is statically assigned to helper \(j\) after stage \(k\),

\[
\widehat T_{i\rightarrow j}^{static}(k)
=
\widehat T_i^{1:k}
+
\widehat T_{i\rightarrow j}^{act}(k)
+
\widehat T_j^{k+1:K_i}
+
\widehat T_j^{up}.
\]

Important fairness rule:

> Static-LB and Ours-D2D must use the same candidate cut points, the same device profiles, the same activation-transfer model, and the same assumption about cached executable tail segments.

The key difference is information timing:

\`\`\`text
Static-LB:
profile -> decide before execution -> fixed plan

Ours-D2D:
start normal execution -> observe actual progress -> dynamically assist
\`\`\`

---

## 9. Method D — Ours-D2D

### 9.1 Mechanism

All selected clients first execute normally.

When helper \(j\) finishes its own representation generation/uplink early, it becomes idle. If another selected client \(i\) is predicted to determine the server fusion barrier, the method considers handing off the recipient's uncompleted encoder tail.

The recipient does **not** send raw data. It sends an intermediate activation \(a_i^k\).

The candidate assisted path is:

\[
i: L_i^{1:k}(x_i)
\rightarrow a_i^k
\rightarrow j
\rightarrow L_i^{k+1:K_i}
\rightarrow server.
\]

For candidate \((i,j,k)\), predicted helper completion is

\[
T_{i\rightarrow j}^{help}(k)
=
t_j^{idle}
+
T_{i\rightarrow j}^{act}(k)
+
T_j^{tail(i,k)}
+
T_j^{up}.
\]

The system should accept a handoff only if the predicted fusion barrier decreases:

\[
\Delta T^{fusion}
=
T_{before}^{fusion}
-
T_{after}^{fusion}
> 0.
\]

This gives a useful safety property under an accurate predictor:

\[
T_t^{Ours} \le T_t^{NoD2D},
\]

because “no handoff” remains a feasible action.

### 9.2 Required model-availability assumption

A helper cannot execute a recipient's modality-specific tail using its own encoder.

Therefore the implementation must explicitly assume one of the following:

- candidate encoder-tail segments are pre-deployed/cached on helpers; or
- model-transfer overhead is explicitly included.

For the first version, use **pre-cached executable tail segments** and state this assumption in both the paper and code config. Do not hide model transfer if pre-caching is not used in the physical prototype.

---

# Part III. Simulation and physical validation

## 10. Formal simulation matrix

D2D experiments fix:

\`\`\`text
discovery = ISODATA
scheduler = Ours
selected-client trace = identical across system methods
\`\`\`

Reuse formal B values:

\`\`\`text
UCI-HAR : B in {2, 3, 4}, main B=2
MHEALTH : B in {4, 5, 8}, main B=4
PAMAP2  : B in {3, 4, 6}, main B=3
IEMOCAP : B in {3, 4, 6}, main B=3
\`\`\`

Formal units remain:

\`\`\`text
UCI-HAR 5 repeats
MHEALTH 5 folds
PAMAP2 8 folds
IEMOCAP 5 folds
\`\`\`

For stochastic hardware/network replay, use a separate **system seed** from the Stage3 learning seed. Recommended formal setting:

\`\`\`text
system_seeds = 20 independent profile/runtime replays
\`\`\`

The system-seed average/std is a system uncertainty statistic and must not be confused with the fold/repeat learning statistic.

---

## 11. System conditions

### 11.1 Main condition

Use empirical distributions measured on the six boards.

### 11.2 Heterogeneity sensitivity

Do not invent arbitrary “fast = 2x” devices if real board data are available.

Construct Low/Medium/High heterogeneity from measured board profiles, for example by selecting board groups whose empirical forward-latency coefficient of variation is low/medium/high.

Report the actual CV:

\[
CV = \frac{\sigma(T^{enc})}{\mu(T^{enc})}.
\]

### 11.3 D2D network sensitivity

Use measured D2D distributions. For sensitivity, choose empirical low/median/high conditions (e.g., measured lower quartile / median / upper quartile throughput) rather than unsupported arbitrary bandwidths.

### 11.4 Runtime variation / profile error

This is the critical comparison against Static-LB.

Evaluate increasing mismatch between nominal profile and realized runtime. Prefer replay from empirical repeated measurements; if an artificial perturbation is additionally used, report its exact distribution.

Hypothesis:

\[
\text{runtime uncertainty}\uparrow
\Rightarrow
\text{Static-LB prediction error}\uparrow
\Rightarrow
\text{relative value of online D2D adaptation}\uparrow.
\]

---

## 12. Primary and secondary metrics

### Primary system metric

\[
\boxed{\text{Forward Fusion Synchronization Latency} \downarrow}
\]

Per round:

\[
T_t^{fusion}=\max_i T_{i,t}^{arrival}.
\]

### Secondary system metrics

- Mean fusion synchronization latency ↓
- P95 fusion synchronization latency ↓
- Speedup vs No-D2D ↑

\[
Speedup = \frac{T^{NoD2D}}{T^{method}}.
\]

- Synchronization gap ↓

\[
Gap_t = \max_i T_{i,t}^{arrival} - \min_i T_{i,t}^{arrival}.
\]

- D2D activation traffic ↓
- Handoff count
- Handoff acceptance rate
- Helper utilization
- Straggler waiting reduction

### Learning-quality metric

Macro-F1 remains the primary learning metric.

For No-D2D, Static-LB, and Ours-D2D, if the same mathematical encoder computation and representation are preserved, reuse the Stage3 learning result and verify representation equivalence on test cases.

For Lightweight, report its newly trained Macro-F1 because changing the encoder can change utility.

Do not mix “system-seed std” with “fold/repeat Macro-F1 std.”

---

## 13. Main paper tables / figures for Innovation 3

### Table A — Main four-method comparison

\`\`\`text
Method
Macro-F1 ↑
Mean Fusion Sync Latency ↓
P95 Fusion Sync Latency ↓
Speedup vs No-D2D ↑
Sync Gap ↓
D2D Traffic ↓
\`\`\`

### Figure A — Runtime heterogeneity

\`\`\`text
x: measured heterogeneity / runtime CV
y: mean fusion synchronization latency
lines: No-D2D, Lightweight, Static-LB, Ours-D2D
\`\`\`

### Figure B — D2D link quality

\`\`\`text
x: measured D2D throughput condition
y: speedup vs No-D2D
\`\`\`

### Figure C — Round-level timeline case study

Show one representative scheduled round:

\`\`\`text
No-D2D:  fast clients finish -> idle -----------------> wait for straggler
Static:  preplanned handoff
Ours:    observed idle helper -> activation handoff -> earlier fusion start
\`\`\`

### Table B — Hardware validation

\`\`\`text
Method
Measured Fusion Latency
Simulated Fusion Latency
Absolute Error
Relative Error
\`\`\`

Also report MAPE:

\[
MAPE
=
\frac{1}{N}
\sum_n
\frac{|T_n^{sim}-T_n^{real}|}{T_n^{real}}.
\]

---

## 14. Six-board physical deployment

The six boards are used as **calibration and validation evidence**, not as a substitute for the four-dataset formal simulation.

Recommended physical study:

1. deploy the current modality-specific encoder stages on all boards;
2. profile per-stage compute latency;
3. profile board-to-server and board-to-board links;
4. select representative Ours-ISODATA scheduling rounds;
5. run:
   - No-D2D,
   - Static-LB,
   - Ours-D2D,
   - Lightweight where the lightweight model is deployable;
6. measure time from round forward start to the server receiving all representations;
7. compare simulator prediction and physical measurement.

Use at least:

- one sensor dataset (preferably MHEALTH because it has four modalities and main B=4);
- one heterogeneous modality dataset (IEMOCAP) if all three modality encoders can be deployed on the boards.

If IEMOCAP encoders are impractical on the available boards, do not fake the result. State the hardware limitation and retain IEMOCAP in trace-driven simulation.

---

# Part IV. IEEE Transactions-style paper organization

The uploaded reference paper uses the following logic: Introduction → Related Work → System/Latency Models → Problem Formulation and Solution Overview → Proposed Policy → Scheduling Method → Resource Management Method → Evaluation → Conclusion → Appendix. Its central latency model defines a synchronous round by the slowest participating client, i.e. a max/makespan objective. This organization is particularly suitable for our system paper because our third innovation is also a synchronization-barrier problem.

The proposed paper organization below preserves that progression while accommodating three innovations.

---

# I. INTRODUCTION

## A. Motivation

Start from the deployment problem rather than from algorithms.

1. Multimodal edge learning benefits from complementary modalities.
2. In the target scenario, each client is physically unimodal and the server does not initially know client modality identities.
3. Random participation can fail to provide useful modality coverage.
4. Even after modality-aware scheduling is solved, heterogeneous modality encoders and heterogeneous devices produce representations at different times.
5. Server-side multimodal fusion is synchronous: fusion cannot begin until all required representations arrive.
6. Therefore the system has two coupled questions:
   - who should participate?
   - once selected, how can their representations become fusion-ready efficiently?

## B. Gap

Existing FL/SFL resource-management work usually assumes known client roles and optimizes generic round latency, client-server partitioning, bandwidth, or model compression. Existing collaborative execution work shows that idle edge resources can mitigate stragglers, but our target has a distinct **multimodal fusion barrier** after modality-aware scheduling.

## C. Contributions

Write three contributions, not a long list of implementation details.

1. **Unsupervised latent modality discovery.** Discover modality-like client groups without physical modality labels and without assuming a known modality count.
2. **Modality-aware scheduling and group-aware fusion.** Use discovered groups to increase multimodal participation coverage and exploit group identity during server fusion.
3. **D2D-assisted forward synchronization.** Reuse idle capacity of early-finishing selected clients to execute residual encoder stages of stragglers, minimizing the forward fusion-ready makespan without transmitting raw data.

Close the Introduction with a short results preview only after results are available.

---

# II. RELATED WORK

Organize by problem mechanism, not by chronological paper list.

## A. Multimodal distributed / federated learning

Discuss heterogeneous modality availability and multimodal collaborative learning. Distinguish our physical-unimodal-client setup from conventional clients that each own all modalities.

Use MultimodalHD as a relevant heterogeneous-sensor multimodal method, especially when discussing resource-efficient modality encoding.

## B. Client scheduling under system heterogeneity

Use Cui et al. TCAD as an important precedent for the observation that synchronous distributed training is limited by the slowest selected client and for separating scheduling from resource management.

Clarify that their ISODATA clusters clients by **computational latency**, while our ISODATA operates on **learned modality fingerprints**. The same algorithm name must not blur the very different semantics.

## C. Split/Split-Federated learning under heterogeneous resources

Discuss SplitFed as background, then emphasize recent 2025 works:

- HeteroSFL: heterogeneous bottleneck compression;
- Xie et al. TWC 2025: adaptive model splitting and bandwidth/resource policy;
- Chen et al. INFOCOM WKSHPS 2025: capacity-dependent lower-layer workload.

These provide mechanism-level baselines rather than identical problem definitions.

## D. Collaborative edge execution and straggler mitigation

Discuss DeepThings as an early edge work-stealing reference and ECO-SFL (2026) as the closest recent SFL work using helpers to process recipients' residual layer-wise workload.

Explicitly state the novelty boundary:

> ECO-SFL is close in the generic “helper mitigates straggler” mechanism; therefore our novelty cannot be claimed merely as “fast clients help slow clients.” Our paper must center the method on the multimodal fusion-ready barrier, the linkage to modality-aware selected clients, modality-specific encoder heterogeneity, and the online handoff decision under activation-transfer cost.

---

# III. MULTIMODAL SPLIT LEARNING SYSTEM AND MODELS

This section mirrors the “System and Models” role of the reference TCAD paper.

## A. System model

Define:

- client set \(C\);
- latent/physical modality;
- server;
- selected client set \(S_t\);
- modality-specific client encoder \(E_i\);
- server group-aware fusion;
- common downstream task.

Clearly state that raw modality labels are hidden from Ours during discovery/scheduling.

## B. Representation and fusion model

For client \(i\):

\[
h_i = E_i(x_i;\theta_i).
\]

The server receives \(\{h_i:i\in S_t\}\), projects/group-fuses them, and predicts the downstream label.

## C. Forward latency model

For No-D2D:

\[
T_{i,t}^{arrival}
=
T_{i,t}^{enc}
+
T_{i,t}^{up}.
\]

Server fusion-ready time:

\[
T_t^{fusion}
=
\max_{i\in S_t}T_{i,t}^{arrival}.
\]

This is the direct analogue of the max/makespan modeling style in the reference paper, but our event is “representation ready for multimodal fusion,” not “FL model update finished.”

## D. D2D activation-transfer model

For a handoff at stage \(k\):

\[
T_{i\rightarrow j}^{act}(k)
=
L_{ij} + |a_i^k|/R_{ij}.
\]

Then define helper tail computation and helper-to-server upload.

## E. Assumptions

List explicitly:

- trusted D2D domain;
- no raw-data transfer;
- legal activation handoff stages;
- tail segment availability/caching assumption;
- forward synchronization is the optimization target;
- backward is outside the claimed system objective.

---

# IV. PROBLEM FORMULATION AND SOLUTION OVERVIEW

Follow the reference paper's pattern: define the optimization target first, then show the whole solution.

## A. Learning-side problems

Define discovery quality and modality-aware participation conceptually. The detailed algorithms are deferred to Sections V/VI.

## B. Forward synchronization problem

Given already selected \(S_t\), choose a valid handoff plan \(\mathcal H_t\):

\[
\min_{\mathcal H_t}
\max_{i\in S_t}
T_{i,t}^{arrival}(\mathcal H_t)
\]

subject to:

- helper availability;
- no overlapping conflicting assignments;
- legal encoder cut;
- D2D transfer cost;
- helper compute availability;
- logical representation ownership;
- optional cache/storage constraints.

## C. Framework overview figure

One figure should show:

\`\`\`text
Stage 1 partition
 -> Stage 2 fingerprint / modality discovery
 -> modality-aware scheduling
 -> common-label Split Learning
 -> heterogeneous client forward
 -> D2D runtime monitor
 -> residual-layer handoff if useful
 -> all representations arrive
 -> group-aware server fusion
\`\`\`

This figure should be the equivalent of Fig. 1 in the reference paper: it is the one figure that lets a reader understand the complete policy.

---

# V. LATENT MODALITY DISCOVERY

This section corresponds to the first algorithmic contribution.

## A. Rationale

Explain why physical modality labels are unavailable and why modality-specific encoders produce different latent geometric structures.

## B. Client fingerprint

Define class centroids, pairwise centroid distances, concatenation, and within-unit z-score normalization.

## C. ISODATA discovery

State that ISODATA is selected because the modality count is not assumed known.

Do not claim novelty for ISODATA itself. The contribution is the modality-fingerprint formulation and how discovered identities are used by the later system.

## D. Discovery evaluation

Report:

- estimated q;
- ARI;
- NMI;
- Hungarian accuracy.

Use existing \`results/training/paper-results/\` outputs.

---

# VI. MODALITY-AWARE SCHEDULING AND GROUP-AWARE FUSION

## A. Fixed-budget group round-robin scheduling

Define B and the predicted group source.

## B. Common-label weak binding

Explain label alignment without naturally paired events.

## C. Hierarchical group-aware fusion

Use the current implemented path:

\`\`\`text
client token
 -> prototype conditioning
 -> within-group attention
 -> across-group attention
 -> shared backbone
 -> classifier
\`\`\`

## D. Learning hypotheses

- better modality coverage should improve/usefully stabilize multimodal learning;
- Oracle is a ground-truth scheduling reference, not an unattainable theoretical upper bound;
- Random is identity-agnostic.

## E. Existing results

All results in this section come from the already finished formal Stage3 and \`mytools/paper-related/\`. Do not regenerate them merely for the D2D system study.

---

# VII. D2D-ASSISTED FORWARD SYNCHRONIZATION

## A. Straggler observation

Show that heterogeneous encoders/devices lead to unequal representation arrival times.

## B. Runtime helper/recipient state

Define:

\[
H(t)=\{j: \text{client }j\text{ has finished its own required forward work}\}
\]

and unfinished recipients \(R(t)\).

## C. Candidate residual-layer handoff

Define candidate \((i,j,k)\) and its predicted fusion-time reduction.

## D. Online acceptance rule

Only accept positive-gain handoffs:

\[
\Delta T^{fusion}>0.
\]

## E. Algorithm

Pseudo-code should follow IEEE algorithm style:

\`\`\`text
Input: selected clients, stage profiles, network profiles, legal cuts
Output: forward execution/handoff decisions

1: start all selected clients
2: process completion events
3: when a client becomes idle, identify current predicted straggler
4: enumerate legal recipient/helper/cut candidates
5: estimate resulting fusion-ready time
6: accept best candidate only when Delta T_fusion > 0
7: continue until all required representations reach the server
\`\`\`

## F. Complexity

Report the actual complexity of candidate enumeration based on B, number of legal cut points, and helper candidates.

---

# VIII. EVALUATION

Follow the reference paper's strong habit of stating all experimental parameters before showing results.

## A. Experimental settings

Include:

- datasets and modality definitions;
- folds/repeats;
- B;
- fixed Ours-ISODATA trace source;
- training setup for Innovation 1/2;
- six-board hardware specs;
- network topology;
- software versions;
- number of profile repetitions;
- system seeds.

## B. Baselines

Exactly four main system methods:

1. No-D2D.
2. Lightweight Encoder.
3. Static Load Balancing.
4. Ours-D2D.

For every baseline, state what is held constant and what changes.

## C. Main forward synchronization results

Answer:

> Does Ours-D2D reduce fusion-ready latency compared with the three alternatives?

## D. Impact of heterogeneity

Answer:

> Does the benefit grow when selected clients become more heterogeneous?

## E. Impact of D2D network quality

Answer:

> When does activation transfer cease to be worthwhile?

The expected behavior is that the positive-gain rule rejects harmful handoffs, causing Ours to approach No-D2D under poor links.

## F. Runtime variation / profile mismatch

This is the key comparison with Static-LB.

## G. Accuracy-latency tradeoff

Especially important for Lightweight because its model changes.

## H. Hardware validation

Report simulator-vs-board errors and demonstrate that the simulator reproduces physical trends.

## I. Ablation

At minimum:

- without positive-gain rejection;
- fixed handoff layer vs searched handoff layer;
- nominal static profile vs online runtime observation.

---

# IX. CONCLUSION

Conclude with the three-stage story rather than repeating tables:

1. infer latent modality structure;
2. use the discovered structure for multimodal participation/fusion;
3. exploit runtime heterogeneity to reduce the server's forward fusion barrier.

State limitations explicitly:

- trusted D2D collaboration;
- encoder-tail caching/model availability;
- D2D benefit depends on idle helper resources;
- current optimization is forward fusion synchronization, not total backward-inclusive training time.

---

# APPENDIX A. Recommended proofs / analytical properties

## A. No-harm property under exact latency prediction

If “no handoff” is always feasible and the algorithm accepts a handoff only if predicted fusion-ready time decreases, then under exact prediction:

\[
T_t^{Ours} \le T_t^{NoD2D}.
\]

This property is relative to No-D2D only. Do not claim that Ours is guaranteed to dominate Lightweight or Static-LB.

## B. Representation-equivalence check

For any handoff:

\[
L_i^{k+1:K_i}(L_i^{1:k}(x_i))
\]

must equal the uninterrupted encoder output up to floating-point tolerance.

This is a required unit/integration test.

---

# APPENDIX B. Real references and verification links

The following references were checked against publisher/DBLP/CVF pages. Links are included for manual verification.

## [R1] Reference paper used for organization

Y. Cui, K. Cao, G. Cao, M. Qiu, and T. Wei, “Client Scheduling and Resource Management for Efficient Training in Heterogeneous IoT-Edge Federated Learning,” *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems*, vol. 41, no. 8, pp. 2407–2420, Aug. 2022. DOI: 10.1109/TCAD.2021.3110743.

- DOI: https://doi.org/10.1109/TCAD.2021.3110743
- IEEE Xplore: https://ieeexplore.ieee.org/document/9531573

## [R2] HeteroSFL — recent lightweight/heterogeneous SFL reference

X. Chen, J. Li, D. Fan, and C. Chakrabarti, “HeteroSFL: Split Federated Learning With Heterogeneous Clients and Non-IID Data,” *IEEE Internet of Things Journal*, vol. 12, no. 15, pp. 30460–30474, 2025. DOI: 10.1109/JIOT.2025.3572393.

- DOI: https://doi.org/10.1109/JIOT.2025.3572393
- IEEE Xplore: https://ieeexplore.ieee.org/document/11008529

## [R3] Ladon — 2025 split-computing compression baseline mechanism

Y. Matsubara, M. Mendula, and M. Levorato, “A Multi-Task Supervised Compression Model for Split Computing,” in *Proc. IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, 2025, pp. 4913–4922. DOI: 10.1109/WACV61041.2025.00481.

- DOI: https://doi.org/10.1109/WACV61041.2025.00481
- CVF: https://openaccess.thecvf.com/content/WACV2025/html/Matsubara_A_Multi-Task_Supervised_Compression_Model_for_Split_Computing_WACV_2025_paper.html
- Official code: https://github.com/yoshitomo-matsubara/ladon-multi-task-sc2

## [R4] 2025 heterogeneous SFL model-splitting/resource baseline

C. Xie, Z. Chen, W. Yi, H. Shin, and A. Nallanathan, “Tackling Class Imbalance and Client Heterogeneity for Split Federated Learning in Wireless Networks,” *IEEE Transactions on Wireless Communications*, vol. 24, no. 6, pp. 4920–4936, June 2025. DOI: 10.1109/TWC.2025.3545236.

- DOI: https://doi.org/10.1109/TWC.2025.3545236
- IEEE Xplore: https://ieeexplore.ieee.org/document/10910050
- Open manuscript: https://repository.essex.ac.uk/40379/1/SFL_Revised_NOMARK.pdf

## [R5] 2025 capacity-dependent layer allocation in heterogeneous devices

X. Chen, L. Li, F. Ji, and W. Wu, “Memory-Efficient Split Federated Learning for LLM Fine-Tuning on Heterogeneous Mobile Devices,” in *IEEE INFOCOM 2025 Workshops*, 2025. DOI: 10.1109/INFOCOMWKSHPS65812.2025.11152998.

- DOI: https://doi.org/10.1109/INFOCOMWKSHPS65812.2025.11152998
- IEEE Xplore: https://ieeexplore.ieee.org/document/11152998
- arXiv: https://arxiv.org/abs/2506.02940

## [R6] ECO-SFL — closest recent helper/recipient collaborative SFL work

C. Guo, H. Sun, X. Li, X. Tang, and Y. Jie, “ECO-SFL: Efficient collaborative Split Federated Learning for mitigating stragglers via resource heterogeneity in IoT devices,” *Information Processing & Management*, 2026, Article 104904. DOI: 10.1016/j.ipm.2026.104904.

- DOI: https://doi.org/10.1016/j.ipm.2026.104904
- ScienceDirect: https://www.sciencedirect.com/science/article/pii/S0306457326002955

This is the closest reference to the generic “helper client processes a recipient's residual layer-wise workload” mechanism. It must therefore be discussed directly when positioning novelty.

## [R7] MultimodalHD

Q. Zhao, X. Yu, S. Hu, and T. Rosing, “MultimodalHD: Federated Learning Over Heterogeneous Sensor Modalities using Hyperdimensional Computing,” in *Design, Automation & Test in Europe Conference & Exhibition (DATE)*, 2024, pp. 1–6. DOI: 10.23919/DATE58400.2024.10546794.

- DOI: https://doi.org/10.23919/DATE58400.2024.10546794
- DBLP: https://dblp.org/rec/conf/date/ZhaoYHR24
- Official code supplied/verified: https://github.com/QuanlingZhao/DATE-24-MultimodalHD

## [R8] DeepThings — collaborative edge work stealing

Z. Zhao, K. M. Barijough, and A. Gerstlauer, “DeepThings: Distributed Adaptive Deep Learning Inference on Resource-Constrained IoT Edge Clusters,” *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems*, vol. 37, no. 11, pp. 2348–2359, Nov. 2018. DOI: 10.1109/TCAD.2018.2858384.

- DOI: https://doi.org/10.1109/TCAD.2018.2858384
- IEEE Xplore: https://ieeexplore.ieee.org/document/8493499

## [R9] SplitFed background

C. Thapa, M. A. P. Chamikara, S. Camtepe, and L. Sun, “SplitFed: When Federated Learning Meets Split Learning,” in *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 36, no. 8, pp. 8485–8493, 2022. DOI: 10.1609/aaai.v36i8.20825.

- DOI: https://doi.org/10.1609/aaai.v36i8.20825
- AAAI: https://ojs.aaai.org/index.php/AAAI/article/view/20825

---

# APPENDIX C. What must not be claimed

1. Do not claim that ISODATA itself is novel.
2. Do not claim that “fast client helps slow client” alone is novel; ECO-SFL is already close to that generic mechanism.
3. Do not call the current D2D objective “end-to-end training latency.”
4. Do not claim MultimodalHD is reproduced on IEMOCAP unless a justified audio/video/text HDC implementation is actually built and evaluated.
5. Do not claim Ours is theoretically always better than Lightweight or Static-LB.
6. Do not use synthetic hardware coefficients as the main evidence when six real boards are available.
7. Do not let Static-LB ignore D2D activation-transfer overhead while Ours pays it.
8. Do not mix learning-fold variance and system-runtime variance in one error bar.

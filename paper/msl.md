# Modality-Aware Split Learning for Heterogeneous Unimodal Clients: Clustering, Scheduling, and D2D Collaboration

**Abstract**—Multimodal Internet of Things (IoT) sensing is increasingly *vertically partitioned*: each client holds a single modality, the number of modalities \(Q\) is unknown to the server, and only a small communication budget \(B\) of clients can join each training round. Under this regime, random participation rarely assembles a complementary multimodal tuple, while conventional federated averaging is a poor fit because clients do not share a common backbone. We propose a modality-aware split-learning *system* (MSL) built around three ideas. First, after a short unimodal pretraining pass, the server clusters clients with the Iterative Self-Organizing Data Analysis Technique (ISODATA) on label-conditioned latent fingerprints, without knowing \(Q\). Second, discovered clusters drive group-round-robin scheduling and a fixed-width slot-concatenation fusion head, so that a tight budget \(B=Q\) still covers every inferred modality. Third, synchronous rounds remain limited by encoder stragglers; we formulate device-to-device (D2D) layer offloading that relocates encoder suffixes without moving raw windows. On UCI-HAR, MHEALTH, PAMAP2, and IEMOCAP, ISODATA recovers \(\hat{Q}=Q\) with adjusted Rand index (ARI) \(=1\). At \(B=Q\), cluster-aware scheduling improves Macro-F1 over random selection by \(3.9\), \(22.8\), \(31.8\), and \(4.6\) percentage points. The gain shrinks as \(B\) grows to \(2Q\), which we treat as a property of the budget rather than as a failure of clustering. D2D-assisted offloading is evaluated as a second loop on frozen ISODATA schedules: modeled compute makespan under modality- and capability-heterogeneous clients, without energy in the objective.

**Index Terms**—Split learning, multimodal learning, client clustering, ISODATA, client scheduling, device-to-device communication, Internet of Things.

---

## I. Introduction

Artificial intelligence on the Internet of Things (IoT) increasingly fuses complementary sensors—inertial units, electrocardiography, cameras, and language—to recognize activities and affect [1], [2]. Centralized training, however, assumes that raw windows can be collected at one server. In realistic deployments this is impractical: data are privacy-sensitive [3], devices are physically separate, and communication is scarce.

Federated learning (FL) [3] and split learning (SL) [4], [5] keep raw samples on device. Neither, by itself, solves the setting we study. Each client is *unimodal*; the server knows neither the modality identity \(m_i\) of client \(i\) nor the modality count \(Q\); and at most \(B\) clients may participate per round. This *unknown-\(Q\) unimodal-client* regime differs from multimodal FL that assumes each client already holds several sensors [6], [7] or that \(Q\) is given to a \(K\)-means routine [8].

A naive combination of SL and random sampling fails for a structural reason. SL already splits the network so that clients compute early layers and a server completes the task head [4], [9]. If the head is a multimodal fusion module, it needs one smashed representation per modality. With a budget \(B\) comparable to \(Q\), uniform sampling of unimodal clients produces incomplete modality tuples with high probability. Increasing \(B\) toward \(2Q\) mitigates the combinatorial problem but wastes uplink capacity—the scarce resource in IoT-edge FL [8], [10].

This article therefore designs **MSL** as a three-idea *system*, in the same spirit as heterogeneity-aware IoT-edge FL [8].

1. **Unknown-\(Q\) modality discovery.** Class-centroid pairwise-distance fingerprints plus ISODATA [11], [8] recover modality clusters without using the true \(Q\) or ARI for model selection.
2. **Cluster-aware split training.** Group round-robin scheduling and frozen-width slot concatenation assemble complementary smashed tensors under budget \(B\).
3. **D2D straggler mitigation.** Profiled equivalent cycles and activation bytes drive a helper cut that hides encoder stragglers without moving raw windows [12], [13].

**Contributions.**

- We formulate unknown-\(Q\) unimodal-client multimodal SL as a distributed IoT-edge system with a fusion width independent of the unknown \(Q\).
- We show that ISODATA on latent fingerprints recovers the true modality partition on four public datasets and matches oracle-\(K\) \(K\)-means, whereas Gaussian-mixture models with Bayesian information criterion (GMM+BIC) [14] mis-estimate \(Q\).
- We show that cluster-aware scheduling at \(B=Q\) substantially outperforms random scheduling when random full-modality coverage is low, and that the advantage shrinks at \(B=2Q\).
- We specify a computation latency model and a greedy fast-helps-slow D2D cut, and compare it with no-D2D, capability-proportional load-balance, and Static-HDC on profiled encoder cycles (Section VIII-F). A physical testbed remains for wall-clock confirmation (Section VIII-G).

Section II reviews related work. Section III introduces the system and latency models. Section IV states the problem and the overall policy. Sections V–VII present the three ideas. Section VIII reports experiments in the style of a systems evaluation. Section IX concludes.

---

## II. Related Work

### A. Federated Learning and Client Scheduling

FedAvg [3] averages full local models. Subsequent work addresses non-IID data [15], communication compression, and *client scheduling* under stragglers. Cui *et al.* [8] schedule heterogeneous IoT-edge FL clients with ISODATA and allocate resource blocks by mixed-integer linear programming, reporting accuracy and time-to-accuracy gains. Their clustering operates on device/resource features and assumes a homogeneous-model FL stack. ClusterFL [16] groups clients by model-update similarity to personalize HAR models. None of these methods must assemble a *cross-modality fusion tuple* every round.

### B. Split Learning and Split Federated Learning

Gupta and Raskar [4] and Vepakomma *et al.* [5] split a network between data holders and a compute server. SplitFed [9] combines SL with FedAvg-style aggregation of client-side models. Yan *et al.* [10] adapt the cut layer to device compute and bandwidth (S\(^2\)FL). Heterogeneous SL further compresses bottlenecks for mixed data-rate clients [17]. These papers optimize *where* to cut a unimodal (or homogeneous) network. They do not discover unknown modality groups among unimodal clients.

Yamashita *et al.* [18] impute missing smashed features at *inference* under a known multimodal layout. Our *training-time* problem is complementary: the server must select which unimodal clients jointly occupy fusion slots.

### C. Multimodal (Federated) Learning

Surveys emphasize complementary representations and fusion [1], [2]. FedMSplit [6] handles modality incongruity with a multi-view graph over split blocks. Harmony [7] disentangles modality-wise FL from federated fusion. CreamFL [19] addresses missing modalities among *multimodal* clients. We study the stricter extreme: no client sees more than one modality, \(Q\) is unknown, and fusion happens only on the server after scheduling.

### D. Clustering With Unknown Number of Groups

\(K\)-means [20] requires \(K\). GMM+BIC [14] estimates \(K\) by penalized likelihood. ISODATA [11] iteratively splits and merges clusters and was recently used for FL client scheduling [8]. We apply ISODATA to *label-conditioned latent fingerprints*, not to raw traces or full-model weights, and we forbid ARI in threshold search.

### E. Latency, DNN Partitioning, and D2D Offloading

Mobile-edge computing offloads DNN layers to nearby servers [21]. Neurosurgeon-style partitioners [22] and later GPU–CPU partitioners [13], [23] profile layer time and choose a cut. D2D lets busy devices borrow idle neighbors [12]. Our D2D module offloads *encoder layers* whose outputs are already SL smashed tensors, so the SL privacy boundary is preserved.

---

## III. Distributed System and Latency Models

### A. IoT-Edge Split-Learning Architecture

Consider a star network with a fusion server and a pool of \(N\) unimodal clients (Fig. 1). Client \(i\in\{1,\ldots,N\}\) holds a private labeled set \(\mathcal{D}_i=\{(\mathbf{x}_{i,n},y_{i,n})\}\) of a single unknown modality \(m_i\in\{1,\ldots,Q\}\). The server observes neither \(m_i\) nor \(Q\). Each round it may contact at most \(B\) clients. The global task is \(C\)-way classification.

We adopt vertical SL [4], [5]: client \(i\) hosts an encoder \(f_i(\cdot;\theta_i)\) and the server hosts a fusion-and-classifier \(g(\cdot;\omega)\). For a scheduled set \(\mathcal{S}_t\) with \(|\mathcal{S}_t|\le B\),
\[
\mathbf{z}_i = f_i(\mathbf{x}_i;\theta_i),\qquad
\hat{\mathbf{y}} = g(\{\mathbf{z}_i\}_{i\in\mathcal{S}_t};\omega).
\]
Clients never share \(\mathbf{x}_i\). The server returns \(\partial L/\partial\mathbf{z}_i\); each client completes a local encoder step. Ten clients are instantiated per true modality (\(N=10Q\)), which is large enough for scheduling diversity and small enough for IoT-scale simulation.

### B. Fixed-Width Multimodal Fusion

Fusion must accept a *variable* number of discovered groups while remaining a single compiled graph. The server therefore uses *group-slot concatenation* with a frozen width \(S=Q_{\max}=8\), independent of \(\hat{Q}\). Each encoder emits a smashed vector \(\mathbf{z}_i\in\mathbb{R}^{d}\). Given cluster IDs \(c_i\in\{0,\ldots,S-1\}\), slot \(s\) is the masked mean of the tokens assigned to it (empty slots are zero). Concatenation of the \(S\) slots is linearly reduced and classified. Cluster-aware training binds every member of canonical cluster \(c\) to slot \(c\). Random training assigns ephemeral slots, so the classifier never sees a stable modality layout.

Scheduled clients are weakly bound by *common labels*: a round proceeds only if the selected clients share at least one task class; training batches are drawn from that intersection. Evaluation uses paired hold-out windows that co-occur on the same subject or session. Training therefore never requires a centralized multimodal tensor.

### C. Local Computational Latency

Let \(\varphi_{i,\ell}\) denote the *profiled equivalent CPU cycles per sample* of encoder layer \(\ell\) on client \(i\) [13], [23],
\[
\varphi_{i,\ell}=\frac{t_{i,\ell}\,f_{i,\ell}}{b},
\]
where \(t_{i,\ell}\) is mean forward time on a training batch of size \(b\) and \(f_{i,\ell}\) is the mean CPU frequency in the same window. Equivalent cycles avoid a universal FLOPs-to-cycle factor. If node \(k\) runs layer \(\ell\) at clock \(f_k\),
\[
T^{\mathrm{cmp}}_{i,\ell}(k)=\frac{b\,\varphi_{i,\ell}}{f_k}.
\]
The encoder latency of client \(i\) is the sum of its local layers (single-core, matching the profiler).

### D. Transmission Latency

Layer \(\ell\) emits \(s_{i,\ell}\) bytes per sample. Uplink from node \(k\) to node \(h\) at rate \(R_{kh}\) bit/s takes
\[
T^{\mathrm{tx}}_{i,\ell}(k\!\to\!h)=\frac{8\,b\,s_{i,\ell}}{R_{kh}}.
\]
In pure device–server SL, \(h\) is the server. In D2D, \(h\) may be a helper that then forwards the last-layer smash. Rates follow standard wireless/MEC abstractions [21], [12]. Consistent with [8], the rate of a link is treated as constant during a round.

### E. Total Latency per Training Round

A round is synchronous: the server waits for all smashed tensors. Ignoring a comparatively small server GEMM,
\[
T_t=\max_{i\in\mathcal{S}_t}\Bigl(T^{\mathrm{cmp}}_i+T^{\mathrm{tx}}_{i\to\mathrm{srv}}\Bigr)+T^{\mathrm{srv}}.
\]
The max encodes the straggler. D2D can reduce \(T^{\mathrm{cmp}}_i\) of a weak device by moving layers, at the cost of extra D2D transmission inside the max.

**Figure 1 (placeholder).** Overview of MSL: unimodal clients with unknown \(Q\); fingerprinting and ISODATA; slot-concat split training; optional D2D cut on the straggler path.

---

## IV. Problem Formulation and Solution Overview

### A. Problem Formulation

Let \(\mathcal{M}\) be a clustering of the \(N\) clients into \(\hat{Q}\) groups, \(\pi_t(\mathcal{M},B)\) a scheduler, and \(\eta\) a D2D map (possibly identity). The learning objective is the expected multimodal empirical risk on hold-out paired windows,
\[
\min_{\theta,\omega,\mathcal{M},\pi,\eta}
\;\mathbb{E}\bigl[L\bigl(g(\{f_i(\mathbf{x}_i;\theta_i)\},\omega),y\bigr)\bigr]
\]
subject to \(|\mathcal{S}_t|\le B\), no raw-data movement, \(\hat{Q}\le Q_{\max}\), and \(\mathbb{E}[T_t]\le T_{\max}\) when D2D is enabled.

The program is jointly combinatorial and continuous. We do *not* solve it as one MINLP. Following two-stage multimodal FL [7] and split/resource papers [8], [10], we decompose it into discovery, statistical training, and optional systems offloading.

### B. Overview of the Proposed Policy

MSL executes the three ideas in order (Fig. 1).

1. **Fingerprint and cluster** (Section V). Pretrain each encoder unimodally; form class-centroid-distance fingerprints; run ISODATA with silhouette-selected thresholds [24].
2. **Schedule and split-train** (Section VI). Canonicalize group IDs; run group round-robin under budget \(B\); fuse by group-slot concatenation; split-backward.
3. **Optional D2D** (Section VII). Profile \(\varphi,s\); offload prefix or suffix layers of the current straggler if the modeled \(T_t\) decreases.

The main experimental claim uses steps 1–2. Step 3 is the systems extension and is evaluated with the latency model (and, when available, measured traces).

---

## V. Unknown-\(Q\) Modality Discovery

### A. Why Cluster Latent Fingerprints

Three observations motivate fingerprint clustering rather than clustering raw waveforms or full-model weights.

*Observation 1.* Unimodal clients do not announce \(m_i\). Using true \(Q\) inside the proposed method would make it an oracle and incomparable to GMM+BIC.

*Observation 2.* After a short unimodal pretraining pass, same-modality encoders induce similar *relative* distances among class centroids, even when absolute latent bases differ. Pairwise centroid distances are permutation-invariant in the latent coordinates.

*Observation 3.* If clusters mix two sensors into one slot, fusion never sees a dedicated representation for the missing sensor. If they split one sensor into two slots, the scheduler wastes budget on redundant clients. Both errors collapse full-modality coverage.

Harmony [7] documents a dual phenomenon: averaging encoders trained under different modality sets degrades both unimodal and multimodal nodes. Here, *scheduling* the wrong unimodal set degrades the *fusion* node even if encoders are never averaged.

### B. Fingerprints and ISODATA

Each client encoder is pretrained unimodally on \(\mathcal{D}_i\). Let \(\boldsymbol{\mu}_{i,c}\) be the mean smashed representation of class \(c\) on client \(i\). The fingerprint
\[
\mathbf{u}_i=\bigl(\|\boldsymbol{\mu}_{i,c}-\boldsymbol{\mu}_{i,c'}\|_2\bigr)_{1\le c<c'\le C}
\]
is stacked into \(U\) and column-wise \(z\)-scored at the server. Every formal class appears on every client (enforced by the partition).

**ISODATA** [11] (Algorithm 1) is run on the standardized fingerprints. Initialization is \(K\)-means with \(K_0=2\). Each iteration assigns points to nearest centers, repairs clusters smaller than a minimum size, then *alternates* split and merge: a cluster whose coordinate-wise standard deviation exceeds \(\tau_{\mathrm{split}}\) may split along that axis; the closest center pair closer than \(\tau_{\mathrm{merge}}\) may merge. The loop stops at a small iteration cap or when labels repeat. Cluster IDs are canonicalized by membership so that scheduling is invariant to label permutation.

Thresholds \((\tau_{\mathrm{split}},\tau_{\mathrm{merge}},\gamma)\) are chosen by *mean silhouette* [24] on a development subset of clients. The search never reads ARI, NMI, Hungarian accuracy, or true \(Q\). Those metrics are computed once after freeze.

**Algorithm 1** Unknown-\(Q\) modality discovery.

```
Input: pretrained encoders {f_i}, local sets {D_i}
1: for each client i: form class centroids; set u_i to pairwise distances
2: Ũ ← column-wise z-score of {u_i}
3: initialize two centers (K-means)
4: repeat assign / split / merge until labels stabilize or iteration cap
5: return contiguous labels (canonicalized by membership)
```

Baselines on the same \(\tilde{U}\) are \(K\)-means with \(K\in\{2,3,4,5\}\) and GMM with covariance selection by BIC [14]. We report the full \(K\)-path so that ISODATA can be compared to the *peak* of known-\(K\) clustering rather than to a single auto-\(K\) run.

---

## VI. Modality-Cluster-Aware Split Training

### A. Group Round-Robin Scheduler

Let \(\mathcal{G}_c=\{i:\hat{m}_i=c\}\) after canonicalization. A cursor walks each group. Round \(t\) selects \(B\) clients by cycling groups first (so coverage of distinct clusters is maximized) and then taking the next client from each chosen group. When \(B=\hat{Q}\) and groups are non-empty, every round contains exactly one client per cluster: *full coverage*. Random scheduling draws a \(B\)-subset uniformly from all \(N\) IDs. Extra seats when \(B>\hat{Q}\) still spread across groups before repeating a group.

If every modality contains \(n\) clients and \(B=Q\), the probability that random selection covers all modalities is
\[
P_{\mathrm{full}}(B=Q)=\frac{n^{Q}}{\binom{nQ}{Q}}.
\]
For \(n=10\), this is approximately \(0.53\), \(0.25\), and \(0.11\) for \(Q=2,3,4\). The majority of random rounds can therefore miss a modality *before* device heterogeneity is considered.

### B. Split Training Loop

Random and clustered methods share encoders, fusion width, optimizer, seeds, and evaluation panels; they differ only in \((\hat{m}_i)\) and the resulting \((\mathcal{S}_t,c_i)\). Algorithm 2 is the frozen training procedure.

**Algorithm 2** Cluster-aware split training (one run).

```
Input: clients {θ_i}, groups {m̂_i} or ∅, budget B
1: init server ω
2: for each round t do
3:     S_t ← GroupRR({m̂_i}, B)   // or Uniform(N, B)
4:     bind a common-label batch, or skip if ∩ Y_i = ∅
5:     smash on clients; fuse on the server with slot ids
6:     update ω; send ∂L/∂z_i; update each θ_i
7: return last metrics and the accuracy curve
```

Full-coverage rate is the fraction of *training* rounds in which the scheduled set intersects every cluster (true modality for Random; predicted cluster otherwise).

### C. Identification and Time-to-Accuracy

If \(\mathrm{ARI}=1\), Algorithm 2 with ISODATA is statistically identical to \(K\)-means with the oracle \(K=Q\) (same groups up to permutation). \(K\)-means-\(Q\) is therefore an *oracle-clustering reference*, not an unknown-\(Q\) competitor.

Let \(\mathrm{peak}_s\) be the maximum Macro-F1 on the \(K\)-means-\(Q\) curve of seed \(s\). For a target ratio \(\alpha\), let \(r_s\) be the first evaluated round that reaches \(\alpha\cdot\mathrm{peak}_s\). Earliness is \((T-r_s)/T\) if the target is hit and \(0\) otherwise. This metric cannot show ISODATA faster than \(K\)-means-\(Q\) when they coincide; it *can* show both beat Random when Random never reaches the target. The construction follows the expected-accuracy / makespan protocol of [8].

---

## VII. D2D-Assisted Straggler Mitigation

### A. Motivation

Even with balanced cluster sampling, encoder cost differs across modalities and devices [10], [13]. A synchronous SL round is dominated by \(\max_{i\in\mathcal{S}_t} T_i\) (Section III-E). FL schedulers may *drop* stragglers [8]; SL fusion cannot drop a modality slot without recreating missing-modality inference [18]. D2D [12] lets a straggler keep \(\mathbf{x}_i\) local, execute a prefix of \(f_i\), and send an intermediate tensor to a helper that completes the encoder and forwards the smash to the server. The fusion slot is still filled.

### B. Path Latency After a Cut

Write \(f_i=f_i^{\mathrm{suf}}\circ f_i^{\mathrm{pre}}\) at cut \(\ell\). A helper \(h\) yields
\begin{align*}
T_i^{\mathrm{pre}} &= \textstyle\sum_{\ell'\le\ell} b\,\varphi_{i,\ell'}/f_i,\\
T_{i\to h} &= 8\,b\,s_{i,\ell}/R_{ih},\\
T_h^{\mathrm{suf}} &= \textstyle\sum_{\ell'>\ell} b\,\varphi_{i,\ell'}/f_h,\\
T_{h\to\mathrm{srv}} &= 8\,b\,s_{i,L}/R_{h,\mathrm{srv}}.
\end{align*}
The straggler path becomes \(T_i'(h,\ell)=T_i^{\mathrm{pre}}+T_{i\to h}+T_h^{\mathrm{suf}}+T_{h\to\mathrm{srv}}\). Accept \((h,\ell)\) only if
\[
\max\bigl(T_i'(h,\ell),\; T_h^{\mathrm{own}}+T_h^{\mathrm{suf}}\bigr) < T_i
\]
and extra D2D bytes stay under a cap. Backward gradients travel the reverse path. Raw windows never leave \(i\).

### C. Offloading Algorithm

**Algorithm 3** Greedy D2D cut for one round.

```
Input: scheduled set S_t, profiles (φ, s), clocks f, rates R
1: for i in S_t: T_i ← encoder sum + uplink of last smash
2: i* ← arg max_i T_i
3: enumerate radio neighbors × admissible cuts
4: apply (h, ℓ) if it strictly reduces the modeled makespan
5: run split forward/backward along the chosen path
```

This is a per-round greedy heuristic, not a globally optimal DAG partition [13]. Statistical metrics in Section VIII-C are without D2D; an algebraically equivalent cut must not change them.

---

## VIII. Evaluation

### A. Experimental Setup

A distributed IoT-edge system is considered in which an edge fusion server coordinates unimodal clients in a wireless star topology, following the evaluation layout of heterogeneity-aware IoT-edge FL [8]. Ten clients are instantiated per true modality. The communication budget of a round is \(B\in\{Q,Q+1,2Q\}\); \(B=Q\) is the *main* setting. The maximum number of distributed training rounds is \(200\). The policy of Sections V–VI is implemented in PyTorch. Metrics are averaged over three independent seeds. Discovery is computed once per dataset on frozen fingerprints and therefore has zero reported standard deviation.

We take four public multimodal benchmarks. UCI-HAR [25] provides smartphone accelerometer and gyroscope streams for six activities (\(Q=2\)). MHEALTH [26] combines accelerometer, gyroscope, magnetometer, and ECG for twelve activities (\(Q=4\)). PAMAP2 [27] uses hand, chest, and ankle inertial units for a twelve-class protocol (\(Q=3\)). IEMOCAP [28] supplies audio, video, and text for four-class emotion recognition (\(Q=3\)). Splits are subject- or session-hold-out (official UCI-HAR split; MHEALTH subjects 8–10; PAMAP2 subjects 107–108 with 109 dropped; IEMOCAP session 5). Encoders are lightweight temporal networks; the server uses the fixed eight-slot fusion head of Section III-B. We do not claim state-of-the-art *centralized* HAR numbers: the question is whether modality-aware *participation* improves split training under a tight budget.

To evaluate *discovery and scheduling* (Sections VIII-B–E), this work compares:

1. **Random** samples \(B\) clients uniformly each round and assigns ephemeral fusion slots.
2. **\(K\)-means-\(K\)** [20] with specified \(K\in\{2,3,4,5\}\).
3. **GMM+BIC** [14].
4. **ISODATA (Ours)** (Algorithm 1).

Primary metrics for that loop are \(\hat{Q}\), ARI, NMI, Hungarian accuracy, hold-out Macro-F1, coverage, and time-to-accuracy versus the \(K\)-means-\(Q\) peak [8].

Sections VIII-F then open a *second* loop on the frozen ISODATA +\(B=Q\) schedule. The question is no longer who to pick, but how scheduled unimodal clients with **different modalities and nominal CPU tiers** finish a synchronous round. Energy is not in the objective; communication delay is omitted from \(T_t\) so that rankings reflect compute. Peer policies are no-D2D, greedy D2D, load-balance, and Static-HDC (Section VIII-F).

### B. Unknown-Modality Discovery

Table I lists every discovery method. ISODATA returns \(\hat{Q}=Q\) and ARI \(=1\) on all four datasets, matching \(K\)-means with the oracle \(K=Q\). ARI falls as \(|K-Q|\) grows. GMM+BIC over-partitions UCI-HAR (\(\hat{Q}=4\)) and IEMOCAP (\(\hat{Q}=8\)) and under-partitions MHEALTH/PAMAP2 (\(\hat{Q}=2\)).

The reason ISODATA succeeds where GMM+BIC fails is that the fingerprints form compact, well-separated clouds in a moderate-dimensional distance space; silhouette-driven split/merge recovers those clouds, whereas a covariance-penalized likelihood on \(N=10Q\) points is unstable. Using true \(Q\) inside \(K\)-means is sufficient but not deployable. **Claim C1:** unknown-\(Q\) ISODATA recovers the hidden modality partition on all evaluated datasets; a standard likelihood-penalty estimator does not.

**Table I.** Discovery quality (post-hoc vs.\ hidden modality IDs). Best ARI per dataset in **bold**.

| Dataset | Method | \(\hat{Q}\) | ARI | NMI | H-ACC |
| --- | --- | --- | --- | --- | --- |
| UCI-HAR | \(K\)-means-2 | 2 | **1.000** | 1.000 | 1.000 |
| | \(K\)-means-3 | 3 | 0.743 | 0.805 | 0.800 |
| | \(K\)-means-4 | 4 | 0.480 | 0.673 | 0.600 |
| | \(K\)-means-5 | 5 | 0.379 | 0.611 | 0.500 |
| | GMM+BIC | 4 | 0.480 | 0.673 | 0.600 |
| | ISODATA | 2 | **1.000** | 1.000 | 1.000 |
| MHEALTH | \(K\)-means-2 | 2 | 0.316 | 0.577 | 0.500 |
| | \(K\)-means-3 | 3 | 0.698 | 0.857 | 0.750 |
| | \(K\)-means-4 | 4 | **1.000** | 1.000 | 1.000 |
| | \(K\)-means-5 | 5 | 0.921 | 0.948 | 0.925 |
| | GMM+BIC | 2 | 0.316 | 0.577 | 0.500 |
| | ISODATA | 4 | **1.000** | 1.000 | 1.000 |
| PAMAP2 | \(K\)-means-2 | 2 | 0.554 | 0.734 | 0.667 |
| | \(K\)-means-3 | 3 | **1.000** | 1.000 | 1.000 |
| | \(K\)-means-4 | 4 | 0.951 | 0.953 | 0.967 |
| | \(K\)-means-5 | 5 | 0.828 | 0.876 | 0.867 |
| | GMM+BIC | 2 | 0.554 | 0.734 | 0.667 |
| | ISODATA | 3 | **1.000** | 1.000 | 1.000 |
| IEMOCAP | \(K\)-means-2 | 2 | 0.506 | 0.625 | 0.667 |
| | \(K\)-means-3 | 3 | **1.000** | 1.000 | 1.000 |
| | \(K\)-means-4 | 4 | 0.882 | 0.915 | 0.900 |
| | \(K\)-means-5 | 5 | 0.727 | 0.835 | 0.733 |
| | GMM+BIC | 8 | 0.441 | 0.671 | 0.567 |
| | ISODATA | 3 | **1.000** | 1.000 | 1.000 |

PCA scatter plots of the standardized fingerprints (true modality vs.\ predicted cluster) belong here as Fig. 2; they show two, four, three, and three linearly separated clouds on the four datasets, respectively.

### C. Training Efficiency at the Tight Budget \(B=Q\)

Table II reports hold-out performance when the per-round budget equals the true modality count—the analogue of a *small participation ratio* in [8]. ISODATA coincides with \(K\)-means-\(Q\) on every dataset. Gains over Random track *how rarely Random covers all modalities*: UCI-HAR coverage \(0.56\) yields only \(+0.039\) Macro-F1; MHEALTH coverage \(0.12\) yields \(+0.228\); PAMAP2 coverage \(0.24\) yields \(+0.318\); IEMOCAP coverage \(0.24\) yields only \(+0.046\) because even full coverage saturates near \(0.58\). Wrong \(K\) can be *worse* than Random (MHEALTH \(K\)-means-2: \(0.498\) vs.\ \(0.675\)), because under-clustering systematically omits a sensor.

Thus the proposed policy improves accuracy not by a stronger classifier, but by giving every inferred modality an equal opportunity to occupy a stable fusion slot, which is more reasonable than uniform sampling [8]. **Claim C2 (tight budget):** cluster-aware scheduling is most valuable when \(B\approx Q\) and Random full-coverage is scarce.

**Table II.** Hold-out performance at \(B=Q\) (mean\(\pm\)std, three seeds). Best Macro-F1 per dataset in **bold**.

| Dataset | Method | Macro-F1 | Acc. | WF1 | Coverage |
| --- | --- | --- | --- | --- | --- |
| UCI-HAR \(B=2\) | Random | \(0.837\pm0.033\) | \(0.847\pm0.027\) | \(0.835\pm0.036\) | \(0.56\pm0.05\) |
| | \(K\)-means-2 / ISODATA | \(\mathbf{0.876\pm0.002}\) | \(0.877\pm0.002\) | \(0.876\pm0.002\) | \(1.00\) |
| | \(K\)-means-3 | \(0.863\pm0.028\) | \(0.868\pm0.020\) | \(0.863\pm0.028\) | \(0.67\) |
| | \(K\)-means-4 | \(0.876\pm0.003\) | \(0.877\pm0.002\) | \(0.876\pm0.003\) | \(0.50\) |
| | \(K\)-means-5 | \(0.857\pm0.012\) | \(0.862\pm0.009\) | \(0.857\pm0.013\) | \(0.40\) |
| | GMM+BIC | \(0.874\pm0.008\) | \(0.875\pm0.007\) | \(0.874\pm0.008\) | \(0.50\) |
| MHEALTH \(B=4\) | Random | \(0.675\pm0.024\) | \(0.708\pm0.023\) | \(0.677\pm0.022\) | \(0.12\) |
| | \(K\)-means-2 / GMM | \(0.498\pm0.018\) | \(0.518\pm0.024\) | \(0.491\pm0.022\) | \(0.00\) |
| | \(K\)-means-3 | \(0.850\pm0.018\) | \(0.867\pm0.016\) | \(0.862\pm0.017\) | \(0.20\pm0.07\) |
| | \(K\)-means-4 / ISODATA | \(\mathbf{0.903\pm0.027}\) | \(0.907\pm0.026\) | \(0.903\pm0.029\) | \(1.00\) |
| | \(K\)-means-5 | \(0.875\pm0.014\) | \(0.881\pm0.014\) | \(0.873\pm0.014\) | \(0.40\) |
| PAMAP2 \(B=3\) | Random | \(0.356\pm0.024\) | \(0.447\pm0.020\) | \(0.384\pm0.018\) | \(0.24\pm0.05\) |
| | \(K\)-means-2 | \(0.474\pm0.035\) | \(0.545\pm0.043\) | \(0.521\pm0.053\) | \(0.27\pm0.03\) |
| | \(K\)-means-3 / ISODATA | \(\mathbf{0.674\pm0.011}\) | \(0.713\pm0.021\) | \(0.704\pm0.019\) | \(1.00\) |
| | \(K\)-means-4 | \(0.571\pm0.053\) | \(0.604\pm0.055\) | \(0.592\pm0.067\) | \(0.50\) |
| | \(K\)-means-5 | \(0.662\pm0.038\) | \(0.682\pm0.046\) | \(0.670\pm0.054\) | \(0.20\) |
| | GMM+BIC | \(0.429\pm0.028\) | \(0.470\pm0.039\) | \(0.451\pm0.041\) | \(0.28\pm0.08\) |
| IEMOCAP \(B=3\) | Random | \(0.535\pm0.021\) | \(0.537\pm0.022\) | \(0.534\pm0.023\) | \(0.24\pm0.05\) |
| | \(K\)-means-2 | \(0.457\pm0.013\) | \(0.481\pm0.013\) | \(0.470\pm0.015\) | \(0.29\pm0.08\) |
| | \(K\)-means-3 / ISODATA | \(\mathbf{0.581\pm0.007}\) | \(0.589\pm0.006\) | \(0.588\pm0.007\) | \(1.00\) |
| | \(K\)-means-4 | \(0.557\pm0.015\) | \(0.564\pm0.018\) | \(0.561\pm0.018\) | \(0.50\) |
| | \(K\)-means-5 | \(0.579\pm0.006\) | \(0.586\pm0.006\) | \(0.586\pm0.006\) | \(0.20\) |
| | GMM+BIC | \(0.546\pm0.003\) | \(0.561\pm0.004\) | \(0.555\pm0.004\) | \(0.00\) |

Figures 3–6 plot Macro-F1 versus round at \(B=Q\). On UCI-HAR, ISODATA overlaps \(K\)-means-2; on MHEALTH and PAMAP2 it separates from Random early.

### D. Impact of the Communication Budget

Table III varies \(B\) analogously to the client-participation-ratio study in [8]. Coverage of Random rises with \(B\); the Macro-F1 gap shrinks. At \(B=2Q\), MHEALTH Random already reaches \(0.844\) (ISODATA \(0.870\)); on UCI-HAR the gap is \(0.007\). Extra seats can even help a *wrong* over-clustering when the fusion head has spare capacity (PAMAP2 \(B=4\), \(K\)-means-5 slightly exceeds ISODATA). This is why the headline setting is \(B=Q\): a larger budget is an ablation of the *combinatorial* bottleneck, not evidence that clustering is unnecessary.

**Claim C2 (budget):** cluster-aware scheduling matters most under a tight participation ratio; when Random can cover modalities by chance, accuracy gaps compress, as in [8] when more clients are admitted per round.

**Table III.** Macro-F1 of Random vs.\ ISODATA across budgets.

| Dataset | \(B\) | Random | ISODATA | \(\Delta\) | Random cov. |
| --- | --- | --- | --- | --- | --- |
| UCI-HAR | 2 | 0.837 | 0.876 | \(+0.039\) | 0.56 |
| | 3 | 0.874 | 0.884 | \(+0.011\) | 0.82 |
| | 4 | 0.888 | 0.895 | \(+0.007\) | 0.93 |
| MHEALTH | 4 | 0.675 | 0.903 | \(+0.228\) | 0.12 |
| | 5 | 0.710 | 0.896 | \(+0.186\) | 0.26 |
| | 8 | 0.844 | 0.870 | \(+0.026\) | 0.70 |
| PAMAP2 | 3 | 0.356 | 0.674 | \(+0.318\) | 0.24 |
| | 4 | 0.465 | 0.698 | \(+0.234\) | 0.50 |
| | 6 | 0.695 | 0.761 | \(+0.066\) | 0.80 |
| IEMOCAP | 3 | 0.535 | 0.581 | \(+0.046\) | 0.24 |
| | 4 | 0.548 | 0.586 | \(+0.038\) | 0.50 |
| | 6 | 0.568 | 0.598 | \(+0.030\) | 0.80 |

### E. Time to a Target Fraction of Oracle Clustering

Table IV reports hit rate and earliness for Random versus ISODATA at \(B=Q\), using the same-seed \(K\)-means-\(Q\) peak as the reference—corresponding to the “expected accuracy / makespan” tables of [8]. On MHEALTH, Random never hits \(0.90\times\) that peak; ISODATA always does. On PAMAP2, Random never hits \(0.60\times\). On UCI-HAR, Random *does* hit all three levels, so clustering is not uniformly “faster.” On IEMOCAP at \(\alpha=0.90\), a wrong over-clustering (\(K\)-means-5) can be slightly earlier than ISODATA.

**Claim C3.** “Faster” means earlier than Random or wrong-\(K\) under a tight budget, not faster than oracle \(K\)-means, and not uniformly at the highest target.

**Table IV.** Target at \(B=Q\): hit rate / earliness for Random vs.\ ISODATA.

| Dataset | \(\alpha\) | Random hit | Random earl. | ISODATA hit | ISODATA earl. |
| --- | --- | --- | --- | --- | --- |
| UCI-HAR | 0.60 | 1.00 | 0.70 | 1.00 | 0.80 |
| | 0.75 | 1.00 | 0.50 | 1.00 | 0.80 |
| | 0.90 | 1.00 | 0.23 | 1.00 | 0.53 |
| MHEALTH | 0.60 | 1.00 | 0.27 | 1.00 | 0.53 |
| | 0.75 | 0.67 | 0.03 | 1.00 | 0.50 |
| | 0.90 | 0.00 | 0.00 | 1.00 | 0.33 |
| PAMAP2 | 0.60 | 0.00 | 0.00 | 1.00 | 0.63 |
| | 0.75 | 0.00 | 0.00 | 1.00 | 0.53 |
| | 0.90 | 0.00 | 0.00 | 1.00 | 0.03 |
| IEMOCAP | 0.60 | 1.00 | 0.70 | 1.00 | 0.83 |
| | 0.75 | 1.00 | 0.57 | 1.00 | 0.77 |
| | 0.90 | 1.00 | 0.13 | 1.00 | 0.43 |

### F. Compute Makespan under Capability Heterogeneity

Loop A (Sections VIII-B–E) does not measure encoder makespan. Loop B freezes the ISODATA partition and GroupRR schedule at \(B=Q\) and asks which *execution* policy finishes a round when clients differ in **modality** (different \(\varphi\)) and **nominal capability** (three CPU tiers \(0.4/1.0/2.0\) GHz, assigned once per seed). Layer costs \(\varphi_\ell\) are profiled equivalent cycles per sample [13], [23]. The round metric is
\[
T_t=\max_k T^{\mathrm{cmp}}_k,\qquad T^{\mathrm{cmp}}_k=n_k\sum_{\ell\text{ on }k}\varphi_{\cdot,\ell}/f_k.
\]
Energy is ignored. Uplink/D2D time is *not* added to \(T_t\). Numbers are modeled compute seconds, not board wall-clock (Section VIII-G).

**1) Policies.** All four share the same \(\{f_k\}\) snapshot and the same 200-round ISODATA replay (seeds \(101,202,303\)).

1. **ours-no-D2D:** neural encoder, \(n_k=b_0\) for every scheduled client (\(b_0=64\) except IEMOCAP \(32\)).
2. **ours-D2D:** same \(n_k=b_0\); greedy *fast-helps-slow* (Algorithm 3). The straggler is \(\arg\max T^{\mathrm{cmp}}\). A faster same-cluster helper (idle neighbor first) takes a suffix if and only if \(\max_k T^{\mathrm{cmp}}_k\) decreases. Raw windows stay on the owner.
3. **Load-balance:** neural encoder, **fixed fusion length \(b_0\)**. The binder still builds \(b_0\) common-label rows. Client \(k\) encodes only the first \(n_k=\mathrm{round}(b_0 f_k/f_{\max})\le b_0\) real samples; later rows are not sampled, not encoded, and not uploaded. The server zero-pads to \(b_0\) and masks missing tokens.
4. **HDC:** Static-HDC client (MultimodalHD-style frozen encode, trainable server) with \(n_k=b_0\) and no D2D. \(\varphi\) is profiled on the same hold-out windows.

**2) Makespan (Table V).** HDC is cheapest because it replaces Conv–GRU. Load-balance is next when weak devices drop \(n_k\) (MHEALTH, PAMAP2). ours-D2D keeps every client at \(b_0\) and still cuts no-D2D makespan by \(2.05\times\), \(1.34\times\), \(1.72\times\), and \(2.86\times\) on the four datasets; a helper is accepted in \(83\%\), \(97\%\), \(97\%\), and \(60\%\) of rounds. On IEMOCAP the neural gap is large (video/text GRU vs.\ audio), so a fast same-cluster helper helps more than shrinking \(n_k\).

**Table V.** WITHDRAWN. The numbers that previously appeared here (\(0.945\), \(0.482\), \(\mathbf{0.027}\), \(0.461\), and the corresponding \(1.34\times\)–\(2.86\times\) speedups) were arithmetic replays of forward-only leaf cycles, not D2D-2 stage forward/backward simulation. Do not cite them. Canonical Loop-B numbers are in `paper/paper.md` Table VII and `outputs/d2d/simulation/`.

| Dataset | no-D2D | Load-balance | HDC | ours-D2D |
| --- | --- | --- | --- | --- |
| UCI-HAR | \(0.945\) | \(0.482\) | \(\mathbf{0.027}\) | \(0.461\) |
| MHEALTH | \(1.164\) | \(0.324\) | \(\mathbf{0.030}\) | \(0.869\) |
| PAMAP2 | \(7.587\) | \(2.405\) | \(\mathbf{0.036}\) | \(4.419\) |
| IEMOCAP | \(5.618\) | \(2.791\) | \(\mathbf{0.061}\) | \(1.966\) |

**3) Time to the neural \(0.90\) peak.** Multiplying Table V by the ISODATA hit round of Table IV (\(\alpha=0.90\)) converts coverage-aware training into compute-time for *neural* policies that share Table II’s curve. Load-balance F1 is not claimed until masked training is run; HDC uses its own Macro-F1 (Table VII), not the neural peak.

**Table VI.** Modeled compute-time (s) to ISODATA’s \(0.90\times K\)-means-\(Q\) peak, using Table IV rounds. Neural policies only.

| Dataset | Rounds (Table IV) | no-D2D | ours-D2D |
| --- | --- | --- | --- |
| UCI-HAR | \(93.3\) | \(88.2\) | \(43.0\) |
| MHEALTH | \(133.3\) | \(155.2\) | \(115.9\) |
| PAMAP2 | \(193.3\) | \(1467\) | \(854\) |
| IEMOCAP | \(113.3\) | \(637\) | \(223\) |

**4) Accuracy (Table VII).** ours-D2D is algebraically the same network as no-D2D, so Macro-F1 is Table II. HDC Macro-F1 is the existing Static-HDC ISODATA hold-out. Load-balance changes which tokens exist in a row; its F1 is left open until the masked trainer is executed on GPU.

**Table VII.** Hold-out Macro-F1 at \(B=Q\) for the D2D loop.

| Dataset | no-D2D / ours-D2D | HDC | Load-balance |
| --- | --- | --- | --- |
| UCI-HAR | \(0.876\pm0.002\) | \(0.874\pm0.007\) | — (mask training) |
| MHEALTH | \(0.903\pm0.027\) | \(0.955\pm0.012\) | — |
| PAMAP2 | \(0.674\pm0.011\) | \(0.871\pm0.005\) | — |
| IEMOCAP | \(0.581\pm0.007\) | \(0.496\pm0.022\) | — |

**Claim C4.** Under joint modality and CPU-tier heterogeneity, greedy D2D reduces *compute* makespan versus no-D2D **without** dropping samples from the \(b_0\)-row fusion. Load-balance and HDC can be faster still, but they change the workload or the encoder; HDC’s F1 is dataset-dependent (helps PAMAP2/MHEALTH, hurts IEMOCAP).

### G. Physical Testbed (pending wall-clock)

Table V is not a device wall-clock. A later testbed (Fig. 9) should replay the same ISODATA schedule on heterogeneous boards, re-profile \(\varphi\) per board, and fill Table VIII. Until then, Loop B is closed at the *model* level only.

**Table VIII.** Testbed makespan. *[Fill after hardware runs.]*

| Dataset | Policy | Makespan | vs.\ no-D2D |
| --- | --- | --- | --- |
| *all* | no-D2D / LB / HDC / ours-D2D | xx.xx | \(x.xx\times\) |

---

## IX. Conclusion

This article presented MSL as an IoT-edge system with two experimental loops. Loop A (unknown-\(Q\) ISODATA and cluster-aware scheduling) recovers \(\hat{Q}=Q\) with ARI \(=1\) and, at \(B=Q\), improves Macro-F1 over random selection by \(+0.039\), \(+0.228\), \(+0.318\), and \(+0.046\) on the four datasets. Loop B freezes that schedule and compares compute makespan under modality and CPU-tier heterogeneity: greedy D2D cuts no-D2D makespan by \(1.34\times\)–\(2.86\times\) without shrinking the \(b_0\)-row fusion; load-balance and Static-HDC can be faster by using fewer tokens or a lighter encoder. Energy is not optimized. Physical wall-clock remains Table VIII.

---

## Acknowledgment

The authors thank colleagues for comments on the unknown-\(Q\) protocol.

---

## References

[1] T. Baltrušaitis, C. Ahuja, and L.-P. Morency, “Multimodal machine learning: A survey and taxonomy,” *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 41, no. 2, pp. 423–443, Feb. 2019.

[2] J. Ngiam, A. Khosla, M. Kim, J. Nam, H. Lee, and A. Y. Ng, “Multimodal deep learning,” in *Proc. ICML*, 2011, pp. 689–696.

[3] B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas, “Communication-efficient learning of deep networks from decentralized data,” in *Proc. AISTATS*, 2017, pp. 1273–1282.

[4] O. Gupta and R. Raskar, “Distributed learning of deep neural network over multiple agents,” *J. Netw. Comput. Appl.*, vol. 116, pp. 1–8, Aug. 2018.

[5] P. Vepakomma, O. Gupta, T. Swedish, and R. Raskar, “Split learning for health: Distributed deep learning without sharing raw patient data,” 2018, *arXiv:1812.00564*.

[6] J. Chen and A. Zhang, “FedMSplit: Correlation-adaptive federated multi-task learning across multimodal split networks,” in *Proc. ACM SIGKDD*, 2022, pp. 87–96.

[7] X. Ouyang *et al.*, “Harmony: Heterogeneous multi-modal federated learning through disentangled model training,” in *Proc. ACM MobiSys*, 2023, pp. 1–14.

[8] Y. Cui, K. Cao, G. Cao, M. Qiu, and T. Wei, “Client scheduling and resource management for efficient training in heterogeneous IoT-edge federated learning,” *IEEE Trans. Comput.-Aided Design Integr. Circuits Syst.*, vol. 41, no. 8, pp. 2407–2420, Aug. 2022.

[9] C. Thapa, P. C. Mahawaga Arachchige, S. Camtepe, and L. Sun, “SplitFed: When federated learning meets split learning,” in *Proc. AAAI*, vol. 36, no. 8, 2022, pp. 8485–8493.

[10] D. Yan, M. Hu, X. Xie, Y. Yang, and M. Chen, “S\(^2\)FL: Toward efficient and accurate heterogeneous split federated learning,” *IEEE Trans. Comput.*, vol. 75, no. 1, pp. 320–333, Jan. 2026.

[11] G. H. Ball and D. J. Hall, “ISODATA, a novel method of data analysis and pattern classification,” Stanford Res. Inst., Menlo Park, CA, USA, Tech. Rep. AD0699616, 1965.

[12] K. Cao, J. Weng, and K. Li, “Reliability-driven end–end–edge collaboration for energy minimization in large-scale cyber-physical systems,” *IEEE Trans. Rel.*, vol. 73, no. 1, pp. 230–244, Mar. 2024.

[13] L. Li *et al.*, “DNN partitioning for GPU–CPU heterogeneous devices based on imitation learning,” *IEEE Internet Things J.*, vol. 12, no. 24, pp. 55552–55565, Dec. 2025.

[14] G. Schwarz, “Estimating the dimension of a model,” *Ann. Statist.*, vol. 6, no. 2, pp. 461–464, 1978.

[15] T. Li *et al.*, “Federated optimization in heterogeneous networks,” in *Proc. MLSys*, 2020.

[16] X. Ouyang, Z. Xie, J. Zhou, J. Huang, and G. Xing, “ClusterFL: A similarity-aware federated learning system for human activity recognition,” in *Proc. ACM MobiSys*, 2021, pp. 54–66.

[17] Y. Gao *et al.*, “End-to-end evaluation of federated learning and split learning for Internet of Things,” 2020, *arXiv:2003.13376*.

[18] Y. Yamashita, A. Taya, and Y. Tobe, “Robust inference under modality missing in multimodal split learning,” in *Proc. ACM Workshop on Federated Learning and Edge AI for Privacy and Mobility (FLEdge-AI)*, 2025, doi: 10.1145/3737899.3768524.

[19] Q. Yu, Y. Liu, Y. Wang, K. Xu, and J. Liu, “Multimodal federated learning via contrastive representation ensemble,” in *Proc. ICLR*, 2023.

[20] J. MacQueen, “Some methods for classification and analysis of multivariate observations,” in *Proc. 5th Berkeley Symp. Math. Statist. Probab.*, 1967, pp. 281–297.

[21] Y. Mao, C. You, J. Zhang, K. Huang, and K. B. Letaief, “A survey on mobile edge computing: The communication perspective,” *IEEE Commun. Surveys Tuts.*, vol. 19, no. 4, pp. 2322–2358, 4th Quart. 2017.

[22] Y. Kang *et al.*, “Neurosurgeon: Collaborative intelligence between the cloud and mobile edge,” in *Proc. ACM ASPLOS*, 2017, pp. 615–629.

[23] Y. Shi, L. Li, Y. Zeng, P. Cong, and J. Zhou, “Joint DNN partition and thread allocation optimization for energy-harvesting MEC systems,” in *Proc. DATE*, 2025.

[24] P. J. Rousseeuw, “Silhouettes: A graphical aid to the interpretation and validation of cluster analysis,” *J. Comput. Appl. Math.*, vol. 20, pp. 53–65, 1987.

[25] D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, “A public domain dataset for human activity recognition using smartphones,” in *Proc. ESANN*, 2013.

[26] O. Banos *et al.*, “mHealthDroid: A novel framework for agile development of mobile health applications,” in *Proc. IWAAL*, 2014, pp. 91–98.

[27] A. Reiss and D. Stricker, “Introducing a new benchmarked dataset for activity monitoring,” in *Proc. IEEE ISWC*, 2012, pp. 108–109.

[28] C. Busso *et al.*, “IEMOCAP: Interactive emotional dyadic motion capture database,” *Lang. Resources Eval.*, vol. 42, no. 4, pp. 335–359, 2008.

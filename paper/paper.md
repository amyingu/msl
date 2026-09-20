# Modality-Aware Split Learning for Unimodal Clients With Unknown Modalities: Discovery, Scheduling, and D2D Straggler Mitigation

**Abstract**—Multimodal sensing applications increasingly distribute heterogeneous modalities across resource-constrained edge devices. In this setting, each client may possess only one modality, while the server knows neither the modality identity of each client nor the number of modalities. This makes conventional random participation unsuitable for multimodal fusion: under a tight per-round communication budget, a randomly selected client set often misses one or more modalities. This paper presents modality-aware split learning (MSL), a three-stage framework for this setting. First, each client constructs a label-conditioned fingerprint from pairwise distances between latent class centroids, and the server applies the Iterative Self-Organizing Data Analysis Technique (ISODATA) to discover modality clusters without using the true modality count. Second, a cluster-aware round-robin scheduler selects complementary clients and maps discovered clusters to stable fusion slots in a fixed-width server model. Third, we formulate an optional device-to-device (D2D) layer-offloading policy to reduce the synchronous makespan caused by computational stragglers. Experiments on UCI-HAR, MHEALTH, PAMAP2, and IEMOCAP show that ISODATA recovers the true modality partition on all four datasets. At the tight budget of one client per true modality, MSL improves Macro-F1 over random scheduling by 3.9, 22.8, 31.8, and 4.6 percentage points, respectively. The gain decreases as the budget grows, consistent with the increasing probability that random sampling covers all modalities. The D2D component is evaluated with a trace-driven simulator on measured encoder stage profiles; physical wall-clock confirmation and a measured link profile remain pending and are not reported as testbed speedups.

**Index Terms**—Client clustering, device-to-device collaboration, multimodal learning, split learning, straggler mitigation, Internet of Things.

---

## I. Introduction

Multimodal learning combines complementary information from heterogeneous sources such as inertial sensors, physiological signals, audio, video, and language [1], [2]. Although centralized multimodal models can exploit correlations among these sources, moving raw observations to a common server is often undesirable because of privacy, ownership, and communication constraints. Federated learning (FL) keeps raw data local by exchanging model updates [3], whereas split learning (SL) partitions a neural network between clients and a server and exchanges intermediate activations and their gradients [4], [5]. Neither paradigm, by itself, solves the systems problem considered in this paper: physically separate clients hold different and individually unknown modalities, but useful training rounds require a complementary multimodal client set.

We consider a pool of \(N\) unimodal clients. Client \(i\) owns examples from one latent modality \(m_i\), and the server initially knows neither \(m_i\) nor the total number \(Q\) of modalities. At most \(B\) clients can participate in a round. This setting differs from most multimodal FL studies, which assume that modality identities or modality combinations are known [10]–[12]. It also differs from conventional client clustering, whose objective is typically personalization or resource balancing [13], [14]. Here, clustering has a structural role: it determines which clients can jointly form a multimodal training tuple and which input slot their smashed representations occupy at the server.

Random sampling is particularly inefficient when \(B\) is close to \(Q\). If every modality contains \(n\) clients and \(B=Q\), the probability of selecting exactly one client from every modality is

\[
P_{\mathrm{full}}(B=Q)=\frac{n^Q}{\binom{nQ}{Q}}. \tag{1}
\]

For the experimental setting \(n=10\), this probability is approximately \(0.526\), \(0.246\), and \(0.109\) for \(Q=2,3,4\), respectively. Thus, the majority of random rounds can lack a modality even before device heterogeneity and stragglers are considered.

To address this problem, we develop **modality-aware split learning (MSL)**. MSL first pretrains lightweight local encoders and summarizes the label-conditioned geometry of each client by a class-centroid-distance fingerprint. It then uses ISODATA [15] to infer the number and membership of modality clusters. The discovered partition drives a fixed-budget group round-robin scheduler and a stable slot-concatenation fusion head. Finally, because synchronous training remains limited by its slowest participant, we formulate a D2D extension that can move a suffix of a straggler's encoder to an idle neighboring device without transmitting the raw input.

The principal contributions are as follows.

1. We formulate multimodal SL for unimodal clients with unknown modality identities and unknown \(Q\), under a client budget independent of the inferred number of modalities.
2. We propose a label-conditioned latent fingerprint and an unknown-\(Q\) ISODATA discovery procedure. On four datasets, the procedure recovers the true modality partition without using adjusted Rand index (ARI) or the true \(Q\) for hyperparameter selection.
3. We design a modality-cluster-aware scheduler and a fixed eight-slot fusion model. At \(B=Q\), the complete method improves Macro-F1 over random participation by up to 31.8 percentage points.
4. We derive computation, communication, and synchronous-round latency models and give a D2D helper-selection algorithm for mitigating encoder stragglers. Trace-driven simulation uses measured forward/backward stage profiles; the client–server and D2D link rates remain a frozen placeholder until the physical testbed, and Load-Balancing Macro-F1 is not claimed until masked retraining is completed.

The remainder of this paper is organized as follows. Section II reviews related work. Section III presents the system and latency models. Section IV formulates the joint problem and outlines MSL. Sections V–VII describe modality discovery, cluster-aware split training, and D2D collaboration. Section VIII reports the evaluation and limitations, and Section IX concludes the paper.

---

## II. Related Work

### A. Federated and Split Learning

FedAvg established a practical framework for training a common model from decentralized data [3]. SL instead places an early network segment at the data holder and a later segment at a server, transmitting smashed data in the forward pass and cut-layer gradients in the backward pass [4], [5]. SplitFed combines the two paradigms by federating client-side subnetworks while retaining server-side split execution [6]. End-to-end comparisons show that FL and SL have different computation, communication, and privacy tradeoffs in IoT deployments [8]. Importantly, keeping raw inputs local does not constitute a formal privacy guarantee; smashed representations may require complementary defenses in security-sensitive deployments.

Recent work adapts the split location or server training to heterogeneous devices. S\(^2\)FL slides the split point according to computation and bandwidth and balances data used by the server-side model [7]. These approaches assume compatible model semantics across participants. MSL instead asks which unimodal clients should participate together when the modalities themselves are unknown.

### B. Multimodal Federated and Split Learning

FedMSplit handles modality incongruity through correlation-adaptive federated multitask learning across split networks [10]. Harmony separates modality-specific representation learning from multimodal fusion and addresses heterogeneous modality combinations [11]. CreamFL uses contrastive representation ensembles for multimodal federated learning [12]. These methods establish the importance of modality-aware model organization, but they do not study the extreme case in which every client is unimodal and the server must first infer modality membership before constructing a training tuple.

Multimodal SL is less explored. Yamashita *et al.* improve inference robustness when smashed features from known modalities are missing [9]. Their missing-modality problem is complementary to ours: MSL attempts to prevent missing modalities during training through discovery and scheduling, while their method mitigates unavailable features during inference.

Hyperdimensional computing (HDC) offers a lightweight alternative to neural client encoders. MultimodalHD applies HDC to federated learning over heterogeneous sensor modalities [29]. Our Model-Lightweight baseline follows this direction with frozen modality-adapted HDC clients, bit-packed hypervectors, and a trainable server; it retains the MSL data split, discovered clusters, weak binding, and fixed-slot fusion.

### C. Client Clustering and Scheduling

Cui *et al.* use ISODATA to group heterogeneous IoT clients by resource characteristics and jointly manage wireless resources [13]. ClusterFL groups clients by similarity for personalized human-activity recognition [14]. In both cases, clusters improve efficiency or statistical compatibility. MSL instead clusters label-conditioned representations so that each inferred group approximates a physical modality and can occupy a consistent fusion slot.

The proposed discovery stage is compared with three classical alternatives. \(K\)-means requires a specified \(K\) [16]; Gaussian mixture models can select the component count using the Bayesian information criterion (BIC) [17]; and ISODATA can change the number of clusters through iterative split and merge operations [15]. We use the silhouette coefficient [18] only on a development subset to select ISODATA thresholds, while ARI [28] and true modality labels are reserved for post-hoc evaluation.

### D. DNN Partitioning and D2D Collaboration

Mobile edge computing reduces on-device computation by moving workloads toward nearby servers [20]. Neurosurgeon profiles layer execution and communication to select a mobile–cloud DNN partition [19]. More recent partitioners explicitly model heterogeneous processors [22] or jointly optimize partitioning and thread allocation [23]. End–end–edge systems additionally use D2D links so that underutilized neighboring devices can assist overloaded devices [21]. Inspired by these studies, MSL models a helper executing a suffix of the scheduled client's encoder. Unlike dropping the slow client, this preserves its modality contribution to the synchronous fusion round.

---

## III. Multimodal Distributed System and Latency Models

### A. Distributed Learning Architecture

Consider an edge server and a client set \(\mathcal{N}=\{1,\ldots,N\}\). Client \(i\) holds

\[
\mathcal{D}_i=\{(\mathbf{x}_{i,r},y_{i,r})\}_{r=1}^{|\mathcal{D}_i|},
\]

where all \(\mathbf{x}_{i,r}\) belong to one hidden modality \(m_i\in\{1,\ldots,Q\}\), and \(y_{i,r}\in\{1,\ldots,C\}\). The server knows the client identifiers and task label space, but not \(m_i\) or \(Q\). The raw feature dimensions may differ across modalities.

Client \(i\) owns an encoder \(f_i(\cdot;\boldsymbol{\theta}_i)\), and the server owns a fusion classifier \(g(\cdot;\boldsymbol{\omega})\). For a selected set \(\mathcal{S}_t\), \(|\mathcal{S}_t|=B\), client \(i\in\mathcal{S}_t\) computes

\[
\mathbf{h}_i=f_i(\mathbf{x}_i;\boldsymbol{\theta}_i)\in\mathbb{R}^{128} \tag{2}
\]

and uploads \(\mathbf{h}_i\). The server computes the prediction and loss, then returns \(\nabla_{\mathbf{h}_i}\ell\) so that each client can update \(\boldsymbol{\theta}_i\). Thus, raw \(\mathbf{x}_i\) remains local, but intermediate representations and gradients cross the trust boundary.

### B. Multimodal Fusion and Weak Binding

The server uses \(S=8\) fixed slots, where \(S=Q_{\max}\). Let \(\hat m_i\) be client \(i\)'s discovered cluster. For batch example \(r\), the mean token in slot \(s\) is

\[
\bar{\mathbf z}_{r,s}=
\begin{cases}
\dfrac{1}{|\mathcal I_{r,s}|}\sum_{i\in\mathcal I_{r,s}}p(\mathbf h_{i,r}), & |\mathcal I_{r,s}|>0,\\[4pt]
\mathbf 0, & \text{otherwise},
\end{cases} \tag{3}
\]

where \(p(\cdot)\) is a server-side \(128\)-dimensional projection and \(\mathcal I_{r,s}=\{i:\hat m_i=s\}\). Concatenating all slots produces

\[
\mathbf v_r=\rho\!\left([\bar{\mathbf z}_{r,1};\ldots;\bar{\mathbf z}_{r,S}]\right), \qquad
\hat{\mathbf y}_r=g(\mathbf v_r;\boldsymbol{\omega}), \tag{4}
\]

where \(\rho\) is a learned linear projection. A fixed \(S\) keeps the server architecture identical across discovery methods and values of \(\hat Q\).

The training clients do not require timestamp-paired samples. For each scheduled set, the binder finds the labels shared by all selected clients and draws a class-balanced local batch for every shared label. Corresponding positions therefore share a semantic label but need not describe the same physical event. We call this **common-label weak binding**. In contrast, evaluation uses aligned multimodal windows from held-out subjects or sessions.

### C. Local Computation Latency

Let \(L_i\) be the number of encoder layers at client \(i\). For layer \(\ell\), let \(c^{\mathrm f}_{i,\ell}\) and \(c^{\mathrm b}_{i,\ell}\) denote profiled equivalent forward and backward CPU cycles per sample, \(b_t\) the batch size, and \(f_i\) the effective device frequency. The local encoder time is

\[
T^{\mathrm{cmp}}_{i,t}=
\frac{b_t}{f_i}\sum_{\ell=1}^{L_i}
\left(c^{\mathrm f}_{i,\ell}+c^{\mathrm b}_{i,\ell}\right). \tag{5}
\]

Equivalent cycles are obtained from measured layer time and sampled frequency rather than from a universal FLOP-to-cycle coefficient, because kernel efficiency varies across operators and devices [22], [23].

### D. Transmission Latency

Let \(a_i\) and \(g_i\) be the per-sample byte sizes of the smashed activation and returned gradient. With uplink and downlink rates \(R^{\uparrow}_{i0}\) and \(R^{\downarrow}_{0i}\), the split-communication latency is

\[
T^{\mathrm{com}}_{i,t}=
\frac{8b_ta_i}{R^{\uparrow}_{i0}}+
\frac{8b_tg_i}{R^{\downarrow}_{0i}}. \tag{6}
\]

Protocol headers, retransmissions, and contention can be included as an additive measured term. Equation (6) is the idealized payload model used for policy design.

### E. Total Latency per Training Round

Because all selected modalities are fused before the loss is evaluated, the round is synchronous. Let \(T^{\mathrm{srv}}_t\) denote server-side forward, backward, and optimizer time. The baseline round makespan is

\[
T_t=T^{\mathrm{srv}}_t+
\max_{i\in\mathcal S_t}
\left(T^{\mathrm{cmp}}_{i,t}+T^{\mathrm{com}}_{i,t}\right). \tag{7}
\]

The maximizing client is the round straggler. Equation (7) explains why simply improving average client time is insufficient: a helper is useful only when it shortens the critical path without creating a new one.

---

## IV. Problem Formulation and Solution Overview

### A. Problem Formulation

Let \(\mathcal{M}=\{\hat m_i\}_{i=1}^{N}\) be an inferred client partition, \(\pi_t(\mathcal M,B)\) a scheduler, and \(\eta_t\) a possible D2D offloading decision. The learning objective is

\[
\min_{\boldsymbol\theta,\boldsymbol\omega,\mathcal M,\pi,\eta}
\quad
\mathbb E_{t,r}\!left[
\ell\!\left(g(\{f_i(\mathbf x_{i,r})\}_{i\in\mathcal S_t}),y_r\right)
\right] \tag{8}
\]

subject to

\[
|\mathcal S_t|=B,\quad \hat Q\le Q_{\max},\quad
\mathbf x_i\text{ remains at its owner},\quad
\mathbb E[T_t]\le T_{\max}. \tag{9}
\]

Problem (8) mixes discrete clustering, scheduling, and offloading decisions with continuous network optimization. Solving it as one mixed-integer nonlinear program would also entangle statistical and systems effects. We therefore decompose it into three stages: modality discovery, modality-aware split training, and optional latency-aware D2D execution.

### B. MSL Overview

MSL performs the following operations.

1. **Local pretraining and fingerprinting:** each client trains its encoder on its unimodal data, computes one latent centroid per task class, and uploads only the resulting centroid-distance fingerprint.
2. **Unknown-\(Q\) discovery:** the server standardizes the fingerprints and applies ISODATA with development-selected split and merge thresholds.
3. **Cluster-aware split training:** a fixed-budget round-robin scheduler covers discovered clusters, and the server places each selected token in a stable cluster slot.
4. **Optional D2D mitigation:** after layer profiling, the server evaluates feasible cut–helper pairs and accepts an offload only if it reduces the modeled round makespan.

The discovery output is frozen before the three-seed split-training runs. Ground-truth modality labels are used only to report discovery and coverage metrics, not to operate MSL.

---

## V. Modality-Aware Clustering Based on ISODATA

### A. Modality Heterogeneity Observations

Raw feature clustering is inappropriate because modalities have different dimensions and raw samples remain private. Directly comparing independently trained encoder weights is also unreliable because neural parameterizations are not identifiable. MSL instead relies on a weaker observation: after supervised unimodal pretraining, clients of the same modality tend to exhibit similar *relative class geometry*. Pairwise distances among class centroids are invariant to translations and orthogonal changes of basis in latent space, making them more comparable than raw centroid coordinates.

Clustering errors affect learning in two different ways. Merging two true modalities assigns semantically different tokens to one slot and can leave another modality uncovered. Splitting one modality consumes multiple cluster slots and can cause the scheduler to spend its fixed budget on redundant clients. Consequently, estimating \(\hat Q\) is not merely descriptive; it directly controls the construction of multimodal rounds.

### B. Class-Centroid-Distance Fingerprint

For client \(i\), let

\[
\boldsymbol\mu_{i,c}=
\frac{1}{|\mathcal D_{i,c}|}
\sum_{(\mathbf x,y)\in\mathcal D_i:y=c}
f_i(\mathbf x;\boldsymbol\theta_i), \tag{10}
\]

where every formal task class must occur locally. The fingerprint is

\[
\mathbf u_i=
\left[
\|\boldsymbol\mu_{i,c}-\boldsymbol\mu_{i,c'}\|_2
\right]_{1\le c<c'\le C}
\in\mathbb R^{C(C-1)/2}. \tag{11}
\]

For each fingerprint coordinate, the server subtracts the client-wise mean and divides by the client-wise standard deviation. If a coordinate has zero variance, its divisor is set to one.

### C. Unknown-\(Q\) ISODATA

ISODATA begins with two \(K\)-means centers, alternates split and merge phases, removes undersized clusters, and stops after convergence or 20 iterations. A cluster is eligible for splitting when (i) it contains enough clients, (ii) its maximum coordinate-wise standard deviation exceeds \(\tau_{\mathrm{split}}\), and (iii) its mean within-cluster distance exceeds the global mean. The selected center is displaced in both directions along the highest-variance coordinate by \(\gamma\sigma_{\max}\). In a merge phase, disjoint center pairs closer than \(\tau_{\mathrm{merge}}\) are merged, with at most two merges per iteration. The number of clusters is capped at \(Q_{\max}=8\).

The parameters \((\tau_{\mathrm{split}},\tau_{\mathrm{merge}},\gamma)\) are selected by silhouette coefficient on a client development subset [18]. The true \(Q\), ARI, normalized mutual information (NMI), and Hungarian matching accuracy are excluded from selection. This separation is essential: using ARI to tune discovery would leak the hidden modality labels.

**Algorithm 1: Unknown-modality discovery**

1. Locally pretrain each \(f_i\) and compute (10)–(11).
2. Standardize \(\{\mathbf u_i\}_{i=1}^{N}\) at the server.
3. Initialize two clusters with \(K\)-means.
4. Alternate assignment/update and one admissible split or merge operation.
5. Repair clusters smaller than the minimum size and enforce \(1\le\hat Q\le8\).
6. Return contiguous cluster labels \(\hat m_i\in\{0,\ldots,\hat Q-1\}\).

The baselines are \(K\)-means with \(K\in\{2,3,4,5\}\) and GMM+BIC. \(K\)-means with \(K=Q\) is an oracle-count diagnostic rather than a deployable unknown-\(Q\) competitor.

---

## VI. Device–Server Collaborative Split Learning With Multimodal Data

### A. Cluster-Aware Fixed-Budget Scheduling

For every discovered cluster, the scheduler maintains a shuffled client queue and a cyclic cursor. At round \(t\), it rotates the cluster order and allocates the \(B\) selections as uniformly as possible across clusters. When \(B=\hat Q\), it chooses exactly one client from every discovered cluster; when \(B>\hat Q\), every cluster receives \(\lfloor B/\hat Q\rfloor\) clients before the remainder is assigned cyclically. Multiple clients in the same cluster are averaged within their slot according to (3).

For balanced true modality groups, the random full-coverage probability for a general budget \(B\) is

\[
P_{\mathrm{full}}(B)=
\frac{\sum_{j=0}^{Q}(-1)^j\binom{Q}{j}\binom{n(Q-j)}{B}}
{\binom{nQ}{B}}, \tag{12}
\]

with infeasible binomial terms treated as zero. Equation (12) predicts that the advantage of cluster-aware scheduling should shrink as \(B\) approaches \(2Q\), which is tested in Section VIII-D.

### B. Split Forward and Backward Passes

For a weakly bound batch, selected encoders produce client tokens, and the server applies (3)–(4). The server minimizes class-balanced cross-entropy

\[
\mathcal L_t=-\frac{1}{b_t}\sum_{r=1}^{b_t}
\log \hat y_{r,y_r}. \tag{13}
\]

It updates \(\boldsymbol\omega\) and returns each token gradient to its originating client. Client \(i\) then computes

\[
\nabla_{\boldsymbol\theta_i}\mathcal L_t=
\left(\frac{\partial\mathbf h_i}{\partial\boldsymbol\theta_i}\right)^{\!\top}
\nabla_{\mathbf h_i}\mathcal L_t. \tag{14}
\]

Both client and server optimizers use AdamW, and gradients are clipped to norm 5. A round without a common label is skipped rather than populated with incorrectly aligned targets.

### C. Slot Semantics and Baselines

For all clustering methods, canonicalized cluster IDs define stable fusion slots. The Random baseline samples \(B\) clients uniformly without replacement and assigns them to ephemeral slots according to their within-round order. It therefore measures the benefit of the complete modality-aware policy—coverage plus stable slot semantics—not coverage in isolation. A random-slot-permutation ablation is required to quantify these two mechanisms separately and is listed as future work in Section VIII-F.

---

## VII. Device-to-Device Collaboration

### A. Motivation and Assumptions

Dropping a slow client is undesirable when that client supplies the only instance of a required modality. We instead consider a faster neighboring helper \(h\) that executes a suffix of straggler \(i\)'s encoder. An eligible helper is idle in the current training round, belongs to the same discovered modality cluster, has a higher nominal computational capability, and supports the same encoder architecture. The straggler must execute at least the first stage locally, so raw input is never transmitted. Encoder parameters are authenticated and versioned; any parameter or optimizer-state synchronization required during training is included in the measured latency.

### B. Collaborative Latency Model

Let cut \(k\in\{1,\ldots,L_i-1\}\) place layers \(1{:}k\) on client \(i\) and layers \(k+1{:}L_i\) on helper \(h\). Let \(s_{i,k}\) be the bytes per sample at the cut and \(R_{ih}\) the D2D rate. The forward critical-path time is

\[
T^{\mathrm f}_{i\rightarrow h}(k)=
\frac{b_t\sum_{\ell=1}^{k}c^{\mathrm f}_{i,\ell}}{f_i}
+\frac{8b_ts_{i,k}}{R_{ih}}
+\frac{b_t\sum_{\ell=k+1}^{L_i}c^{\mathrm f}_{i,\ell}}{f_h}
+\frac{8b_ta_i}{R^{\uparrow}_{h0}}. \tag{15}
\]

The backward path reverses these operations and includes transmission of the cut-layer gradient. Denote the combined forward/backward value by \(T^{\mathrm{off}}_i(h,k)\). If \(T_h^{\mathrm{own}}\) is the helper's existing load, the candidate round makespan is

\[
T_t(h,k)=T_t^{\mathrm{srv}}+
\max\!\left{
T^{\mathrm{off}}_i(h,k),
T_h^{\mathrm{own}}+T_h^{\mathrm{assist}}(i,k),
\max_{j\in\mathcal S_t\setminus\{i\}}T_j
\right}. \tag{16}
\]

Communication is not an optimization objective in this work. Nevertheless, activation, gradient, serialization, and state-synchronization delays are measured under a fixed link profile and included in (15)–(16). Only candidates satisfying the helper-memory, architecture, neighborhood, and parameter-version constraints are feasible.

### C. Greedy D2D Offloading Policy

**Algorithm 2: Per-round D2D straggler mitigation**

1. Estimate every selected client's baseline latency from the frozen computation profiles and fixed link profile.
2. Sort selected clients by decreasing predicted completion time.
3. For the current straggler \(i^\star\), enumerate unselected, faster, same-cluster helpers and all safe cuts \(k\ge1\).
4. Evaluate (16), including helper occupancy and forward, backward, and state-synchronization delays.
5. Select the feasible helper–cut pair with the largest positive reduction in round makespan.
6. Reserve the helper, update the predicted loads, and continue with the next critical client.
7. Stop when no positive-gain pair remains; clients without an accepted pair execute locally.

This greedy policy implements the “fast helps slow” principle and does not claim global optimality. Ours-D2D changes only execution placement: it uses exactly the same selected clients, examples, model, and optimizer updates as Ours-no-D2D. Their learning curves should therefore coincide up to numerical tolerance.

---

## VIII. Evaluation

### A. Experimental Setup

**Datasets:** UCI-HAR contains smartphone accelerometer and gyroscope streams for six activities [24]. MHEALTH combines accelerometer, gyroscope, magnetometer, and ECG measurements for 12 activities [25]. PAMAP2 uses hand, chest, and ankle inertial units; we use 12 activities, 512-sample windows, and stride 100 [26]. IEMOCAP supplies audio, video, and text for four-class emotion recognition [27].

**Splits:** UCI-HAR uses its official subject split. MHEALTH trains on subjects 1–7 and tests on 8–10. PAMAP2 trains on subjects 101–106, tests on 107–108, and excludes 109. IEMOCAP trains on sessions 1–4 and tests on session 5. There are ten simulated clients per modality.

**Models and protocol:** Time-series clients use temporal convolutional layers followed by a two-layer bidirectional GRU, attention pooling, and a 128-dimensional projection. IEMOCAP uses a Conv-GRU audio encoder and GRU encoders for video and text. The server projects every token to 128 dimensions, mean-pools tokens within each of eight slots, concatenates the slots, and applies a two-layer classifier. Every condition runs for 200 rounds with one update per round and seeds \(\{101,202,303\}\). Evaluation occurs at round 0 and every 20 rounds. Budgets are \(B\in\{Q,Q+1,2Q\}\), with \(B=Q\) designated as the main setting.

**Metrics:** Discovery quality is measured by estimated cluster count, ARI, NMI, and Hungarian-matched clustering accuracy. Classification uses Macro-F1 as the primary metric, with accuracy and weighted-F1 as secondary metrics. Scheduling quality is measured by the fraction of rounds that contain all true modalities. Values are mean (pm) sample standard deviation over three training seeds. Discovery is deterministic for the frozen fingerprints and therefore has zero reported standard deviation.

### B. Unknown-Modality Discovery

Table I reports the post-hoc discovery results. ISODATA estimates the correct \(Q\) and obtains perfect ARI, NMI, and matching accuracy on all four datasets. It therefore matches \(K\)-means supplied with the oracle \(K=Q\). GMM+BIC overestimates the number of UCI-HAR and IEMOCAP modalities and underestimates it on MHEALTH and PAMAP2.

**TABLE I — UNKNOWN-MODALITY DISCOVERY**

| Dataset | Method | \(\hat Q\) | ARI | NMI | H-ACC |
|---|---:|---:|---:|---:|---:|
| UCI-HAR | ISODATA / \(K\)-means-2 | 2 | **1.000** | **1.000** | **1.000** |
|  | GMM+BIC | 4 | 0.480 | 0.673 | 0.600 |
| MHEALTH | ISODATA / \(K\)-means-4 | 4 | **1.000** | **1.000** | **1.000** |
|  | GMM+BIC | 2 | 0.316 | 0.577 | 0.500 |
| PAMAP2 | ISODATA / \(K\)-means-3 | 3 | **1.000** | **1.000** | **1.000** |
|  | GMM+BIC | 2 | 0.554 | 0.734 | 0.667 |
| IEMOCAP | ISODATA / \(K\)-means-3 | 3 | **1.000** | **1.000** | **1.000** |
|  | GMM+BIC | 8 | 0.441 | 0.671 | 0.567 |

These results show that the learned fingerprints contain a strong modality signal under the evaluated partitions. They do not establish that the same frozen thresholds generalize to unseen datasets; cross-dataset threshold transfer remains an open question.

### C. Modality-Cluster-Aware Scheduling

Table II compares Random and ISODATA at \(B=Q\). ISODATA produces full modality coverage in every round and improves Macro-F1 on all datasets. The largest gains occur on MHEALTH and PAMAP2, where the random full-coverage rates are only 0.12 and 0.24. The observed random rates are close to the theoretical probabilities from (1), \(0.109\) and \(0.246\), respectively.

**TABLE II — MAIN RESULTS AT \(B=Q\)**

| Dataset | Random Macro-F1 | MSL Macro-F1 | Gain | Random coverage | MSL coverage |
|---|---:|---:|---:|---:|---:|
| UCI-HAR, \(B=2\) | \(0.837\pm0.033\) | **\(0.876\pm0.002\)** | +0.039 | 0.56 | **1.00** |
| MHEALTH, \(B=4\) | \(0.675\pm0.024\) | **\(0.903\pm0.027\)** | +0.228 | 0.12 | **1.00** |
| PAMAP2, \(B=3\) | \(0.356\pm0.024\) | **\(0.674\pm0.011\)** | +0.318 | 0.24 | **1.00** |
| IEMOCAP, \(B=3\) | \(0.535\pm0.021\) | **\(0.581\pm0.006\)** | +0.046 | 0.24 | **1.00** |

On MHEALTH, \(K\)-means-2 and GMM+BIC merge the four modalities into two clusters and obtain Macro-F1 \(0.498\pm0.018\), below Random. On PAMAP2, the correct-\(K\) result is \(0.674\pm0.011\), while \(K\)-means-2 obtains \(0.474\pm0.035\). These failures support the mechanism underlying MSL: an incorrect partition can be worse than no cluster-aware policy because the scheduler repeatedly constructs incomplete or redundant modality sets.

### D. Budget Sensitivity

Table III shows that the MSL–Random gap generally contracts as more clients are selected. This agrees with (12): a larger \(B\) makes full coverage increasingly likely even without discovery. The exception is not a reversal but a change in which incorrect-\(K\) configuration happens to train best; the unknown-\(Q\) ISODATA result remains tied to the oracle-count \(K\)-means result because their partitions are identical.

**TABLE III — MACRO-F1 VERSUS CLIENT BUDGET**

| Dataset | Budget | Random | MSL | Difference |
|---|---:|---:|---:|---:|
| UCI-HAR | \(Q=2\) | 0.837 | 0.876 | +0.039 |
|  | \(Q+1=3\) | 0.874 | 0.884 | +0.011 |
|  | \(2Q=4\) | 0.888 | 0.895 | +0.007 |
| MHEALTH | \(Q=4\) | 0.675 | 0.903 | +0.228 |
|  | \(Q+1=5\) | 0.710 | 0.896 | +0.186 |
|  | \(2Q=8\) | 0.844 | 0.870 | +0.026 |
| PAMAP2 | \(Q=3\) | 0.356 | 0.674 | +0.318 |
|  | \(Q+1=4\) | 0.464 | 0.698 | +0.234 |
|  | \(2Q=6\) | 0.695 | 0.761 | +0.066 |
| IEMOCAP | \(Q=3\) | 0.535 | 0.581 | +0.046 |
|  | \(Q+1=4\) | 0.548 | 0.586 | +0.038 |
|  | \(2Q=6\) | 0.568 | 0.598 | +0.030 |

### E. Convergence and Time to Target

For seed \(s\), define the reference peak as the maximum Macro-F1 of the \(K\)-means-\(Q\) curve. A method reaches target \(\alpha\in\{0.60,0.75,0.90\}\) at its first evaluation round \(r_s\) satisfying \(F_1(r_s)\ge\alpha F_{1,s}^{\mathrm{peak}}\). Earliness is \((200-r_s)/200\), or zero if the target is never reached.

At MHEALTH \(B=4\), Random never reaches the 0.90 target, whereas MSL reaches it for all three seeds with mean earliness 0.333. At PAMAP2 \(B=3\), Random never reaches even the 0.60 target, whereas MSL reaches the 0.60 and 0.75 targets with earliness 0.633 and 0.533. MSL and \(K\)-means-\(Q\) have identical curves whenever their discovered partitions coincide; accordingly, we do not claim an optimization-speed advantage over the oracle-count baseline.

**Figure placeholders:** Fig. 1 should depict the discovery–scheduling–split-training–D2D pipeline. Figs. 2–5 should use the generated \(B=Q\) convergence plots in the corresponding `outputs/<dataset>/<split>/summary/B*/figures/` directories.

### F. D2D-Assisted Straggler Acceleration

The first two innovations are evaluated by the discovery and scheduling baselines in Sections VIII-B–VIII-E. To isolate the third innovation, all experiments in this subsection fix ISODATA discovery and cluster-aware scheduling. The main setting is \(B=Q\), 200 rounds, and seeds 101, 202, and 303 on all four datasets. Budgets \(Q+1\) and \(2Q\) are reserved for sensitivity analysis.

#### 1) Compared Policies

We compare four policies. **Ours-no-D2D** runs the complete neural encoder at each selected owner. **Ours-D2D** applies Algorithm 2 while replaying exactly the same clients, examples, labels, and optimizer updates as Ours-no-D2D. **Model-Lightweight (HDC)** [29] replaces each neural client encoder with the existing frozen 1000-bit modality-adapted HDC encoder and retains a trainable server. **Load-Balancing** retains the neural encoder and the same scheduled clients but allocates an unequal number of real token positions according to device capability.

Let \(M\) be the server batch size (64 for the three HAR datasets and 32 for IEMOCAP), and let \(q_k\) be client \(k\)'s nominal capability. Load-Balancing assigns

\[
n_k=\max\!\left(n_{\min},
\min\!\left(M,\left\lfloor
M\frac{q_k}{q_{\max,t}}+0.5
\right\rfloor\right)\right), \qquad
q_{\max,t}=\max_{j\in\mathcal S_t}q_j. \tag{17}
\]

The binder first constructs \(M\) deterministically interleaved common-label positions whose per-class counts differ by at most one, and we set \(n_{\min}=C\) so that every selected client contributes at least one position per class. Client \(k\) samples and encodes only the first \(n_k\) real positions. It sends an \(n_k\times d\) representation and position identifiers; unassigned positions are neither sampled nor executed. The server scatters the variable-length tensors into an \(M\times|\mathcal S_t|\times d\) tensor, pads missing entries with zeros, and supplies a sample–client mask to the existing slot fusion. Because at least one selected client has \(n_k=M\), every supervised row contains at least one real representation.

For Load-Balancing, client-level modality coverage is insufficient. We additionally report

\[
\mathrm{TokenCoverage}_t=
\frac{\sum_{r=1}^{M}\sum_{k\in\mathcal S_t}m_{r,k}}
{M|\mathcal S_t|}, \tag{18}
\]

and the fraction of rows containing at least one valid token from every discovered modality. These quantities expose the statistical price of reducing weak-client computation.

#### 2) Trace-Driven Simulation

The simulator consumes measured forward/backward stage times, activation and gradient sizes, server compute time, and a frozen nominal-capability assignment. Communication is held at one measured client–server/D2D link profile: serialization and transfer delay are included in end-to-end latency, but bandwidth and energy are not optimized. The main study varies compute heterogeneity, straggler proportion, and the availability of faster same-cluster helpers.

**TABLE IV — TRACE-DRIVEN SYSTEM PARAMETERS**

| Parameter | Main value | Sensitivity |
|---|---|---|
| Discovery/scheduling | ISODATA, cluster-aware | Fixed |
| Client budget | \(B=Q\) | \(Q+1,2Q\) |
| Server batch \(M\) | 64; IEMOCAP 32 | Fixed |
| Nominal capability ratios | moderate \(0.4:1.0:2.0\) GHz | homogeneous \(1:1:1\); severe \(0.2:1.0:2.5\) GHz |
| Straggler proportion | one slow/mid/fast cycle per discovered cluster | implied by the frozen tier assignment |
| Faster same-cluster helpers | unscheduled, same ISODATA cluster, higher Hz | homogeneous has none |
| Client–server/D2D link | placeholder \(10\) Mbps / \(50\) Mbps, \(2\) ms RTT | not optimized; replace after testbed |
| Seeds/rounds | 3/200 | Fixed |

Each full-model encoder must be reprofiled for forward and backward execution at safe stage boundaries; the current forward-only leaf profiles are insufficient for training-time D2D results. Every simulated round records predicted makespan, selected helper/cut, \(n_k\), mask density, encoded samples, D2D bytes, state-synchronization bytes, and decision overhead.

#### 3) Completed HDC Learning Results

The learning component of Model-Lightweight is already complete at \(B=Q\) over three seeds. Table V reports its Macro-F1. The recorded single-machine training times are not used as heterogeneous-device latency results; HDC client and server execution must be profiled under the same system protocol as the other policies.

**TABLE V — MODEL-LIGHTWEIGHT (HDC) ACCURACY AT \(B=Q\)**

| Dataset | Macro-F1 |
|---|---:|
| UCI-HAR | \(0.874\pm0.007\) |
| MHEALTH | \(0.955\pm0.012\) |
| PAMAP2 | \(0.871\pm0.005\) |
| IEMOCAP | \(0.496\pm0.022\) |

#### 4) Physical Testbed

The physical experiment should contain at least one weak client, one faster same-cluster helper, and one server on a controllable network. The final manuscript must identify the processor, memory, operating system, framework version, thread count, frequency policy, and network interface. CPU affinity and dynamic frequency must be controlled or logged. Link rates and round-trip times are measured once to instantiate the fixed link profile.

**TABLE VI — PHYSICAL TESTBED CONFIGURATION**

| Role | Device/processor | Memory | Threads/frequency policy | Network | Software |
|---|---|---:|---|---|---|
| Weak client | TBD | TBD | TBD | TBD | TBD |
| Fast helper | TBD | TBD | TBD | TBD | TBD |
| Edge server | TBD | TBD | TBD | TBD | TBD |

Ours-no-D2D and Ours-D2D replay identical saved schedules and minibatches. Before latency is reported, their logits, losses, cut gradients, parameter gradients, and updated parameters must agree within a predefined numerical tolerance. Load-Balancing replays the same client IDs and label positions but applies (17) and the corresponding masks. HDC uses its frozen training-only-selected mapping and an independent server checkpoint.

#### 5) Metrics and Closed-Loop Evidence

The primary systems metrics are mean and P95 synchronous round latency. Secondary metrics are encoded samples, valid tokens per second, D2D bytes, helper utilization, policy-decision overhead, and accepted-offload rate. Energy is outside the scope of this work.

Round latency alone is not a fair comparison because HDC changes the model and Load-Balancing reduces valid tokens. We therefore report: (i) final Macro-F1 after 200 rounds; (ii) time to 0.60, 0.75, and 0.90 of the same-seed Ours-no-D2D peak; (iii) Macro-F1 at fixed wall-clock budgets; and (iv) actual encoded samples required to reach each target. Ours-D2D and Ours-no-D2D should have the same per-round learning curve, so their comparison isolates systems acceleration. HDC and Load-Balancing are evaluated as latency–accuracy tradeoffs.

**TABLE VII — TRACE-DRIVEN CLIENT-PATH MAKESPAN AT \(B=Q\), 200 ROUNDS \(\times\) 3 SEEDS**

Times are seconds from measured stage cycles mapped onto the frozen frequency tiers, plus the placeholder link model. They are **not** device wall-clock. \(T^{\mathrm{srv}}\) is not yet profiled. HDC time is client forward plus a 125-byte payload only. Time-to-target is omitted until those times can be composed with the learning curves. Encoded-sample counts are \(200\times 3\times B\times M\) for full-token policies and that quantity times TokenCoverage for Load-Balancing. Macro-F1 is taken only from completed training runs.

| Setting | Dataset | Policy | Mean | P95 | Encoded samples | Token cov. | D2D bytes/round | Accept | Macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Moderate | UCI-HAR | Ours-no-D2D | 3.662 | 5.984 | 76800 | 1.00 | 0 | — | \(0.876\pm0.002\) (Table II) |
|  |  | Ours-D2D | 2.995 | 4.316 | 76800 | 1.00 | \(5.89\times10^{6}\) | 0.40 | pending numerical equivalence |
|  |  | Load-Balancing | 2.224 | 5.984 | 57820 | 0.753 | 0 | — | pending masked training |
|  |  | HDC | 0.047 | 0.074 | 76800 | 1.00 | 0 | — | \(0.874\pm0.007\) (Table V) |
|  | MHEALTH | Ours-no-D2D | 5.138 | 5.876 | 153600 | 1.00 | 0 | — | \(0.903\pm0.027\) |
|  |  | Ours-D2D | 4.474 | 5.738 | 153600 | 1.00 | \(1.18\times10^{7}\) | 0.80 | pending numerical equivalence |
|  |  | Load-Balancing | 1.362 | 2.389 | 88040 | 0.573 | 0 | — | pending masked training |
|  |  | HDC | 0.045 | 0.058 | 153600 | 1.00 | 0 | — | \(0.955\pm0.012\) |
|  | PAMAP2 | Ours-no-D2D | 24.740 | 32.177 | 115200 | 1.00 | 0 | — | \(0.674\pm0.011\) |
|  |  | Ours-D2D | 20.880 | 31.548 | 115200 | 1.00 | \(4.48\times10^{7}\) | 0.60 | pending numerical equivalence |
|  |  | Load-Balancing | 9.289 | 32.177 | 73880 | 0.641 | 0 | — | pending masked training |
|  |  | HDC | 0.066 | 0.077 | 115200 | 1.00 | 0 | — | \(0.871\pm0.005\) |
|  | IEMOCAP | Ours-no-D2D | 334.023 | 575.880 | 57600 | 1.00 | 0 | — | \(0.581\pm0.006\) |
|  |  | Ours-D2D | 130.054 | 138.653 | 57600 | 1.00 | \(7.22\times10^{7}\) | 0.70 | pending numerical equivalence |
|  |  | Load-Balancing | 163.418 | 575.880 | 36720 | 0.638 | 0 | — | pending masked training |
|  |  | HDC | 0.259 | 0.431 | 57600 | 1.00 | 0 | — | \(0.496\pm0.022\) |
| Severe | UCI-HAR | Ours-no-D2D | 6.638 | 11.913 | 76800 | 1.00 | 0 | — | Table II |
|  |  | Ours-D2D | 3.492 | 5.004 | 76800 | 1.00 | \(9.81\times10^{6}\) | 0.67 | pending numerical equivalence |
|  |  | Load-Balancing | 2.903 | 11.913 | 53900 | 0.702 | 0 | — | pending masked training |
|  |  | HDC | 0.078 | 0.139 | 76800 | 1.00 | 0 | — | Table V |
|  | MHEALTH | Ours-no-D2D | 9.988 | 11.695 | 153600 | 1.00 | 0 | — | Table II |
|  |  | Ours-D2D | 7.105 | 11.419 | 153600 | 1.00 | \(1.32\times10^{7}\) | 0.90 | pending numerical equivalence |
|  |  | Load-Balancing | 1.956 | 2.379 | 81080 | 0.528 | 0 | — | pending masked training |
|  |  | HDC | 0.080 | 0.108 | 153600 | 1.00 | 0 | — | Table V |
|  | PAMAP2 | Ours-no-D2D | 46.451 | 64.297 | 115200 | 1.00 | 0 | — | Table II |
|  |  | Ours-D2D | 30.226 | 63.039 | 115200 | 1.00 | \(5.72\times10^{7}\) | 0.77 | pending numerical equivalence |
|  |  | Load-Balancing | 13.026 | 64.297 | 68960 | 0.599 | 0 | — | pending masked training |
|  |  | HDC | 0.118 | 0.146 | 115200 | 1.00 | 0 | — | Table V |
|  | IEMOCAP | Ours-no-D2D | 557.453 | 1151.730 | 57600 | 1.00 | 0 | — | Table II |
|  |  | Ours-D2D | 110.738 | 124.655 | 57600 | 1.00 | \(7.22\times10^{7}\) | 0.70 | pending numerical equivalence |
|  |  | Load-Balancing | 198.976 | 1151.730 | 33520 | 0.582 | 0 | — | pending masked training |
|  |  | HDC | 0.455 | 0.857 | 57600 | 1.00 | 0 | — | Table V |

A homogeneous control (\(1.0\) GHz for every client) yields identical Ours-no-D2D, Ours-D2D, and Load-Balancing times, zero accepted offloads, and TokenCoverage \(=1\). That is the expected no-straggler outcome of Algorithm 2 and (17), not a tuned table. Under moderate and severe tiers, Ours-D2D reduces mean client-path time relative to Ours-no-D2D on every dataset while keeping every scheduled client at full \(M\) tokens. Load-Balancing is often faster still, but it drops TokenCoverage to \(0.53\)–\(0.75\) and FullModalRowRate to \(0.21\)–\(0.51\); its P95 can match Ours-no-D2D whenever the current straggler is also \(q_{\max,t}\) and therefore keeps \(n_k=M\). HDC client-forward time is one to three orders of magnitude smaller than the neural encoder path, at the Macro-F1 already measured in Table V. The large IEMOCAP neural times are dominated by a measured audio-GRU backward cost of \(6.96\times10^{9}\) cycles/sample; they should be re-profiled on the testbed rather than scaled by a constant. Source files: `outputs/d2d/encoder-profile/stage_profiles.jsonl`, `outputs/d2d/encoder-profile/hdc_encoder_profiles.csv`, `outputs/d2d/simulation/{homogeneous,moderate,severe}/summary.json`.

The result discussion answers three distinct questions rather than declaring one universal winner: whether Ours-D2D shortens an identical learning trajectory; whether HDC provides a favorable representation-efficiency tradeoff; and how much accuracy Load-Balancing sacrifices as token/full-modal-row coverage decreases. Only the first half of the first question and the HDC accuracy side of the second question are closed. Physical MAPE against Table VI remains open.

#### 6) Sensitivity, Ablations, and Limitations

The D2D sensitivity study varies nominal capability ratios, straggler proportion, helper count, and client budget while holding the link profile fixed. Required Ours-D2D ablations remove the helper-load term, fix the cut at the encoder midpoint, or disable the positive-gain guard. Load-Balancing sweeps \(n_{\min}\) and capability ratios and plots Macro-F1 against TokenCoverage and full-modal-row rate.

Three additional limitations delimit the current learning evidence. First, the current Random comparison changes both modality coverage and slot stability; a stable-slot/random-coverage factorial ablation is needed to separate the two effects. Second, the four datasets have at most four modalities and balanced simulated client counts, so scalability to large and imbalanced modality pools remains untested. Third, label-conditioned fingerprints require a common task label space and local examples of every formal class. Missing local classes will require masked distances or another fingerprint design.

---

## IX. Conclusion

This paper studied split learning when modalities are physically distributed across unimodal clients and are initially unknown to the server. MSL represents each client by a class-centroid-distance fingerprint, discovers modality groups with unknown-\(Q\) ISODATA, and uses those groups for fixed-budget round-robin scheduling and stable slot-concatenation fusion. ISODATA recovered the true modality partition on UCI-HAR, MHEALTH, PAMAP2, and IEMOCAP. Under the tight budget \(B=Q\), MSL improved Macro-F1 over random scheduling by 3.9–31.8 percentage points, with the largest gains in regimes where random modality coverage was least likely. The advantage decreased at larger budgets, as predicted by the coverage analysis. We further formulated a computation-focused D2D policy in which faster same-cluster devices assist slower owners without changing the learning trajectory. Trace-driven simulation on measured encoder stages shows a mean client-path reduction for Ours-D2D under heterogeneous frequencies, a larger but statistically costly reduction for Load-Balancing, and a much cheaper client-forward path for HDC. Remaining steps are numerical equivalence of the D2D runtime, masked Load-Balancing training, a measured link profile, and physical testbed MAPE.

---

## References

[1] T. Baltrušaitis, C. Ahuja, and L.-P. Morency, “Multimodal machine learning: A survey and taxonomy,” *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 41, no. 2, pp. 423–443, Feb. 2019, doi: 10.1109/TPAMI.2018.2798607.

[2] J. Ngiam, A. Khosla, M. Kim, J. Nam, H. Lee, and A. Y. Ng, “Multimodal deep learning,” in *Proc. 28th Int. Conf. Mach. Learn. (ICML)*, 2011, pp. 689–696.

[3] H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas, “Communication-efficient learning of deep networks from decentralized data,” in *Proc. 20th Int. Conf. Artif. Intell. Statist. (AISTATS)*, 2017, pp. 1273–1282.

[4] O. Gupta and R. Raskar, “Distributed learning of deep neural network over multiple agents,” *J. Netw. Comput. Appl.*, vol. 116, pp. 1–8, Aug. 2018, doi: 10.1016/j.jnca.2018.05.003.

[5] P. Vepakomma, O. Gupta, T. Swedish, and R. Raskar, “Split learning for health: Distributed deep learning without sharing raw patient data,” arXiv:1812.00564, 2018.

[6] C. Thapa, P. C. M. Arachchige, S. Camtepe, and L. Sun, “SplitFed: When federated learning meets split learning,” in *Proc. AAAI Conf. Artif. Intell.*, vol. 36, no. 8, 2022, pp. 8485–8493, doi: 10.1609/aaai.v36i8.20825.

[7] D. Yan, M. Hu, X. Xie, Y. Yang, and M. Chen, “S\(^2\)FL: Toward efficient and accurate heterogeneous split federated learning,” *IEEE Trans. Comput.*, vol. 75, no. 1, pp. 320–334, Jan. 2026, doi: 10.1109/TC.2025.3626198.

[8] Y. Gao *et al.*, “End-to-end evaluation of federated learning and split learning for Internet of Things,” in *Proc. IEEE 39th Symp. Reliable Distrib. Syst. (SRDS)*, 2020, pp. 91–100, doi: 10.1109/SRDS51746.2020.00017.

[9] Y. Yamashita, A. Taya, and Y. Tobe, “Robust inference under modality missing in multimodal split learning,” in *Proc. Federated Learning Edge AI Privacy Mobility (FLEdge-AI)*, 2025, pp. 59–65, doi: 10.1145/3737899.3768524.

[10] J. Chen and A. Zhang, “FedMSplit: Correlation-adaptive federated multi-task learning across multimodal split networks,” in *Proc. 28th ACM SIGKDD Conf. Knowl. Discovery Data Mining*, 2022, pp. 87–96, doi: 10.1145/3534678.3539384.

[11] X. Ouyang *et al.*, “Harmony: Heterogeneous multi-modal federated learning through disentangled model training,” in *Proc. 21st Annu. Int. Conf. Mobile Syst., Appl. Services (MobiSys)*, 2023, pp. 530–543, doi: 10.1145/3581791.3596844.

[12] Q. Yu, Y. Liu, Y. Wang, K. Xu, and J. Liu, “Multimodal federated learning via contrastive representation ensemble,” in *Proc. Int. Conf. Learn. Representations (ICLR)*, 2023.

[13] Y. Cui, K. Cao, G. Cao, M. Qiu, and T. Wei, “Client scheduling and resource management for efficient training in heterogeneous IoT-edge federated learning,” *IEEE Trans. Comput.-Aided Design Integr. Circuits Syst.*, vol. 41, no. 8, pp. 2407–2420, Aug. 2022, doi: 10.1109/TCAD.2021.3110743.

[14] X. Ouyang, Z. Xie, J. Zhou, G. Xing, and J. Huang, “ClusterFL: A clustering-based federated learning system for human activity recognition,” *ACM Trans. Sensor Netw.*, vol. 19, no. 1, pp. 1–32, Feb. 2023, doi: 10.1145/3554980.

[15] G. H. Ball and D. J. Hall, “ISODATA, a novel method of data analysis and pattern classification,” Stanford Research Institute, Menlo Park, CA, USA, Tech. Rep. AD-699616, 1965.

[16] J. MacQueen, “Some methods for classification and analysis of multivariate observations,” in *Proc. 5th Berkeley Symp. Math. Statist. Probability*, vol. 1, 1967, pp. 281–297.

[17] G. Schwarz, “Estimating the dimension of a model,” *Ann. Statist.*, vol. 6, no. 2, pp. 461–464, Mar. 1978, doi: 10.1214/aos/1176344136.

[18] P. J. Rousseeuw, “Silhouettes: A graphical aid to the interpretation and validation of cluster analysis,” *J. Comput. Appl. Math.*, vol. 20, pp. 53–65, Nov. 1987, doi: 10.1016/0377-0427(87)90125-7.

[19] Y. Kang *et al.*, “Neurosurgeon: Collaborative intelligence between the cloud and mobile edge,” in *Proc. 22nd Int. Conf. Architectural Support Program. Lang. Operating Syst. (ASPLOS)*, 2017, pp. 615–629, doi: 10.1145/3037697.3037698.

[20] Y. Mao, C. You, J. Zhang, K. Huang, and K. B. Letaief, “A survey on mobile edge computing: The communication perspective,” *IEEE Commun. Surveys Tuts.*, vol. 19, no. 4, pp. 2322–2358, 4th Quart. 2017, doi: 10.1109/COMST.2017.2745201.

[21] K. Cao, J. Weng, and K. Li, “Reliability-driven end–end–edge collaboration for energy minimization in large-scale cyber-physical systems,” *IEEE Trans. Rel.*, vol. 73, no. 1, pp. 230–244, Mar. 2024, doi: 10.1109/TR.2023.3297124.

[22] L. Li, T. Liu, M. Zhao, P. Cong, Z. Wu, and J. Zhou, “DNN partitioning for GPU–CPU heterogeneous devices based on imitation learning,” *IEEE Internet Things J.*, vol. 12, no. 24, pp. 55552–55565, Dec. 2025, doi: 10.1109/JIOT.2025.3624053.

[23] Y. Shi, L. Li, Y. Zeng, P. Cong, and J. Zhou, “Joint DNN partition and thread allocation optimization for energy-harvesting MEC systems,” in *Proc. Design, Automation Test Eur. Conf. (DATE)*, 2025.

[24] D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, “A public domain dataset for human activity recognition using smartphones,” in *Proc. 21st Eur. Symp. Artif. Neural Netw., Comput. Intell. Mach. Learn. (ESANN)*, 2013, pp. 437–442.

[25] O. Banos *et al.*, “mHealthDroid: A novel framework for agile development of mobile health applications,” in *Proc. 6th Int. Work-Conf. Ambient Assisted Living Daily Activities (IWAAL)*, 2014, pp. 91–98, doi: 10.1007/978-3-319-13105-4_14.

[26] A. Reiss and D. Stricker, “Introducing a new benchmarked dataset for activity monitoring,” in *Proc. 16th Int. Symp. Wearable Comput. (ISWC)*, 2012, pp. 108–109, doi: 10.1109/ISWC.2012.13.

[27] C. Busso *et al.*, “IEMOCAP: Interactive emotional dyadic motion capture database,” *Lang. Resources Eval.*, vol. 42, no. 4, pp. 335–359, Dec. 2008, doi: 10.1007/s10579-008-9076-6.

[28] L. Hubert and P. Arabie, “Comparing partitions,” *J. Classification*, vol. 2, no. 1, pp. 193–218, Dec. 1985, doi: 10.1007/BF01908075.

[29] Q. Zhao, X. Yu, S. Hu, and T. Rosing, “MultimodalHD: Federated learning over heterogeneous sensor modalities using hyperdimensional computing,” in *Proc. Design, Automation Test Eur. Conf. Exhib. (DATE)*, 2024, pp. 1–6, doi: 10.23919/DATE58400.2024.10546794.

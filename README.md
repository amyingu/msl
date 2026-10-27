# MSL

[中文](#中文) | [English](#english)

> Formal-paper experiments on `exp/formal-msl` are governed by
> [`FORMAL_PROTOCOL.md`](FORMAL_PROTOCOL.md). The README commands for
> `run_scheduling.py` / `run_d2d.py` describe the historical JSON workflow;
> `run_d2d.py` requires explicit legacy acknowledgement and is not a formal CSV
> publication entrypoint.

## 中文

### 项目简介

MSL 面向“客户端各自持有单一模态、服务器不知道真实模态分组和模态数量”的多模态拆分学习场景。完整流程包括：

1. 四个数据集的预处理、固定 holdout 和每模态 10 客户端划分；
2. 客户端预训练、指纹提取、无监督 ISODATA 参数搜索、聚类和动态分组融合训练；
3. 最新四策略 D2D 慢客户端加速仿真；
4. 与每次运行一一对应的 CSV/XLSX 表格和 PDF/PNG 图。

融合层根据本次聚类得到的组数动态构造，不使用固定 8-slot 或静态融合协议。

### 实验方法

调度训练一次运行以下全部方法：Random、KMeans-2/3/4、GMM+BIC、ISODATA、Centralized-Weak 和 Centralized-Paired。D2D 实验包含 Ours w/o D2D、Load Balance、HDC 和 Ours D2D。

### 无监督 ISODATA 参数选择

聚类前，服务器可以访问本轮所有客户端上传的标准化指纹。参数搜索只使用这些指纹，并按以下顺序排序 243 个候选：

```text
valid_rate → aggregate_silhouette → structural_convergence_rate → stability → deterministic tie-break
```

参数冻结前不读取真实模态标签、真实模态数 Q、ARI、NMI、Hungarian accuracy 或 exact partition。真实标签只在唯一参数确定后用于事后聚类指标。搜索协议与候选表随运行结果保存。

### 安装

推荐使用 Conda：

```bash
conda env create -f environment.yml
conda activate msl
pip install -e .
```

也可在已有 Python 环境中安装：

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

正式 GPU 实验使用 CUDA；单元测试使用 CPU 和合成数据即可完成。

### 数据获取

仓库不包含原始数据或处理后数据。请从官方来源获取：

- [UCI-HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [MHEALTH](https://archive.ics.uci.edu/dataset/319/mhealth+dataset)
- [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring)
- [IEMOCAP](https://sail.usc.edu/iemocap/release_form.php)（需按官方要求申请）

放置目录：

```text
local/datasets/
├── UCI-HAR/
├── MHEALTH/
├── PAMAP2/
└── IEMOCAP/
```

`scripts/prepare_data.py` 会检查 IEMOCAP 特征缓存；缓存缺失时自动完成音频、文本和视频预处理。

四个数据集的正式 holdout、客户端划分和训练默认值位于 `configs/data/`。正式调度和 D2D 配置分别位于 `configs/scheduling/default.yaml` 与 `configs/d2d/default.yaml`。CLI 可选择其他配置文件，但每次运行都会保存实际解析后的配置。

### 三阶段完整复现

每次启动新实验前，先将已有 `local/results/` 手动归档到 `local/result_snapshots/`。入口脚本检测到已有结果时会拒绝创建新实验，避免覆盖。

推荐从仓库根目录一键执行完整流程：

```bash
bash run_experiment.sh
```

可通过环境变量覆盖运行资源，例如：

```bash
MSL_WORKERS=2 MSL_DEVICE=cuda:0 bash run_experiment.sh
```

也可以分阶段执行：

```bash
conda run -n msl python scripts/prepare_data.py

conda run -n msl python scripts/run_scheduling.py \
  --workers 4 \
  --device cuda

conda run -n msl python scripts/run_d2d.py \
  --workers 4 \
  --device cuda
```

调度流水线依次执行：指纹预训练与提取、无标签搜索、参数冻结、全部聚类、Centralized-Weak、质量阈值冻结、全部调度训练、Centralized-Paired、结果汇总。质量目标为 `0.60/0.75/0.80/0.90 × F_ref`，其中 `F_ref` 是 Centralized-Weak 每个 seed 最后五次评估的均值再跨 seed 平均。

正式结果不保留最终模型 checkpoint。客户端预训练编码器只在 scheduling 与 D2D 之间临时保留，D2D 完成后自动删除。

### 结果目录

当前正式结果使用固定且扁平的目录：

```text
local/results/
├── README.md
├── status.json
├── runs/
│   ├── scheduling/
│   │   ├── QUALITY_TARGETS.json
│   │   └── <dataset>/
│   │       ├── dataset.pt
│   │       ├── partition/
│   │       ├── fingerprints/
│   │       ├── isodata_search/{candidates.csv,selection.json}
│   │       ├── clustering/{assignments.csv,metrics.csv}
│   │       └── training/{centralized,M1,M2,M3}/
│   └── d2d/
│       ├── profiles/
│       └── <dataset>/M*/seed_*/
└── output/
    ├── scheduling/<dataset>/{*.csv,*.xlsx,figures/}
    └── d2d/<dataset>/{*.csv,*.xlsx,figures/}
```

`README.md` 记录完整配置、命令、Git 状态和环境；`status.json` 记录机器可读的阶段状态；`runs` 保存唯一一份预处理数据、指纹、搜索证据、聚类分配、合并后的训练记录和 D2D trace；`output` 保存对应的 CSV/XLSX 表格与 PDF/PNG 图。固定 holdout、run-id 和方法空目录不再占用层级。

可单独重新整理调度结果并选择绘图方法：

```bash
conda run -n msl python scripts/run_scheduling.py \
  --report-only \
  --methods isodata gmm_bic centralized_weak centralized_paired
```

D2D 表格和图片可通过 `scripts/run_d2d.py --report-only` 从已完成的原始结果重新生成。

### 验证

```bash
conda run -n msl python -m compileall -q src scripts tests
PYTHONPATH=src conda run -n msl python -c "import msl.protocol, msl.discovery.stage, msl.train.trainer, msl.d2d.formal"
conda run -n msl pytest -q
```

测试仅使用合成数据，不读取真实数据、历史快照或 `local/results/`。

### 第三方方法说明

HDC 实现参考 `QuanlingZhao/DATE-24-MultimodalHD` 的 commit `229aaa0c8ed4c3c6259b02317dbaebc4caed9064`，本仓库保留独立实现与对应测试。数据集和第三方依赖仍受各自许可证约束。

## English

### Overview

MSL targets multimodal split learning where each client owns one modality and the server does not know the true modality partition or the true number of modalities. The repository provides preprocessing and frozen client partitions, label-free clustering with dynamic-group scheduling training, and the latest four-policy D2D simulation. Each run produces paired CSV/XLSX tables and PDF/PNG figures. The historical fixed eight-slot protocol is not used.

One scheduling run executes Random, KMeans-2/3/4, GMM+BIC, ISODATA, Centralized-Weak, and Centralized-Paired. D2D compares Ours w/o D2D, Load Balance, HDC, and Ours D2D.

### Label-free ISODATA selection

Before clustering, the server may use all standardized client fingerprints in the current cohort. The 243 candidates are ranked by valid rate, aggregate silhouette, structural convergence rate, stability, and a deterministic tie-break, in that order.

True modality labels, true Q, ARI, NMI, Hungarian accuracy, and exact partition are unavailable during selection. They are opened only after one configuration has been frozen and are used solely for post-hoc diagnostics.

### Installation

```bash
conda env create -f environment.yml
conda activate msl
pip install -e .
```

Alternatively:

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

CUDA is used for formal experiments. Unit tests run on CPU with synthetic data.

### Datasets

Raw and processed datasets are not distributed. Obtain them from the official [UCI-HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), [MHEALTH](https://archive.ics.uci.edu/dataset/319/mhealth+dataset), [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring), and [IEMOCAP](https://sail.usc.edu/iemocap/release_form.php) pages, then place them under `local/datasets/`. IEMOCAP requires its official access process.

`scripts/prepare_data.py` validates the IEMOCAP feature cache and automatically performs audio, text, and video preprocessing when it is missing.

Frozen dataset settings live in `configs/data/`; scheduling and D2D defaults live in `configs/scheduling/default.yaml` and `configs/d2d/default.yaml`.

### End-to-end reproduction

Run the complete workflow from the repository root:

```bash
bash run_experiment.sh
```

Runtime resources can be overridden, for example:

```bash
MSL_WORKERS=2 MSL_DEVICE=cuda:0 bash run_experiment.sh
```

The same workflow can be run stage by stage:

```bash
conda run -n msl python scripts/prepare_data.py
conda run -n msl python scripts/run_scheduling.py \
  --workers 4 --device cuda
conda run -n msl python scripts/run_d2d.py \
  --workers 4 --device cuda
```

Before a new formal run, manually archive the existing `local/results/` directory under `local/result_snapshots/`. The entry point refuses to overwrite an existing results tree. Quality targets are `0.60/0.75/0.80/0.90 × F_ref`, where `F_ref` is derived from the final five Centralized-Weak evaluations per seed and then averaged across seeds. Final model checkpoints and temporary encoder caches are not retained.

### Results and validation

Raw artifacts are stored under `local/results/runs/{scheduling,d2d}/`; matching tables and figures are stored under `local/results/output/{scheduling,d2d}/`. `README.md` records the resolved configuration and environment, while `status.json` records machine-readable stage status. Rebuild selected scheduling plots with `scripts/run_scheduling.py --report-only --methods ...`; rebuild D2D reports with `scripts/run_d2d.py --report-only`.

```bash
conda run -n msl python -m compileall -q src scripts tests
PYTHONPATH=src conda run -n msl python -c "import msl.protocol, msl.discovery.stage, msl.train.trainer, msl.d2d.formal"
conda run -n msl pytest -q
```

Tests use synthetic data only and do not read real datasets, archived results, or `local/results/`.

### License

The code is released under the MIT License. Dataset and third-party dependency licenses remain separate.

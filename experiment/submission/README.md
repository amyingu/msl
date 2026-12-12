# 三数据集投稿实验

以下命令从仓库根目录运行。使用项目开发环境的 Python 3.11，GPU 负责训练，计时标定和回放使用 Linux CPU。主实验的计算基准是提交 `14a7a98`。新增的 `isodata_mean` 方法只替换服务器融合模块。其余入口沿用原默认值。

## 输入和复用

`MSL_PILOT` 下需有已完成的 `preparation`、`training/M1`、`ablations/encoder/M1` 及原运行清单。`MSL_PROFILES` 需是同一份准备数据校准的默认设备模型。下面的三个路径也是本次运行使用的默认值。重跑时改用新的空 `MSL_OUT`。计时按当前实现要求从服务器测量文件校验数据和分组哈希。切勿将不同划分混到同一目录。

```bash
export MSL_PILOT=outputs/pilot-m1-09z8l21q
export MSL_PROFILES=outputs/baseline-check-v1/profiles
export MSL_OUT=outputs/submission-v1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
datasets=(--dataset uci_har --dataset mhealth --dataset pamap2)
python -m experiment.submission.common
python -m experiment.submission.audit
python experiment/train.py --source-root "$MSL_PILOT/preparation" --output-root "$MSL_OUT" "${datasets[@]}" --method fedavg_lf --method cool_inspired --method mu_splitfed --device cuda
python experiment/train.py --source-root "$MSL_PILOT/preparation" --output-root "$MSL_OUT/ablations/mean" "${datasets[@]}" --method isodata_mean --device cuda
python experiment/simulate.py --source-root "$MSL_PILOT/preparation" --profile-root "$MSL_PROFILES" --results-root "$MSL_PILOT/training" --output-root "$MSL_OUT" "${datasets[@]}" --compare-csfl-g
python -m experiment.submission.discovery --device cuda
```

## 设备实验与汇总

`calibrate` 使用逻辑核 8，`check_clock` 使用 10–18，`sensitivity` 使用 12–19。更换主机时可按可用逻辑核调整亲和性。分开运行校准和压力测试可避免争用。模拟选择开销、标定和训练程序耗时均受主机负载影响。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m experiment.submission.calibrate
python -m experiment.submission.check_clock
python -m experiment.submission.sensitivity
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m experiment.submission.timing
python -m experiment.submission.tables
python -m experiment.submission.rescale
python -m experiment.submission.figures
python -m unittest discover -s tests -v
python -m msl.d2d.validation
```

## 统计口径

- 每种子 200 轮，在第 0 轮和每隔 10 轮记录三个分类指标。`tables/main_54.csv` 采用百分数。`training` 的原始记录采用 0–1 的小数。无卸载 MSL 是额外对照。`tables/paired_results.csv` 同时包含这 9 行对照。
- 同一数据集三次训练共用同一份划分和预训练权重。不同方法共享规定的总人数预算，已知模态的 FedAvg-LF、COOL-inspired 享有额外信息。ISODATA 的预测簇数用于统一预算，RandomSL 和联邦方法只需要该标量。COOL 使用每轮的真实参与名单。其余调度由确定性种子回放，并与已有日志逐轮核验。
- 设备与网络采用原项目的异构 CPU、等分带宽和逐轮衰落模型。主表 `timing` 对所有方法计入本地并行预训练，按实际客户端样本数与批量 64 的单批成本线性折算。预测簇方法另计指纹前向、类别中心、上传、聚类与参考编码器分发。启动链路用首轮信道。分割学习在启动时发送活动类别位图，每轮下发共同标签。每 10 轮同簇兼容浮点状态全量上行、聚合、逐客户端下发。联邦方法每轮对选中设备下发和回传编码器与分类头。COOL 另计特征、标签、类别专长和更新幅度，融合头按满类别批次估计，客户端选择采用已探索状态标定。未额外模拟云雾层级、普通协议头、重传和网络拥塞。D2D 沿用项目状态及反向协议头。通信量为上述建模载荷。
- `timing` 的单轮时间含客户端选择、配对搜索、计算、通信、标签协调和周期同步。服务器按实际模型重新校准，模拟时间不含测试、磁盘读写与离线性能标定。联邦方法完整客户端更新直接测量，分割学习由阶段成本组合。`tables/intact_clock_check.csv` 对照整段分割学习客户端计算，`calibration_comparison.csv` 对照带额外类别头的联邦方法。不同方法实现有差异，两表口径分开。
- `d2d_csfl_g` 和 `sensitivity` 的核心时延单独用于比较卸载决策，含前向、服务器及反向同步，不含启动、搜索和周期聚合。敏感性表另列搜索开销。M1 穷举包括双向合法切点和无卸载方案。`slow_first` 按稿件算法 3 的慢设备优先顺序，以当前双设备时钟近似收益。`csfl_r` 随机选可达伙伴后选择局部最优切点，保留正收益配对。M2 固定设备坐标，每次仅改变一个因素，不推断 M2 精度。
- 发现压力测试只用训练集，按客户端完整类别前提判定整组可用性。缺类时保留划分和计数，直接记失败。ISODATA 按项目阈值网格搜索，K-Means 和 Ward 取 2–8 簇的最高轮廓系数，GMM 比较全协方差 BIC，算法报错时记失败。固定真实 K 仅作额外参考。ARI 和 NMI 在成功的试验内计算。
- 80% 首次达标时间按第一个满足条件的测试点描述，不插值，不作为挑选模型或参数的依据。未达标逐种子记 NR，只有全体种子达标时报告平均时间。固定期限结果取各配对单元中无卸载 MSL 总时间的 50% 和 100%，已结束的训练保留最后记录。若预训练未完成则留空。
- `rescale` 用整段客户端实测周期与分阶段预测周期之比，按模态缩放分割学习前向、反向和优化器计算量，重算配对、切点及链路竞争。启动和搜索成本在这项敏感性检查中保持不变。联邦客户端本就使用整段标定，保留其原值。输出见 `tables/calibration_sensitivity.csv`。

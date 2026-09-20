# Encoder layer-wise forward profiling

本目录为后续 D2D 系统仿真生成两个 encoder 层参数：

- `φ_i` = `cycles_per_sample` [cycles/sample]
- `s_i` = `output_bytes_per_sample` [bytes/sample]

后续模型（本轮不实现）可以使用：

```text
T_comp(d,m,i,k) = B * φ_{d,m,i} / f_k
T_comm(d,m,i,k->h) = 8 * B * s_{d,m,i} / R_kh
```

`f_k` 与 `R_kh` 属于后续 literature-grounded simulation，不由本 profiler 给出。

## φ 的定义

`cycles_per_sample` **不是** hardware PMU / `perf` 的 retired-cycle 计数。

它是 **profiled equivalent CPU cycles per sample**：

```text
φ_i = t_i * f_i / B
```

其中：

- `t_i`：该 layer 在真实 batch 上、measurement window 内的平均 forward 时间（秒）
- `f_i`：同一 window 内、被绑定 benchmark core 的 `/proc/cpuinfo` `cpu MHz` 算术平均（Hz）
- `B`：当前协议 `protocol.DATASETS[dataset]["batch_size"]`

用纳秒时：

```text
cycles_per_sample
  = avg_forward_time_ns * avg_frequency_hz / 1e9 / batch_size
```

每个 layer 只保存一个 `avg_frequency_hz`（window 均值），不保存 min/max/median。

### 为什么不用固定 2.10 GHz

当前服务器是 Intel Xeon Silver 4216。Linux 会动态调频，工作时可能进入 Turbo（约 3.1 GHz）。用标称 2.10 GHz 会系统性地偏估 `φ`。

### 为什么不用 FLOPs → cycles

不同算子的向量化、访存、kernel 实现和指令行为不同，没有统一的 FLOPs/cycle 换算。正式参数来自实测 forward 时间 × 观测频率。

## s 的定义

```text
s_i = (output.numel() * output.element_size()) / B
```

来自真实 layer forward 的主数据流 tensor。GRU 的 `(output, hidden)` 只计 `output`（后续只用序列输出）。PackedSequence 会 unpack 成 padded sequence 再计字节，以匹配后续模块看到的 activation。

## 协议

- 设备：CPU only，默认 `taskset`/affinity 到 logical CPU 0
- `OMP_NUM_THREADS=1`，`MKL_NUM_THREADS=1`，`torch.set_num_threads(1)`
- 频率采样在独立进程、绑到另一颗 logical CPU（默认 1），约每 50 ms 读一次 `/proc/cpuinfo`
- `model.train()`，只跑 forward（保留 BN / Dropout 的 train 行为）
- 输入来自当前 hold-out 训练 split，不是随机 tensor
- AttentionPool 作为 atomic layer；不再单独 profile `pool.score`

## CLI

仓库根目录：

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -m msl.d2d.profiling.profile_encoders \
    --all \
    --cpu-id 0 \
    --monitor-cpu-id 1 \
    --warmup 20 \
    --repeats 100 \
    --min-measurement-seconds 0.5 \
    --frequency-sample-interval-ms 50
```

若 process 无法 pin 到 benchmark CPU，正式 profiling 会失败，而不是在多核迁移下静默继续。

输出在 `outputs/d2d/encoder-profile/`。

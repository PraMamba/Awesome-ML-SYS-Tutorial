# codes：动态 batching 与 Ulysses padding 的 CPU 复算

本目录只有一个纯 CPU 的最小脚本 `packing_sim.py`，用来复算正文里的几组数字，**不测量 GPU 吞吐、显存或通信时间**。

## 运行

```bash
python3 packing_sim.py
```

依赖：仅 Python 3 标准库（`math`、`random`、`dataclasses`）。不需要 PyTorch、Triton 或 GPU。

## 它复算了什么

1. **固定 batch 的 padding 浪费**：2000 条 `[256, 2048]` 均匀分布合成序列，按 `max_seq_len=2048` 计槽位，得到利用率 57.2%。
2. **贪心 first-fit 的填充**：复刻 `DynBszBuffer.get_samples` / `is_ready_for_micro_batch` / `batch_data_generator` 的控制流，对 `[256, 2048]` 与 `[128, 8192]` 两组合成序列、`buffer=200/500`、`budget=4096/8192` 输出 batch 数、超预算 batch 数、单样本 batch 数、平均 token 数与 `fill_vs_budget`。其中「超预算」来自 `force=True` 分支：当某条样本长度超过预算时，它会被单独选中，实际 token 数超过预算。
3. **batch warmup**：按 `get_cur_token_micro_bsz` 的整数除法复算 `step=0/10/25/50/75/100/150` 的 token 预算。
4. **Ulysses padding**：按 `sp_chunk_size = ceil(seq_len/sp)` 复算 `seq_len=1002/8193` 等样例的 padding 量。

## 已记录的输出（2026-12-22，Python 3）

```text
== 1. Fixed-sample padding waste (illustrative) ==
fixed bs=4, max_seq_len=2048: avg_valid_len=1172, padded_slots=4096000, utilization=57.2%

--- pool: uniform [256, 2048] (n=6000, avg=1138) ---
budget= 4096 buffer=200: batches=1709, single_sample=   1, over_budget=   0, avg_tokens=  3994, fill_vs_budget= 97.5%
budget= 4096 buffer=500: batches=1705, single_sample=   0, over_budget=   0, avg_tokens=  4004, fill_vs_budget= 97.7%
budget= 8192 buffer=200: batches= 844, single_sample=   0, over_budget=   0, avg_tokens=  8088, fill_vs_budget= 98.7%
budget= 8192 buffer=500: batches= 844, single_sample=   1, over_budget=   0, avg_tokens=  8088, fill_vs_budget= 98.7%
offline FFD (window=1000, budget=4096): bins=275, utilization=99.0% (not the loader)

--- pool: uniform [128, 8192] (n=6000, avg=4112) ---
budget= 4096 buffer=200: batches=4635, single_sample=3432, over_budget=2999, avg_tokens=  5323, fill_vs_budget=130.0%
budget= 4096 buffer=500: batches=4618, single_sample=3375, over_budget=2999, avg_tokens=  5343, fill_vs_budget=130.4%
budget= 8192 buffer=200: batches=3127, single_sample= 607, over_budget=   0, avg_tokens=  7891, fill_vs_budget= 96.3%
budget= 8192 buffer=500: batches=3113, single_sample= 573, over_budget=   0, avg_tokens=  7926, fill_vs_budget= 96.8%

== 3. Batch warmup schedule (matches get_cur_token_micro_bsz) ==
step=  0 -> token_budget=200
step= 10 -> token_budget=999
step= 25 -> token_budget=2198
step= 50 -> token_budget=4196
step= 75 -> token_budget=6194
step=100 -> token_budget=8192
step=150 -> token_budget=8192

== 4. Ulysses padding overhead on packed sequences ==
seq_len= 1000, sp=4: chunk=250, padded=1000, pad_tokens=0, overhead=0.0%
seq_len= 1002, sp=4: chunk=251, padded=1004, pad_tokens=2, overhead=0.2%
seq_len= 8192, sp=8: chunk=1024, padded=8192, pad_tokens=0, overhead=0.0%
seq_len= 8193, sp=8: chunk=1025, padded=8200, pad_tokens=7, overhead=0.1%
```

## 口径与局限

- 合成序列的分布、长度范围、seed 都是任意的，不对应 VeOmni 的真实数据集或某个模型的长度分布；这组数字只用来演示控制流与量级，不能当作 VeOmni 的实测。
- 脚本只模拟了 `dynamic_batching.py` 的 `main` 路径；`worker` 路径的 `DynamicBatchingSizeDataset._get_micro_batch` 逻辑相近但实现独立，没有单独模拟。
- 真实 `TextBatchingStrategy` 的长度来自 `attention_mask.sum()`；脚本用整数长度代替，没有模拟 padding、`input_ids` 长度与有效 token 长度不一致的情况。
- 离线 FFD 只用于同一分布下的对照，窗口与在线 loader 不同，不是严格的上界。
- 脚本不涉及 MoE 的专家计数、Group GEMM 的 grid 规模或 all-to-all 通信量；正文里这些数字是按源码公式推导的估算。

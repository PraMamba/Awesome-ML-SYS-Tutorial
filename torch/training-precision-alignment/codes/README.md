# codes：纯 CPU 的 dlogp 与容差算例

`dlogp_ledger.py` 是正文第 2 节与第 3 节数字的唯一来源。它不调用任何训练框架源码，也不读真实模型或数据，只做三件事：

1. 用同一批随机 logits（`[256, 4096]`）与 token id，比较三种「另一端」：
   - 只改 fp32 `logsumexp` 的累加顺序（reverse 逐列累加）；
   - 把 logits 压到 bf16 再上转回 fp32；
   - 分别把 5% / 1% 的选中 token 错位成下一个 token（模拟 mask/tokenizer 类逻辑错误）。
2. 按 RL-Kernel WS2 合约的口径计算 `dlogp` 的 mean / p95 / p99 / max、`max ratio0`、`approx_kl0`、`clipfrac0`（`clip_eps=0.2`）。
3. 按 Megatron-LM `expected_rel_bound` 的公式（`k * C^(L+1-l) * eps`）在 `L=32, C=1.03, k=4` 下算出 bf16/fp32 的逐层上界，以及常见 `atol` 与 `eps_fp32` 的倍数关系。

## 运行

环境：Python 3.12.3、torch 2.10.0+cu129（只使用 CPU）、numpy 2.2.6；不访问 CUDA，不需要 GPU。

```bash
cd torch/training-precision-alignment
python3 codes/dlogp_ledger.py
```

## 输出（2026-12-22 实测）

```text
# 1) 参考实现与 fp32 累加顺序变化的 dlogp
fp32 reference vs reversed-sum mean=7.451e-07  p95=1.907e-06  p99=1.907e-06  max=2.861e-06  max_ratio0=1.000  approx_kl0=5.054e-13  clipfrac0=0.000

# 2) logits 经 bf16 表示再上转回 fp32 的 dlogp
fp32 reference vs bf16 logits mean=2.588e-03  p95=7.708e-03  p99=1.451e-02  max=1.595e-02  max_ratio0=1.015  approx_kl0=6.864e-06  clipfrac0=0.000

# 3) 5% 选中 token 错位（mask/tokenizer 类逻辑错误）的 dlogp
fp32 reference vs shifted ids mean=1.061e-01  p95=0.000e+00  p99=3.359e+00  max=5.315e+00  max_ratio0=85.633  approx_kl0=4.548e-01  clipfrac0=0.047

# 3b) 1% 选中 token 错位：均值被稀释，分位数和 max 仍然报警
fp32 reference vs 1% shifted mean=5.191e-03  p95=0.000e+00  p99=0.000e+00  max=1.060e+00  max_ratio0=2.887  approx_kl0=3.385e-03  clipfrac0=0.008

# 4) 注意：第 3 组里 95% 位置的 dlogp 恰好为 0，均值因此被稀释
exact-zero positions: 244/256

# 5) ratio0 = exp(dlogp) 的小量近似
dlogp=0.001  ratio0=1.001001  ratio0-1=0.001001
dlogp=0.01   ratio0=1.010050  ratio0-1=0.010050
dlogp=0.1    ratio0=1.105171  ratio0-1=0.105171

# 6) Megatron expected_rel_bound(L=32, C=1.03, k=4)
l=1  depth=32 fp32_bound=1.228e-06  bf16_bound=8.047e-02
l=16 depth=17 fp32_bound=7.881e-07  bf16_bound=5.165e-02
l=32 depth=1  fp32_bound=4.911e-07  bf16_bound=3.219e-02

# 7) 容差与 fp32 机器 epsilon 的倍数
atol=2e-06 ~= 16.8 * eps_fp32
atol=1e-05 ~= 83.9 * eps_fp32
atol=1e-04 ~= 838.9 * eps_fp32
atol=1e-03 ~= 8388.6 * eps_fp32
```

## 口径与边界

- `dlogp = reference - candidate`；文中 WS2 的定义是 `train_recomputed_logp - rollout_old_logp`，符号方向不影响绝对差与最大 ratio 的量级判断，但自己复算时请按两端口径固定符号。
- `approx_kl0 = mean(exp(dlogp) - 1 - dlogp)`，`clipfrac0 = mean(ratio0 落在 [0.8, 1.2] 外)`；这两个是 WS2 Diagnostics 里的 `ratio0` / `clipfrac0` / `approx_kl0` 口径，`clip_eps=0.2` 是这里显式设定的假设。
- 逐层上界直接照搬 Megatron-LM `tests/functional_tests/python_test_utils/test_optimizer_grads_match.py` 的 `expected_rel_bound`：`C=1.03, k=4, L=32` 是脚本默认，`eps` 取 `torch.finfo(dtype).eps`（FP8 在脚本里用 bf16 epsilon，此处不涉及）。
- 所有数字都是**合成算例**，只用于展示「均值会被尾部分布稀释」「dtype 与层深决定容差量级」这两个量级关系；不能作为任何真实模型、真实 tokenizer 或真实训练任务的精度结论。

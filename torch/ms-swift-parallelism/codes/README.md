# codes：SP/RP 分解与 zigzag 的算术核对

本目录只有 `gcd_split_check.py`，用纯 Python 复算正文里 SP/RP 分解、zigzag 分片与 ring step 计划的算术，不初始化分布式、不加载模型、不测性能。

## 运行

```bash
python3 gcd_split_check.py
```

依赖：仅 Python 3 标准库（`math`）。

## 它核对了什么

1. `sp = gcd(num_heads, world)`、`rp = world // sp`、`pad_to = world*2 (rp>1) else sp`、`2*rp*sp` 的表格（`num_heads=32`）。
2. GQA 口径差异：当前代码先读 `num_key_value_heads`，因此 `num_q=32, num_kv=2` 时 `W=8` 得到 `sp=2, rp=4`，不是按 Q 头算出的 `8/1`。
3. `SequenceParallel._split_packed` 的 zigzag 归属（`rp=4` 时 rank 0 拿 `[0,7]`，rank 1 拿 `[1,6]`，rank 2 拿 `[2,5]`，rank 3 拿 `[3,4]`）。
4. `zigzag_ring_flash_attn_varlen_forward` 的 step 形态：step 0 为 `q_all × kv_local (causal)`；`step <= rank` 为 `q_all × kv_front (noncausal)`；`step > rank` 为 `q_tail × kv_all (noncausal)`。
5. `pad_to` 与各 rank 的 token 切分关系（区分 `rp=1` 纯 Ulysses 与 `rp>1` 的 `2*rp` zigzag 再按 `sp` 切分）。

## 已记录的输出（2026-12-25，Python 3）

```text
== 1. GCD decomposition (num_heads=32) ==
world | sp | rp | pad_multiple | seq_chunks(2*rp*sp)
    7 |  1 |  7 |           14 |    14
    8 |  8 |  1 |            8 |    16
   12 |  4 |  3 |           24 |    24
   16 | 16 |  1 |           16 |    32
   24 |  8 |  3 |           48 |    48
   32 | 32 |  1 |           32 |    64
   48 | 16 |  3 |           96 |    96

== 2. GQA caveat: current code reads num_key_value_heads first ==
model config              | num_q | num_kv | W=8 -> sp/rp | W=24 -> sp/rp
MHA (num_kv == num_q)     |    32 |     32 | 8/1          | 8/3
GQA 8:1                   |    32 |      4 | 4/2          | 4/6
GQA 16:1                  |    32 |      2 | 2/4          | 2/12

== 3. Zigzag assignment (rp=4, 8 chunks) ==
rank 0: [0, 7]
rank 1: [1, 6]
rank 2: [2, 5]
rank 3: [3, 4]

== 4. Ring step plan (rp=4) ==
rank 0: step0:q_all x kv_local(causal) ; step1:q_tail x kv_all(noncausal) ; step2:q_tail x kv_all(noncausal) ; step3:q_tail x kv_all(noncausal)
rank 1: step0:q_all x kv_local(causal) ; step1:q_all x kv_front(noncausal) ; step2:q_tail x kv_all(noncausal) ; step3:q_tail x kv_all(noncausal)
rank 2: step0:q_all x kv_local(causal) ; step1:q_all x kv_front(noncausal) ; step2:q_all x kv_front(noncausal) ; step3:q_tail x kv_all(noncausal)
rank 3: step0:q_all x kv_local(causal) ; step1:q_all x kv_front(noncausal) ; step2:q_all x kv_front(noncausal) ; step3:q_all x kv_front(noncausal)

== 5. Padding multiple vs per-rank token layout ==
W=8, sp=8, rp=1: pad_to=8 (pure Ulysses: no zigzag, each rank gets 1 contiguous slice of length S_pad/8)
W=8, sp=4, rp=2: pad_to=16 (2*rp=4 zigzag chunks of length S_pad/4 -> 2 chunks/rp_rank -> split by sp=4 -> S_pad/8 tokens/rank)
W=8, sp=2, rp=4: pad_to=16 (2*rp=8 zigzag chunks of length S_pad/8 -> 2 chunks/rp_rank -> split by sp=2 -> S_pad/8 tokens/rank)
W=8, sp=1, rp=8: pad_to=16 (2*rp=16 zigzag chunks of length S_pad/16 -> 2 chunks/rp_rank -> split by sp=1 -> S_pad/8 tokens/rank)
W=7, sp=1, rp=7: pad_to=14 (2*rp=14 zigzag chunks of length S_pad/14 -> 2 chunks/rp_rank -> split by sp=1 -> S_pad/7 tokens/rank)
```

## 口径与局限

- 这些是整数算术，不验证真实 `single_all_to_all` 的形状变换、跨 rank 通信或数值正确性；张量形状变换以正文引用的源码为准。
- GQA 表格基于 `num_key_value_heads` 优先的读法；具体模型的 `num_q/num_kv` 需要看其 `config.json`，脚本里的数值只是示例。
- `causal_step_plan` 是对 `zigzag_ring_flash_attn_varlen_forward` 中 `step == 0` / `step <= rank` / `else` 三个分支的归纳，未包含 batch 维、packed 多序列与 `half_index` 的细节；这些以源码为准。
- 脚本不测吞吐、显存或通信时间；正文里的 512K 示例、`Training Speed` 注释与性能说法均未在本脚本中验证。

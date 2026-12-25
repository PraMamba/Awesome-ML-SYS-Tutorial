# codes/：单卡 QLoRA 账本复算

`qlora_ledger.py` 是 `torch/unsloth/readme.md` 第一节和第四节引用的纸面账本，纯 CPU、只用 Python 标准库。它不调用 Unsloth、PyTorch、bitsandbytes 或任何 GPU，也不代表某次具体训练的实测结果；它的用途是把文章里的估算假设写死，让读者可以改一个参数重算量级。

## 运行方式

```bash
cd torch/unsloth
python3 codes/qlora_ledger.py
# 可选：把中间结果写成 JSON
python3 codes/qlora_ledger.py --json /tmp/unsloth_ledger.json
```

环境：Python 3.12.3（标准库即可）。

## 假设（全部写在脚本 `ASSUMPTIONS` 里）

- Llama-2-7B 量级：6.74B 总参数、hidden 4096、intermediate 11008、32 层，seq_len=2048、batch=1，词表 32000。
- 6.74B 含 input embedding + lm_head（32K 词表共 262M）；假设这两个模块被 skip 量化、保持 bf16，因此 NF4 只对剩余 6.478B 计算。该 skip 名单在 `unsloth_zoo` 中，本次未核实。
- NF4 4 bit/param、blocksize 64；double quant 的 absmax 为 8 bit，二级 blocksize 256、fp32 统计量。
- LoRA rank 16、每层 7 个 target、32 层；A/B 用 bf16；AdamW 状态为 fp32 一阶 + 二阶（8 B/param）。
- 反量化缓冲取最大单个线性层 4096×11008（bf16）。
- 激活按每层保存的六类张量估算（hidden 残差流、QKV、gate/up、SwiGLU 输出、attention 输出、两次 norm 输出），假设 FlashAttention/SDPA 不物化 T×T 矩阵、不计 workspace。
- 带宽账用 H100 SXM 量级参数：3.35 TB/s HBM、989 TFLOP/s bf16；SwiGLU 按每元素 5 FLOP、融合读写 6 B、非融合读写 12 B 粗算。

## 实际运行结果（2026-12-22）

```text
NF4 基座权重 (6.478B, 不含 embedding)          3.239 GB
NF4 double-quant absmax                        0.103 GB
NF4 基座小计                                   3.342 GB
embedding + lm_head (bf16, 32K vocab)          0.524 GB
LoRA A/B (rank 16, 7 targets, 32 层)            0.059 GB
LoRA 梯度 (bf16)                               0.059 GB
AdamW fp32 状态 (m+v)                          0.235 GB
单层反量化缓冲 (4096×11008 bf16)                0.090 GB
logits (2048×32K bf16)                         0.131 GB
对照：全量 bf16 基座权重                        13.480 GB
LoRA 参数量                                    29.36 M
激活：单层 252.7 MB；32 层 8.087 GB
固定项合计（不含激活与 logits）                 4.309 GB
无 GC 总计（粗估）                             12.526 GB
有 GC 总计（粗估）                              4.692 GB
bf16 算力/带宽脊点                             295.2 FLOP/byte
SwiGLU 融合 135.3 MB -> 40.4 us；非融合 270.5 MB -> 80.8 us
SwiGLU 算术强度                                0.83 FLOP/byte
gate/up GEMM 峰值算力时间                       186.7 us
同一 GEMM 读 bf16 权重                          26.9 us
同一 GEMM 的 NF4 读 + 反量化写读                 60.6 us
```

## 怎么读这些数字

- **4-bit 之后，权重不是主矛盾**：NF4 基座 3.34 GB，加上保持 bf16 的 embedding/lm_head 约 3.86 GB；8 GB 量级的激活才是无 checkpoint 时的主要占用。开 checkpoint 后总账从约 12.5 GB 降到约 4.7 GB。
- **全参数 bf16 微调放不下**：6.74B × (2 B 权重 + 2 B 梯度 + 8 B AdamW 状态) ≈ 80.9 GB，再加激活，80GB 卡也不够；这是 LoRA/QLoRA 在单卡上成为默认选项的直接原因。
- **4-bit 省容量、付带宽**：一个 gate/up GEMM 读 bf16 权重约 27 µs，NF4 读入 + 反量化写回 + 读回约 61 µs；多出来的约 34 µs 相对于 187 µs 的 GEMM 峰值算力时间约占 18%，batch 越小占比越高。
- **逐元素 kernel 是访存受限**：SwiGLU 算术强度 0.83 FLOP/byte，远低于 295 FLOP/byte 的脊点；融合一次省一半访存（约 40 µs），但更重要的收益是不物化中间张量、反向把三个输出写回原缓冲区。

## 限制

- 这是纸面模型：忽略显存碎片、allocator 保留、CUDA context、通信、temporary workspace、激活保存策略的具体差异。
- 未考虑 QLoRA 中 optimizer 用 `adamw_8bit` 或 Q-GaLore 的情况；若使用，0.235 GB 的 AdamW 状态会进一步缩小。
- 未考虑 `unsloth_fused_ce_loss` 是否真的省掉 logits、梯度检查点实际搬哪些张量（实现均在 `unsloth_zoo`）。
- 所有时间都是「字节 ÷ 峰值带宽」或「FLOP ÷ 峰值算力」的乐观下界，不是实测；真实 kernel 达不到 100% 峰值。
- 若要用于其他模型规模，直接改 `ASSUMPTIONS` 后重跑；注意 `embedding_params` 与 `params` 的关系（总参数是否包含 embedding/lm_head），避免重复计数。

# Automodel 的线性注意力 CP：两条切分路径、三种状态交接与 FP32 参数隔离

[图解索引与读图约定](../pics/readme.md)

在同一个多模型训练框架里，如果同时维护 Qwen3.5 / Qwen3.5-MoE、Qwen3.8-Flash-Next、Kimi Linear、Kimi K3（含 VLM）、GLM-5.3-Flash、Dory2、Nemotron Shortcut 与 Nemotron V3 Mamba-2，最刺眼的不是各家模型结构有多不同，而是「让跨 CP rank 的循环状态和短卷积接上」这件事长出了**三套彼此独立的并行机制**和**两条互相冲突的序列布局**。

更微妙的陷阱藏在回退路径里：Qwen3.5 把 `blockdiag_cp` 连续切分当作 packed 场景的主路径，却把 DualChunkSwap 的全序列 all-gather 留作静默回退，一旦 `_packed_seq_ids` 丢失且 mask 不是 4D，训练不会报错，只会悄悄放弃文档边界并把激活显存拉升到 `O(S_global)`；Nemotron Shortcut 则在 CP 下直接禁用 FLA 后端，改用 cuDNN `summary` 算子加 Python 前缀循环与 `left_halo` 自己完成状态交接；Nemotron V3 Mamba-2 干脆不切序列，通过 Ulysses all-to-all 把序列维换成 head 维，代价是组数不足时必须复制 B/C 通道。

本专题共享同一组最小工作样本（MWE：`S=16`、`Doc A=[A0..A9]`、`Doc B=[B0..B5]`、全局 `cu_seqlens=[0, 10, 16]`、`CP=4`、短卷积核宽 `W=3`、GDN `H_k=4, H_v=8`、KDA `H=4`），基本切分失效演示与两条主路线的共性推导见系列总览 [../readme.md](../readme.md)。单卡 KDA 推导见 [KDA 线性注意力](../../../transformers/kda_linear_attention/deep-dive.md)，横向框架定位见 [同一个设计问题，五种工程答案](../../../rlhf/training-backend-landscape/readme.md)，FLA 算子内部的 KCP 机制见同目录 [flash-linear-attention](./flash-linear-attention.md)。

> **核验边界声明**：本文是纯静态源码审计，未执行 GPU 实测，不报告真实吞吐或时延。文中出现的字节数与通道数均为**公式推导（标注假设与单位，明确未做 GPU 实测）**；源码事实、合理推断与作者个人判断会在正文中明确区分。所有固定 commit 溯源与 fork 边界统一收拢于文末 [附录：参考源码与核验口径](#附录参考源码与核验口径)。

---

## 一、Automodel 的三条状态交接路径：一张并排架构图看清分工

把 16 个 token 按连续区间切给 4 张 GPU（`GPU 0: [A0..A3]`、`GPU 1: [A4..A7]`、`GPU 2: [A8,A9,B0,B1]`、`GPU 3: [B2..B5]`），如果各卡独立算，会同时坏在两处：`GPU 1` 的 `A4, A5` 缺左 halo `[A2, A3]` 且 `A4..A7` 缺 `S(A0..A3)`；跨文档边界的 `GPU 2` 不仅在 `A8, A9` 上缺 `[A6, A7]` 与 `S(A0..A7)`，还必须在 `B0` 处把状态清零重置，绝不能把 `Doc A` 的尾巴泄漏到 `GPU 3` 的 `B2..B5` 上。

面对同一个状态断点，Automodel 源码没有强行统一成一种原语，而是按模型家族分化出三条路径：

<details>
<summary>展开流程图 · 三个模型族的状态交接</summary>

```mermaid
flowchart TD
    subgraph P1["路径 A: FLA KCP 连续切分 (Qwen3.5/3.8, Kimi Linear/K3, GLM-5.3, Dory2)"]
        A1["本地分片: [B, S_local, H] + 全局 cu_seqlens"] --> A2["build_cp_context(cu_seqlens, group, conv1d_kernel_size, cu_seqlens_cpu)"]
        A2 --> A3["FLA causal_conv1d(cp_context): 算子内跨 rank halo 与段重置"]
        A3 --> A4["FLA chunk_gated_delta_rule / chunk_kda (cp_context): 算子内仿射摘要状态链"]
        A4 --> A5["输出: [B, S_local, H] (Dory2 为 m 倍虚序列另建一份 cu_seqlens * m context)"]
    end

    subgraph P2["路径 B: Nemotron Shortcut GDP 自研 token split (禁用 FLA CP)"]
        B1["Nemotron4PackedRows: seq_lens 生成 offsets 与 local_segments (first/last/continues/through)"] --> B2["conv: left_halo 通过 gather_sequence 收集全组 tail (W-1) 取 rank-1 拼接"]
        B1 --> B3["split.summary (cuDNN 或 torch loop): 计算本片 added 与 transition"]
        B3 --> B4["through / covered 掩码选择 + gather_ranks 收集全组摘要"]
        B4 --> B5["Python rank 循环前缀合成 initial + masked_fill(~continues, 0.0) -> split.forward"]
    end

    subgraph P3["路径 C: Nemotron V3 Mamba-2 Ulysses hidden-parallel"]
        C1["输入: [B, L_local, D] (若遇 DualChunkSwap 先 undo)"] --> C2["n_groups 小于 cp 时 _repeat_group_state 复制 B/C 通道"]
        C2 --> C3["_all_to_all_cp2hp -> [B, L_global, D/cp] (完整序列 x 头分片)"]
        C3 --> C4["mamba_split_conv1d_scan_combined: 本地全序列 conv + SSD scan (seq_idx 复位)"]
        C4 --> C5["_all_to_all_hp2cp -> [B, L_local, D] (必要时 redo DualChunkSwap)"]
    end
```

</details>

用共享 MWE（`S=16, CP=4, W=3, cu_seqlens=[0,10,16]`）对照回答五个问题，三条路径的本质差异一目了然：

| 观察维度 | 路径 A：FLA KCP（Qwen3.5/3.8, Kimi, GLM, Dory2） | 路径 B：Nemotron Shortcut GDP（cuDNN/torch） | 路径 C：Nemotron V3 Mamba-2（Ulysses） |
| --- | --- | --- | --- |
| **1. 4 张卡当前持有** | 连续 4 token：`G0:[A0..A3]`、`G1:[A4..A7]`、`G2:[A8,A9,B0,B1]`、`G3:[B2..B5]` | 与左同，另附 `local_segments`（`G2` 的 `through=False, continues=True`） | A2A 前各卡 4 token 全头；A2A 后每卡完整 16 token 与 `num_heads/4` 个 head |
| **2. 执行的核心算子** | `build_cp_context` + FLA `causal_conv1d(cp_context)` + `chunk_gated_delta_rule` / `chunk_kda` | `left_halo` + `split.summary` + `gather_ranks` + Python 前缀循环 + `split.forward` | `_repeat_group_state`（若 `n_groups < cp`）+ `_all_to_all_cp2hp` + `mamba_split_conv1d_scan_combined` |
| **3. 中间态与 Shape 变化** | 激活保持 `[B, 4, H]`；跨 rank 只传 FLA 内部 conv 边界与仿射摘要（Dory2 recurrence 用 `cu_seqlens * m` 虚序列） | `added: [B, H_v, d_v, d_k]`、`transition: [B, H_v, d_k, d_k]`、拼 `covered` 得 `carried: [B, H_v, d_k+1, d_k]` | `[B, 4, D]` 变为 `[B, 16, D/4]`；若 `n_groups < 4`，B/C 先放大 `4/n_groups` 倍再切分 |
| **4. 最终输出** | 本地连续 `[B, 4, H]`，可直接进残差与 FFN | 本地连续 `[B, 4, H]`（conv 切掉前 `history=2` 个输出） | `_all_to_all_hp2cp` 换回 `[B, 4, D]`（遇 DualChunkSwap 则再 redo） |
| **5. 漏掉边界/保护会坏哪个 token** | 缺全局 `cu_seqlens` 或 padding 未独立成段时，`B0` 与 `B1` 被 `A9` 污染，pad 尾部污染末段文档状态 | 缺 `left_halo` 坏 `A4,A5,A8,A9,B2,B3`；用乘零代替 `through`/`continues` 选择时，一旦 `Doc A` 含非有限态，`carried` 中的 `0*NaN` 会污染 `GPU 3`（`B2..B5`）及后续同文档切片（`GPU 2` 内的 `B0,B1` 依赖 `segments.offsets` 重置） | 缺 `seq_idx` 复位时 `B0..B5` 继承 `Doc A` 尾巴；缺 `bc_start` 对齐时 conv 的 B/C 权重与组错位 |

### 入口分发与 8 模型支持矩阵

三条路径的分岔并不始于线性层内部，而始于并行框架的两个上游钩子（**源码事实**）：

1. **`apply_cp` 钩子**：recipe 把 `cp_size` 写入 `ParallelismSizes`，`MeshContext` 建出 `cp` 轴，`parallelize_model` 在 `cp_enabled` 时调用 `apply_cp`。`apply_cp` 按层类型分三路：TE 的 `DotProductAttention` 调 `set_context_parallel_group`；暴露 `setup_cp_attention` 的模型自带注意力调它；`linear_attention` 层把 `_cp_mesh` 塞给 `block.linear_attn`（Qwen3.5 专用 parallelizer 还会在 `_apply` 里遍历所有 `CPAwareGatedDeltaNet` 设置同一个 mesh）；`mamba` 层则构造 `MambaContextParallel`。
2. **`prepare_model_inputs_for_cp` 钩子**：`_prepare_cp_sharder` 只在 `cp_size > 1` 或模型自有 THD 准备时调用它，再由 `ContextParallelSharder.shard()` 调 `shard_batch` 完成切分。这一步决定了整篇文章最重要的布局分岔。

| 模型 / 层 | CP 布局与 sharder 触发 | 状态与 conv 传递 | FLA CP 接入 | 关键开关、硬限制与全注意力耦合 |
| --- | --- | --- | --- | --- |
| **Qwen3.5 / Qwen3.5-MoE**（GDN） | `_packed_seq_ids` 是 Tensor 或 `attention_mask` 为 4D 时走 `blockdiag_cp`（`make_cp_blockdiag_batch_and_ctx`）；否则回退 `shard_batch_aux_only` + `round_robin_local_indices`（DualChunkSwap） | packed 用全局 `packed_cu_seqlens`；回退把全序列当单文档 `[0, S_global]` | `causal_conv1d(cp_context)` + `chunk_gated_delta_rule(cp_context)` | packed 要求 local batch=1、`backend.attn='sdpa'`；4D mask 只提供 validity（diagonal 作 0/1 id），不提供真实文档边界；Qwen3.5 dense 还拒绝 MTP；回退不保文档边界且显存 `O(S_global)` |
| **Qwen3.8-Flash-Next**（GDN + QSA） | 自有 `shard_batch_for_qwen3_8_flash_next_cp`，永远连续切分 | GDN 继承 Qwen3.5 父类，每层建自己的 `BlockdiagCpModelState`；pad 尾部单独成段 | GDN 用 FLA CP | TP 必须为 1；不支持图像/视频；packed 时 batch 只能有一行；`pad_multiple=indexer_compress_ratio`；QSA all-gather full K/V + 全局 route IDs，且 QSA 的 cuDNN 后端拒绝 CP |
| **Kimi Linear**（KDA + MLA） | 自有 `shard_batch_for_kimi_cp`，连续切分 | KDA 用 FLA CP；conv 直接用 FLA `ShortConvolution` | `chunk_kda(cp_context)` | CP 下 `kda_mode` 强制为 `chunk`，`output_final_state` 仅非 CP 开启；MLA 只 all-gather compressed KV latent（`kv_lora_rank + qk_rope_head_dim`）；没有 K3 的 token 重排与训练卷积规避 |
| **Kimi K3**（KDA + MLA，含 VLM） | 连续切分；batch 的 doc id map 随 KDA/MLA 共用 | 同上，另加 `_valid_first_token_order` 重排与 `KimiTrainingShortConvolution` | KDA CP，context 在 checkpoint 层外按 row 预建并缓存 | `kda_mode`、`kda_conv_backend`、`kda_chunk_impl`；`kda_chunk_impl='fused'` 不接受 `cp_context`；VLM 用 `kimi_vlm_token_order` 还原媒体位置；提供 `kda_disable_recompute` |
| **GLM-5.3-Flash**（KDA + DSA） | 连续 packed；`num_chunks > 1` 时把 doc id 放进 NamedTuple 供 PP splitter 切分 | KDA 用 FLA CP；conv 是自带 `_TorchShortConvolution`（CUDA 且有 FLA 时调 FLA `causal_conv1d`） | `chunk_kda(cp_context)`，每次 `build_fla_cp_context` 都会 clone 边界 | 注意力后端限定 `sdpa`/`cudnn`；CPU/无 FLA 时 KDA 退回 torch 参考实现；DSA 在 CP 时 all-gather full hidden 再按 document 范围计算 |
| **Dory2**（GDP） | 自有 `_shard_batch_for_cp`，走 `make_cp_blockdiag_batch_and_ctx`；THD 缺 `_packed_seq_ids` 时直接拒绝 | conv 与虚序列 recurrence 各建一个 FLA CP context（后者边界乘 `linear_num_householder`） | `chunk_gated_delta_rule(cp_context)` | 必须 `backend.gated_delta_product='fla'`（torch 路径禁止 CP）；注意力 varlen 后端按 `attn` 映射为 `te` 或 `dense` |
| **Nemotron Shortcut**（GDP） | 连续切分；本地 batch 可大于 1 | 自研 `_TokenSplitGDP`（cuDNN summary 或 torch loop）+ `left_halo` | **CP 下禁用 FLA**（FLA 只走非 CP） | CP 时 `gated_delta_product` 只能是 `cudnn` 或 `torch`；`pad_multiple=gdp_conv_kernel`；packed 行需 `seq_lens`，不接受文档 id mask |
| **Nemotron V3 Mamba-2** | 不走 `prepare_model_inputs_for_cp`；FSDP2 由 `NemotronHModelParallelizer` 直接构造，EP 通用路径才走 `apply_cp` 的 `mamba` 分支 | all-to-all 后每卡持完整序列，融合 `mamba_split_conv1d_scan_combined` 用 `seq_idx` 复位 | 不使用 FLA | 严格整除约束：`num_heads % cp_size == 0`，`n_groups < cp_size` 时 `cp_size % n_groups == 0` 且复制 B/C，`n_groups >= cp_size` 时 `n_groups % cp_size == 0` |

**作者个人判断**：上表暴露了一个常被忽略的耦合现实。线性注意力层确实用状态传递或摘要避开了全序列 KV gather，但混合模型里的 full-attention 层未必跟着省下来。Kimi Linear / K3 的 MLA 只 gather compressed KV latent，Qwen3.8 的 QSA gather full per-head K/V，而 GLM-5.3 的 DSA 在 CP 下仍然 all-gather **full hidden**。评估整体 CP 通信与显存峰值时，不能只盯着线性层。

---

## 二、`blockdiag_cp` 连续切分 vs DualChunkSwap 回退：一次静默降级的代价账

在 Automodel 里，「配置 FLA CP」并没有一个独立的 `enable_cp_kernel` 开关。除了 Kimi K3 在 checkpoint 层外预建并缓存 `cp_context`，其余接入 FLA 的模型只要进入 `_forward_with_cp` 且 CP 组大小大于 1，就会调用 `build_cp_context`。真正决定运行时搬运多少激活、显存是否随 `S_global` 膨胀的，是 `CPAwareGatedDeltaNet.forward` 开头对 `current_blockdiag_cp_state()` 的一次分支判断。

为什么 Qwen3.5 会保留两条路径？因为 Softmax attention 侧为了因果负载均衡，习惯把序列切成 `2 * CP` 块、让 rank `r` 同时拿头部 chunk `r` 和尾部 chunk `2*CP - 1 - r`（DualChunkSwap）；但线性递推和 causal conv 天生要求按 token 顺序连续扫描。当 packed 批次具备 `_packed_seq_ids`（或 4D mask，但后者仅作 validity）且满足 `backend.attn='sdpa'` 时，sharder 建立 `blockdiag_cp` 状态走连续主路径；否则，它悄悄回退到 `shard_batch_aux_only` + `round_robin_local_indices`，线性层为了兼容 attention 的头尾布局，只能把整条序列 all-gather 回来重新排序。

先检查位置，再检查文档边界。下图沿用全局位置加一作为输入值。

![回退能还原全局行序，但单段 cu 会使 A8、A9 混进 B0](../pics/automodel/boundary.svg)

**图 25**　上半只走 DualChunkSwap 回退。下半左侧是连续主路径的参照。假定原本要隔离两篇，且位置恰好是 0…15 的置换。合法单文档没有这个泄漏问题。 [高清 PNG](../pics/automodel/boundary.png) · [源码依据](../pics/readme.md#fig-25)

<details>
<summary>展开流程图 · 连续主路径和回退的调用顺序</summary>

```mermaid
flowchart TD
    subgraph FAST["主路径: blockdiag_cp 连续切分 (O(S/P) 激活, 保文档边界)"]
        F0["G0: [A0..A3] | G1: [A4..A7] | G2: [A8,A9,B0,B1] | G3: [B2..B5]"]
        F1["BlockdiagCpModelState: 全局 packed_cu_seqlens = [0, 10, 16] (+ CPU 副本)"]
        F2["零 hidden all-gather: FLA 内部传 conv halo (W-1=2) 与仿射状态摘要"]
        F3["输出直接保持 [B, S_local=4, H]; 无需全序列 hidden 归约，仍交换边界梯度"]
        F0 --> F1 --> F2 --> F3
    end

    subgraph SLOW["回退路径: DualChunkSwap 头尾布局 (O(S) 激活, 丢失文档边界)"]
        S0["G0: [A0,A1]+[B4,B5] | G1: [A2,A3]+[B2,B3] | G2: [A4,A5]+[B0,B1] | G3: [A6,A7]+[A8,A9]"]
        S1["前向输入: differentiable all-gather hidden (O(S)) + all-gather positions"]
        S2["torch.argsort(positions) + index_select 重排成 dense [A0..A9, B0..B5] (另占 O(S))"]
        S3["切本 rank 连续 4 token; 硬造单文档 cu_seqlens = [0, 16] 喂给 FLA (抹平 B0 边界!)"]
        S4["前向输出: all-gather 输出 (O(S)) 并按原 positions 还原回 DualChunkSwap"]
        S5["反向传播: _AllGatherConcatFn.backward 对全序列梯度执行 all-reduce (O(S))"]
        S0 --> S1 --> S2 --> S3 --> S4 --> S5
    end
```

</details>

### MWE 4-GPU 分步快照表（`S=16, CP=4, Doc A=[A0..A9], Doc B=[B0..B5]`）

| 阶段 / 路径 | `GPU 0` | `GPU 1` | `GPU 2` | `GPU 3` | 对 `A4/A8/B0/B2` 与显存的影响 |
| --- | --- | --- | --- | --- | --- |
| **主路径 `blockdiag_cp`**：输入 | `[A0..A3]`, shape `(B,4,H)` | `[A4..A7]`, `(B,4,H)` | `[A8,A9,B0,B1]`, `(B,4,H)` | `[B2..B5]`, `(B,4,H)` | `B` 固定为 1；每个 rank 仅存 `S/4 = 4` token |
| **主路径 `blockdiag_cp`**：算子与输出 | `cu_seqlens=[0,10,16]`，FLA 算完仍 `(B,4,H)` | 同左，从 FLA 拿 `[A2,A3]` 与 `S(A0..A3)` | 同左，在 `B0` 处按 `[0,10,16]` 重置状态 | 同左，拿 `[B0,B1]` 与 `S(B0..B1)` | `A4,A8,B0,B2` 全部正确；无全序列张量拷贝 |
| **回退 `DualChunkSwap`**：初始分片 | `[A0,A1]+[B4,B5]` | `[A2,A3]+[B2,B3]` | `[A4,A5]+[B0,B1]` | `[A6,A7]+[A8,A9]` | 本地 seq 必须为偶数，否则 `_build_dual_chunk_local_positions` 报错 |
| **回退 `DualChunkSwap`**：undo gather 后 | 持全量 16 token + `positions` | 持全量 16 token + `positions` | 持全量 16 token + `positions` | 持全量 16 token + `positions` | 产生 `all-gather` 缓冲 + `index_select` dense 副本两份 `O(S)` 张量 |
| **回退 `DualChunkSwap`**：切片算 FLA | 切 `[A0..A3]`，但 `cu_seqlens=[0,16]` | 切 `[A4..A7]`，`cu_seqlens=[0,16]` | 切 `[A8,A9,B0,B1]`，`cu_seqlens=[0,16]` | 切 `[B2..B5]`，`cu_seqlens=[0,16]` | **致命语义差异**：`cu_seqlens=[0,16]` 抹掉 `10` 号边界，`B0,B1` 吞进 `A9` 历史与状态，连带 `B2..B5` 全错 |
| **回退 `DualChunkSwap`**：redo + 反向 | 输出再次 `all-gather` 16 token 还原为 `[A0,A1]+[B4,B5]` | 同左 | 同左 | 同左 | 反向 `_AllGatherConcatFn.backward` 对 `[B,16,H]` 全序列梯度做 `all-reduce` |

下面这段**精简后的真实源码节选**（来自 `CPAwareGatedDeltaNet._undo_attention_load_balancing`）直观展示了回退路径是怎样把局部性彻底放弃掉的：

```python
# 真实源码节选：Qwen3.5 CPAwareGatedDeltaNet._undo_attention_load_balancing
cp_rank = dist.get_rank(cp_group)
seq_len = hidden_states.shape[1]

cp_order_hidden = self._all_gather_concat(hidden_states, cp_group, dim=1, differentiable=True)
cp_order_positions = self._all_gather_concat(original_positions, cp_group, dim=0)

sort_order = torch.argsort(cp_order_positions)
sorted_positions = cp_order_positions.index_select(0, sort_order)
expected_positions = torch.arange(
    sorted_positions.numel(),
    device=sorted_positions.device,
    dtype=sorted_positions.dtype,
)
if not torch.equal(sorted_positions, expected_positions):
    raise RuntimeError(
        f"Qwen3.5 CP linear-attn layer {self.layer_idx} requires dense global token positions "
        "covering 0..S-1 after gathering CP shards."
    )
full_hidden = cp_order_hidden.index_select(1, sort_order)

start = cp_rank * seq_len
end = start + seq_len
return full_hidden[:, start:end], sorted_positions
```

执行逻辑可以拆成三拍：先用可微分的 `_all_gather_concat` 拉回全序列 `hidden_states`（以及不可微的 `original_positions`）；再用 `argsort` 校验并强要求位置索引严格覆盖 `0..S-1`（否则直接抛 `RuntimeError`），通过 `index_select` 拷贝出一份按时间排序的 `full_hidden`；最后只切走本 rank 对应的 `full_hidden[:, start:end]`，却把 `sorted_positions` 留给后面的 `_redo_attention_load_balancing` 做逆向还原。

### 算一笔显存账（公式推导，未做 GPU 实测）

假设 `B = 1`、`S_global = 8192`、`H = 4096`、`CP = 8`、`bf16`（2 字节/元素）：

- 本地分片 `hidden_states`：`1024 * 4096 * 2 B = 8 MiB`；
- 输入侧 `cp_order_hidden`（all-gather 结果）：`8192 * 4096 * 2 B = 64 MiB`；
- 排序后的 `full_hidden`（`index_select` dense 副本）：`8192 * 4096 * 2 B = 64 MiB`；
- 输出侧 `_redo_attention_load_balancing` 再次 all-gather：`64 MiB`；
- 反向传播 `_AllGatherConcatFn.backward`：对全序列梯度做 all-reduce。

仅看这几份 hidden 级缓冲，单层瞬时峰值就已落在百 MiB 量级，且严格随 `S_global` 线性膨胀；上述数字不含中间激活、位置索引与重算开销，仅为基于 shape 的静态算术。

### 两条路径的契约对比

| 维度 | `blockdiag_cp` 连续主路径 | DualChunkSwap 回退路径 |
| --- | --- | --- |
| 触发条件 | `current_blockdiag_cp_state() is not None`（packed 或 4D mask，且 `backend.attn='sdpa'`） | 无 blockdiag 状态；走 `shard_batch_aux_only` + `round_robin_local_indices` |
| 序列 pad 规则 | 序列 pad 到 `2*cp` 后切片；doc id 的每一段连续 run（含 padding run）都成为一段 | 全局 seq pad 到 `2*cp` 的倍数；本地 seq 必须为偶数 |
| `cu_seqlens` 来源 | `BlockdiagCpModelState.packed_cu_seqlens` + `packed_cu_seqlens_cpu` | 每层现建单文档 `[0, S_global]`，无文档边界 |
| 跨 rank 通信 | 无 hidden all-gather；由 FLA 在 `cp_context` 内交换 conv 边界与仿射摘要 | 每层至少两次全序列 all-gather（输入/输出）+ 反向全序列梯度 all-reduce |
| 显存阶与约束 | 激活 `O(S_global / CP)`；local batch 必须为 1；Qwen3.5 dense 拒绝 MTP | 激活 `O(S_global)`；不能表达 packed 文档；本地 seq 为奇数时报错 |
| 激活重算线程安全 | 用 `_ThreadSharedVar` 而非 `ContextVar`（autograd worker 线程读 `ContextVar` 会得 `None`），要求训练步骤串行 | 位置索引通过显式参数传递 |

---

## 三、路径 B 与路径 C 的硬细节：自研前缀合成与组复制

并非所有模型都把跨 rank 交接委托给 FLA。Automodel 里最能体现「底层原语决定上层算法」的两处实现，分别是 Nemotron Shortcut 的 GDP 和 Nemotron V3 的 Mamba-2。

### 3.1 Nemotron Shortcut GDP：不用 FLA 的 `summary`、掩码选择与 `left_halo`

Nemotron Shortcut 在 CP 模式下直接拒绝 FLA 后端：`_GDP_TOKEN_SPLITS` 注册表里只有 `torch` 和 `cudnn` 两个实现，一旦 `self.token_split is None` 就抛错。因此它自己写了一套 `_TokenSplitGDP`：

- **段内摘要**：cuDNN 提供每段的 `summary` 算子以及带初始/最终状态的 fwd/bwd 算子；不跑 cuDNN 时，`torch` 后端（`_LoopTokenSplit.summary`）用 FP32 token loop 对恒等映射迭代来算出同一个仿射摘要。
- **跨 rank 前缀扫描**：`_TokenSplitGDP.forward` 调 `gather_ranks` 把所有 rank 的摘要收齐，然后在 **Python 的 `for rank in range(cp.rank)` 循环**里做 `state ← _carry(state, transition) + added` 的前缀合成（严格来说，「扫描」发生在 Python 循环而非跨 rank cuDNN scan kernel 里）。反向完全对称：先算各 rank 的 `state_gradient`，再对后续 rank 的映射做带转置的前缀合成。
- **边界元数据**：`Nemotron4PackedRows` 从 `seq_lens`/`seq_lens_padded` 生成 `offsets` 和 token 在文档内的 `position`；CP 下 `local_segments` 记下 `first`/`last`、`continues`（本 rank 首段是否从上一 rank 延续）以及 `through`（是否由更早 rank 开始的同一段覆盖整个 slice）。

下面这段**精简后的真实源码节选**（来自 `_TokenSplitGDP.forward`）揭示了一个极其关键的数值安全设计：

```python
# 真实源码节选：Nemotron Shortcut _TokenSplitGDP.forward
segments, cp = rows.local_segments, rows.cp
split.warm_up(key, value, log_decay, beta, any(ctx.needs_input_grad))
added, transition = split.summary(key, value, log_decay, beta, segments)
# A slice hands the state that enters it on only where one document covers it; elsewhere the state that
# leaves it began inside it. The masks select: a product with zero would carry a non-finite state of one
# document into every later slice of its row.
through = segments.through[:, None, None, None]
covered = through.expand_as(transition[..., :1, :]).float()
carried = torch.cat((transition.float().masked_fill(~through, 0.0), covered), dim=-2)
value_dim = added.shape[-2]
maps = gather_ranks(torch.cat((added.float(), carried), dim=-2), cp)
initial = torch.zeros_like(maps[0, ..., :value_dim, :])
for rank in range(cp.rank):
    initial = _carry(initial, maps[rank, ..., value_dim:, :]) + maps[rank, ..., :value_dim, :]
# A slice that begins a document or a padding run starts from an empty state.
initial = initial.masked_fill(~segments.continues[:, None, None, None], 0.0)
ctx.save_for_backward(query, key, value, log_decay, beta)
ctx.split, ctx.rows, ctx.initial, ctx.carried = split, rows, initial, carried
return split.forward(query, key, value, log_decay, beta, segments, initial)
```

注意这段代码里 `carried` 的形状巧思：`added` 是 `[B, H_v, d_v, d_k]`，`transition` 是 `[B, H_v, d_k, d_k]`；把布尔掩码 `through` 扩成末行 `covered` 拼到 `transition` 下方后，得到 `carried` 形状 `[B, H_v, d_k + 1, d_k]`。`_carry` 只取前 `d_k` 行做 `state @ transition`，最后一行 `covered` 专门充当「是否由前卡延续的同一段覆盖整片」的选择掩码；在算完前缀循环后，再用 `initial.masked_fill(~segments.continues, 0.0)` 把以新文档或 padding 开头的 slice 入口强制清零。

用 MWE 对照 4 张卡的 `local_segments` 和 `left_halo`（`W=3`, `history = W - 1 = 2`）：

![R0 不接入也不穿过，R2 接入 A 但不让它穿过 B](../pics/automodel/through.svg)

**图 26**　continues 看首位，through 看末位是否至少为本片长度。R2 的转移和 covered 标记被屏蔽，B 的 added 仍然传下去。若前一状态为 NaN，乘零不能代替选择。 [高清 PNG](../pics/automodel/through.png) · [源码依据](../pics/readme.md#fig-26)

| GPU | 本地 token | `through`（前卡延续且覆盖整片?） | `continues`（延续左邻?） | `left_halo` 取回的前驱 | 若缺保护会坏在哪里 |
| --- | --- | --- | --- | --- | --- |
| `GPU 0` | `[A0, A1, A2, A3]` | `False`（末位 3 小于片长 4，A 从本片开始） | `False`（row 起点） | `[0, 0]`（并保留 `tails[..., :0].sum()` 空反向边） | 去掉空反向边会导致反向 `gather_sequence` 集合通信挂死/不对等 |
| `GPU 1` | `[A4, A5, A6, A7]` | `True`（全属 `Doc A`） | `True`（续 `GPU 0`） | `[A2, A3]`（来自 `GPU 0` 末尾） | 缺 `left_halo` 坏 `A4, A5` |
| `GPU 2` | `[A8, A9, B0, B1]` | **`False`**（跨 `Doc A/B`） | `True`（`A8` 续 `GPU 1`） | `[A6, A7]`（供 `A8, A9`；`B0` 按 `offsets` 归零） | `through` 若错设 `True`，`Doc A` 状态穿过 `GPU 2` 污染 `GPU 3`；若用 `0*state` 而非选择掩码，`Doc A` 非有限态经 `carried` 污染 `GPU 3`（`B2..B5`）及后续同文档切片（`GPU 2` 内的 `B0, B1` 依赖 `segments.offsets` 重置） |
| `GPU 3` | `[B2, B3, B4, B5]` | `True`（全属 `Doc B`） | `True`（续 `GPU 2` 末尾 `Doc B`） | `[B0, B1]`（来自 `GPU 2` 末尾） | 拿到的入口态应为 `S(B0..B1)`，绝不能含 `S(A0..A7)` |

卷积的 `left_halo` 还有一笔容易被低估的通信账（**源码事实 + 公式推导**）：`_convolve` 调用 `gather_sequence(tensor[:, -history:], cp)`，收集的是**全组所有 rank 的 tail**，再从中取 `rank - 1` 的那一份，而不是只向左侧邻居做点对点通信。因此每 rank 前向收发 `cp * B * history * conv_dim` 个元素，全组网络总流量约为 `cp^2 * B * history * conv_dim`，反向再跑同量一次；不过只要 `history` 与 `conv_dim` 远小于序列长度，绝对字节数通常可控。最后拼到 `mixed` 前面、用偏移 `history` 的 `Nemotron4PackedRows(rows.offsets, rows.local_position(history))` 跑卷积，再切掉前 `history` 个输出。

另外两处实现边界值得记住：一是 Nemotron Shortcut 的 `cudnn`/`fla` GDP 只接受 `bf16`，而 Dory2 的 FLA 路径会把非 16-bit 输入主动 cast 到 `bf16`；二是 Nemotron Shortcut 与 Dory2 的普通 loop 路径都设有 8 GiB 级中间状态上限，但 **Nemotron Shortcut 的 8 GiB 上限只覆盖非 CP 的 `gated_delta_product_loop`，不覆盖 CP 的 `_LoopTokenSplit.summary`**。

### 3.2 Nemotron V3 Mamba-2：Ulysses hidden-parallel 与 B/C 组复制

Mamba-2 完全绕开了跨 rank 状态扫描：`MambaContextParallel` 用 `_all_to_all_cp2hp` 把 `[B, L_local, D]` 换成 `[B, L_global, D/cp]`，让每张卡在完整序列上只计算 `num_heads / cp` 个 head，算完再经 `_all_to_all_hp2cp` 换回。因此 conv1d 和 SSM scan 都融合在单个 `mamba_split_conv1d_scan_combined` kernel 里，跨文档复位只靠本地 `seq_idx`（按全局 `cu_seqlens` 生成），**不需要 `left_halo`**；若上游传入 DualChunkSwap 布局，它在 SSM 前 undo、之后 redo。

真正的约束藏在 B/C 分组通道上。z/x 各占 `d_inner` 可以随 head 平均切，但 B/C 各占 `n_groups * d_state`，当组数少于 `cp_size` 时，all-to-all 前必须调用 `_repeat_group_state` 把组通道复制成 `n_groups * repeat * d_state`，拆完后每卡仍保留 `n_groups_local * d_state`（源码三条显式断言）：

- `num_heads % self.cp_size == 0`（每卡至少 1 个 head）；
- `n_groups < self.cp_size` 时，要求 `self.cp_size % n_groups == 0`，`group_repeat_count = cp_size // n_groups`，`n_groups_local = 1`；
- `n_groups >= self.cp_size` 时，要求 `n_groups % self.cp_size == 0`，`group_repeat_count = 1`，`n_groups_local = n_groups // cp_size`。

conv 的 B/C 权重切片也通过 `bc_start = (cp_rank // group_repeat_count) * bc_size` 对齐到对应 replica。**这里有一处典型的注释与源码冲突**：参数区注释写着「returns views so grads flow to full params」，但 `_slice_conv_param` 实际执行了 `torch.cat(...).contiguous()`，返回的是新拷贝张量而非 view（梯度仍能通过 autograd 追踪 `cat` 回流，但每次 forward 会多一次小权重拷贝）。

![B/C 的第 0 组给 R0、R1，第 1 组给 R2、R3，八个头各出现一次](../pics/automodel/group-repeat.svg)

**图 27**　蓝色是按组展开的输入，卷积参数用 rank // 2 找原组。这里把 Mamba 的 num_heads 与 n_groups 单独设为 8 和 2，不套 GDN 的键值头定义。 [高清 PNG](../pics/automodel/group-repeat.png) · [源码依据](../pics/readme.md#fig-27)

算一组具体数字感受 B/C 复制的开销（**公式推导，未做 GPU 实测**）：假设 `num_heads = 64`、`head_dim = 64`（`d_inner = 4096`）、`cp = 8`、`n_groups = 1`、`d_state = 128`。每张卡计算 `8` 个 head、`d_inner_local = 512`；因为 `n_groups < cp`，`group_repeat_count = 8`，B/C 在 all-to-all 前被扩成 `8 * 128 = 1024` 通道，拆分后每卡仍拿 `d_state = 128`。若按全局 conv 通道 `4096 + 2*128 = 4352` 均分，每卡应为 `544` 通道；实际本地 conv 通道却是 `512 + 2*128 = 768`，**多出的 224 个通道全部来自 B/C 组复制**（SSM 的 head 状态本身未被复制，被复制的是共享的 group 输入）。

---

## 四、Kimi K3 的三道局部防护与 FP32 参数隔离

读到 Kimi K3 时，问题从「怎么切」转向了「为什么单卡上本来正确的训练，开了 CP 或重算就会静默错掉」。K3 针对 FLA 和 activation checkpointing 加了三道局部补丁，而且**均未回移到同一 commit 的 Kimi Linear**。

<details>
<summary>展开流程图 · K3 重排、重算与卷积</summary>

```mermaid
flowchart TD
    subgraph L["防护 1: _valid_first_token_order (防 doc 中间 masked token 拆段)"]
        L1["原始 packed 行含 mid-doc mask: [A0..A3, PAD, PAD, A4..A9, B0..B3]"]
        L2["判断: (masked[:, :-1] & ~masked[:, 1:]).any()"]
        L3["若为 False (纯尾部 pad): 返回 None, 零重排开销"]
        L4["若为 True: torch.argsort(masked.to(int8), dim=1, stable=True)"]
        L5["同步 gather input_ids/labels/position_ids/padding_mask/loss_mask/doc_id; VLM 存 kimi_vlm_token_order"]
        L1 --> L2
        L2 -->|"纯尾部"| L3
        L2 -->|"夹在 doc 中间"| L4 --> L5
    end

    subgraph R["防护 2: 规避 FLA @tensor_cache identity 缓存前向/重算错配"]
        R1["FLA 按 Python tensor identity (id) 缓存边界 helper"]
        R2["风险: forward 命中缓存而 checkpoint recompute miss (或反之) -> 走不同操作"]
        R3["策略 1 (Qwen3.8 非 CP packed / GLM-5.3 _core 与 build_fla_cp_context): cu_seqlens.clone() 每次冷启动"]
        R4["策略 2 (Kimi K3): 在 checkpoint 层外按 row 预建并缓存在 KimiPackedContext._fla_contexts"]
        R1 --> R2
        R2 --> R3
        R2 --> R4
    end

    subgraph B["防护 3: KimiTrainingShortConvolution + _ContiguousConvolutionGradient"]
        B1["FLA ShortConvolution 遇全长=1 文档误走 inference update 路径返回 0"]
        B2["继承 nn.Conv1d 调 functional causal_conv1d (保留 fp32 [C,1,W] 权重)"]
        B3["包一层 identity autograd 节点: 把 expanded/strided dy 先 materialize 为 contiguous"]
        B1 --> B2 --> B3
    end
```

</details>

### 4.1 为什么夹在文档中间的 masked token 会拆坏 FLA CP？

非 CP 的 KDA 会用 `_get_unpad_data` 把 mask 掉的 token 压掉，masked span 不会打断同一文档的 conv 与递推；但 FLA CP 内核按 `doc_id` 变化切出 `segment_cu_seqlens`。来看一个基于 MWE 的改动序列（`S=16`，`Doc A` 中间插了 2 个 `PAD`，`Doc B` 缩短为 4 个 token）：

![稳定排序让 A4 重新接在 A3 后，P 移到 B 的后面](../pics/automodel/valid-first.svg)

**图 29**　每行八格，换行不截断。同步移动监督标签和位置等字段，不能只移动 input_ids。此处假定 P 无监督且满足 Kimi K3 的位置约束。 [高清 PNG](../pics/automodel/valid-first.png) · [源码依据](../pics/readme.md#fig-29)

| 状态 | 序列布局（索引 `0..15`） | `doc_id` 连续 run 切出的 `segment_cu_seqlens` | 语义是否正确 |
| --- | --- | --- | --- |
| 重排前（直接喂给 FLA CP） | `[A0..A3, PAD, PAD, A4..A9, B0..B3]` | `[0, 4, 6, 12, 16]`（4 段：`A0..A3` / `PAD` / `A4..A9` / `B0..B3`） | **错误**：`A4..A9` 被切成新文档，丢失 `A0..A3` 的 conv 历史与 RNN 状态 |
| `_valid_first_token_order` 稳定排序后 | `[A0..A9, B0..B3, PAD, PAD]` | `[0, 10, 14, 16]`（3 段：`Doc A` / `Doc B` / `PAD`） | **正确**（前提：masked token 无非 `-100` 监督标签，且模型不依赖绝对位置） |

关键判断只有四行：`masked = doc_ids <= _PAD_DOC_ID`，若 `not bool((masked[:, :-1] & ~masked[:, 1:]).any())` 就返回 `None`，避免对纯尾部 padding 做无谓重排；否则用 `torch.argsort(masked.to(torch.int8), dim=1, stable=True)` 把所有 masked token 挪到行尾并保留 valid token 的相对顺序。

这套重排之所以对 K3 合法，依赖两个隐含前提（**源码事实**）：一是 K3 的 MLA 把 `q_rot/k_rot` 直接拼接、不施加 rotary，`position_ids` 在 forward 里被 `del`；二是 masked token 在常见数据里对应的 label 为 `-100`（sharder **本身没有检查**这一点，若业务数据给 masked span 保留了有效监督标签，重排后监督关系不再与相邻关系对齐）。同时文本路径没有把逆排列暴露给下游；VLM 路径则专门记录了 `kimi_vlm_token_order`，用于把 doc id scatter 回源顺序、把 embedding gather 到 CP 顺序。

### 4.2 `cu_seqlens.clone()` 的真正意图：冷启动 FLA 的 identity cache

`cu_seqlens.clone()` 经常被笼统描述成「防缓存碰撞」，其实源码注释写得非常准确：**它的作用是让 FLA 的 `@tensor_cache` identity cache 在每次调用时都冷启动**（FLA 按对象 identity 缓存边界 helper；关于 FLA 侧 `@tensor_cache` 的实现细节见同目录 [flash-linear-attention](./flash-linear-attention.md)）。若前向命中缓存而 checkpoint 重算时 miss，两次执行可能走不同操作。Automodel 里各模型的策略并不一致：

- **Qwen3.8 非 CP packed 与 GLM-5.3**：在 `_core` 以及 CP 的 `build_fla_cp_context` 里主动调用 `cu_seqlens.clone()` 强行冷启动；
- **Kimi K3**：在 checkpoint 层外按 row 预建 context 并缓存在 `KimiPackedContext._fla_contexts` 里；
- **Qwen3.5 回退路径**：每层现建 `torch.tensor([0, global_seq_len])`，天生具有新对象 identity；
- **Qwen3.5 blockdiag 与 Qwen3.8 CP 路径**：直接复用 step 级 `packed_cu_seqlens`，**层内没有 clone**（在启用 PP 微批交错与 selective activation checkpoint 时是否存在前向/重算不一致，列为未实测待核验项）。

### 4.3 `KimiTrainingShortConvolution` 与 `_ContiguousConvolutionGradient`

FLA 的 `ShortConvolution` 会把所有序列长度都为 1 的批路由到 inference-only 的 update kernel；在无 cache 且 `output_final_state=False` 时，该路径返回 0，导致训练拿不到正确输出与梯度。Kimi K3 因此绕开它，自定义继承 `nn.Conv1d` 的 `KimiTrainingShortConvolution`，保留 checkpoint 的 `[channels, 1, width]` 权重，对所有长度统一调用 FLA functional `causal_conv1d`，并在返回前套上 identity autograd 节点 `_ContiguousConvolutionGradient`：它保持前向数值不变，但在反向时把来自 `sum()` 等算子的 expanded/strided `dy` 预先 materialize 成 contiguous，防止 FLA 卷积 backward 读取非连续 cotangent 时出错。

### 4.4 FP32 参数隔离：子模块边界 + FSDP 按 dtype 分组

线性注意力/SSM 的衰减与门控参数（如 `A_log`、`dt_bias`、`D`）不能随主干一起被压到 bf16，但只写一句 `dtype=torch.float32` 很容易被 bulk cast 或 FSDP 混精度覆盖掉。Automodel 在多数模型里采用了一套结构性隔离流程：

<details>
<summary>展开流程图 · FP32 参数隔离</summary>

```mermaid
flowchart LR
    M1["独立子模块 holder (_fp32_params): SSMGate / KimiKDAFp32Params / Glm5NextKDAFp32Params / Nemotron4GDPDecay / NemotronV3MambaFP32Params"]
    M2["模型声明 _keep_in_fp32_modules_strict = ['_fp32_params']"]
    M3["cast_model_to_dtype(skip_modules=('_fp32_params',)): 临时摘掉子模块, cast 后在 finally 挂回"]
    M4["fully_shard_by_dtype: 把 fp32 unit 单独划成 dtype-uniform FSDP 组"]
    M5["Nemotron Shortcut 特例: _replicate_mesh (fp32_replicate + 单 rank fp32_shard), 不 gather 权重只 all-reduce 梯度"]
    M1 --> M2 --> M3 --> M4 --> M5
```

</details>

各个模型对这套模式的覆盖程度并不齐平（**源码事实**）：

- **Qwen3.5 / Qwen3.8**：`install_ssm_gate` 把 HF 建好的 bare parameter `A_log`/`dt_bias` 移进 `SSMGate`（`_fp32_params`），原属性通过只读 descriptor 暴露。**易踩坑**：`SSMGate` 的 docstring 说它持有 fp32 参数，但 `_resolve_ssm_dtype` 会优先采用配置项 **`mamba_ssm_dtype`**，只有未设置时才默认 fp32；如果显式设成 `bf16`，它就不再是 fp32。
- **Kimi K3 vs Kimi Linear**：Kimi K3 不仅有 `KimiKDAFp32Params`，还把 q/k/v 三个 `KimiTrainingShortConvolution` 与 `o_norm` 全包进 `_KimiFp32Module`（conv 权重显式建在 fp32）；同 commit 的 Kimi Linear 没有这层包装，conv 和 `o_norm` 仍是 model dtype。
- **Nemotron V3 Mamba-2**：用 `NemotronV3MambaFP32Params` 持有 `dt_bias`/`A_log`/`D`，CP 路径先从 holder 切片再交给 `MambaContextParallel`。
- **Dory2 的缺口**：`A_log`/`dt_bias` 在构造时是默认 float32，但仓库里**没有**为它建立 `_fp32_params` holder 或 `_keep_in_fp32_modules_strict` 声明，`gdp_gates` 只是在计算时 `.float()`。在 bf16 训练与 FSDP 策略下它能否维持 fp32 存储，不能直接照搬 Qwen/Kimi 的假设。

---

## 五、易踩坑汇总（Gotchas）与反事实推演

### 5.1 高风险 Gotchas 清单

1. **Qwen3.5 静默回退到 `O(S_global)` 且无门禁**：packed 批次一旦丢失 `_packed_seq_ids` 且 mask 非 4D，会落入 `shard_batch_aux_only`，丢失全部文档边界并拉满全序列 all-gather 缓冲。长序列开训前务必确认 sharder 选择日志或 `current_blockdiag_cp_state()`。
2. **布局与后端强绑定**：Qwen3.5-MoE packed 仅接受 `backend.attn='sdpa'`（4D mask 仅作 validity）；Qwen3.8 QSA 的 cuDNN 后端拒绝 CP；Kimi K3 `kda_chunk_impl='fused'` 拒绝 `cp_context`；Dory2 禁止 `torch` GDP 走 CP（只许 `fla`）；Nemotron Shortcut 禁止 `fla` GDP 走 CP（只许 `cudnn` 或 `torch`）。
3. **Padding 必须独立成段**：Kimi/K3/GLM 的 `segment_cu_seqlens`、Qwen3.8 的尾段补全以及 Qwen3.5 blockdiag 的 run 切分，都把 `doc_id=0` 的 padding run 变成独立 segment，防止末段真实文档和 pad 发生状态混用。
4. **K3 补丁未覆盖 Kimi Linear**：`_valid_first_token_order`、`KimiTrainingShortConvolution`、`_ContiguousConvolutionGradient` 和 `_KimiFp32Module` 包装均只存在于 Kimi K3。
5. **激活重算下的状态可见性**：blockdiag CP 为何用 `_ThreadSharedVar` 而非 `ContextVar`？因为 activation checkpoint 的 recompute 跑在 autograd worker 线程里，`ContextVar` 在那边会读到 `None`；代价是训练步骤必须串行，状态槽仅在单次 fwd/bwd 生命周期内有效。
6. **文档与实现冲突（以源码为准）**：
   - `MambaContextParallel` 的 `_slice_conv_param` 注释说「returns views」，实际执行 `torch.cat(...).contiguous()` 返回新张量；
   - `kimi_k3/cp.py` 的模块 docstring 仍以 Kimi Linear 自述并引用已退休的 `_cp_make_batch_fn`，实际入口已是 `ContextParallelSharder` + `prepare_model_inputs_for_cp`；
   - `SSMGate` docstring 称持有 fp32 参数，实际受 `mamba_ssm_dtype` 控制，仅未设置时默认 fp32。
7. **硬整除与形状断言**：`MambaContextParallel` 断言 `num_heads % cp_size == 0` 及 `n_groups` 与 `cp_size` 的双向整除分支；Qwen3.8 断言 `TP=1`、packed 单行、`pad_multiple=indexer_compress_ratio`；blockdiag 断言 `local batch=1`；DualChunkSwap 断言本地 seq 为偶数。
8. **8 GiB loop 上限的盲区**：Nemotron Shortcut 的 8 GiB 中间状态上限仅覆盖普通非 CP `gated_delta_product_loop`，不覆盖 CP 下的 `_LoopTokenSplit.summary`。

### 5.2 三个反事实推演（What happens if...）

#### 反事实 1：关掉 `blockdiag_cp`（或丢失 `_packed_seq_ids`）退回 DualChunkSwap，额外 `O(S_global)` 显存与反向 `all-reduce` 具体落在哪几步？为什么没有显式门禁拦住它？

- **源码事实**：`CPAwareGatedDeltaNet.forward` 仅凭 `current_blockdiag_cp_state() is None` 就切入回退路径。额外的 `O(S_global)` 显存精确落在三处张量上：（1）输入侧 `_all_gather_concat(hidden_states, cp_group, dim=1, differentiable=True)` 产出的 `cp_order_hidden [B, S_global, H]`；（2）`index_select` 排序产出的 dense 副本 `full_hidden [B, S_global, H]`；（3）输出侧 `_redo_attention_load_balancing` 再次 all-gather 产出的全序列输出缓冲。反向传播中，`_AllGatherConcatFn.backward` 对全序列梯度执行 `all-reduce`。此外回退路径硬造 `[0, S_global]` 单文档边界，如果输入其实是 packed 文档，**所有后续文档的开头 token（如 MWE 中的 `B0`）都会静默吞入前一篇文档的状态**。
- **合理推断**：源码没有为回退加显式报错门禁，是因为它承担了兼容「非 packed 单文档 + attention 侧头尾负载均衡布局」的合法职责；工程上把「unpacked」与「意外丢失 `_packed_seq_ids`」混成了同一个 `None` 分支，导致后者静默滑进昂贵且丢边界的回退路径。

#### 反事实 2：Nemotron GDP 如果在跨文档切分时直接把 `transition` 或 `initial` 乘以 `0`，而不是使用 `through`/`covered`/`continues` 掩码选择语义，会发生什么？

- **源码事实**：`_TokenSplitGDP.forward` 的注释直接给出了原因：`a product with zero would carry a non-finite state of one document into every later slice of its row`。在 IEEE 754 浮点语义下，`0.0 * NaN = NaN`、`0.0 * Inf = NaN`。
- **推演后果**：回到 MWE，假设 `GPU 0` 或 `GPU 1` 上的 `Doc A` 在训练某一步出现了非有限状态（`NaN` 或 `Inf`），哪怕 `GPU 2` 正确地检测到了 `Doc A -> Doc B` 的文档边界，只要 `_carry` 做的是矩阵乘零而不是利用 `through`/`covered`（`masked_fill(~through, 0.0)` 配合末行布尔标记 `covered`）以及 `masked_fill(~segments.continues, 0.0)` 做选择截断，这个非有限值就会在跨 rank 前缀循环中穿透 `GPU 2`，把 `GPU 3`（`B2..B5`）乃至该行后续所有切片的状态与梯度全部染成 `NaN`（而 `GPU 2` 内部的 `B0, B1` 则依靠 `segments.offsets` 在本地 `split.forward` 处归零）。

#### 反事实 3：如果把 Qwen3.5/Qwen3.8 的 `mamba_ssm_dtype` 显式设成 `bf16`，或在 Kimi K3 中去掉层外预建 context 且不做 `cu_seqlens.clone()`，各自会出现什么风险？

- **`mamba_ssm_dtype='bf16'`（源码事实 + 合理推断）**：`_resolve_ssm_dtype` 会遵循显式配置而非 `SSMGate` 的 docstring，因此 `A_log`/`dt_bias` 实际上会以 `bf16` 存储（`_fp32_params` 只是隔离出了一个 dtype-uniform 的子模块单元，并没有强行把 `bf16` 拉回 `fp32`）。在长序列衰减累乘与小学习率更新下，`bf16` 存储可能带来数值精度退化与下溢风险（本文未做 GPU 数值实测）。
- **去掉预建 context 与 `cu_seqlens.clone()`（源码事实 + 外部依赖边界）**：FLA 的 `@tensor_cache` 按对象 identity 缓存边界 helper。在 activation checkpoint 下，若 forward 与 recompute 对同一个 `cu_seqlens` 对象的缓存命中状态不一致，两者可能走不同的内部操作（具体是否必然触发取决于 FLA 缓存实现与 PP/AC 微批交错方式，需 GPU 重算对照验证）。

---

## 六、三条可迁移的分布式系统设计原则

1. **状态语义决定并行原语，强行复用注意力布局会引发静默全量回退。** Softmax attention 偏爱 DualChunkSwap，线性递推与 conv1d 偏爱连续分片。当两者共处一个混合模型时，要么像 `blockdiag_cp` / Qwen3.8 / Kimi 那样把序列主布局统一切成连续分片，要么在触发全量 all-gather 回退时加显式日志/告警门禁，绝不能把「元数据意外丢失」和「合法单文档」塞进同一个静默分支。
2. **跨文档隔离必须用「选择语义」而非「乘零语义」，且 padding 要自成独立段。** 在有非有限值风险的前缀扫描与状态交接里，乘零挡不住 `0 * NaN` 跨文档传播；掩码选择（`through`/`covered`/`continues`）、`segment_cu_seqlens` 把 padding run 单独成段、以及 `_valid_first_token_order` 压实 mid-doc mask，共同守住了「每个有效文档严格独立」的不变量。
3. **混精度与缓存安全要靠结构性边界，不能靠注释或默认值假设。** `_fp32_params` 子模块 + `skip_modules` + `fully_shard_by_dtype`、对抗 recompute 线程切换的 `_ThreadSharedVar`、以及对抗对象 identity 缓存错配的 `cu_seqlens.clone()` / 预建 context，都是把隐式假设变成可验证结构约束的做法；相反，`SSMGate` docstring 与 `_slice_conv_param` 注释的漂移则提醒我们：分布式排查永远要读执行体而不是只看注释。

---

## 附录：参考源码与核验口径

### 版本基线、Fork 边界与核验口径

- **上游锁定 commit**：`f902f101a7f156592e93a2598b1509bcf11f3469`（NVIDIA-NeMo/Automodel），下文全部源码链接均固定在此 commit，未使用 `main`/`master`。
- **Fork vs Upstream 边界**：本地 PraMamba fork 的 HEAD 为 `6b32475a9`；`git diff --name-status f902f101..HEAD` 仅列出 `.claude/` 下新增的工具文件与 `.claude/settings.json` 的一处修改，因此引用的源码路径与行号在两个版本上完全一致。工作树另有未跟踪的 `.claude/settings.local.json` 与 `.worktrees/`，不影响源码结论。
- **测试与实测边界**：本文为纯静态源码审计，未运行 GPU 实测、吞吐或时延 benchmark，也未执行文末列出的 L2 functional test（仅作「源码准备了哪些路径」的旁证）。
- **外部依赖边界**：Automodel 仓库不含 FLA 源码；FLA 的 `@tensor_cache` 按对象 identity 缓存的机制已在同系列 [flash-linear-attention](./flash-linear-attention.md) 中按 FLA 源码确认，本文仅在 Automodel 调用侧核验 `cu_seqlens.clone()` 与预建 context 的意图。
- **未确认项**：Qwen3.5 blockdiag 与 Qwen3.8 CP 路径层内未 clone `cu_seqlens` 在 PP 微批交错 + selective AC 下的行为、Kimi Linear 遇到 mid-doc mask 或 1-token 文档时的表现、Dory2 在 FSDP bf16 下的实际参数存储精度、Mamba 组复制真实通信耗时与 Qwen3.5 回退路径真实峰值显存，均待 GPU 对照实测。

### 并网入口、Sharder 与 Blockdiag CP

- `nemo_automodel/components/distributed/mesh.py`：[L71-L84](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/mesh.py#L71-L84)
- `nemo_automodel/components/moe/parallelizer.py`：[L1194-L1203](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/moe/parallelizer.py#L1194-L1203)、[L1341-L1391](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/moe/parallelizer.py#L1341-L1391)、[L1365-L1376](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/moe/parallelizer.py#L1365-L1376)、[L1466-L1468](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/moe/parallelizer.py#L1466-L1468)
- `nemo_automodel/components/distributed/parallelizer_utils.py`：[L456-L485](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/parallelizer_utils.py#L456-L485)
- `nemo_automodel/components/distributed/context_parallel/utils.py`：[L382-L475](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/utils.py#L382-L475)、[L428-L443](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/utils.py#L428-L443)
- `nemo_automodel/components/distributed/context_parallel/sharder.py`：[L17-L25](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/sharder.py#L17-L25)、[L131-L156](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/sharder.py#L131-L156)、[L371-L380](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/sharder.py#L371-L380)、[L555-L571](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/sharder.py#L555-L571)
- `nemo_automodel/components/distributed/blockdiag_cp/batch.py`：[L63-L326](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/blockdiag_cp/batch.py#L63-L326)、[L157-L166](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/blockdiag_cp/batch.py#L157-L166)、[L170-L183](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/blockdiag_cp/batch.py#L170-L183)、[L174-L183](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/blockdiag_cp/batch.py#L174-L183)、[L202-L213](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/blockdiag_cp/batch.py#L202-L213)
- `nemo_automodel/components/distributed/blockdiag_cp/state.py`：[L52-L66](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/blockdiag_cp/state.py#L52-L66)、[L180-L213](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/blockdiag_cp/state.py#L180-L213)、[L180-L236](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/blockdiag_cp/state.py#L180-L236)
- `nemo_automodel/components/models/common/utils.py`：[L1504-L1608](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/common/utils.py#L1504-L1608)、[L1560-L1608](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/common/utils.py#L1560-L1608)

### Qwen3.5 / Qwen3.5-MoE 与 Qwen3.8-Flash-Next

- `nemo_automodel/components/models/qwen3_5/model.py`：[L1621-L1621](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5/model.py#L1621-L1621)、[L1696-L1718](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5/model.py#L1696-L1718)、[L1702-L1706](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5/model.py#L1702-L1706)、[L1714-L1718](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5/model.py#L1714-L1718)
- `nemo_automodel/components/models/qwen3_5/parallelization.py`：[L39-L39](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5/parallelization.py#L39-L39)、[L112-L130](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5/parallelization.py#L112-L130)
- `nemo_automodel/components/models/qwen3_5_moe/model.py`：[L1192-L1192](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/model.py#L1192-L1192)、[L1213-L1213](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/model.py#L1213-L1213)、[L1419-L1419](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/model.py#L1419-L1419)、[L1496-L1501](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/model.py#L1496-L1501)、[L1496-L1508](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/model.py#L1496-L1508)、[L1496-L1513](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/model.py#L1496-L1513)、[L1510-L1513](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/model.py#L1510-L1513)、[L1804-L1831](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/model.py#L1804-L1831)
- `nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py`：[L57-L84](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L57-L84)、[L106-L157](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L106-L157)、[L382-L746](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L382-L746)、[L420-L438](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L420-L438)、[L443-L471](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L443-L471)、[L493-L526](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L493-L526)、[L501-L505](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L501-L505)、[L544-L572](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L544-L572)、[L550-L572](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L550-L572)、[L551-L589](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L551-L589)、[L661-L671](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L661-L671)、[L718-L728](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L718-L728)、[L749-L802](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L749-L802)、[L771-L802](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L771-L802)
- `nemo_automodel/components/models/qwen3_8_flash_next/cp.py`：[L209-L399](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/cp.py#L209-L399)、[L244-L245](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/cp.py#L244-L245)、[L301-L302](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/cp.py#L301-L302)
- `nemo_automodel/components/models/qwen3_8_flash_next/layers.py`：[L287-L293](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/layers.py#L287-L293)、[L291-L372](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/layers.py#L291-L372)、[L303-L372](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/layers.py#L303-L372)、[L343-L361](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/layers.py#L343-L361)、[L357-L361](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/layers.py#L357-L361)、[L630-L773](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/layers.py#L630-L773)、[L658-L662](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/layers.py#L658-L662)、[L741-L770](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/layers.py#L741-L770)、[L755-L757](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/layers.py#L755-L757)
- `nemo_automodel/components/models/qwen3_8_flash_next/model.py`：[L826-L826](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/model.py#L826-L826)、[L1132-L1159](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/model.py#L1132-L1159)、[L1369-L1369](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_8_flash_next/model.py#L1369-L1369)

### Kimi Linear 与 Kimi K3（含 VLM / fused KDA）

- `nemo_automodel/components/models/kimi_linear/cp.py`：[L192-L215](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_linear/cp.py#L192-L215)、[L424-L511](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_linear/cp.py#L424-L511)
- `nemo_automodel/components/models/kimi_linear/model.py`：[L449-L490](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_linear/model.py#L449-L490)、[L532-L556](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_linear/model.py#L532-L556)、[L586-L604](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_linear/model.py#L586-L604)、[L586-L611](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_linear/model.py#L586-L611)、[L752-L790](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_linear/model.py#L752-L790)、[L780-L780](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_linear/model.py#L780-L780)、[L790-L790](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_linear/model.py#L790-L790)、[L1382-L1405](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_linear/model.py#L1382-L1405)
- `nemo_automodel/components/models/kimi_k3/config.py`：[L113-L119](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/config.py#L113-L119)
- `nemo_automodel/components/models/kimi_k3/cp.py`：[L15-L27](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L15-L27)、[L242-L262](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L242-L262)、[L265-L297](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L265-L297)、[L285-L297](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L285-L297)、[L544-L566](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L544-L566)、[L544-L666](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L544-L666)、[L563-L566](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L563-L566)、[L620-L620](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L620-L620)、[L620-L627](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L620-L627)、[L707-L716](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L707-L716)、[L713-L716](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L713-L716)
- `nemo_automodel/components/models/kimi_k3/model.py`：[L980-L1044](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L980-L1044)、[L1004-L1020](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1004-L1020)、[L1096-L1123](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1096-L1123)、[L1126-L1133](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1126-L1133)、[L1126-L1196](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1126-L1196)、[L1126-L1250](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1126-L1250)、[L1159-L1196](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1159-L1196)、[L1220-L1250](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1220-L1250)、[L1284-L1310](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1284-L1310)、[L1323-L1330](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1323-L1330)、[L1416-L1418](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1416-L1418)、[L1425-L1454](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1425-L1454)、[L1428-L1431](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1428-L1431)、[L1499-L1502](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1499-L1502)、[L1511-L1516](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1511-L1516)、[L1517-L1535](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1517-L1535)、[L1543-L1547](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1543-L1547)、[L2175-L2175](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L2175-L2175)、[L2215-L2222](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L2215-L2222)、[L2215-L2226](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L2215-L2226)、[L2639-L2677](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L2639-L2677)、[L2659-L2677](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L2659-L2677)
- `nemo_automodel/components/models/kimi_k3/multimodal.py`：[L93-L93](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/multimodal.py#L93-L93)、[L387-L393](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/multimodal.py#L387-L393)、[L425-L429](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/multimodal.py#L425-L429)
- `nemo_automodel/components/models/kimi_k3/kda_fused/__init__.py`：[L148-L166](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/kda_fused/__init__.py#L148-L166)

### GLM-5.3-Flash 与 Dory2（GDP）

- `nemo_automodel/components/models/glm5_next/cp.py`：[L35-L52](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/cp.py#L35-L52)、[L159-L170](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/cp.py#L159-L170)、[L173-L205](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/cp.py#L173-L205)、[L197-L205](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/cp.py#L197-L205)
- `nemo_automodel/components/models/glm5_next/layers.py`：[L270-L293](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/layers.py#L270-L293)、[L328-L352](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/layers.py#L328-L352)、[L438-L557](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/layers.py#L438-L557)、[L513-L516](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/layers.py#L513-L516)、[L530-L554](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/layers.py#L530-L554)、[L886-L917](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/layers.py#L886-L917)
- `nemo_automodel/components/models/glm5_next/model.py`：[L301-L301](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/model.py#L301-L301)、[L742-L750](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/model.py#L742-L750)
- `nemo_automodel/components/models/dory2/model.py`：[L470-L501](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/model.py#L470-L501)、[L488-L489](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/model.py#L488-L489)、[L488-L495](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/model.py#L488-L495)
- `nemo_automodel/components/models/dory2/streams.py`：[L138-L174](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/streams.py#L138-L174)、[L138-L204](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/streams.py#L138-L204)、[L177-L204](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/streams.py#L177-L204)、[L194-L204](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/streams.py#L194-L204)、[L195-L203](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/streams.py#L195-L203)
- `nemo_automodel/components/models/dory2/gdp.py`：[L107-L108](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/gdp.py#L107-L108)、[L187-L225](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/gdp.py#L187-L225)、[L346-L351](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/gdp.py#L346-L351)、[L376-L422](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/gdp.py#L376-L422)、[L401-L421](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/gdp.py#L401-L421)、[L506-L511](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/gdp.py#L506-L511)
- `nemo_automodel/components/models/dory2/layers.py`：[L324-L325](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/dory2/layers.py#L324-L325)

### Nemotron Shortcut（GDP）与 Nemotron V3 Mamba-2

- `nemo_automodel/components/models/nemotron_shortcut/model.py`：[L348-L366](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/model.py#L348-L366)、[L411-L418](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/model.py#L411-L418)
- `nemo_automodel/components/models/nemotron_shortcut/parallelization.py`：[L43-L65](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/parallelization.py#L43-L65)
- `nemo_automodel/components/models/nemotron_shortcut/cp.py`：[L103-L120](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/cp.py#L103-L120)、[L103-L202](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/cp.py#L103-L202)
- `nemo_automodel/components/models/nemotron_shortcut/gdp.py`：[L34-L55](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L34-L55)、[L86-L100](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L86-L100)、[L102-L142](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L102-L142)、[L157-L195](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L157-L195)、[L260-L274](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L260-L274)、[L559-L581](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L559-L581)、[L559-L630](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L559-L630)、[L756-L756](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L756-L756)、[L759-L773](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L759-L773)、[L776-L831](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L776-L831)、[L776-L856](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L776-L856)、[L813-L821](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L813-L821)、[L813-L831](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L813-L831)、[L833-L856](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L833-L856)、[L893-L918](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L893-L918)、[L989-L1029](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L989-L1029)、[L1010-L1015](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L1010-L1015)、[L1071-L1077](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L1071-L1077)
- `nemo_automodel/components/distributed/context_parallel/mamba.py`：[L73-L117](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/mamba.py#L73-L117)、[L73-L167](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/mamba.py#L73-L167)、[L363-L590](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/mamba.py#L363-L590)、[L407-L422](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/mamba.py#L407-L422)、[L428-L504](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/mamba.py#L428-L504)、[L506-L517](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/mamba.py#L506-L517)、[L544-L559](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/mamba.py#L544-L559)、[L566-L587](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/mamba.py#L566-L587)、[L582-L587](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/mamba.py#L582-L587)
- `nemo_automodel/components/models/nemotron_v3/layers.py`：[L206-L225](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_v3/layers.py#L206-L225)、[L355-L385](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_v3/layers.py#L355-L385)、[L355-L441](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_v3/layers.py#L355-L441)、[L398-L441](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_v3/layers.py#L398-L441)、[L413-L420](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_v3/layers.py#L413-L420)
- `nemo_automodel/components/models/nemotron_v3/model.py`：[L106-L106](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_v3/model.py#L106-L106)
- `nemo_automodel/components/models/nemotron_v3/parallelization.py`：[L107-L132](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_v3/parallelization.py#L107-L132)、[L113-L132](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_v3/parallelization.py#L113-L132)

### L2 功能测试脚本（仅作路径旁证，未执行）

- `tests/functional_tests/context_parallel/run_qwen3_5_moe_linear_attn_cp.py`：[L18-L29](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/tests/functional_tests/context_parallel/run_qwen3_5_moe_linear_attn_cp.py#L18-L29)
- `tests/functional_tests/context_parallel/run_mamba_cp.py`：[L16-L26](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/tests/functional_tests/context_parallel/run_mamba_cp.py#L16-L26)
- `tests/functional_tests/context_parallel/run_qwen3_8_flash_next_packed_cp.py`：[L16-L32](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/tests/functional_tests/context_parallel/run_qwen3_8_flash_next_packed_cp.py#L16-L32)

同系列其他框架：[torchtitan](./torchtitan.md)、[flash-linear-attention](./flash-linear-attention.md)、[Megatron-LM](./megatron-lm.md)，总览返回 [../readme.md](../readme.md)。

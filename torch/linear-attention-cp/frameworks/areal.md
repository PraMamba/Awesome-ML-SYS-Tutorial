# AReaL 的线性注意力 CP：用 all-to-all 换回完整序列，代价藏在哪些边界上

[图解索引与读图约定](../pics/readme.md)

当上下文并行（CP）把一条 16 token 的 packed 序列切到 4 张 GPU 上之后，线性注意力立刻撞上了一个比 Softmax 更尖锐的问题：Softmax 至少可以通过 Ring Attention 在线归约分块统计量，但 KDA 的 delta-rule 状态矩阵和 depthwise causal `conv1d` 都强依赖连续的时间顺序，单卡握着 `S/CP` 个 token 时连当前窗口的左邻居都不齐全。在 `torch/linear-attention-cp` 系列里，各家框架分化出「搬激活（Ulysses）」与「搬仿射摘要（状态传递）」两条路线。AReaL 的 Megatron-Core 线性注意力实现没有碰状态摘要，而是坚定站在 headwise all-to-all 一侧：先用 `all_to_all_single_autograd` 把序列分片置换成 head 分片，再解开镜像 zigzag 布局，让每张卡在**完整序列**上只算自己那一份 head，算完按逆序打包送回。这套看似克制的方案，真正的复杂度并不在 kernel 里，而在三道容易悄无声息失效的边界上：`input_lens % (tp_size * cp_size * 2) == 0` 的对齐约束、`cu_seqlens` 对象身份缓存的隐含契约，以及「模型侧说忽略 CP、外围引擎却照切输入」的静默断裂。

本文是 `torch/linear-attention-cp` 系列的 AReaL 分篇；跨框架共享的最小工作样本（MWE）、朴素切分错位演示与两条主路线的定量账本见 [系列主文](../readme.md)。其余框架对照见 [torchtitan](./torchtitan.md) 与 [megatron-lm](./megatron-lm.md)，KDA 单卡内核与公式推导见 [KDA 线性注意力](../../../transformers/kda_linear_attention/deep-dive.md)，后端整体分工见 [训练框架横向调研](../../../rlhf/training-backend-landscape/readme.md)。

> **事实边界声明**：本文基于只读静态源码审计撰写，**未运行 GPU 训练、NCCL 通信或 CP 数值等价测试**，不含任何吞吐、显存或端到端延迟实测结论。下文明确区分 **源码事实**、**算术推导（标注假设与单位）**、**合理推断** 与 **作者个人判断**；全部 40 位 commit hash、行号链接、依赖版本基线与测试边界统一收拢在文末 `## 附录：参考源码与核验口径`。

---

## 一、先划清边界：四条叫「CP」的路径，只有两条真接上了线性注意力

读 AReaL 源码时，最容易踩的第一个坑是把「配置里有 `cp_size`」等同于「线性注意力支持 CP」。实际上，AReaL 内部并存着四条独立路径，它们的实现归属、通信语义和失败模式完全不同。

<details>
<summary>展开流程图 · 引擎与算子分派</summary>

```mermaid
flowchart LR
    CFG["ParallelStrategy.context_parallel_size"] --> MCORE["MegatronEngine (tp-cp-ep-dp-pp)"]
    CFG --> ARCHON["ArchonEngine (FSDP + dp_shard_cp)"]
    CFG --> FSDP["FSDPEngine (sp_size = cp_size)"]

    MCORE --> KDA["KDA / BailingMoeV3 (已接 CP: headwise A2A + zigzag + conv1d)"]
    MCORE --> LTN["Lightning / BailingMoeV2.5 (已接 CP: headwise A2A + zigzag, 无 conv)"]

    ARCHON --> Q35["Qwen3.5 GDN (有 conv + GDN kernel, 但无 apply_cp, 仅 warning)"]
    FSDP --> ULY["HF Softmax Ulysses (仅改 flash_attention, 无线性注意力分支且不报错)"]
```

</details>

把这张图翻译成可核对的能力矩阵（全部为 **源码事实**）：

| 路径 | 线性注意力与内核 | CP 实际机制 | 关键约束 | Conv1d | 当前边界与失败模式 |
| --- | --- | --- | --- | --- | --- |
| **MCore KDA**（`BailingMoeV3ForCausalLM`） | `KimiDeltaAttention`，`fla.ops.kda.chunk_kda` | CP 组内 `q/k/v`、`beta`、`g` 做 CP→HP A2A；输出 HP→CP | `(H/TP) % CP == 0`；引擎要求 `input_lens % (tp*cp*2) == 0` | 有，depthwise causal | 仅训练；推理显式抛 `NotImplementedError`；未移植 FP8/mxfp8 快路径 |
| **MCore Lightning**（`BailingMoeV2_5ForCausalLM` 等） | `LightningSelfAttention`，`fla.ops.simple_gla.chunk_simple_gla` | `q/k/v` 做 CP→HP A2A；输出 HP→CP；`g_gamma` 按 `cp_rank` 本地切片 | 头数整除仅在 V2.5 builder 校验，模块 `__init__` 无自检 | 无 | 走 RoPE；无 `beta`/动态 `g`；未显式拒绝推理态 |
| **Archon Qwen3.5**（`GatedDeltaNet`） | `chunk_gated_delta_rule` | `parallelize_qwen3_5` 记录 `"CP will be ignored"` 后跳过，不调用 `apply_cp` | 仅 FSDP；外围 `archon_engine` 仍按 `cp_enabled` 切输入 | 有 | **静默错位风险**：warning 而非 abort |
| **FSDPEngine Ulysses**（HF softmax 模型） | Softmax attention（HF flash-attention） | `apply_monkey_patch` 替换 flash attention 入口或视觉模型 attention 类 | 只检查 query/KV head 整除，不识别 attention 类型 | 不适用 | **无线性分支也无专属异常**（仅 `tree training + sp_size > 1` 报错） |

这里有两层常被误读的背景值得提前点破：

1. **AReaL 只有 headwise A2A，没有 chunkwise 状态摘要**：对照 [Megatron-LM 分篇](./megatron-lm.md) 里的 headwise / chunkwise 双路线，AReaL 里的 `chunk_kda` 与 `chunk_simple_gla` 指的是**单卡 kernel 内部的分块算法**，跨 GPU 的 CP 维度完全靠 all-to-all 把时间轴留在一张卡里消化掉。代价是头数必须联合被 TP 和 CP 整除，换来的是不需要实现跨 rank 的仿射状态复合算子。
2. **没有单独的 `parallel.py` 注入点**：在当前 commit 下 `mcore/parallel.py` 并不存在。CP 拓扑由 `alloc_mode.py` 解析 `TRAIN_BACKEND` 的 `c` 维度写入 `ParallelStrategy.context_parallel_size`，再在 `MegatronEngine.create_process_group` 中以固定顺序 `order="tp-cp-ep-dp-pp"` 传给 `mpu.initialize_model_parallel`。注意这个顺序意味着 **CP 组是在 TP 之后切分的**：每个 TP rank 先分得 `H/TP` 个头，CP 再把这 `H/TP` 个头拆给 `CP` 张卡。

以下为 **源码事实** 节选（精简自 `MegatronEngine.create_process_group` 调用处），展示了 CP 拓扑在进入模型之前如何固化到全局 parallel state：

```python
mpu.initialize_model_parallel(
    tensor_model_parallel_size=self.parallel_strategy.tensor_parallel_size,
    pipeline_model_parallel_size=self.parallel_strategy.pipeline_parallel_size,
    virtual_pipeline_model_parallel_size=vpp_size if vpp_size > 1 else None,
    use_sharp=False,
    order="tp-cp-ep-dp-pp",
    context_parallel_size=self.parallel_strategy.context_parallel_size,
    expert_model_parallel_size=self.parallel_strategy.expert_parallel_size,
    expert_tensor_parallel_size=self.parallel_strategy.expert_tensor_parallel_size,
)
```

这段代码之后，KDA 与 Lightning 的构造函数甚至不接收 `cp_size` 参数，而是通过各自的 `_get_cp_world_size` / `_get_cp_rank` / `_get_cp_group` 直接读取 `mpu`（未初始化时退回 `1 / 0 / None`）。与此同时，`MegatronEngine` 对需要 padded BSHD 的模型遇到 `CP > 1` 会直接抛 `NotImplementedError`，所以本文讨论的 KDA/Lightning CP 实际上全部运行在 packed THD 路径上。

另外还有一个**很容易在单测或自定义构造里踩到的盲区**（**源码事实**）：`hf_to_mcore_base_args` 把 `context_parallel_size` 硬编码为 `1`。默认训练配置 `cli_args.py` 设 `bridge_type="mbridge"`，走 `mbridge` 分支时 `LLMBridge._build_base_config()` 会把真实的 `self.mpu.cp_size` 写入 `tf_config.context_parallel_size`，因此 V3/V2.5 builder 的头数整除校验能拿到真实值；但如果绕过 bridge 直接调用 `make_mcore_model(bridge=None)`，builder 读取到的 CP 可能是 1，只有 KDA 因为在 `__init__` 里又读了一次 `mpu` 才会被拦住，而 `LightningSelfAttention` 没有这层自检。**切勿把非 bridge 路径下「模型构造成功」等价为「头数可被 TP×CP 整除」。**

---

## 二、为什么朴素切分会坏，以及统一 MWE 在 AReaL 入口撞上的第一堵墙

回到 [系列主文](../readme.md) 定义的统一 MWE：

- Packed 总长度 `S = 16`，两段文档：`Doc A = [A0..A9]`（len 10），`Doc B = [B0..B5]`（len 6），`cu_seqlens = [0, 10, 16]`；
- 并行规模 `CP = 4`（设 `TP = 1`），短卷积核宽 `W = 3`（左 halo `W - 1 = 2`）；
- 头配置：GDN 例子用 `H_k = 4, H_v = 8`（GVA 2:1），KDA 例子用 `H = 4`。

如果直接把这份原始 MWE 喂给 AReaL 的 `preprocess_packed_seqs_context_parallel`（以及 KDA 内部的 `_build_zigzag_undo_indices`），它**不会运行到 attention kernel，甚至不会进入 A2A**，而是当场撞上两道硬墙（**算术推导 + 源码事实**）：

1. **对齐墙（`ValueError`）**：AReaL 引擎的 `align_to_multiple_of = tp_size * cp_size * 2`。在 `TP = 1, CP = 4` 下，每条子序列的长度都必须被 `1 * 4 * 2 = 8` 整除；如果 `TP = 2, CP = 4`，更要被 `2 * 4 * 2 = 16` 整除。原始 MWE 的 `Doc A` 长 10（`10 % 8 = 2`），`Doc B` 长 6（`6 % 8 = 6`），两者同时触发 `ValueError`。如果按真实引擎规则把 `[10, 6]` 向上 pad，在 `TP = 1, CP = 4` 下会变成 `[16, 8]`（`S = 24`，每卡 6 token，`c_A = 2, c_B = 1`）；在 `TP = 2, CP = 4` 下则会膨胀到 `[16, 16]`（`S = 32`，每卡 8 token）。
2. **布局墙（静默乱序）**：注意主文给出的全局首尾 zigzag 切法是按**整条 packed 序列**切 8 个 half-chunk（`GPU 0: [A0,A1]+[B4,B5]`、`GPU 1: [A2,A3]+[B2,B3]`、`GPU 2: [A4,A5]+[B0,B1]`、`GPU 3: [A6,A7]+[A8,A9]`）。**AReaL 做的不是这种全局切法，而是「逐文档镜像 zigzag」**：它遍历 `cu_seqlens` 里的每一条文档，把**每条文档各自**切成 `2 * CP` 份，`GPU r` 从**每条文档**同时拿第 `r` 份（front）和第 `2*CP - 1 - r` 份（mirrored back）。同时，AReaL 的 KDA 在当前配置下是 `qk_dim = v_dim = H * D`（对称头数），对应 MWE 的 `H = 4` 而不是 GVA 2:1 的 `H_k = 4, H_v = 8`。

为了让每个 token 的下标都能在 4 张 GPU 上一眼验算，下面先给出原始 `[10, 6]` 失败的原因，再另取两篇新文档，构造满足 `input_lens % 8 == 0` 的最小 `S = 16` 样本：**`Doc A' = [A0..A7]`（len 8）+ `Doc B' = [B0..B7]`（len 8），`cu_seqlens = [0, 8, 16]`，`CP = 4, TP = 1, H = 4`**（此时 `t_per_cp = 4`，每段文档的半块长度 `c_A = c_B = 1`）。这套对齐样本回答了全部 5 个 MWE 核验问题。

![先分别向上补到 16 与 8，另取两篇各八个 token 演示逐文档镜像](../pics/areal/per-document.svg)

**图 19**　原始 10+6 会被此入口拒绝。上半是调用前可做的长度对齐，灰色表示需补的位置。下半独立换例，每行从每篇文档各取两个 token，KDA 用四个对称头。 [高清 PNG](../pics/areal/per-document.png) · [源码依据](../pics/readme.md#fig-19)

### 图解 1：AReaL 完整 MWE 数据流（Per-sequence Zigzag → A2A → Undo → 本地全序列 → Redo → A2A）

把右侧行号看成 A2A 的收件顺序。先找 B6，再问如果跳过 redo，哪个输出会误用它的门？

![B6 在按 rank 拼接的第 7 行，恢复到第 14 行后再回第 7 行](../pics/areal/undo-redo.svg)

**图 20**　索引从 0 开始。表中一行对应一张源卡，右侧是拼接行号。R1 第四格的输出门一直留在本地。把 B6 换成 B5，正确往返是 11 → 13 → 11。 [高清 PNG](../pics/areal/undo-redo.png) · [源码依据](../pics/readme.md#fig-20)

<details>
<summary>展开流程图 · 四卡完整 undo 与 redo</summary>

```mermaid
flowchart TD
    subgraph S0["阶段 0: 入口对齐检查 (align = tp*cp*2 = 8)"]
        RAW["原始 MWE: Doc A len=10, Doc B len=6 -> 10%8!=0, 6%8!=0, 触发 ValueError"]
        ALN["对齐样本: Doc A' [A0..A7] + Doc B' [B0..B7], cu_seqlens=[0,8,16], H=4"]
    end

    subgraph S1["阶段 1: 逐文档镜像 Zigzag 输入 (每卡 shape: [4, B, H=4, D])"]
        Z0["GPU 0: [A0, A7, B0, B7] | H=0..3 | gate 留本地"]
        Z1["GPU 1: [A1, A6, B1, B6] | H=0..3 | gate 留本地"]
        Z2["GPU 2: [A2, A5, B2, B5] | H=0..3 | gate 留本地"]
        Z3["GPU 3: [A3, A4, B3, B4] | H=0..3 | gate 留本地"]
    end

    A1["all_to_all_single_autograd (CP->HP, split=None 等份切 head)"]

    subgraph S2["阶段 2: A2A 接收端仍为 Zigzag 块序 (shape: [16, B, H_local=1, D])"]
        R0["GPU 0 (H=0): [A0,A7,B0,B7 | A1,A6,B1,B6 | A2,A5,B2,B5 | A3,A4,B3,B4]"]
        R1["GPU 1 (H=1): 同上 16 行 (不同 head)"]
        R2["GPU 2 (H=2): 同上 16 行 (不同 head)"]
        R3["GPU 3 (H=3): 同上 16 行 (不同 head)"]
    end

    UNDO["x = x[undo_idx] | undo_idx=[0,4,8,12,13,9,5,1, 2,6,10,14,15,11,7,3]"]

    subgraph S3["阶段 3: 恢复连续时间序并本地算完 (shape: [B, 16, H_local=1, D])"]
        C0["每卡持有完整 [A0..A7 | B0..B7], 按 cu_seqlens=[0,8,16] 隔离"]
        C1["KDA: 切片 conv1d -> chunk_kda (beta/g 同步 undo)"]
        C2["Lightning: RoPE -> chunk_simple_gla (无 conv, g_gamma 按 rank 切)"]
    end

    REDO["out = out[redo_idx] | redo_idx=[0,7,8,15, 1,6,9,14, 2,5,10,13, 3,4,11,12]"]
    A2["all_to_all_single_autograd (HP->CP, 仅 core_attn_out)"]

    subgraph S4["阶段 4: 回到 Zigzag 序列分片, 与本地 gate 对齐相乘"]
        O0["GPU 0: Out[A0, A7, B0, B7] * sigmoid(gate[A0, A7, B0, B7])"]
        O1["GPU 1: Out[A1, A6, B1, B6] * sigmoid(gate[A1, A6, B1, B6])"]
        O2["GPU 2: Out[A2, A5, B2, B5] * sigmoid(gate[A2, A5, B2, B5])"]
        O3["GPU 3: Out[A3, A4, B3, B4] * sigmoid(gate[A3, A4, B3, B4])"]
    end

    RAW -.->|"另换两篇长度为 8 的文档"| ALN
    ALN --> Z0 & Z1 & Z2 & Z3
    Z0 & Z1 & Z2 & Z3 --> A1
    A1 --> R0 & R1 & R2 & R3
    R0 & R1 & R2 & R3 --> UNDO
    UNDO --> C0
    C0 --> C1 & C2
    C1 & C2 --> REDO
    REDO --> A2
    A2 --> O0 & O1 & O2 & O3
```

</details>

对照上面的流程图，逐阶段记录 4 张 GPU 上张量的真实内容与形状变化（**公式推导：严格依据 `_build_zigzag_undo_indices` 下标公式手算，`t_per_cp = 4, c = 1`，未跑 GPU**）：

| 阶段 | `GPU 0` | `GPU 1` | `GPU 2` | `GPU 3` | 本地 Shape（KDA `q` 示例，省略 `B=1`） | 省略本步会先错在哪个 token？ |
| --- | --- | --- | --- | --- | --- | --- |
| **1. Zigzag 输入** | `[A0, A7, B0, B7]`（全 `H=0..3`） | `[A1, A6, B1, B6]` | `[A2, A5, B2, B5]` | `[A3, A4, B3, B4]` | `[4, H=4, D]`；`gate` `[4, H=4, D]` | 若误喂全局首尾 zigzag，GPU 0 拿到 `[A0,A1,B6,B7]`，后续 `undo` 全盘错位 |
| **2. CP→HP A2A 后** | 16 行（`rank0..3` 块依次拼接），仅 `H=0` | 同序 16 行，仅 `H=1` | 同序 16 行，仅 `H=2` | 同序 16 行，仅 `H=3` | `[16, H_local=1, D]` | 若未先把 `qkv` 拆成 `[q,k,v]` 三段再各自 A2A，切点会跨过 `q/k/v` 边界，全部通道语义混杂 |
| **3. `undo_idx` 还原** | 连续 `[A0..A7, B0..B7]`，`H=0` | 连续 16 行，`H=1` | 连续 16 行，`H=2` | 连续 16 行，`H=3` | `[1, 16, H_local=1, D]` | **省略 `undo`**：`A7` 紧贴 `A0`、`B0` 插到 `A1` 前，`A4/A7/B0/B2` 全部吃进错误前驱，`cu_seqlens=[0,8,16]` 彻底失效 |
| **4. 全序列本地计算** | `conv1d`（左补 2 零）+ `chunk_kda`（`B0` 重置） | 同左（`H=1`） | 同左（`H=2`） | 同左（`H=3`） | `[1, 16, H_local=1, D]` | 若 `conv1d` 不传 `seq_idx`（或 fallback 不 pad/unpad），`Doc A'` 尾巴 `A6, A7` 会漏进 `B0, B1` |
| **5. `redo_idx` 打包** | 恢复 `[A0,A7,B0,B7 \| ... \| A3,A4,B3,B4]`，`H=0` | 同序，`H=1` | 同序，`H=2` | 同序，`H=3` | `[16, H_local=1, D]` | **省略 `redo`**：HP→CP 会把连续 `[A0..A3]` 塞给 GPU 0，与本地 `gate[A0,A7,B0,B7]` 错位相乘（`A1` 被 `A7` 的门控乘，`A7` 则落到 GPU 1 并被 `B6` 的门控乘！） |
| **6. HP→CP A2A 后** | `Out[A0, A7, B0, B7]`，全 `H=0..3` | `Out[A1, A6, B1, B6]` | `Out[A2, A5, B2, B5]` | `Out[A3, A4, B3, B4]` | `[4, H=4, D]`；与本地 `gate` 精确对齐 | 若把 `out_norm` / `gate` 提前到 HP→CP 前，`H/TP` 与 `H/(TP·CP)` 维度直接不匹配 |

可以顺手核验一个 `undo_idx` 的具体计算：`Doc B'` 起始位置 `cu_s = 8 // 4 = 2`，所以 `B0`（`o=0, k=0, front, rank=0, j=0`）位于接收端的 `0*4 + 2 + 0 = 2` 号行；`B4`（`o=4, k=4, back, rank=3, j=0`）位于 `3*4 + 2 + 1 = 15` 号行；而 `A4`（`Doc A'`, `cu_s=0, o=4, k=4, back, rank=3, j=0`）位于 `3*4 + 0 + 1 = 13` 号行。这一套下标不依赖任何跨卡同步通信，除了那一次校验 `lens % (2 * cp_size) != 0` 的 host sync。

---

## 三、KDA 与 Lightning 的真实分水岭：哪些张量进 A2A，哪些留在本地

明白数据流之后，下一个关键工程问题是：**到底哪些张量必须穿过 `all_to_all_single_autograd`？** 很多读者看到 `KimiDeltaAttention` 和 `LightningSelfAttention` 都叫「线性注意力 + gate」，容易误把两者的 gate 一视同仁。实际上，KDA 里同时存在两个名字都带 gate 的张量，去向截然相反。

### 图解 2：KDA vs Lightning 通信载荷、门控分流与语义差异

<details>
<summary>展开流程图 · KDA 和 Lightning 的载荷</summary>

```mermaid
flowchart LR
    subgraph KDA["KDA (BailingMoeV3, no_kda_lora=True)"]
        K_IN["本地投影: qkv | beta | g | gate"]
        K_SPLIT["qkv 先拆为 [q, k, v] 三段"]
        K_A2A["CP->HP A2A: q, k, v, beta, g (5 次等份 A2A)"]
        K_KERN["undo -> 切片 conv1d -> chunk_kda (A_log/dt_bias 本地切片, beta.float().sigmoid())"]
        K_BACK["redo -> HP->CP A2A: core_attn_out"]
        K_NORM["out_norm(out) * sigmoid(gate.float())"]
        K_IN --> K_SPLIT --> K_A2A --> K_KERN --> K_BACK --> K_NORM
        K_IN -.->|"output gate 留本地 [S/CP]"| K_NORM
    end

    subgraph LTN["Lightning (BailingMoeV2.5)"]
        L_IN["本地投影: linear_qkv(q,k,v) + QK RMSNorm | linear_gate"]
        L_A2A["CP->HP A2A: q, k, v (3 次等份 A2A, 无 beta/g)"]
        L_KERN["undo -> _apply_rope -> chunk_simple_gla (g_gamma 为 ALiBi 固定 buffer 按 rank 切)"]
        L_BACK["redo -> HP->CP A2A: attn_output"]
        L_NORM["gate_norm(out) * gate.sigmoid() (注: docstring 写反!)"]
        L_IN --> L_A2A --> L_KERN --> L_BACK --> L_NORM
        L_IN -.->|"output gate 留本地 [S/CP]"| L_NORM
    end
```

</details>

把两者的张量形状、精度策略与源码语义冲突摊进同一张对照表（**源码事实**）：

| 维度 | KDA（默认 `no_kda_lora=True`） | Lightning（`LightningSelfAttention`） |
| --- | --- | --- |
| **本地投影输出（进入 A2A 前）** | `qkv [S/CP, B, 3HD/TP]`、`beta [S/CP, B, H/TP]`、`g [S/CP, B, HD/TP]`、`gate [S/CP, B, HD/TP]` | `q/k/v [S/CP, B, H/TP, D]`、`gate [S/CP, B, H/TP, D]` |
| **进入 CP→HP A2A 的张量** | `q`、`k`、`v`（先按 `[qk, qk, v]` 拆段再分别 A2A）、`beta`、衰减特征 `g` | `query`、`key`、`value` |
| **留在本地不进 A2A** | output `gate`、`conv1d` 权重/偏置切片、`A_log`/`dt_bias` 切片、`out_norm` | output `gate`、`g_gamma`（按 `cp_rank` 切本地 head 段的 buffer） |
| **从 HP→CP 返回** | `core_attn_out [S/CP, B, H/TP, D]` | `attn_output [S/CP, B, H/TP, D]` |
| **位置编码与短卷积** | 无 RoPE（`rotary_pos_emb` 保留未用）；有 depthwise causal `conv1d` | 有 RoPE（在 `undo` 之后执行，确保位置编号为全局 `[0, seq_len)`）；无 `conv1d` |
| **decay / beta / 核** | `beta.float().sigmoid()` + 动态 `g` + `chunk_kda`（`initial_state=None, output_final_state=False`） | 无 `beta`、无动态 `g`；`g_gamma` 固定 buffer + `chunk_simple_gla`（丢弃 final state） |
| **decay 与门控精度** | `A_log`/`dt_bias` 为 fp32 Parameter；`beta` 升 fp32；`torch.sigmoid(gate.float())` 后转回 `x.dtype` | `g_gamma` 为 fp32 buffer（`persistent=False`）；`GroupRMSNorm` 内部 fp32；**`gate.sigmoid()` 未显式升 fp32** |
| **A2A 实现与环境差异** | 带旧版 PyTorch `_AllToAll` 自定义 autograd fallback；`qkv` 用 sections 拆分 | 无条件导入 `all_to_all_single_autograd`（旧版 PyTorch 在 import 处即失败）；无 fallback |
| **推理保护** | `inference_context` / `inference_params` 直接抛 `NotImplementedError` | 无显式推理拒绝（尽管文件导入与返回语义都仅面向训练前向） |
| **注释/docstring 与代码冲突** | 文件头已明确说明移除了 ant-megatron 的 FP8/mxfp8 与 fuse 路径 | **两处严重冲突**（见下文） |

这里把几条最容易导致「看注释写 bug」或「数值悄然漂移」的细节单独拎出来：

1. **为什么 `qkv` 必须先拆段再 A2A？** KDA 与 Lightning 都调用 `all_to_all_single_autograd(input, output_split_sizes=None, input_split_sizes=None, group=cp_group)`，走第 0 维等份切分契约。如果把 `[q | k | v]` 拼在一起直接沿隐藏维切 `CP` 份，切点会直接劈开 `q/k/v` 的边界；先按 TP-local 的 `[qk, qk, v]` 拆成三段分别做 head 拆分并堆到第 0 维，接收端才能精确还原 `[S, B, H/(TP·CP)]`。
2. **TP+SP 时，投影前的长度和 A2A 入口长度不是同一个量**：KDA forward 用 `hidden_states.shape[0] * sp_size * cp_size` 还原全局长度；Lightning 注释则说明 `TEColumnParallelLinear` 内部已对 sequence 维做 all-gather，进入 A2A 时 `q/k/v` 的序列维已经是 `S/CP`。
3. **output `gate` 留本地的数学依据**：无论是 KDA 的 `in_proj` 产出的 `gate` 还是 Lightning 的 `linear_gate`，它们都只依赖当前 token 的本地 hidden state，且只在最终逐元素相乘时介入，不参与时间递推或跨 head 混合。由于 `undo` 与 `redo` 在核计算前后成对出现，HP→CP 之后 `core_attn_out` 精确回到与本地 `gate` 相同的 zigzag 顺序，**省掉了整整一份 `[S/CP, B, H/TP, D]` 的双向 A2A 通信**。
4. **`LightningSelfAttention` 的两处 docstring vs 源码冲突（按源码为准！）**：
   - 第一处：docstring 写的是 `Gate: sigmoid(g_norm(g_proj(hidden_states))) * attention_output`，但实际代码是**先对 `attention_output` 做 `gate_norm`，再乘 `gate.sigmoid()`**，norm 的作用对象完全反了；
   - 第二处：模块头写着 `linear attention with learned decay`，但当前实现的 `g_gamma` 是由 ALiBi slopes 与层号算出的固定 buffer（`persistent=False`），并非可学习参数。更要注意一个版本差异：这里用的是 `1 - layer_idx/(num_layers - 1) + 1e-5`（注释称对齐 SGLang/HybridEngine），而 HF 的 `modeling_bailing_moe_v2_5.py` 用的是 `(layer_idx - 1)/(N - 1)`，同一份 checkpoint 在 AReaL 与 HF 之间会在部分层产生不同 scale。
5. **KDA 的 `safe_gate` 版本探测防静默错算**：如果 FLA 暴露了 `kda_gate_ref`，`use_gate_in_kernel` 初始为 `False`，走 kernel 外 `fused_kda_gate(g, A_log, dt_bias)`；否则初始为 `True`。当 checkpoint 需要 clamped（safe）gate 时，代码强制切回 in-kernel 并用 `inspect.signature(chunk_kda)` 检查 `safe_gate` 与 `lower_bound` 两个参数。因为老版本 FLA 若通过 `**kwargs` 静默吞掉这两个参数，模型会不报错地退回无界 softplus decay，损失瞬间无意义。AReaL 这里宁可抛 `ImportError` 也不带病跑。
6. **Conv1d 的 packed 隔离双分支**：KDA 的 `conv1d` 在 CP→HP 与 `undo` 之后、q/k/v split 之前运行，权重先按 q/k/v 拆再取本地 CP head 切片。有 `causal_conv1d_fn` 且激活为 `silu`/`swish` 时，优先复用 `PackedSeqParamsWithSeqidx.seq_idx`（没有则从 `cu_seqlens` 构造 `[1, total_tokens]`）防跨文档泄漏；无该 kernel 时则用 `_pad_packed_qkv` → `F.conv1d` → `_unpad_packed_qkv` 兜底。

---

## 四、两个最隐蔽的生命周期机制：`cu_seqlens` 对象缓存与参数梯度切片归约

前面解释了「单次前向怎么算对」，但在真实训练里，同一 microbatch 会反复经过几十层 KDA/Lightning（加上 activation recompute replay），而且 `conv1d`、`A_log`、`dt_bias` 这些参数在 CP>1 时**并没有变成新参数**，只是通过 view 取了本地 head/channel 切片。下面这张图把两个极易忽略的跨层、跨卡生命周期画在一起。

### 图解 3：`cu_seqlens` 对象身份缓存生命周期与参数梯度切片归约路径

<details>
<summary>展开流程图 · 缓存与参数梯度的生命周期</summary>

```mermaid
flowchart TD
    subgraph CACHE["左侧: _get_zigzag_undo_redo_indices 对象身份缓存"]
        IN["输入: (total_len, cp_size, cu_seqlens, device)"]
        CHK{"cu_seqlens is None?"}
        KEY["key = (int(total_len), int(cp_size), str(device))"]
        HIT{"key in cu_seqlens._kda_zigzag_cache? (Lightning 用 _zigzag_idx_cache)"}
        FAST["直接命中: 返回缓存的 (undo, redo) (零重建, 零 host sync)"]
        BUILD["调用 _build_zigzag_undo/redo_indices (含 1 次 lens%(2*CP) host sync)"]
        STORE["若 cu_seqlens 非 None: 挂载到该 tensor 对象属性上"]

        IN --> CHK
        CHK -->|"是: 无对象可挂载"| BUILD
        CHK -->|"否"| KEY --> HIT
        HIT -->|"命中 (同一 microbatch 多层 / recompute)"| FAST
        HIT -->|"未命中 (新对象 / 新长度)"| BUILD --> STORE
    end

    subgraph GRAD["右侧: 切片参数的梯度归约闭环 (KDA 内部无任何 all_reduce / hook)"]
        VIEW["_get_parameter_local_cp 从完整 TP-local 参数 (A_log/dt_bias/conv1d) view 出本地 CP 切片"]
        BWD["反向: conv1d / A_log / dt_bias 仅当前 rank 的切片位置写入非零梯度, 其余位置为 0"]
        BR{"registry.py 双分支"}
        MB["默认 bridge_type=mbridge: bridge.get_model()"]
        MGB["megatron-bridge: provider.provide_distributed_model()"]
        DDP["MCore core_v0.19.0 DDP / FSDP2 参数 buffer: 沿 intra_dp_cp_group (含 CP!) 归约"]
        OK["合并后: 切片参数获得完整梯度; in_proj/out_proj/beta_proj 获得全序列梯度"]

        VIEW --> BWD --> BR
        BR --> MB & MGB
        MB & MGB --> DDP --> OK
    end
```

</details>

再把 AReaL 引擎里容易混淆的「三类归约组」拆清楚（**源码事实**）：

| 归约对象 | 所在位置与接口 | 归约组是否含 CP？ | 说明与误用后果 |
| --- | --- | --- | --- |
| **模型参数梯度**（含切片的 `conv1d`/`A_log`/`dt_bias` 与未切片的 `in_proj`/`out_proj`/`beta_proj`） | `registry.py`（`mbridge` 调用 `bridge.get_model` / `megatron-bridge` 调用 `provider.provide_distributed_model`）→ MCore `core_v0.19.0` 的 DDP/FSDP buffer | **含 CP**（`intra_dp_cp_group` 与带 CP 的 DP 组） | KDA/Lightning 内部没有任何 `all_reduce`/`reduce_scatter`/`register_hook`/`main_grad`；`sharded_state_dict` 仍按 TP 完整本地参数存盘。若外部只沿不含 CP 的 DP 归约，其他 CP rank 的切片梯度全部丢失 |
| **loss normalizer 权重** | `train_engine.py` / `MegatronEngine.compute_total_loss_weight()` | **含 CP**（`get_data_parallel_group(with_context_parallel=True)`） | 只归约 loss 分母权重，不负责参数梯度本身 |
| **token count 与 loss multiplier** | `compute_global_token_count()`、`_per_token_loss_multiplier()`、`loss_multiplier` | **不含 CP**（纯 DP 组） | 与上一行分属不同层级，静态审计不能把两者混为一谈（其与 DDP `1/(DP×CP)` 缩放的逐项数值对齐需 GPU 实测核验） |

注意 `A_log` 与 `dt_bias` 的切片语义也有微妙差别：两者都是沿着 dim 0 按 CP 切，但 `A_log` 的本地完整形状是 `H/TP`（按 head 切），`dt_bias` 的本地完整形状是 `H·D/TP`（按 key-channel 切）。

### 核心源码节选：`_get_zigzag_undo_redo_indices`（精简自真实源码）

下面节选自 `kda_attention.py` 的 `_get_zigzag_undo_redo_indices`（仅略去多行 docstring 注释，保留全部可执行逻辑）：

```python
def _get_zigzag_undo_redo_indices(
    total_len: int,
    cp_size: int,
    cu_seqlens: Tensor | None,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    key = (int(total_len), int(cp_size), str(device))
    cache = (
        getattr(cu_seqlens, "_kda_zigzag_cache", None)
        if cu_seqlens is not None
        else None
    )
    if cache is not None and key in cache:
        return cache[key]
    undo = _build_zigzag_undo_indices(total_len, cp_size, cu_seqlens, device)
    redo = _build_zigzag_redo_indices(undo)
    if cu_seqlens is not None:
        if cache is None:
            cache = {}
            cu_seqlens._kda_zigzag_cache = cache
        cache[key] = (undo, redo)
    return undo, redo
```

**读前与读后要点**：这个函数体现了一个非常务实的优化：只要同一 microbatch 的各层共享同一个 `cu_seqlens` 张量对象，整套模型（含 recompute replay）就只做**一次**向量化下标构建与 **一次** `lens % (2 * cp_size)` 的 host sync，其余层全部直接命中 Python dict。同时，KDA 把缓存挂在 `_kda_zigzag_cache`，Lightning 挂在 `_zigzag_idx_cache`，混合模型里两类层共用同一个 `cu_seqlens` 也不会互相覆盖。**但它的前提同样锋利**：`key` 里完全不包含 `cu_seqlens` 的实际分段内容，只以对象本身作为身份标识！

---

## 五、清单式 Gotchas 与反事实追问

### 容易踩的 6 条硬坑（核验速查）

1. **头数整除的双层不对称**：KDA 在模块 `__init__` 和 V3 builder 里双检 `(H/TP) % CP == 0`；Lightning 只在 V2.5 builder 里检。在非 bridge 路径（`hf_to_mcore_base_args` 写死 `context_parallel_size=1`）下，只有 KDA 能靠读 `mpu` 自救。
2. **对齐因子被低估**：KDA 内部报错文案只提 `2*CP`，实际引擎 `preprocess_packed_seqs_context_parallel` 强制 `tp_size * cp_size * 2`。绕过引擎直接喂长度能被 `2*CP` 整除但不被 `2*TP*CP` 整除的序列，会在后续 reshape / A2A 里炸掉。
3. **布局假设写死为「逐文档镜像 zigzag」**：`_build_zigzag_undo_indices` 不会检查输入究竟是不是两段镜像布局。喂入 contiguous CP 或全局首尾 zigzag，它会安静地把 token 顺序打乱。
4. **`g` 与 `gate` 语义相反**：KDA 的 decay `g` 进 A2A，output `gate` 留本地；重排前向时把 `out_norm` 或 `gate` 提前到 HP→CP 前，维度直接失配。
5. **Lightning docstring 与实现两处冲突**：`gate_norm` 实际作用在 `attention_output` 而非 `gate` 上；`g_gamma` 实际是固定 ALiBi buffer 而非 learned decay（且系数公式与 HF V2.5 存在差异）。
6. **KDA 精度与 FLA 签名陷阱**：`A_log`/`dt_bias`/`beta`/`sigmoid(gate.float())` 均保持 fp32，而 Lightning 的 `gate.sigmoid()` 未显式升 fp32；`safe_gate`/`lower_bound` 靠 `inspect.signature(chunk_kda)` 防老版 FLA 通过 `**kwargs` 静默吞参数。

### 三个反事实追问：「如果……会怎样？」

#### 追问 1：如果 `cu_seqlens` 在每一层或每个 microbatch 都被重建为全新的张量对象（或原地改写内容但总长不变），会发生什么？

下面只改变同一个 cu 对象的中间边界。如果把缓存键里的总长当作分段身份，会读到哪一个旧下标？

![同一个对象从 8+16 变为 16+8，redo 的第二格应从 7 改为 1](../pics/areal/cache.svg)

**图 30**　假定设备、总长、CP 与 cu 对象身份全不变。旧对象缓存只查前三项，命中后跳过重建。新建 cu 对象可让新分段重新生成索引。 [高清 PNG](../pics/areal/cache.png) · [源码依据](../pics/readme.md#fig-30)

- **情况 A（每层新建对象）**：**正确性不受影响，但缓存命中率直接归零**。每次调用 `getattr(cu_seqlens, "_kda_zigzag_cache", None)` 都是 `None`，于是每一层前向和 recompute replay 都重新分配 `undo`/`redo` 张量，并反复触发 `_build_zigzag_undo_indices` 里的 `bool(((lens % (2 * cp_size)) != 0).any())` device-to-host 同步（**源码事实**）。在长流水线深层模型里，这类每层一次的 host sync 会打断 GPU kernel 发射队列（**合理推断**，未做 GPU 实测）。
- **情况 B（每个 microbatch 新建对象、但同一 microbatch 内跨层复用）**：这恰好是设计预期。旧 `cu_seqlens` 被垃圾回收时，挂载在它身上的 `_kda_zigzag_cache` 也跟着释放，不会产生跨 step 的内存泄漏。
- **情况 C（复用同一对象但原地改写分段内容、总长 `total_len` 不变）**：**正确性静默崩溃！** 因为 `key = (int(total_len), int(cp_size), str(device))` 不哈希 `cu_seqlens` 的元素值。例如从 `[0, 8, 16]` 原地改成 `[0, 16]`（或不同文档长度组合），缓存仍会返回旧的 `undo_idx`/`redo_idx`，直接把新 microbatch 的 token 顺序打乱且不抛任何异常。

#### 追问 2：为什么 AReaL 的 FSDP 路径只支持 softmax Ulysses，而 Archon Qwen3.5 选择静默打印 `"CP will be ignored"` 而不是直接 abort？

先区分 **源码事实** 与 **工程后果**：

- **FSDPEngine 侧（源码事实）**：`ParallelHelper.sp_size` 直接映射 `cp_size`，`apply_monkey_patch` 只替换视觉模型的 text attention 类或 HF 的 `flash_attention._flash_attention_forward`，头数校验也不检查 attention 类型；引擎侧显式报错只有 `tree training + sp_size > 1`。结果是：如果有人在 FSDPEngine 上用 `sp_size > 1` 跑带 GDN 层的 HF 模型，输入照样会被 pad/slice 到每张卡 `S/SP`，但线性注意力层里没有任何 A2A，进程不报错地各自在残缺序列上算完。
- **Archon Qwen3.5 侧（源码事实）**：`parallelize_qwen3_5` 在 `parallel_dims.cp_enabled` 时只打一条 warning `"CP will be ignored"`，没有调用 `apply_cp`，**也没有把 `parallel_dims.cp` 清零**。因此外围的 `archon_engine` 仍会在 `cp_enabled` 分支里对 inputs/labels 执行 `ulysses_slice_inputs`、在输出端执行 `ulysses_gather_output`，FSDP 的 `dp_shard_cp` 网格也依然把 CP 维度囊括其中。这比单纯「禁用 CP 跑成 DP」更危险：如果用户把日志里的 warning 当成无害降级，实际发生的却是「序列已被外围切开，但模型内 Qwen3.5 GDN 层完全没做跨 CP 通信」（**源码事实推导出的执行路径**）。
- **为什么不 abort？（合理推断 + 作者个人判断）**：Archon 属于 `experimental/` 路径，在早期并行接入时往往把模型并行化函数与引擎入口解耦，先用 warning 占位标记「该模型尚未接 `apply_cp`」。但一旦引擎入口和 `parallel_dims` 共享同一个 `cp_enabled` 标志，模型侧单方面「忽略」就打破了契约：它既没有回退成 `CP=1` 的完整序列执行，也没有 fail-fast 阻止启动。生产上遇到 Qwen3.5 必须显式使用 `CP=1` 的 FSDP-only 配置。

#### 追问 3：如果把 `CP` 扩大到超过 `H/TP`（或给 KDA 塞进 GVA 2:1 的 `H_k=4, H_v=8`），会发生什么？

- 当 `CP > H/TP` 时（例如 `H=4, TP=1, CP=8`），`heads_per_tp % cp_size != 0` 会直接在 `KimiDeltaAttention.__init__` 与 V3/V2.5 builder 处抛 `ValueError`；即便绕过构造校验，`_all_to_all_cp2hp` 也会因为 `hidden % cp_size != 0` 失败。
- 当试图给当前 AReaL KDA 传入非对称的 GVA 2:1（`H_k=4, H_v=8`）时，AReaL 的 KDA 仍按 `qk_dim = v_dim = H * D` 对称维护头数与 `A_log`/`dt_bias`/`conv1d` 切片，不能直接按 Softmax GQA 那样用 `repeat_interleave` 复制 KV 头绕过（具体机制差异见 [系列主文](../readme.md)）。

---

## 六、可迁移的分布式系统设计原则

从 AReaL 这份克制但边界分明的源码里，可以抽出三条放到任何分布式训练后端都成立的设计原则：

1. **「忽略某个并行开关」是最危险的降级语义，必须 fail-fast 或端到端归零**：模型侧如果没实现某个并行维（如 Archon Qwen3.5 的 CP），要么在入口直接 abort，要么保证引擎、数据切片和进程组网格全部同步回退。只打 warning 却不清空 `cp_enabled`，会把「不支持」悄悄变成「输入切了、通信没做」的静默数值错误。
2. **数据布局变换与对齐约束必须作为同一份契约管理**：AReaL 把 `tp*cp*2` 对齐放在引擎预处理，把 `2*CP` 检查放在 KDA 内部，把「逐文档镜像 zigzag」当成隐式前提。一旦模块被单独调用或换用 contiguous CP，契约就会从最薄弱的校验处漏水。更好的实践是让布局元数据（如 layout enum 与 align factor）随 `PackedSeqParams` 显式传递。
3. **跨层缓存若以对象身份作 key，必须把「不可原地修改」写成显式边界**：把 `(undo, redo)` 挂在 `cu_seqlens` 对象上换取了极佳的零同步复用效率，但同时也把 `cu_seqlens` 变成了隐式的不可变句柄。类似的「张量挂载缓存」策略（如 RoPE cache、block table cache）都必须明确禁止 inplace mutation，或至少给 key 加上轻量版本戳。

---

## 附录：参考源码与核验口径

### A. 锁定版本基线

- **AReaL（上游）**：`inclusionAI/AReaL` @ `10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7`（注：该 pin 下 `areal/models/mcore/parallel.py` 不存在）
- **mbridge（默认 `bridge_type="mbridge"` 依赖）**：`ISEEKYAN/mbridge` @ `310e8fb35ccf4fcd4419d32973e563a6d43ee5fb`
- **Megatron-LM（`pyproject.toml` 固定 `megatron-core==0.19.0`，对应 tag `core_v0.19.0`）**：`NVIDIA/Megatron-LM` @ `5be9626709af2722333bf54797c954c09edeada3`
- **上游来源差异提示**：`kda_attention.py` 文件头注释说明其移植自 `ant-megatron`，移除了 FP8/mxfp8 快路径及 transpose/rms-norm 融合；`lightning_attention.py` 的 `g_gamma` 公式注释称匹配 SGLang/HybridEngine，但与 HF `modeling_bailing_moe_v2_5.py` 存在 `(layer_idx-1)/(N-1)` vs `1 - layer_idx/(num_layers-1) + 1e-5` 的已知差异。

### B. 静态审计边界与现有测试覆盖

本次为只读静态源码审计：**未执行 GPU 训练、未验证实际安装的 FLA / `causal_conv1d` / Megatron-Core 运行时版本行为、未测大规模 NCCL A2A backward、未对 AReaL loss 归一化与 DDP `1/(DP×CP)` 缩放做逐项数值对齐**。仓库内最接近的三个测试同样未覆盖真实 GPU 线性注意力 CP 前向：

| 测试文件（锁定 pin） | 实际覆盖范围 | 明确限制 |
| --- | --- | --- |
| [`test_bailing_v3_kda_cp_helpers.py` L115-L151](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/tests/test_bailing_v3_kda_cp_helpers.py#L115-L151) | `_get_parameter_local_cp` 的 qkv sections、`_all_to_all_cp2hp` 分段调用 | 将 `_all_to_all_equal` 替换为 identity，不验证真实 collective |
| [`test_zigzag_indices.py` L67-L140](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/tests/test_zigzag_indices.py#L67-L140)（另见 [L121-L140](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/tests/test_zigzag_indices.py#L121-L140)） | 向量化 undo/redo 与 loop reference、缓存对象命中与无 `cu_seqlens` 重建 | CPU 单测，不进入 KDA/Lightning forward |
| [`run_fsdp_ulysses_forward.py` L20-L27](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/tests/torchrun/run_fsdp_ulysses_forward.py#L20-L27) | FSDP Ulysses 的模型测试清单 | 仅列 Qwen3 / Qwen3-MoE，不含任何线性注意力模型 |

### C. 核心源码链接索引（已去重，100% 锁定 40 位 commit）

**1. 入口、并行拓扑、Bridge 与 Packed 对齐**

- [`alloc_mode.py` L840-L849](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/api/alloc_mode.py#L840-L849)：`TRAIN_BACKEND` `c` 维度写入 `ParallelStrategy.context_parallel_size`
- [`cli_args.py` L1183-L1189](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/api/cli_args.py#L1183-L1189)：默认 `bridge_type="mbridge"`
- [`pyproject.toml` L161-L161](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/pyproject.toml#L161-L161)：`megatron-core==0.19.0`
- [`pyproject.toml` L162-L162](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/pyproject.toml#L162-L162)：`mbridge` 依赖声明
- [`mbridge/core/llm_bridge.py` L70-L77](https://github.com/ISEEKYAN/mbridge/blob/310e8fb35ccf4fcd4419d32973e563a6d43ee5fb/mbridge/core/llm_bridge.py#L70-L77)：`LLMBridge._build_base_config()` 写入真实 `self.mpu.cp_size`
- [`common.py` L54-L63](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/common.py#L54-L63)：`hf_to_mcore_base_args` 将 `context_parallel_size` 固定为 1
- [`megatron_engine.py` L459-L459](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/megatron_engine.py#L459-L459)：默认走 `mbridge`
- [`megatron_engine.py` L493-L504](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/megatron_engine.py#L493-L504)：`mpu.initialize_model_parallel`（`order="tp-cp-ep-dp-pp"`）
- [`megatron_engine.py` L681-L688](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/megatron_engine.py#L681-L688)：padded BSHD 模型 `CP > 1` 抛 `NotImplementedError`
- [`registry.py` L372-L398](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/registry.py#L372-L398)：`hf_config.architectures` 模型分派
- [`registry.py` L420-L436](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/registry.py#L420-L436)：`mbridge` 分支调用 `bridge.get_model`
- [`registry.py` L648-L662](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/registry.py#L648-L662)：`megatron-bridge` 分支调用 `provider.provide_distributed_model`
- [`packed_context_parallel.py` L150-L207](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/megatron_utils/packed_context_parallel.py#L150-L207)（另见 [L155-L206](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/megatron_utils/packed_context_parallel.py#L155-L206)、[L163-L173](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/megatron_utils/packed_context_parallel.py#L163-L173)）：`preprocess_packed_seqs_context_parallel` 与 `tp_size * cp_size * 2` 对齐检查

**2. BailingMoeV3 & KDA（`bailing_v3.py` / `kda_attention.py`）**

- [`bailing_v3.py` L48-L73](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/bailing_v3.py#L48-L73)：`layer_group_size` KDA/MLA 交错与尾部处理
- [`bailing_v3.py` L211-L238](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/bailing_v3.py#L211-L238)（另见 [L230-L236](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/bailing_v3.py#L230-L236)、[L211-L364](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/bailing_v3.py#L211-L364)）：`_build_kda_attn_spec` 与 `kda_safe_gate`/`kda_lower_bound` 透传
- [`bailing_v3.py` L349-L364](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/bailing_v3.py#L349-L364)：V3 builder CP 头数整除校验
- [`kda_attention.py` L1-L34](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L1-L34)（另见 [L10-L13](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L10-L13)）：文件头说明、无 FP8/mxfp8 移植
- [`kda_attention.py` L110-L137](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L110-L137)：`_get_cp_world_size` / `_get_cp_rank` / `_get_cp_group`
- [`kda_attention.py` L140-L172](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L140-L172)：`_AllToAll` 自定义 autograd fallback
- [`kda_attention.py` L175-L205](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L175-L205)：`_all_to_all_cp2hp`
- [`kda_attention.py` L208-L228](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L208-L228)（另见 [L195-L228](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L195-L228)）：`_all_to_all_hp2cp` 与等份整除检查
- [`kda_attention.py` L258-L307](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L258-L307)（另见 [L271-L284](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L271-L284)、[L280-L284](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L280-L284)）：`_build_zigzag_undo_indices` / `_build_zigzag_redo_indices`
- [`kda_attention.py` L310-L338](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L310-L338)（另见 [L323-L337](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L323-L337)、总览 [L140-L338](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L140-L338)）：`_get_zigzag_undo_redo_indices` 对象缓存
- [`kda_attention.py` L432-L443](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L432-L443)：`__init__` 中 `heads_per_tp % cp_size == 0` 校验
- [`kda_attention.py` L449-L457](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L449-L457)：`kda_gate_ref` 探测与 `use_gate_in_kernel` 切换
- [`kda_attention.py` L459-L484](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L459-L484)（另见 [L468-L484](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L468-L484)）：`inspect.signature(chunk_kda)` 检查 `safe_gate`/`lower_bound`
- [`kda_attention.py` L538-L560](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L538-L560)：depthwise causal `conv1d` 构造
- [`kda_attention.py` L564-L596](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L564-L596)：`A_log` / `dt_bias` fp32 Parameter
- [`kda_attention.py` L643-L677](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L643-L677)：`_pad_packed_qkv` / `_unpad_packed_qkv`
- [`kda_attention.py` L695-L697](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L695-L697)：推理 `inference_context`/`inference_params` 显式抛 `NotImplementedError`
- [`kda_attention.py` L699-L700](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L699-L700)：`hidden_states.shape[0] * sp_size * cp_size` 还原全局长度
- [`kda_attention.py` L725-L739](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L725-L739)：`qkv` 按 `[qk, qk, v]` 分段 A2A
- [`kda_attention.py` L753-L770](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L753-L770)：`conv1d` 权重/偏置按 q/k/v 与 CP 切片
- [`kda_attention.py` L772-L787](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L772-L787)：packed conv fallback
- [`kda_attention.py` L788-L816](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L788-L816)：`causal_conv1d_fn` 与 `seq_idx` 隔离
- [`kda_attention.py` L817-L837](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L817-L837)：non-packed conv 分支
- [`kda_attention.py` L849-L858](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L849-L858)：decay `g` 在 CP→HP 后进入 kernel
- [`kda_attention.py` L861-L929](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L861-L929)（含 [L895-L896](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L895-L896)、[L898-L906](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L898-L906)）：`chunk_kda` 调用、`value_norm`、`A_log`/`dt_bias` CP 切片
- [`kda_attention.py` L939-L952](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L939-L952)（含 [L939-L943](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L939-L943)）：redo 后 `_all_to_all_hp2cp` 与 `_apply_gated_norm`
- [`kda_attention.py` L966-L974](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L966-L974)（forward 总览 [L679-L974](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L679-L974)）：`torch.sigmoid(gate.float())`
- [`kda_attention.py` L976-L1058](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L976-L1058)：`sharded_state_dict` 保留完整 TP 参数

**3. BailingMoeV2.5 & Lightning（`bailing_moe.py` / `lightning_attention.py`）**

- [`bailing_moe.py` L177-L214](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/bailing_moe.py#L177-L214)：V2.5 Lightning builder specs
- [`bailing_moe.py` L335-L350](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/bailing_moe.py#L335-L350)：V2.5 CP 头数整除校验
- [`lightning_attention.py` L3-L26](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L3-L26)（含 [L3-L6](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L3-L6)）：模块说明（含 `learned decay` 描述冲突）
- [`lightning_attention.py` L40-L44](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L40-L44)：无条件导入 `all_to_all_single_autograd`
- [`lightning_attention.py` L70-L97](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L70-L97)：`_get_cp_*` helpers
- [`lightning_attention.py` L134-L174](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L134-L174)：`_all_to_all_cp2hp` / `_all_to_all_hp2cp`
- [`lightning_attention.py` L182-L232](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L182-L232)：Lightning zigzag builders
- [`lightning_attention.py` L235-L263](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L235-L263)（含 [L248-L262](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L248-L262)、总览 [L134-L263](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L134-L263)）：`_zigzag_idx_cache` 缓存
- [`lightning_attention.py` L290-L301](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L290-L301)：`scale = 1/sqrt(attn_head_dim)`
- [`lightning_attention.py` L309-L322](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L309-L322)：`g_gamma` ALiBi 固定 buffer（`persistent=False`）
- [`lightning_attention.py` L345-L373](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L345-L373)（含 [L350-L369](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L350-L369)）：`g_gamma` 按 `cp_rank` 切片与 `chunk_simple_gla`
- [`lightning_attention.py` L398-L418](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L398-L418)：`GroupRMSNorm` fp32 RMS
- [`lightning_attention.py` L444-L453](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L444-L453)：`LightningSelfAttention` docstring（与代码 gate/norm 顺序冲突）
- [`lightning_attention.py` L646-L649](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L646-L649)：SP 序列维说明
- [`lightning_attention.py` L657-L720](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L657-L720)（含 [L673-L677](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L673-L677)、[L692-L701](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L692-L701)、[L708-L712](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L708-L712)、[L718-L720](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/lightning_attention.py#L718-L720)）：`linear_gate`、`_apply_rope`、HP→CP 与 `gate_norm(out) * gate.sigmoid()`

**4. Loss / 梯度归约组（AReaL + Megatron-LM `core_v0.19.0`）**

- [`megatron_engine.py` L2394-L2397](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/megatron_engine.py#L2394-L2397)、[L2394-L2416](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/megatron_engine.py#L2394-L2416)、[L2405-L2416](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/megatron_engine.py#L2405-L2416)、[L2416-L2416](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/megatron_engine.py#L2416-L2416)、[L2484-L2488](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/megatron_engine.py#L2484-L2488)：loss normalizer（含 CP）vs `compute_global_token_count` / `_per_token_loss_multiplier` / `loss_multiplier`（不含 CP）
- [`train_engine.py` L62-L97](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/core/train_engine.py#L62-L97)：`compute_total_loss_weight()` DP+CP 归约
- [`distributed_data_parallel.py` L216-L224](https://github.com/NVIDIA/Megatron-LM/blob/5be9626709af2722333bf54797c954c09edeada3/megatron/core/distributed/distributed_data_parallel.py#L216-L224)：`intra_dp_cp_group` 传入 DDP
- [`param_and_grad_buffer.py` L1037-L1037](https://github.com/NVIDIA/Megatron-LM/blob/5be9626709af2722333bf54797c954c09edeada3/megatron/core/distributed/param_and_grad_buffer.py#L1037-L1037)：参数 buffer 使用含 CP 的 DP 组
- [`torch_fully_sharded_data_parallel.py` L77-L77](https://github.com/NVIDIA/Megatron-LM/blob/5be9626709af2722333bf54797c954c09edeada3/megatron/core/distributed/torch_fully_sharded_data_parallel.py#L77-L77)：Torch FSDP2 使用含 CP 的 DP 组

**5. Archon Qwen3.5 与 FSDPEngine Ulysses 边界**

- [`archon/qwen3_5/model/model.py` L142-L195](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/experimental/models/archon/qwen3_5/model/model.py#L142-L195)：`GatedDeltaNet` 与 `chunk_gated_delta_rule`
- [`archon/qwen3_5/infra/parallelize.py` L94-L111](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/experimental/models/archon/qwen3_5/infra/parallelize.py#L94-L111)（含 [L101-L105](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/experimental/models/archon/qwen3_5/infra/parallelize.py#L101-L105)、[L94-L137](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/experimental/models/archon/qwen3_5/infra/parallelize.py#L94-L137)）：`parallelize_qwen3_5` 记录 `"CP will be ignored"` 后跳过
- [`archon_engine.py` L1050-L1057](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/experimental/engine/archon_engine.py#L1050-L1057)：`ulysses_slice_inputs`
- [`archon_engine.py` L1411-L1416](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/experimental/engine/archon_engine.py#L1411-L1416)：`ulysses_gather_output`
- [`archon/parallel_dims.py` L195-L207](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/experimental/models/archon/parallel_dims.py#L195-L207)：`dp_shard_cp` 网格包含 CP 维
- [`fsdp_utils/parallel.py` L170-L175](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/fsdp_utils/parallel.py#L170-L175)：`ParallelHelper.sp_size` 返回 `cp_size`
- [`fsdp_engine.py` L438-L441](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/fsdp_engine.py#L438-L441)：仅 `tree training + sp_size > 1` 显式报错
- [`fsdp_engine.py` L1470-L1472](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/fsdp_engine.py#L1470-L1472)：`set_ulysses_sequence_parallel_group`
- [`fsdp_engine.py` L2283-L2317](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/fsdp_engine.py#L2283-L2317)：`sp_size > 1` 时输入 pad/slice
- [`ulyssess_patch.py` L149-L249](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/transformers/ulyssess_patch.py#L149-L249)（含 [L165-L177](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/transformers/ulyssess_patch.py#L165-L177)、[L206-L249](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/transformers/ulyssess_patch.py#L206-L249)）：仅校验头数并替换 softmax attention

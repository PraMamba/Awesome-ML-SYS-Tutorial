# VeOmni 线性注意力并行深潜：纯 Ulysses、512B 对齐打包与模型白名单边界

[图解索引与读图约定](../pics/readme.md)

在多卡长序列训练里，如果一个框架同时塞进了五套不同时代的线性注意力模型（`Qwen3.5`、`Qwen3.5-MoE`、`Qwen4-Exp`、`Kimi K3`、`GLM-5.3-Flash`），横跨 GDN 与 KDA 两种算法、CUDA 与 Ascend NPU 两种后端，它最棘手的工程问题往往不是「单卡 kernel 怎么写最快」，而是：**如何统一序列分片与递推状态的跨卡契约，又不把每个模型的私有边界混成一团。**

VeOmni 给出的答案很极端，也很干脆：**五套模型全部押注纯 Ulysses（用「完整序列 × 头分片」换回零 halo 的本地 `conv1d` 与 chunk recurrence），没有任何一套实现 ring-style 状态传递 CP。** 更有意思的是，即便在 `Qwen4-Exp` 里把选项命名为 `cp_size > 1`，它的 GDN 分支走的依然是与 Ulysses 同构的全序列 All-to-All 置换；而且在 `build_foundation_model()` 的全局白名单拦截下，这五套模型里**只有 `Qwen4-Exp` 能在正常构建路径打开 CP**。

本文将沿这条设计主线拆解 VeOmni 的三项核心工程取舍：512 字节对齐的合并打包（对比 Kimi K3 的 2D 单包与 GLM-5.3 的五路分开发）、输出门 `z / g_post` 留在本地的带宽账、以及从配置入口到算子守卫的多重边界。全专题统一的最小工作样本（MWE：`S=16`、两条 packed 文档、`CP=4`、短卷积核宽 `W=3`、GDN `H_k=4, H_v=8`、KDA `H=4`）与基础路线推演见 [线性注意力的 Context Parallelism](../readme.md)。**本文为静态源码分析，未运行 GPU/NPU 训练或 benchmark；所有通信量与节省比例均按张量形状与元素字节数公式推导得出，未做实测。**

---

## 一、朴素切分为何会错：VeOmni 选择「以头换序列」

先回到统一的 MWE：`Doc A = [A0..A9]`（长度 10）与 `Doc B = [B0..B5]`（长度 6）拼成 `S = 16`，全局文档边界 `cu_seqlens = [0, 10, 16]`，连续切分（contiguous）给 `CP = 4` 张 GPU，每卡持有 `T = 4` 个 token：

- `GPU 0`：`[A0, A1, A2, A3]`（`Doc A` 起点）
- `GPU 1`：`[A4, A5, A6, A7]`（`Doc A` 中段，缺左侧 `W-1=2` 个卷积前驱 `[A2, A3]` 与状态 `S(A0..A3)`）
- `GPU 2`：`[A8, A9, B0, B1]`（跨文档边界卡，缺 `[A6, A7]` 与 `S(A0..A7)`，且 **`B0` 必须归零重启，绝不能继承 `A9` 的状态**）
- `GPU 3`：`[B2, B3, B4, B5]`（`Doc B` 续段，缺 `[B0, B1]` 与 `S(B0..B1)`，严禁接收 `Doc A` 的状态）

如果不加通信直接本地跑 `conv1d`（`W = 3`）和线性递推，算错的 token 非常具体：卷积会算错 `A4, A5, A8, A9, B2, B3`（若忽略文档边界还会污染 `B0, B1`），递推会丢失 `A4..A9` 与 `B2..B5` 的前序状态。

VeOmni 没有引入状态摘要 All-Gather 和左侧卷积 halo，而是利用「各注意力头在 `conv1d` 和 chunk recurrence 阶段彼此独立」的事实，把所有线性注意力统一做成纯布局置换：**前向先用 All-to-All 把 `[B, T, H, D]` 换成 `[B, S, H/U, D]`，让每张卡拿到完整序列但只算本地头切片，算完后再逆交换回 `[B, T, H, D]`。**

这个设计顺带决定了一个核心区分：**GDN（Gated DeltaNet）与 KDA（Kimi Delta Attention）要跨卡搬运的门控完全不同**（源码事实）：

- **GDN**（`Qwen3.5`、`Qwen3.5-MoE`、`Qwen4-Exp`）：遗忘门是每个 value head 一个标量 `[B, S, H_v]`，所以只需要把很小的投影 `a`（decay 投影）和 `b`（beta）跨卡传过去，接收后再在本地 head slice 上算出 `g`。
- **KDA**（`Kimi K3`、`GLM-5.3-Flash`）：衰减是每个 head 的每个 key channel 一个值 `[B, S, H, D]`，没有标量压缩空间，必须跨卡传与 `g` 等大的张量（Kimi K3 直接送 `g`，GLM-5.3 送 `forget_pre` 并在接收后用本地 `A_log` / `dt_bias` 算出 `g`）。

因此，在 VeOmni 里，**「CP」不等于 ring CP，也不等于显存按 `1/CP` 缩小的状态传递。** `Qwen4-Exp` 的 `_qwen4_exp_sequence_parallel_state()` 只是从 `cp_group` 和 `ulysses_group` 里二选一，把选中的单个 `sp_group` 交给同一个 head-shard 交换；卷积和递推阶段每张卡依然要持有完整序列 `S` 的激活与工作集，只是 heads 变少（`QSA` 主注意力另走「全 query heads 本地、KV all-gather」的布局，与 GDN 不同）。

---

## 二、三种跨卡打包策略：512B 对齐融合包 vs 2D 单包 vs 五路分开发

选定 Ulysses 后，单层前向在忽略 padding 时搬运的总字节数几乎一致，真正的工程分歧落在**发起几次 collective、怎么排内存、以及要不要对齐和校验 dtype**。VeOmni 的五套模型恰好演化出了三条截然不同的实现路径：

1. **Qwen GDN 合并路径（`coalesced_gather_aligned`）**：将 `q, k, v, b, a` 五个张量按 key head 分组拼成 4D 融合张量，再展平成 per-peer 一维包，**按 512 字节边界补尾零**，1 次同步 `all_to_all_single` 完成交换；仅在五个张量 dtype 一致时启用，否则自动退回 5 次通用 `gather_seq_scatter_heads`（无 512B padding）。
2. **Kimi K3 路径**：依赖 `batch=1` 的隐式前提，把 `q, k, v, g, beta` 五个张量压成一个 **2D `[T, C]` 矩阵**，走 1 次通用 `gather_seq_scatter_heads(seq_dim=0, head_dim=1)`，无 512B padding，无显式 dtype 检查。
3. **GLM-5.3-Flash 路径**：放弃打包，`q, k, v, forget_pre`（4D `[B, T, H, D]`）与 `beta.unsqueeze(-1)`（4D `[B, T, H, 1]`）**各自独立发起 1 次** `gather_seq_scatter_heads(seq_dim=1, head_dim=2)`，输入侧共 5 次 A2A，无 512B padding，无显式 dtype 检查。

### 可视化 1：三种打包内存布局与 MWE 512B 对齐快照

下面用 MWE 的 GDN 参数（`B=1, T=4, H_k=4, H_v=8, r=H_v/H_k=2, D_k=D_v=128`, `bf16` 即 `element_size=2` 字节，`quantum = 512 // 2 = 256` 元素）以及 KDA 参数（`B=1, T=4, H=4, D=128, bf16`）并排展示三者的 peer packet 内存布局：

![每个 peer 发九个 512 B 块，第九块仅保留 32 B](../pics/veomni/peer-padding.svg)

**图 24**　每行按一个 k 配两个 v 打包。下方每格 512 B，深蓝有效，末块金色为通信填充。接收端先裁后还原 shape，cu_seqlens 没有新增条目。 [高清 PNG](../pics/veomni/peer-padding.png) · [源码依据](../pics/readme.md#fig-24)

<details>
<summary>展开流程图 · Qwen、Kimi 与 GLM 的打包分支</summary>

```mermaid
flowchart TD
    subgraph Q["路径 A: Qwen GDN coalesced_gather_aligned (1 次 A2A, 有 512B 对齐)"]
        Q1["输入 5 张量: q,k [1,4,4,128], v [1,4,8,128], b,a [1,4,8]"]
        Q2["pack(): v,b,a 按 r=2 并入 H_k=4 -> fused [1,4,4,516]"]
        Q3["prepare_exchange + flatten(1) -> peer [4, 2064] (4128 B/peer)"]
        Q4["F.pad 补 240 个零 (480 B) -> peer [4, 2304] (4608 B = 9 x 512 B)"]
        Q5["同步 all_to_all_single -> 切片 received[:, :2064] (padding 丢弃, 不入序列)"]
        Q1 --> Q2 --> Q3 --> Q4 --> Q5
    end

    subgraph K["路径 B: Kimi K3 2D 单包 (1 次 A2A, 无 512B 对齐, 假设 B=1)"]
        K1["输入 5 张量: q,k,v,g [1,4,512], beta [1,4,4] (含 squeeze(0))"]
        K2["按 sp=4 切通道后拼接 -> _x2d [T=4, C=2052] (4104 B/peer, 非 512B 倍数)"]
        K3["gather_seq_scatter_heads(seq_dim=0, head_dim=1) -> 无 padding 切分还原"]
        K1 --> K2 --> K3
    end

    subgraph G["路径 C: GLM-5.3 五路独立 (5 次 A2A, 无 512B 对齐)"]
        G1["4 次 4D A2A: q, k, v, forget_pre 各 [1,4,4,128] (1024 B/peer 每次)"]
        G2["1 次 4D A2A: beta.unsqueeze(-1) [1,4,4,1] (仅 8 B/peer 却独占一次 collective)"]
        G3["接收后用本地 A_log / dt_bias 计算 g"]
        G1 --> G2 --> G3
    end
```

</details>

把这条流程落在 `CP = 4` 四张 GPU 上，回答「每卡有什么、执行什么、形状怎么变、产出什么、少了哪步具体坏哪个 token」五个问题（公式推导，未实测）：

| 阶段 | `GPU 0` | `GPU 1` | `GPU 2`（跨文档卡） | `GPU 3` | 对 `A4 / A8 / B0 / B2` 的影响 |
| --- | --- | --- | --- | --- | --- |
| 交换前（`q,k,v,b,a`） | `[A0..A3]`, `H_k=0..3, H_v=0..7` | `[A4..A7]`, 全头 | `[A8,A9,B0,B1]`, 全头 | `[B2..B5]`, 全头 | 序列断开；`z` 已留本地不打包 |
| `pack()` 后（`fused`） | `[1, 4, 4, 516]`（`2*128 + 2*128 + 2*2`） | 同左 | 同左 | 同左 | 检验 4D、`q.shape==k.shape`、`H_v%H_k==0`、5 张量同 dtype |
| 对齐打包（`peer`） | `4` 行 × `2064` 元素 → 补 `240` 零 → `2304`（`4608 B`） | 同左 | 同左 | 同左 | 只对齐通信缓冲行长，**不改变 `cu_seqlens`** |
| `all_to_all_single` + 切尾 | 切回 `[:, :2064]` → `[1, 16, 1, 516]`（`H_k=0, H_v=0..1`） | 完整 16 token, `H_k=1, H_v=2..3` | 完整 16 token, `H_k=2, H_v=4..5` | 完整 16 token, `H_k=3, H_v=6..7` | `A4/A8/B2` 左侧前驱全部在本地；`B0` 边界由全局 `cu_seqlens=[0,10,16]` 隔离 |
| 本地 `conv1d` + chunk | 用本地 head slice 卷积权重与 `g` 计算 | 同左 | 同左 | 同左 | 若省略 A2A：`A4,A5,A8,A9,B2,B3` 卷积算错，且 `A4..A9,B2..B5` 丢状态 |
| 逆交换回序列布局 | `[A0..A3]`, `H_v=0..7` | `[A4..A7]`, `H_v=0..7` | `[A8,A9,B0,B1]`, `H_v=0..7` | `[B2..B5]`, `H_v=0..7` | 接着与本地 `z` 做 `RMSNormGated` |

再把三条路径的通信次数与守卫特性拉平对比（反向传播镜像执行一次同样数量的逆交换，`_AlignedPackedAllToAll.backward()` 以 `not heads_to_sequence` 复用同一交换，`_SeqAllToAll.backward()` 互换 `scatter_dim` 与 `gather_dim`，均不缩放梯度）：

| 路径 | 输入投影 A2A | 输出还原 A2A | 前向合计 | 512B padding | dtype 检查 | 关键假设与备注 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen GDN 合并（同 dtype） | 1 | 1 | **2** | 有 | `pack()` 强制相同 | 融合后 `q/k/v` 为视图，`beta/decay` 调 `.contiguous()` |
| Qwen GDN 混合 dtype 回退 | 5 | 1 | **6** | 无 | 有 | 调用方检测 dtype 不同时自动降级 |
| Kimi K3 2D 单包 | 1 | 1 | **2** | 无 | **无显式检查** | 依赖 `batch=1`；注释称 `beta` 统一 dtype 打包后再 cast |
| GLM-5.3 五路 | 5 | 1 | **6** | 无 | **无显式检查** | `beta` 仅 `8 B/peer`（MWE）却独占一次 A2A；`g` 接收后算 |

「一次合并」省下的不是跨卡总字节数，而是每层少发起和等待 **4 次 collective** 以及对应的 Python / 框架调度开销。

### 核心源码节选：`_exchange_aligned` 与 `pack()` 融合布局

先看 `pack()` 如何把 GVA 比例 `r = H_v / H_k` 的 `v / beta / decay` 摊进 `key_heads` 维，保证融合后的 head 维仍是 `H_k`（`gdn_exchange.py` 真实源码节选，进入前已校验 Q/K/V 为 4D、`q.shape == k.shape`、`value_heads % key_heads == 0` 以及五张量 dtype 一致）：

```python
fused = torch.cat(
    (
        q,
        k,
        v.reshape(batch, sequence, key_heads, ratio * value_dim),
        beta.reshape(batch, sequence, key_heads, ratio),
        decay.reshape(batch, sequence, key_heads, ratio),
    ),
    dim=-1,
)
```

再看真正执行 512 字节对齐打包与去尾的 `_exchange_aligned` 核心段（`gdn_exchange.py` 真实源码节选；外层在 `world == 1` 时直接返回、不补零也不通信，输入 `send` 来自 `prepare_exchange(x, world, heads_to_sequence=...)`，它把 `[B, T, H, D]` 转置成 `[world, B, T, H/world, D]`）：

```python
peer = send.flatten(1)
elements = peer.shape[1]
quantum = 512 // peer.element_size()
padding = (-elements) % quantum
if padding:
    peer = torch.nn.functional.pad(peer, (0, padding))
received = torch.empty_like(peer)
dist.all_to_all_single(received, peer, group=group)
received = received[:, :elements].contiguous().reshape(send.shape)
```

**读这两段代码时一定要分清两种截然不同的 padding**：

- **通用 Ulysses 的序列 padding**（`gather_heads_scatter_seq` / `gather_seq_scatter_heads`）：用 `pad_tensor` 补齐序列维，再用 `unpadded_dim_size` 截掉尾部。它改变可见 token 数，必须与 mask 和 `cu_seqlens` 协调。
- **GDN 合并路径的 peer packet 尾 padding**（上面代码）：只补通信缓冲的每一行尾部，接收后立刻用 `received[:, :elements]` 切掉，**永远不会进入模型序列，也不影响 `cu_seqlens`**。

此外还有两个源码事实必须如实说明：第一，**源码没有解释 NCCL 或 HCCL 的哪条硬件约束要求 `512` 这个常量**，切勿把它当作「NCCL 必需的对齐」照抄到其他后端；第二，尽管配置 `AcceleratorConfig` 里存在 `enable_async` 字段，但 GDN 合并交换直接调用**同步**的 `all_to_all_single`，Kimi K3 和 GLM-5.3 调用的 `gather_seq_scatter_heads` 也没有 async 参数，开启 `enable_async` 不会让线性层的 A2A 与投影/卷积重叠（它主要服务于 attention 的 async Ulysses 适配器）。

作为对比，Kimi K3 的 2D 融合包写法如下（`modeling_kimi_k3.py` 真实源码节选；由于 `seq_dim=0, head_dim=1` 都是前两维，`all_to_all_tensor()` 无需做外层 permute，但 `_all_to_all_single()` 在 `scatter_dim != 0` 时仍会自行 reshape/transpose）：

```python
_tensors = [q_proj_states, k_proj_states, v_proj_states, g, beta]
_x2d = torch.cat(
    [t.squeeze(0).view(-1, sp_size, t.shape[-1] // sp_size) for t in _tensors],
    dim=2,
).view(_tensors[0].shape[1], -1)
_x2d = gather_seq_scatter_heads(_x2d, seq_dim=0, head_dim=1, group=group)
```

这里「2D」仅指 `[sequence, channel]` 的二维张量布局，不是 2D 并行。若五张量存在混合 dtype，`torch.cat` 会静默按类型提升把整包变宽，这是它不如 `pack()` 严谨的地方。

---

## 三、输出门 `z / g_post` 为什么留在本地：省下 20%–25% 输入搬运带宽

**跨卡与否的分界线是「是否参与沿时间的递推」，而不是「是不是门控张量」。**

- 递推门（GDN 的 `a/b`、KDA 的 `g/forget_pre/beta`）直接参与 chunk recurrence，必须在头分片侧随 `q/k/v` 一起送到完整序列。
- 输出门（Qwen 的 `z` 是 `RMSNormGated` 的门控输入；Kimi K3 与 GLM-5.3 的 `g_post` 是 `o_norm` 的门）只做逐 token、逐通道乘法，完全不含跨 token 或跨 head 状态。

因此，VeOmni 所有五套模型都把输出门挡在了 A2A 之外：Qwen 在 Output A2A 恢复 `[B, T, H, D]` 后才用本地 `z` 做 gated norm；Kimi K3 与 GLM-5.3 在 Input A2A 之前就在本地算出 `g_post`，等 Output A2A 恢复序列布局后再交给 `o_norm`。数学上与先交换再门控完全等价。

### 可视化 2：输出门留本地 vs 朴素进 A2A 的数据流与带宽账

![四卡各交回 B0 两个输出头，R2 的本地 z 与八头逐一对应](../pics/shared/gate-return.svg)

**图 04**　输出格的数字是头号。对照两处蓝框，O 与 z 都已回到 [1,4,8,Dᵥ]。仅适用于输出门在逆交换后使用的实现，如 ms-swift 的 GDN。 [高清 PNG](../pics/shared/gate-return.png) · [源码依据](../pics/readme.md#fig-04)

<details>
<summary>展开流程图 · 输出门的两种放置方式</summary>

```mermaid
flowchart LR
    subgraph Local["VeOmni 实际方案: 输出门留本地"]
        H1["hidden_states (本地序列 [B, T, d])"]
        P1["投影 q, k, v, 递推门"]
        Z1["本地计算 z / g_post (不进 A2A)"]
        A1["Input A2A (不含 z / g_post)"]
        K1["全序列 conv1d + chunk kernel"]
        A2["Output A2A (恢复 [B, T, H, D])"]
        N1["RMSNormGated / o_norm (归一化后用本地 z / g_post 门控)"]
        H1 --> P1 --> A1 --> K1 --> A2 --> N1
        H1 --> Z1 -.->|"零跨卡通信"| N1
    end

    subgraph Naive["朴素方案: 输出门塞进 Input A2A"]
        H2["hidden_states ([B, T, d])"]
        P2["投影 q, k, v, 递推门 + z / g_post"]
        A3["Input A2A (体积膨胀, 白搬一趟)"]
        K2["全序列 conv1d + chunk kernel (根本不用 z)"]
        N2["在头分片侧算 norm (或又搬回来)"]
        H2 --> P2 --> A3 --> K2 --> N2
    end
```

</details>

再拿相同的 GDN 输入和另外两个框架比较。下图中 β 和衰减投影按代码缩写为 b、a。

![VeOmni 单包和 ms-swift 五包均留 z，LlamaFactory 六路连 z 一起发](../pics/shared/packets.svg)

**图 23**　只计图示 GDN 投影和输出的换轴，忽略位置元数据。图只画逻辑字段，单格字节数不同。VeOmni 取 Qwen 的同 dtype 分支，混合 dtype 走分路。 [高清 PNG](../pics/shared/packets.png) · [源码依据](../pics/readme.md#fig-23)

下面按单 rank 发送字节数 $B \cdot T \cdot C \cdot d$（忽略 padding，$d$ 为元素字节数）做精确公式推导（**公式推导，假设 `H_k = H_v = H = 32, K = V = 128`，未做 GPU/NPU 实测**）：

| 模型算法与口径 | 不含输出门通道 $C_{\mathrm{in}}$ | 含输出门通道 $C_{\mathrm{in}}+HV$ | 输出门本身 $HV$ | 朴素方案相对本地方案的**额外涨幅** | 本地留门相对朴素方案的**节省比例** |
| --- | --- | --- | --- | --- | --- |
| **GDN** 输入侧（$C_{\mathrm{in}}=2HK+HV+2H$） | `12,352`（`386 H`） | `16,448`（`514 H`） | `4,096`（`128 H`） | **+33.16%**（`4096/12352`） | **24.90%**（`4096/16448`） |
| **GDN** 整层前向（加输出侧 $C_{\mathrm{out}}=4096$） | `16,448` | `20,544` | `4,096` | **+24.90%**（`4096/16448`） | **19.94%**（`4096/20544`） |
| **KDA** 输入侧（$C_{\mathrm{in}}=4HK+H$） | `16,416`（`513 H`） | `20,512`（`641 H`） | `4,096`（`128 H`） | **+24.95%**（`4096/16416`） | **19.97%**（源码注释约 20%） |
| **KDA** 整层前向（加输出侧 $C_{\mathrm{out}}=4096$） | `20,512` | `24,608` | `4,096` | **+19.97%**（`4096/20512`） | **16.65%**（`4096/24608`） |

把数字换成具象显存与带宽量级：在 $B=1, T=4096, H=32, D=128$, `bf16`（$d=2$）下，单层单张卡仅靠把 `z` 或 `g_post` 留在本地，就少发送 $1 \times 4096 \times 32 \times 128 \times 2 = 33{,}554{,}432$ B = **32.0 MiB**。整个 SP group 的发送量再乘以 `U`。反过来讲，如果把「相对无门基线的涨幅（+33.16%）」和「相对含门基线的节省（24.90%）」混着写，很容易对不上账，上表把两个分母都明明白白摆出来了。

---

## 四、零 Halo 卷积、状态核派发与五模型支持边界

交换完成后，每张卡持有完整序列 `[B, S, local_heads, D]`，short conv 的左侧 `W-1` 个 token 已经在本地，所以 **VeOmni 的五套模型（含 `Qwen4-Exp` 的 CP 分支）均无卷积边界 halo 通信**，也没有跨层搬运 conv state 或 recurrent state。代价是必须按 head slice 切分本地卷积权重：

- `Qwen3.5` / `Qwen3.5-MoE`：`_get_local_conv1d_weight()` 从完整 depthwise 权重切出 `q, k, v` 三段本地通道；
- `Kimi K3`：`ShortConvolution` 接收 `channel_slice=cs_qk/cs_v`，内部只处理该切片；
- `GLM-5.3`：按 `sp_rank * local_heads * head_dim` 构造 `channel_index`，对融合 conv 权重做 `index_select`。

在进入 chunk kernel 时，各模型仍有三处容易踩错的细节：

1. **GVA 头展开时机**：在 `num_v_heads / num_k_heads > 1` 时，`Qwen3.5` 默认在交换**之后**用 `repeat_interleave` 将 `q/k` 扩成与 `v` 同头数，只有 `flash_qla` 且非 precomputed-state 时才保留 grouped heads；`Qwen4-Exp` 对 `GROUPED_VALUE_HEAD_IMPLS` 保留 grouped heads，`fla_npu` 另要求 `Hv/Hk <= 4` 才直传。排查 kernel shape 时必须按 SP 切完后的本地头数核对。
2. **mask 与 varlen 语义**：`Qwen3.5` 的 GDN 要求调用方提供 `cu_seq_lens_q`（或 shared-prefix plan / cache）；`Kimi K3` 的 `_update_linear_attn_mask()` 在 mask 全 1 时会把它置空，以免覆盖 collator 传来的 packed `cu_seqlens`；遇到真正的 padding mask 时，SP 路径会重新 unpad 并丢弃主机侧 `cu_seqlens_cpu`，而专用 host copy 优先供给 NPU AscendC / `ShortConvolution` 以避免每层 D2H。
3. **两套不同的 KDA 算子入口**：`Kimi K3` 走 VeomniOp 注册的 `veomni_chunk_kda`（支持 `eager` / `fla` / `ascendc`，默认 NPU 走 `ascendc`，CUDA 走 `fla.ops.kda`），开启 `use_gate_in_kernel=True` 与 `use_beta_sigmoid_in_kernel=True`（SP 下传本地 `A_log`/`dt_bias` slice）；而 `GLM-5.3` 走 hub wrapper `chunk_kimi_delta_attention`，在 modeling 里算好 gate 与 sigmoid，并在非 SP 与 SP 两条路径都显式固定 `use_gate_in_kernel=False` 与 `use_beta_sigmoid_in_kernel=False`。**AscendC 的 48-head 守卫只属于 Kimi K3 的 VeomniOp，绝不能套用到 GLM-5.3。**

### 可视化 3：VeOmni 全局入口、CP 白名单与五模型支持边界流程图

不要看到某模型文件里写了 `if sp_enabled:` 就以为它能开 CP。在 VeOmni 里，一个配置要真正跑通，必须连过四道门：`AcceleratorConfig` 拓扑校验、`ParallelState` 校验、`CONTEXT_PARALLEL_MODEL_TYPES` 全局白名单（含平台检查与 `OmniModuleConfig` 旁路），以及模型入口与算子守卫。

<details>
<summary>展开流程图 · 平台和白名单校验</summary>

```mermaid
flowchart TD
    Cfg["配置: model.accelerator (ulysses_size, cp_size)"] --> T["AcceleratorConfig._resolve_topology()"]
    T -->|"拒绝: TP/PP!=1, world 不可整除, CP>1 且 Ulysses>1"| Err1["报错退出"]
    T --> PS["init_parallel_state_from_config() -> DeviceMesh(pp,dp_rep,dp_shard,cp,ulysses,tp)"]
    PS --> Fl["flatten(cp, ulysses) -> sp_group; ParallelState.__post_init__() 再次拒绝 CP x Ulysses"]
    Fl --> Check{"是否 cp_size > 1 ?"}

    Check -->|"否 (Ulysses-only)"| UPath["五套模型均可进入各自 Ulysses 分支 (但头数须整除, 无 head chunking)"]
    Check -->|"是 (开启 CP)"| Gate["build_foundation_model() -> check_context_parallel_supported()"]

    Gate --> Plat["先做平台检查 (NPU CP 不在 Qwen4-Exp 支持范围)"]
    Plat --> WL{"CONTEXT_PARALLEL_MODEL_TYPES 白名单: DeepSeek-V4 (deepseek_v41_vision 除外), qwen4_exp, qwen4_moe"}
    WL -->|"旁路: OmniModuleConfig 查 inner model_type 或 _supports_context_parallel"| Allow["放行"]
    WL -->|"命中 qwen4_exp / qwen4_moe"| Allow
    WL -->|"未命中 (Qwen3.5, Qwen3.5-MoE, Kimi K3, GLM-5.3)"| Deny["抛 NotImplementedError (正常构建路径拒绝 CP)"]

    Allow --> Q4["Qwen4-Exp: 唯一开放 CP 的 GDN 模型 (GPU-only, 须非 eager conv/GDN)"]
    Q4 --> Q4C["注意: Cache prefill/decode 即使非 SP 也不支持 (QSA indexer 对任意 cache 抛错)"]
```

</details>

把五套模型的完整能力与边界收进一张矩阵：

| 模型 | 算法 | 正常路径可用模式 | 切分与整除条件 | Cache / Decode | Packed / MTP / Shared-Prefix 边界 |
| --- | --- | --- | --- | --- | --- |
| `Qwen3.5` | GDN | 仅 Ulysses（GDN 文件无 CP 分支，且被白名单拒绝） | `H_k % U == 0` 且 `H_v % U == 0` | `use_precomputed_states` 固定为 `False`；带 cache 拒多段 `cu_seq_lens_q` | 支持 packed varlen；**SP 与 shared-prefix 互斥；SP 与 MTP 互斥** |
| `Qwen3.5-MoE` | GDN | 仅 Ulysses（同上） | `H_k % U == 0` 且 `H_v % U == 0` | 同上 | 同上 |
| `Qwen4-Exp` | GDN + QSA | **Ulysses 或 CP（五套中唯一开放 CP，仅 GPU）** | GDN 要求 `H_k % sp == 0` 且 `H_v % sp == 0`（QSA 本身无头整除约束，据 README） | **即使非 SP 也不支持 Cache prefill/decode**（QSA indexer 对任意 cache 抛 `NotImplementedError`）；SP 下也拒 cache | `packed_seq_lens` 须非空、全正、总和等于 `seq_len * sp_size`（`batch=1`）；SP/CP 禁 eager conv/GDN |
| `Kimi K3` | KDA | 仅 Ulysses（模块写 `sp_enabled`，但正常构建被白名单拒绝） | `H % sp == 0`（`K3_KDA_HEAD_SHARD=0` 时可取消但退回冗余全算） | head-shard 仅 `cache is None` 时启用；cached single-token decode 抛 `NotImplementedError`（`fused_recurrent_kda` 是 stub） | 支持 packed varlen；dense eager/sdpa 与多样本 packed 互斥；依赖全 1 mask 置空 |
| `GLM-5.3-Flash` | KDA | 仅 Ulysses（白名单 + 模型入口双重拒绝 CP） | `num_heads % U == 0` | Ulysses 路径禁用 cache | **彻底拒绝多样本 packed**（KDA 状态会跨行传播而 DSA 只按 causal+padding 看） |

**全仓库没有 GDN/KDA 的 head chunking，也没有 `CP > H_k` 回退。** 唯一容易混淆的例外在普通 softmax attention 的 Ulysses 适配器：当 `ulysses_size > num_key_value_heads` 且能整除时，它会用 `repeat_interleave` 重复 KV heads。这条回退不适用于任何 GDN/KDA 分支。同理，`Qwen4-Exp` README 提到 QSA 主注意力不受头整除约束（保留全部 query heads、只 all-gather KV），但同模型里的 GDN 仍强制整除，所以整个模型无法靠 QSA 绕开该红线。

---

## 五、约束、易踩坑（Gotchas）与反事实推演

### 5.1 十条容易踩中的源码硬约束

1. **`pack()` 的形状与 dtype 校验极严**：Q/K 须同为 4D 且形状相同，V 的 head 数须是 K 的整数倍，beta/decay 须匹配 V 的 head 数，五者 dtype 必须完全一致，否则直接抛 `ValueError`。Qwen3.5 调用方在混 dtype 时会自动退回 5 次无对齐交换；Kimi K3 的 2D 包没有此守护，混 dtype 会被 `torch.cat` 静默提升变宽。
2. **Kimi K3 隐式依赖 `batch=1`**：`_kda_forward_sp_head_shard()` 使用 `t.squeeze(0)`、`_tensors[0].shape[1]`、`unsqueeze(0)` 与 `pad_input(..., hidden_states.shape[0], ...)`，代码**没有显式断言 `batch_size == 1`**；对照之下，`Qwen4-Exp` 在 packed metadata 入口明确检查了 `batch_size == 1`。
3. **GDN 合并路径不检查各 rank 本地序列等长**：`_exchange_aligned` 直接走等分 `all_to_all_single`，必须由上游 collator 先将所有 rank 补齐到等长。
4. **`Qwen4-Exp` 的 `packed_seq_lens` 校验**：必须非空、全正，且总和等于完整序列长度（SP 下为 `seq_len * sp_size`）。
5. **SP 与 shared-prefix / MTP 互斥**：`Qwen3.5` 与 `Qwen3.5-MoE` 在 `sp_enabled` 时对 shared-prefix 直接报错，对 MTP 断言要求 `ulysses_size == 1` 且 `cp_size == 1`。
6. **Cache 与 SP 组合边界**：`Qwen4-Exp` 即使不在 SP 下也不支持 Cache prefill/decode（QSA indexer 对任意 cache 抛 `NotImplementedError`）；`GLM-5.3` Ulysses 路径拒 cache；`Kimi K3` 带 cache 会退回 legacy full-gather，单 token cached decode 直接抛 `NotImplementedError`。
7. **CP 与 Ulysses 互斥 + 白名单旁路**：`AcceleratorConfig` 与 `ParallelState` 双重拒绝 `cp_size > 1` 且 `ulysses_size > 1`；`check_context_parallel_supported()` 除 `CONTEXT_PARALLEL_MODEL_TYPES` 外，还会检查 `OmniModuleConfig` 的 inner model type 或 `_supports_context_parallel`，新增自定义包装模型时三条路径都要核对。
8. **AscendC 文档注释与实际代码不一致**：模块 docstring 把第三条失效模式写成「stateless varlen calls with more than 48 qk heads」，但代码只判断 `_guarded_routing_enabled() and _stateless_call and H > 48`，**没有检查 `cu_seqlens is not None`**（无 varlen 的 stateless 调用同样拆头）；chunk budget `_KDA_MAX_FUSED_CHUNKS = 32` 的代码也明确仅在 `chunk_size == 64` 时触发。另需注意短于 `_KDA_MIN_FUSED_SEGMENT = 4` 的段会派发到 eager reference（stateless 按段分派，状态化整次回退），SP 对齐产生的 1–3 token 尾段恰好会落入该分支。
9. **AscendC 依赖与开关**：`fla_npu` 版本前缀须为 `1.0` 且会校验私有 helper 源码哈希；kernel 要求 `chunk_size in {32, 64}`、key headdim `<= 256`、`HV % H == 0`、`g` 形状 `[B, T, HV, K]`、`beta` 形状 `[B, T, HV]`、safe gate `lower_bound in [-5, 0)`；可通过 `VEOMNI_KDA_ASCENDC_GUARDED=0` 关闭守卫路由，或用 `VEOMNI_KDA_DEBUG_FINITE_CHECK=1` 在每次调用后检查非有限输出并回退 eager。
10. **`GLM-5.3` 在 Ascend NPU 的部署前置条件（据项目文档）**：Ulysses SP 要求 DSA 的 indexer / attention 两行保持 `eager`，KDA 的 fused NPU rows 尚未接线，packed / `dyn_bsz` 多样本不支持，Switch 风格 load-balance 也被拒绝。

### 5.2 两个反事实追问

**反事实 1：`_exchange_aligned` 里的 512 字节对齐到底对齐了什么？改变 `world_size` 或遇到天然对齐包时会发生什么？**

它对齐的是 **每个 peer packet 的字节长度（`elements * element_size % 512 != 0`），绝不是张量起始指针的 512 字节内存地址对齐**（`torch.empty_like(peer)` 分配的基地址依然由 allocator 决定）。设 `bf16` 下 `quantum = 512 // 2 = 256` 元素：

- 当 `padding = (-elements) % quantum == 0` 时，`if padding:` 分支跳过，`F.pad` 零开销不执行；
- 在 MWE（`B=1, T=4, H_k=4, H_v=8, r=2, D=128`, 融合宽度 `516`）下：`world=4` 时 `elements=2,064`（`4,128 B`）需补 `240` 个零；`world=2` 时 `elements=4,128`（`8,256 B`）需补 `224` 个零；`world=1` 时函数直接早退返回，零 padding 零通信。
- 更反直觉的是，改变 `world_size` 还会直接翻转对齐状态（公式推导）：取 `B=1, T=64, H_k=H_v=4 (r=1), D=128`（宽度 `386`），`world=4` 时 `H_k/world=1`、`elements=24,704`，需要补 `128` 个零；把并行度改为 `world=2` 时 `H_k/world=2`、`elements=49,408` 恰好整除 `256`，padding 瞬间归零！
- 如果有人误以为 `received[:, :elements]` 是在去序列 padding 而删掉它，下游 `.reshape(send.shape)` 会立刻因元素数量不匹配而崩溃。

**反事实 2：为什么 AscendC 的 `_KDA_MAX_FUSED_HEADS = 48` 很容易被误读成「CP 优化」，单卡 ~92 头以上到底会坏在哪里？**

名字里带着 `HEADS`，又恰好常在开启 Ulysses 后「不再触发」，极易让人误以为它是为了跨卡头分片或增大 CP 写的优化。实际上，`chunk_kda_ascendc()` 在单卡内部判断 `_guarded_routing_enabled() and _stateless_call and H > 48` 后，把 qk heads 按 48 个一组递归切开计算（GVA 场景按 `_gva = HV // H` 同步切 `v/g/beta`），最后沿 `dim=2` 拼回输出。**它不碰任何 process group、不发任何 collective，也不改变 head 到 rank 的归属。**

源码将其失效模式明确标注为 `full-head sp1 / non-SP training`：在 `sp=1` 单卡全头场景下，`94/96` 头会在抓取的训练 batch 上产生**非有限输出（NaN/Inf）**，源码注释给出的实测边界约为 `92–96` 头，`48` 只是留出 2 倍余量的安全阈值。所以打开 `sp=2` 或 `sp=4` 让本地头数降到 48 以下时，这个守卫只是刚好不再触发而已；如果反过来在 `sp=1, H=96` 上误设 `VEOMNI_KDA_ASCENDC_GUARDED=0`，就会直接暴露单卡数值损坏风险。

---

## 六、三条可迁移的分布式系统设计原则

1. **先按数据依赖切割，再优化通信打包。** 把逐 token 的输出门（`z / g_post`）留在序列分片侧，比费尽心思做重叠或对齐更能直接砍掉 20%–25% 的单层总搬运量；同理，GDN 只传标量 `a` 而把 `g` 推迟到接收后算，也是把「可延后的小计算」放在通信之后。
2. **严格隔离「缓冲区对齐 padding」与「语义序列 padding」。** 前者只服务 collective 行长对齐、收包即切，绝不进入模型；后者改变可见 token 集合，必须联动 `cu_seqlens` 与 mask。代码接口上最好把它们拆成不同模块或显式命名，防止后续维护者混用。
3. **把「模块内部存在分支」和「全局入口允许开启」当作两件事验收。** VeOmni 里 `Kimi K3` 模块写了 `sp_enabled`、`Qwen4-Exp` README 写了 QSA 无头整除约束、AscendC docstring 写了 `varlen` 限定，但这三处只要有一处和全局白名单、同模型 GDN 分支或实际 `if` 条件不一致，线上就会在完全意想不到的层报错。工程文档与审计永远要从入口到算子逐层穿通。

---

## 附录：参考源码与核验口径

### 版本基线与核验边界

- **上游基线**：`ByteDance-Seed/VeOmni` commit `6534aae35e474e5379877a2ec7b637bbabcd3892`。
- **本地 fork 差异**：核验基于 PraMamba fork，本地 HEAD `695abc939d3720af78b20b33cd2a2f304524deb0`；`git diff --name-status 6534aae..HEAD` 仅包含 `.claude/` 下 23 个工具文件与类型变化的 `CLAUDE.md`，**没有任何 `veomni/**` 源码改动**，因此所有行号在本地 HEAD 与上游基线上完全一致。本地工作树另有未跟踪的 `.claude/settings.local.json` 与 `.worktrees/`，与本文无关。
- **证据等级区分**：
  - **源码事实**：文中类/函数名、断言条件、环境变量、白名单、docstring 与代码差异，均直接对应下方 40 位固定 commit 链接。
  - **公式推导（未实测）**：MWE 512B padding 元素/字节数、输出门 `z / g_post` 通道占比与 `32.0 MiB` 字节数、改变 `world_size` 对齐翻转推导，均仅由张量形状与 dtype 乘法得出，**未运行 GPU/NPU 训练或通信 benchmark**。
  - **项目文档结论（未独立复测）**：`Qwen4-Exp`「CP 仅 GPU」与「QSA 主注意力不受头整除约束」来自其 README；`GLM-5.3` 在 Ascend NPU 的部署限制来自 Ascend NPU 文档。
  - **未确认外部依赖**：512B 对齐的具体 NCCL/HCCL 硬件动机、AscendC `48 / 32 / 4` 阈值与 `fla_npu` 1.0 前缀/私有 helper 哈希，均依赖具体驱动与库版本，更换环境后需重新核验。
- **系列内相关阅读**：[线性注意力的 Context Parallelism](../readme.md)、[KDA 线性注意力](../../../transformers/kda_linear_attention/deep-dive.md)、[training backend landscape](../../../rlhf/training-backend-landscape/readme.md)、[VeOmni 序列长度均衡](../../veomni-dynamic-batching/readme.md)、[TorchTitan](./torchtitan.md)、[Megatron-LM](./megatron-lm.md)、[verl](./verl.md)、[slime 与 ms-swift](./slime-and-ms-swift.md)、[Flash Linear Attention](./flash-linear-attention.md)、[生态对照](./ecosystem-reference.md)。

### 固定 Commit 源码索引（131 条唯一链接，按模块分组去重）

#### 1. 全局入口、并行配置与 CP 白名单

- [`veomni/arguments/arguments_types.py#L1073-L1084`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/arguments/arguments_types.py#L1073-L1084)
- [`veomni/arguments/arguments_types.py#L1073-L1162`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/arguments/arguments_types.py#L1073-L1162)
- [`veomni/arguments/arguments_types.py#L1077-L1080`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/arguments/arguments_types.py#L1077-L1080)
- [`veomni/arguments/arguments_types.py#L1136-L1162`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/arguments/arguments_types.py#L1136-L1162)
- [`veomni/arguments/arguments_types.py#L1148-L1162`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/arguments/arguments_types.py#L1148-L1162)
- [`veomni/arguments/arguments_types.py#L1157-L1162`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/arguments/arguments_types.py#L1157-L1162)
- [`veomni/distributed/parallel_state.py#L83-L122`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/parallel_state.py#L83-L122)
- [`veomni/distributed/parallel_state.py#L97-L102`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/parallel_state.py#L97-L102)
- [`veomni/distributed/parallel_state.py#L411-L436`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/parallel_state.py#L411-L436)
- [`veomni/distributed/parallel_state.py#L497-L693`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/parallel_state.py#L497-L693)
- [`veomni/distributed/parallel_state.py#L640-L693`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/parallel_state.py#L640-L693)
- [`veomni/models/auto.py#L60-L72`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/auto.py#L60-L72)
- [`veomni/models/auto.py#L113-L146`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/auto.py#L113-L146)
- [`veomni/models/auto.py#L128-L146`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/auto.py#L128-L146)
- [`veomni/models/auto.py#L281-L281`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/auto.py#L281-L281)
- [`veomni/models/model_runtime.py#L213-L215`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/model_runtime.py#L213-L215)
- [`veomni/trainer/base.py#L359-L361`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/trainer/base.py#L359-L361)

#### 2. 序列并行通信与 512B 对齐交换

- [`veomni/distributed/sequence_parallel/gdn_exchange.py#L21-L33`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L21-L33)
- [`veomni/distributed/sequence_parallel/gdn_exchange.py#L21-L133`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L21-L133)
- [`veomni/distributed/sequence_parallel/gdn_exchange.py#L23-L33`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L23-L33)
- [`veomni/distributed/sequence_parallel/gdn_exchange.py#L47-L58`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L47-L58)
- [`veomni/distributed/sequence_parallel/gdn_exchange.py#L61-L78`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L61-L78)
- [`veomni/distributed/sequence_parallel/gdn_exchange.py#L91-L107`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L91-L107)
- [`veomni/distributed/sequence_parallel/gdn_exchange.py#L93-L95`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L93-L95)
- [`veomni/distributed/sequence_parallel/gdn_exchange.py#L103-L104`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L103-L104)
- [`veomni/distributed/sequence_parallel/gdn_exchange.py#L110-L123`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L110-L123)
- [`veomni/distributed/sequence_parallel/gdn_exchange.py#L120-L123`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L120-L123)
- [`veomni/distributed/sequence_parallel/gdn_exchange.py#L126-L133`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L126-L133)
- [`veomni/distributed/sequence_parallel/ulysses.py#L96-L135`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/ulysses.py#L96-L135)
- [`veomni/distributed/sequence_parallel/ulysses.py#L96-L335`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/ulysses.py#L96-L335)
- [`veomni/distributed/sequence_parallel/ulysses.py#L191-L213`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/ulysses.py#L191-L213)
- [`veomni/distributed/sequence_parallel/ulysses.py#L206-L213`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/ulysses.py#L206-L213)
- [`veomni/distributed/sequence_parallel/ulysses.py#L302-L314`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/ulysses.py#L302-L314)
- [`veomni/distributed/sequence_parallel/ulysses.py#L317-L335`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/ulysses.py#L317-L335)
- [`veomni/ops/kernels/attention/ulysses.py#L88-L100`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/attention/ulysses.py#L88-L100)

#### 3. Qwen3.5 与 Qwen3.5-MoE GDN

- [`docs/examples/qwen3_5.md#L384-L392`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/docs/examples/qwen3_5.md#L384-L392)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L649-L650`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L649-L650)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L661-L663`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L661-L663)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L668-L886`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L668-L886)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L676-L677`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L676-L677)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L682-L685`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L682-L685)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L700-L707`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L700-L707)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L720-L722`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L720-L722)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L726-L729`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L726-L729)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L796-L802`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L796-L802)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L823-L836`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L823-L836)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L853-L868`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L853-L868)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L874-L886`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L874-L886)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L1086-L1093`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L1086-L1093)
- [`veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L2604-L2613`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L2604-L2613)
- [`veomni/models/transformers/qwen3_5_moe/modeling_qwen3_5_moe.py#L720-L721`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5_moe/modeling_qwen3_5_moe.py#L720-L721)
- [`veomni/models/transformers/qwen3_5_moe/modeling_qwen3_5_moe.py#L740-L779`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5_moe/modeling_qwen3_5_moe.py#L740-L779)
- [`veomni/models/transformers/qwen3_5_moe/modeling_qwen3_5_moe.py#L740-L944`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5_moe/modeling_qwen3_5_moe.py#L740-L944)
- [`veomni/models/transformers/qwen3_5_moe/modeling_qwen3_5_moe.py#L748-L749`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5_moe/modeling_qwen3_5_moe.py#L748-L749)
- [`veomni/models/transformers/qwen3_5_moe/modeling_qwen3_5_moe.py#L754-L757`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5_moe/modeling_qwen3_5_moe.py#L754-L757)
- [`veomni/models/transformers/qwen3_5_moe/modeling_qwen3_5_moe.py#L2924-L2925`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5_moe/modeling_qwen3_5_moe.py#L2924-L2925)

#### 4. Qwen4-Exp GDN 与 QSA 限制

- [`veomni/models/transformers/qwen4_exp/README.md#L60-L63`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/README.md#L60-L63)
- [`veomni/models/transformers/qwen4_exp/README.md#L71-L74`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/README.md#L71-L74)
- [`veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L110-L127`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L110-L127)
- [`veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L110-L965`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L110-L965)
- [`veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L118-L119`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L118-L119)
- [`veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L130-L142`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L130-L142)
- [`veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L695-L698`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L695-L698)
- [`veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L701-L704`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L701-L704)
- [`veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L720-L725`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L720-L725)
- [`veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L720-L746`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L720-L746)
- [`veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L726-L730`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L726-L730)
- [`veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L735-L796`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L735-L796)
- [`veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L874-L880`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L874-L880)
- [`veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L883-L894`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L883-L894)
- [`veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L1013-L1014`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L1013-L1014)

#### 5. Kimi K3 KDA

- [`docs/examples/kimi_k3.md#L81-L86`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/docs/examples/kimi_k3.md#L81-L86)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L131-L287`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L131-L287)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L155-L157`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L155-L157)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L163-L164`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L163-L164)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L165-L168`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L165-L168)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L170-L188`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L170-L188)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L176-L179`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L176-L179)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L180-L187`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L180-L187)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L180-L188`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L180-L188)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L187-L188`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L187-L188)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L191-L206`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L191-L206)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L208-L214`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L208-L214)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L216-L242`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L216-L242)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L244-L272`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L244-L272)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L274-L280`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L274-L280)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L274-L286`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L274-L286)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L853-L970`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L853-L970)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L944-L949`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L944-L949)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L944-L956`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L944-L956)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L948-L956`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L948-L956)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L950-L956`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L950-L956)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L959-L970`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L959-L970)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L1691-L1701`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L1691-L1701)
- [`veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L1881-L1909`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/kimi_k3/modeling_kimi_k3.py#L1881-L1909)

#### 6. GLM-5.3-Flash KDA

- [`docs/hardware_support/ascend_npu.md#L88-L88`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/docs/hardware_support/ascend_npu.md#L88-L88)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L134-L137`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L134-L137)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L134-L146`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L134-L146)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L140-L146`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L140-L146)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L226-L273`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L226-L273)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L961-L1077`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L961-L1077)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L973-L974`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L973-L974)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L985-L999`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L985-L999)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L991-L992`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L991-L992)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L992-L992`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L992-L992)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L1001-L1028`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L1001-L1028)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L1035-L1036`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L1035-L1036)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L1038-L1055`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L1038-L1055)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L1057-L1059`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L1057-L1059)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L1071-L1077`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L1071-L1077)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L1143-L1155`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L1143-L1155)
- [`veomni/models/transformers/glm5_next/modeling_glm5_next.py#L2169-L2170`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/glm5_next/modeling_glm5_next.py#L2169-L2170)

#### 7. AscendC KDA 守卫与 Op 注册

- [`veomni/ops/kernels/kda/__init__.py#L56-L142`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/__init__.py#L56-L142)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L18-L22`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L18-L22)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L60-L93`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L60-L93)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L93-L100`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L93-L100)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L94-L1375`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L94-L1375)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L106-L107`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L106-L107)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L109-L123`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L109-L123)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L125-L134`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L125-L134)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L166-L173`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L166-L173)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L190-L205`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L190-L205)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1170-L1191`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1170-L1191)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1204-L1205`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1204-L1205)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1204-L1244`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1204-L1244)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1246-L1308`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1246-L1308)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1252-L1253`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1252-L1253)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1262-L1265`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1262-L1265)
- [`veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1266-L1308`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/ops/kernels/kda/kimi_k3/ascendc.py#L1266-L1308)

#### 8. 单元测试文件

- [`tests/models/test_qwen4_exp_gdn_exchange.py#L1-L198`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/tests/models/test_qwen4_exp_gdn_exchange.py#L1-L198)
- [`tests/ops/kda/test_kda_ascendc_head_split.py#L1-L180`](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/tests/ops/kda/test_kda_ascendc_head_split.py#L1-L180)

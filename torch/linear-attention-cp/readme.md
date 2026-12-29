# 线性注意力的 Context Parallelism：Ulysses、状态传递与七个工程分岔

[图解索引与读图约定](pics/readme.md)

我在读 torchtitan 的 Qwen3.5 与 Kimi K3 配置时，第一次看到同一个 KDA 算子下面并排挂着两套 Context Parallelism（CP）实现：UlyssesInnerKDA 把序列轴换成 head 轴再算，ContextParallelInnerKDA 则保持序列分片不变，只在 GPU 之间传递状态摘要。两者都叫 CP，但一个把激活从序列维搬到头维，另一个把递推状态压成仿射映射跨 rank 复合。为什么同一条线性递推需要两套不同的并行方案？读完 18 个训练与算子仓库的源码后，本文想回答一个核心问题：**当一条沿 token 方向串行递推的隐状态被切到多张 GPU 上以后，工程上到底是在搬激活、搬状态，还是在搬布局，每一种选择又由哪条约束买单？**

关于 KDA 的 delta rule、chunkwise 分解与 FLA 单卡内核，我已经在 [KDA 线性注意力：从 Delta Rule 快权重到 Kimi Linear 生产内核](../../transformers/kda_linear_attention/deep-dive.md) 里推导过；关于不同训练框架在分布式后端上的整体分工，可以参照 [同一个设计问题，五种工程答案：训练框架横向调研](../../rlhf/training-backend-landscape/readme.md)。本文直接从 CP 的切分、缝合与代价账出发，不再重复单卡公式。

全文分四步展开：

1. 建立贯穿全专题的最小数据样本（S=16、2 条 packed 文档、CP=4、W=3、H_k=4 与 H_v=8），先看朴素切分在哪些具体 token 上出错，再推出 Ulysses 与状态传递两条主路线；
2. 用可复算的通信量与显存账给出两条路线的定量交叉点，并解释混合架构里 zigzag 与 contiguous 的布局冲突；
3. 用两张总览矩阵把 18 个开源框架与 9 份分框架文档按功能归位，再沿七个正交维度拆解各框架的设计取舍；
4. 收束到超长预训练、中等 CP 混合训练与 RL 后训练三种场景的选型参考，列出当前生态空白与可迁移的系统设计原则。

感谢各家框架作者把校验、布局转换与内核边界写进源码。本文涉及的关键内部符号、配置项与固定 40 位 commit 溯源，均集中收拢在文末附录里。

---

## 一、从一次算错的切分开始：全专题统一最小样本

谈并行切分只用 B, S, H, K, V 容易停留在符号层面。为了让你不用翻任何源码也能看清后面各框架的通信、置换与边界补齐，本专题（主文与 9 份分框架文档）统一采用同一套**最小工作样本（Minimal Working Example, MWE）**：

- **Packed 序列**：总长度 S = 16，拼接 2 条长度不等的文档，Doc A = [A0..A9]（10 个 token）与 Doc B = [B0..B5]（6 个 token），全局文档边界 cu_seqlens = [0, 10, 16]；
- **并行规模**：CP = 4 张 GPU（GPU 0 到 GPU 3），连续切分（contiguous）时每卡分到 16 / 4 = 4 个 token；
- **短卷积核宽**：W = 3，每个 token 的因果短卷积 conv1d 需要当前 token 与左侧 W - 1 = 2 个前驱 token，同时必须严守文档边界，不能把 Doc A 的尾巴卷进 Doc B 的开头；
- **头配置**：GDN 示例采用 H_k = 4、H_v = 8（GVA 比例 2:1，便于同时演示非对称头数与 CP > H_k 时无法整除的约束）；KDA 示例采用 H = 4（后文讨论超头数扩展时，再临时把 CP 放大到 8 或举例 H = 32, P = 64）。

![连续分片中 R2 的第三格是新文档 B0](pics/shared/cuts.svg)

**图 01**　横读一行，再换到下一张卡。A4、A8、B2 都要向左找历史。B0 与 A9 同卡，却不能继承它。 [高清 PNG](pics/shared/cuts.png) · [源码依据](pics/readme.md#fig-01)

先试最直观的朴素方案：把 16 个 token 按顺序切成 4 段分给 4 张卡，每张卡独立运行短卷积和线性注意力扫描，不做跨卡通信。这个方案会在两处算错：

![A8 借 A6、A7 得 24，B0 只读自身得 11](pics/shared/windows.svg)

**图 02**　读左边两格，蓝框表示跨卡借入。若漏掉文档边界，B0 会把 A8、A9 也加进来，得到 30。这里只演算卷积的线性部分。 [高清 PNG](pics/shared/windows.png) · [源码依据](pics/readme.md#fig-02)

<details>
<summary>展开流程图 · 四卡缺失的依赖</summary>

```mermaid
flowchart LR
    subgraph G0["GPU 0: [A0..A3] (Doc A 起点)"]
        N0["conv1d 与 RNN 从 0 启动 -> 全部正确"]
    end
    subgraph G1["GPU 1: [A4..A7] (Doc A 中段)"]
        N1["conv1d 缺 [A2, A3] -> A4, A5 算错"]
        S1["RNN 初始态误置 0 -> A4..A7 全部丢失前序状态"]
    end
    subgraph G2["GPU 2: [A8, A9, B0, B1] (跨文档边界卡)"]
        N2["conv1d 缺 [A6, A7] -> A8, A9 算错; B0 必须重置而非继承 A9"]
        S2["A8..A9 缺 S(A0..A7); B0 必须归零重启"]
    end
    subgraph G3["GPU 3: [B2..B5] (Doc B 续段)"]
        N3["conv1d 缺 [B0, B1] -> B2, B3 算错"]
        S3["RNN 初始态误置 0 -> B2..B5 丢失 S(B0..B1)"]
    end
    G0 -.->|"缺少左 halo [A2, A3] 与 S(A0..A3)"| G1
    G1 -.->|"缺少左 halo [A6, A7] 与 S(A0..A7)"| G2
    G2 -.->|"缺少左 halo [B0, B1] 与 S(B0..B1) (严禁传 Doc A 状态)"| G3
```

</details>

| GPU | 持有 token（Contiguous） | 真实需要的左侧 conv1d 历史 (W-1=2) | 真实需要的 RNN 入口状态 | 朴素独立运行会算错的具体 token |
| --- | --- | --- | --- | --- |
| GPU 0 | [A0, A1, A2, A3] | [0, 0]（Doc A 开头） | S = 0 | 无（唯一全对的卡） |
| GPU 1 | [A4, A5, A6, A7] | [A2, A3]（来自 GPU 0） | S(A0..A3)（Doc A 累积态） | 卷积: A4, A5；递推: A4, A5, A6, A7 |
| GPU 2 | [A8, A9, B0, B1] | [A6, A7]（仅给 A8, A9）；B0 必须归零 | S(A0..A7)（仅给 A8, A9）；B0 归零 | 卷积: A8, A9（若忽略文档边界还会污染 B0, B1）；递推: A8, A9 |
| GPU 3 | [B2, B3, B4, B5] | [B0, B1]（来自 GPU 2 末尾） | S(B0..B1)（不是 Doc A 状态） | 卷积: B2, B3；递推: B2, B3, B4, B5 |

这个样例暴露了两类跨卡依赖：左侧短卷积历史和 RNN 入口状态。GPU 2 是最关键的边界情况，它左侧接续 Doc A 的末尾 A8, A9，右侧向外提供的却是新文档 Doc B 的开头 B0, B1。任何只按 rank 编号向右传递历史和状态的方案，都会在 B0 上把 Doc A 的状态带进 Doc B。

既然切开序列会同时断开短卷积历史和 RNN 状态，工程上自然形成两条修复路线：**不切序列、改为切头（Ulysses）；或者保留序列切分、把跨边界的递推压成可结合的仿射摘要再传递（状态传递 CP）。**

---

## 二、两条主路线：同一组最小样本的两种搬运法

### 2.1 路线 A：Ulysses，用头分片换回完整序列

既然切开序列会断开卷积与递推，而各个注意力头之间在这两个阶段彼此独立，就可以在进入卷积和递推之前，**用一次 All-to-All 把「序列分片 × 全头」置换成「全序列 × 头分片」。**

用上面的 MWE 走一遍 Ulysses 前向（忽略输出门 z，假设只搬 GDN 递推需要的 q, k, v, a, b，头数 H_k = 4, H_v = 8，每张卡分到 H_k/CP = 1 个 key 头和 H_v/CP = 2 个 value 头）：

先把注意力放在 B0 上。下面两张图只跟踪它的第 3 个值头 v2，编号从 0 开始。表中的 (T, H_k, H_v) 是三项规模，Q/K 和 V 各自有独立的头轴。

![R2 发出 B0 的 v2、v3，R1 持有整列及 k1](pics/shared/head-exchange.svg)

**图 03**　列头是接收卡。每格含发送方的全部 4 行，只列出 V 头号，同行 Q/K 按列上方的 k 分组。B0 的 v2 从 R2 到 R1，换 v6 就去 R3。 [高清 PNG](pics/shared/head-exchange.png) · [源码依据](pics/readme.md#fig-03)

![四卡各交回 B0 两个输出头，R2 的本地 z 与八头逐一对应](pics/shared/gate-return.svg)

**图 04**　输出格的数字是头号。对照两处蓝框，O 与 z 都已回到 [1,4,8,Dᵥ]。仅适用于输出门在逆交换后使用的实现，如 ms-swift 的 GDN。 [高清 PNG](pics/shared/gate-return.png) · [源码依据](pics/readme.md#fig-04)

<details>
<summary>展开流程图 · 两次 A2A 的全组路径</summary>

```mermaid
flowchart TD
    subgraph S1["步骤 1: 本地投影后 (序列分片 x 全头)"]
        I0["GPU 0: [A0..A3], Hk=0..3, Hv=0..7"]
        I1["GPU 1: [A4..A7], Hk=0..3, Hv=0..7"]
        I2["GPU 2: [A8,A9,B0,B1], Hk=0..3, Hv=0..7"]
        I3["GPU 3: [B2..B5], Hk=0..3, Hv=0..7"]
    end
    A1["Input All-to-All (Seq->Head)"]
    subgraph S2["步骤 2: 本地全序列计算 (全序列 x 头分片)"]
        M0["GPU 0: [A0..A9 | B0..B5], Hk=0, Hv=0..1"]
        M1["GPU 1: [A0..A9 | B0..B5], Hk=1, Hv=2..3"]
        M2["GPU 2: [A0..A9 | B0..B5], Hk=2, Hv=4..5"]
        M3["GPU 3: [A0..A9 | B0..B5], Hk=3, Hv=6..7"]
    end
    A2["Output All-to-All (Head->Seq)"]
    subgraph S3["步骤 3: 恢复序列分片 (可接本地输出门 z)"]
        O0["GPU 0: Out[A0..A3], Hv=0..7"]
        O1["GPU 1: Out[A4..A7], Hv=0..7"]
        O2["GPU 2: Out[A8,A9,B0,B1], Hv=0..7"]
        O3["GPU 3: Out[B2..B5], Hv=0..7"]
    end
    I0 & I1 & I2 & I3 --> A1
    A1 --> M0 & M1 & M2 & M3
    M0 & M1 & M2 & M3 --> A2
    A2 --> O0 & O1 & O2 & O3
```

</details>

| 阶段 | GPU 0 持有内容与 Shape | GPU 1 | GPU 2 | GPU 3 | 对 A4/A8/B0/B2 的影响 |
| --- | --- | --- | --- | --- | --- |
| 交换前 | [A0..A3], (4, H_k=4, H_v=8) | [A4..A7], (4, 4, 8) | [A8,A9,B0,B1], (4, 4, 8) | [B2..B5], (4, 4, 8) | 尚未计算，序列仍断开 |
| Input A2A 后 | 完整 [A0..A9, B0..B5], (16, H_k=1, H_v=2) | 完整 16 token, H_k=1, H_v=2..3 | 完整 16 token, H_k=2, H_v=4..5 | 完整 16 token, H_k=3, H_v=6..7 | A4/A8/B2 前驱与 B0 文档边界均在本地，零 halo 通信 |
| 本地 conv+chunk | 全序列本地卷积 + 递推，输出 (16, H_v=2) | 同左 (H_v=2..3) | 同左 (H_v=4..5) | 同左 (H_v=6..7) | 传入全局 cu_seqlens=[0,10,16] 后，B0 自然清零 |
| Output A2A 后 | [A0..A3], (4, H_v=8) | [A4..A7], (4, 8) | [A8,A9,B0,B1], (4, 8) | [B2..B5], (4, 8) | 回到原序列布局，接本地输出门 z 与输出投影 |

这套方案将时间依赖全部留在单卡内部处理，因此不需要状态摘要和卷积边界通信。但它有一条严格的头数整除限制：当 CP 扩大到 8，而 H_k 仍为 4 时（典型如 Qwen3.5 的 H_k = 16 遇到 CP = 32），Ulysses 会失效在 Input All-to-All 之后的头分片步骤，因为 H_k / CP = 4 / 8 无法整除。

一个自然的问题是：**Softmax Attention 的 Ulysses 在 CP > n_kv_heads 时可以通过复制 KV 头继续运行，为什么这 18 个仓库里没有一家给 GDN/KDA 的 Ulysses 做 key head 复制？** 源码事实是：torchtitan、VeOmni、AReaL、ms-swift、unsloth、SkyRL 都对线性 Ulysses 设置了显式头数整除检查，LlamaFactory 虽无独立断言但也会在张量切分时报错。从机制上推断，GDN/KDA 的 key head、value head、短卷积权重和状态矩阵是成组绑定的，复制一个 key head 必须同步协调对应的 value head、卷积通道与状态布局，无法像 Softmax 那样仅对 K/V 做一行 repeat_interleave。

### 2.2 路线 B：状态传递 CP，不搬激活，搬仿射摘要

既然 Ulysses 绕不开头数整除限制，且每张卡都要为完整 S 个 token 保留激活空间，就需要直接解决序列切开后如何续接状态的问题。

在 chunkwise 线性注意力里，一段连续的本地序列不管包含多少个 token，从外部看它对入口状态 $S_{[t]} \in \mathbb{R}^{K\times V}$ 的作用都是一个**仿射映射**（完整推导见前序 KDA 深度文章）：

$$
S_{[t+1]} = M_t S_{[t]} + H_t,\qquad M_t \in \mathbb{R}^{K\times K},\ H_t \in \mathbb{R}^{K\times V}.
$$

这里的 $M_t$ 表示旧状态经过本段后的线性保留与变换（KDA 的逐维衰减门或 GDN 的标量门都已吸收进 $M_t$），$H_t$ 表示本段在零入口状态下新写入的增量。两段连续序列的合成不需要重扫 token，只需要做一次**仿射复合**：

$$
(M_2, H_2) \circ (M_1, H_1) = (M_2 M_1,\ M_2 H_1 + H_2).
$$

#### 用标量退化样例建立直觉

在把公式套回 4 张卡和矩阵之前，先暂时将状态矩阵退化为单个标量、用一组与下文图 05 完全一致的教学整数系数做口算演练（真实 GDN/KDA 的状态 $S \in \mathbb{R}^{K\times V}$ 与摘要 $(M \in \mathbb{R}^{K\times K}, H \in \mathbb{R}^{K\times V})$ 均为矩阵，且衰减门通常会收缩 $M$ 的数值幅度）。

假设 GPU 0（负责 A0..A3）和 GPU 1（负责 A4..A7）各自独立计算出自己的本地摘要：

| GPU | 负责片段 | 本地摘要 | 对应的状态更新规则 |
| --- | --- | --- | --- |
| GPU 0 | A0..A3 | $M_0 = 2,\ H_0 = 3$ | $S' = 2S + 3$ |
| GPU 1 | A4..A7 | $M_1 = 4,\ H_1 = 1$ | $S' = 4S + 1$ |

**第一种计算方式，顺序递推。** 初始状态 $S_0 = 0$，GPU 1 必须等待 GPU 0 算完 $S_1$：

$$
S_1 = 2 \times 0 + 3 = 3, \qquad S_2 = 4 \times 3 + 1 = 13.
$$

**第二种计算方式，并行算摘要再提前合并。** GPU 0 和 GPU 1 同时算出各自摘要 $(2, 3)$ 与 $(4, 1)$，随后按时间顺序合并：

$$
M_{\mathrm{merged}} = 4 \times 2 = 8, \qquad H_{\mathrm{merged}} = 4 \times 3 + 1 = 13.
$$

代入初始状态 $S_0 = 0$：

$$
S_2 = 8 \times 0 + 13 = 13.
$$

两条路径得到完全相同的结果 13。下面用对照图展示两条计算路径的依赖区别：

```mermaid
flowchart LR
    subgraph SEQ["方式一: 顺序递推 (后卡必须等待前卡状态)"]
        A0["初始状态 S0 = 0"] --> A1["GPU 0: 2*0 + 3 = 3"]
        A1 --> A2["GPU 1: 4*3 + 1 = 13"]
    end
    subgraph PAR["方式二: 并行摘要 + 提前合并 (各卡可同时计算)"]
        B0["GPU 0 本地摘要 (M0=2, H0=3)"] --> BM["合并摘要 (M=4*2=8, H=4*3+1=13)"]
        B1["GPU 1 本地摘要 (M1=4, H1=1)"] --> BM
        BS["初始状态 S0 = 0"] --> BR["应用合并摘要: 8*0 + 13 = 13"]
        BM --> BR
    end
```

把这个标量样例推到底，正好能回答读者最容易卡住的五个问题：

1. **为什么传递两个矩阵就够了？** 线性注意力的递推对任意入口状态都是仿射函数，无论本段内部有 4 个还是 4096 个 token，它对入口状态的作用都被斜率 $M$ 和截距 $H$ 唯一确定。
2. **为什么可以提前计算摘要？** $M_t$ 和 $H_t$ 只依赖本段 token 自己的投影和门控参数，不包含任何上游入口状态 $S_{[t]}$。
3. **为什么后面的 GPU 不需要等待前面的 GPU 完成递推？** 因为 $M_t, H_t$ 与上游状态无关，所有卡可以在同一时间并行算出各自的本地摘要，只在合成入口状态这一步交换很小的摘要矩阵。
4. **为什么摘要能够合并，但不能调换顺序？** 仿射复合满足结合律，两段合并后仍然是一个仿射映射。但它**不满足交换律**。反例：如果误把顺序反过来、先算 GPU 1 再算 GPU 0，结果会变成 $2 \times (4 \times 0 + 1) + 3 = 5 \ne 13$，这正是后文第 4 节 zigzag 布局不能直接做状态传递的原因。
5. **为什么只传递最终状态 $H$ 不够？** 反例：如果 GPU 1 丢弃转移因子 $M_1 = 4$、只把零入口增量 $H_1 = 1$ 传出去，后续就无法仅凭 $H_0 = 3$ 和 $H_1 = 1$ 还原 $4 \times 3 + 1 = 13$，直接相加只会得到错误结果 4。

![A 的两段仿射复合得到 13，B 从零开始得到 5](pics/shared/affine.svg)

**图 05**　紫格是段的入口和出口。两段按时间合成得到 13，若先跑 R1 再跑 R0 则得到 5。下半部单独计算 R2 的尾段，另一文档的 13 不进入它。系数是教学假设。 [高清 PNG](pics/shared/affine.png) · [源码依据](pics/readme.md#fig-05)

#### 回到 4 卡 MWE：跨文档边界怎么处理

掌握了这个标量直觉后，再回到包含 Doc A 和 Doc B 的 4 卡 MWE。GPU 2 同时持有 Doc A 的末尾 A8, A9 和 Doc B 的开头 B0, B1，它的处理方式决定了整条流水线会不会发生跨文档污染：

<details>
<summary>展开流程图 · 仿射合成的三个阶段</summary>

```mermaid
flowchart TD
    subgraph P1["阶段 1: 并行计算本地摘要 (FP32) + 取左侧 W-1=2 卷积 halo"]
        L0["GPU 0 [A0..A3]: 算 (M0, H0) for Doc A"]
        L1["GPU 1 [A4..A7]: halo=[A2,A3]; 算 (M1, H1) for Doc A"]
        L2["GPU 2 [A8,A9,B0,B1]: halo=[A6,A7]仅给A8..A9; 尾摘要=(M_B01, H_B01) for Doc B"]
        L3["GPU 3 [B2..B5]: halo=[B0,B1]; 算 (M3, H3) for Doc B"]
    end
    AG["All-Gather 全组 FP32 仿射摘要 hm (shape: [CP, HV, K, V+K] 或 [CP, HV, V+K, K])"]
    subgraph P2["阶段 2: 按文档边界做前缀合成, 得到各卡首段入口态 h0"]
        E0["GPU 0: entry(A0) = 0"]
        E1["GPU 1: entry(A4) = H0"]
        E2["GPU 2: entry(A8) = M1*H0 + H1; entry(B0) = 0 (文档重启)"]
        E3["GPU 3: entry(B2) = H_B01 (只接 Doc B, 绝不接 Doc A)"]
    end
    subgraph P3["阶段 3: 各卡用正确 h0 本地并行完成 chunkwise 输出"]
        O0["GPU 0: Out[A0..A3]"]
        O1["GPU 1: Out[A4..A7]"]
        O2["GPU 2: Out[A8,A9,B0,B1]"]
        O3["GPU 3: Out[B2..B5]"]
    end
    L0 & L1 & L2 & L3 --> AG
    AG --> E0 & E1 & E2 & E3
    E0 --> O0
    E1 --> O1
    E2 --> O2
    E3 --> O3
```

</details>

| 步骤 | GPU 0 [A0..A3] | GPU 1 [A4..A7] | GPU 2 [A8, A9, B0, B1] | GPU 3 [B2..B5] |
| --- | --- | --- | --- | --- |
| 1. 卷积左边界 (W-1=2) | 本地补 [0,0] | 借 GPU 0 末尾 [A2, A3] | 借 GPU 1 末尾 [A6, A7]，仅作用于 A8, A9；B0 处按文档边界重置 | 借 GPU 2 末尾 [B0, B1] |
| 2. 本地第一遍摘要（FP32） | 输出 Doc A 的 (M0, H0) | 输出 Doc A 的 (M1, H1) | 关键分界：跨文档卡只把最后一段 Doc B 的 (M_B01, H_B01) 往后传，并标记段边界 | 输出 Doc B 的 (M3, H3) |
| 3. All-Gather 后前缀合成 | entry(A0) = 0 | entry(A4) = M0·0 + H0 = H0 | entry(A8) = M1·H0 + H1；entry(B0) = 0 | entry(B2) = H_B01（因 GPU 2 内含新文档起点，合成在此截断） |
| 4. 省略本步会错的 token | 全对 | A4..A7 丢失 S(A0..A3) | A8, A9 丢失 S(A0..A7)；若不截断，B0, B1 会被 Doc A 污染 | B2..B5 丢失 S(B0..B1)，或错误继承 Doc A 状态 |

不同框架对摘要拼接的矩阵次序约定略有差异：FLA 将摘要拼为 [HV, K, V+K]（FP32，前 V 列是 H，后 K 列是 M），Attention Gym 则采用 [HV, V+K, K]，两者字节数相同，只是排布转置。反向传播交换同一形状的梯度摘要，前缀合成方向从左向右改为从右向左。

![FLA 横拼 H 和 M，Attention Gym 按转置约定竖拼](pics/shared/summary-axes.svg)

**图 10**　从上图 H 的右上角 3 追到下图第三行第一列。这里只把同一组系数换一个数学约定，并未在框架之间复制缓冲区。FLA 的 state_v_first 不改变 hm 的轴序。 [高清 PNG](pics/shared/summary-axes.png) · [源码依据](pics/readme.md#fig-10)

下面是一段 18 行**等价伪代码**，用于展示上述仿射前缀合成的文档截断逻辑（非某个框架的原样复制）：

```python
# 等价伪代码：FP32 状态摘要 All-Gather 与按文档边界截断的前缀合成
# 假设每张卡本地已产出末段文档摘要 (H_local, M_local) 及布尔标记 crosses_doc_boundary
# crosses_doc_boundary=True 表示本卡含新文档起点，其末尾摘要只服务于后续卡的新文档
all_H, all_M, all_crosses = all_gather_fp32(H_local, M_local, crosses_doc_boundary)

# 为当前 rank 计算入口状态 entry_state（FP32, shape [H_v, K, V]）
entry_state = zeros(H_v, K, V, dtype=float32)
if cp_rank > 0 and first_doc_continues_from_prev_rank:
    # 沿左侧 rank 逆序回溯（或等价地从最近一个新文档起点 rank 正序扫描）
    start = cp_rank - 1
    while start > 0 and not all_crosses[start]:
        start -= 1
    # 从起点 rank 到 cp_rank - 1 依次执行 S <- M * S + H
    for r in range(start, cp_rank):
        entry_state = matmul(all_M[r], entry_state) + all_H[r]
# GPU 2 的 A8..A9 从 start=0 扫到 r=1，得到 M1*H0 + H1
# GPU 3 的 B2..B5 在 start=2 处遇到 all_crosses[2]=True 停住，只扫 r=2，得到 H_{B0..B1}
```

第 3 行拉齐所有 rank 的 (H, M) 摘要和跨文档标记；第 7 到 14 行解释了 GPU 3 为什么不会吃到 Doc A 的状态：回溯在 start = 2（GPU 2 处）遇到 crosses_doc_boundary 为真时停住，随后正序复合只执行 r = 2 这一步，算出的就是干净的 H_B01。实际生产实现（如 FLA 的仿射合并核）用 Triton 在寄存器里做正反向复合，并配合首段掩码表达相同语义。

总结两条路线的分工：**Ulysses 搬激活、不搬状态、没有卷积边界通信，但受头数整除约束；状态传递搬 FP32 仿射映射、将头数与 CP 规模解耦，但引入了摘要 All-Gather 与左侧卷积边界通信。** 接下来算一笔通信与显存账。

---

## 三、一笔可复算的通信与显存账

先明确假设与边界（**公式推导，未做 GPU 实测**）：单个 packed micro-batch 总长 $S$ 个 token，CP 组大小 $P$，无 TP，单层线性注意力前向一次；激活每元素 $b$ 字节（BF16 取 $b = 2$），状态摘要每元素 4 字节（FP32）；设 $H_k = H_v = H$，key/value head 维分别为 $K, V$；忽略输出门与初始状态；反向通信约为前向的镜像倍数，故仅对比前向集合通信量。

- **Ulysses 前向单卡接收字节数**：输入侧每 token 跨 rank 的通道数为 $C_{\mathrm{in}}$，输出侧为 $C_{\mathrm{out}} = H_v V$。以带标量门 a, b 的 GDN 为例，$C_{\mathrm{in}} = 2HK + HV + 2H$（若输出门 z 也进入输入 A2A，$C_{\mathrm{in}}$ 再加 $HV$）。令 $C = C_{\mathrm{in}} + C_{\mathrm{out}}$，输入与输出各做一次 All-to-All，每张卡从其余 $P-1$ 个 peer 各收一块 $(S/P)\times(C/P)$，单卡收到量为：

$$
B_{\mathrm{ulysses}} = b \cdot \frac{(P-1) S C}{P^2}.
$$

把 $P$ 张卡加总，全组总发送量约为 $b S C (P-1)/P$，即 $O(S)$，随 $P$ 增大趋近常数 $bSC$；单卡收到量随 $P$ 按 $1/P$ 下降。

- **状态传递前向单卡接收字节数**：走 All-Gather 时，每卡产出 $[H_v, K, V+K]$ 的 FP32 摘要并收取 $P-1$ 份，外加宽为 $W$、通道数 $D_{\mathrm{conv}} = 2HK + HV$ 的卷积 halo（FLA 的 CP 卷积要求全组参与 All-Gather，即使仅前驱 rank 的末尾有用）：

$$
B_{\mathrm{state}} = 4(P-1)H_v K(V+K), \qquad B_{\mathrm{conv}} = b(P-1)(W-1)D_{\mathrm{conv}}.
$$

**核心差异在于 $B_{\mathrm{state}}$ 与序列长度 $S$ 无关，却随 $P-1$ 线性增长。** 令 $B_{\mathrm{ulysses}} = B_{\mathrm{state}}$，解出固定 $P$ 时的序列交叉点 $S^*$ 与固定 $S$ 时的并行度交叉点 $P^*$：

$$
S^{*} = \frac{4P^2 H_v K (V+K)}{b C}, \qquad P^{*} = \sqrt{\frac{S b C}{4 H_v K (V+K)}}.
$$

代入一组贴近真实训练的数值验算（$H=32, K=V=128, W=4$，BF16 $b=2$，不含输出门 z 时 $C_{\mathrm{in}}=12352, C_{\mathrm{out}}=4096, C=16448$）：

![P 为 8 时摘要固定 28 MiB，激活在约 8160 token 处追平](pics/shared/bytes.svg)

**图 08**　BF16，32 头，K=V=128，输入加输出 C=16448，摘要用 FP32。条长从同一零点起算。若计入 W=4、12288 通道的全组 halo，紫条还要加约 0.49 MiB。 [高清 PNG](pics/shared/bytes.png) · [源码依据](pics/readme.md#fig-08)

| 场景假设（单层前向推导，未实测） | Ulysses 单卡收到量 | 状态摘要单卡收到量 | 卷积 halo (All-Gather) | 谁更省通信 / 关键结论 |
| --- | --- | --- | --- | --- |
| $S=32768, P=8$ | **112.4 MiB** | **28.0 MiB** | 0.49 MiB | 状态传递约为 Ulysses 的 1/4（单份摘要 4 MiB，缓冲 32 MiB） |
| $S \approx 8{,}160, P=8$（交叉点 $S^*$） | 28.0 MiB | 28.0 MiB | 0.49 MiB | 两条路线持平；低于 4K 时 Ulysses 更省 |
| $S=32768, P=16$（交叉点 $P^* \approx 16.0$） | 60.2 MiB | 60.0 MiB | 1.05 MiB | $P$ 变大摊薄了 Ulysses、推高了 All-Gather 摘要，双方再次打平 |
| $S=32768, P=64$（H=32 < CP=64） | 不可运行（除不尽） | **252.0 MiB** | 4.4 MiB | 可突破头数限制，但单卡需接收 63 份摘要，接收量从 28 MiB 增至 252 MiB |

显存账同样存在一个容易忽略的反差。按激活总量算，两条路线在简单等分下都约为 $bSC/P$：Ulysses 是全序列乘头分片，状态传递是序列分片乘全头。但状态传递额外包含两项开销：一是 All-Gather 后保留 $P$ 份摘要的缓冲（上例 $P=8$ 时为 32 MiB）；二是**每张卡在 chunk 内核里依然看到全部 $H_v$ 个头与完整的 $K\times V$ 状态数组**。按头数线性增长的工作区无法靠增大 CP 继续压缩，只能依赖 TP 或 head chunking。

因此，「状态传递一定比 Ulysses 省通信」只在长 $S$ 且 $P$ 不过大的区间成立；它真正的结构性优势是通信量与 $S$ 解耦，并且不受 head 整除约束。

---

## 四、混合架构的布局冲突：为什么 Zigzag 和状态传递冲突

前两节分析的是单层线性注意力。一旦进入混合架构模型（如 Qwen3.5、Kimi Linear 交替堆叠 Full Attention 和 GDN/KDA），问题就从「选哪条路线」变成「怎么安排 token 布局」。

把 S = 16、CP = 4 的 MWE 按因果 Full Attention 常用的 **zigzag / head-tail 布局**（切成 8 个长度 2 的半块，首尾对称配对给每张卡）摆开，冲突如下表所示：

![整行镜像切分后 B0 到 B5 的因果顺序是 R2、R1、R0](pics/shared/head-tail.svg)

**图 06**　上面每行是存储顺序，下面三组是文档 B 的时间顺序。R3 的两块刚好相邻，R0 的两块隔了 12 个位置。底部箭头只表示依赖。 [高清 PNG](pics/shared/head-tail.png) · [源码依据](pics/readme.md#fig-06)

| GPU | Zigzag / Head-Tail 布局（Full Attention 偏好） | 为何因果 Full Attention 偏好它 | 为何线性状态传递无法直接消费它 |
| --- | --- | --- | --- |
| GPU 0 | [A0, A1] + [B4, B5] | 最早块与最晚块互补，单文档 34 对，当前双文档 14 对 | 同时持有 Doc A 开头和 Doc B 结尾，rank 0 的尾摘要不是 GPU 1 的前驱 |
| GPU 1 | [A2, A3] + [B2, B3] | 次早块配次晚块，双文档仍为 14 对 | 两段半块分属两篇文档，中间缺失 A4..A9 与 B0..B1 |
| GPU 2 | [A4, A5] + [B0, B1] | 中间块配对，双文档 14 对，B0 只能看自身 | B0, B1 在 GPU 2，后续 B2, B3 却在 GPU 1，因果方向逆序 |
| GPU 3 | [A6, A7] + [A8, A9] | Doc A 后两块合计 34 对 | 前驱 A4, A5 与后续 B0, B1 都在 GPU 2，无法按 rank 序复合 |

把同一组位置分别当作一篇和两篇文档，可以直观看到每张卡的可见配对数：

![镜像分片下单文档每卡 34 对，双文档分别为 14、14、14、34 对](pics/shared/causal-pairs.svg)

**图 07**　给每个 Q 数同文档且不晚于它的 K，按整行镜像分片加总。R0 的 1+2+5+6=14，R3 的 7+8+9+10=34。计数含对角，不能据此推算 kernel 用时。 [高清 PNG](pics/shared/causal-pairs.png) · [源码依据](pics/readme.md#fig-07)

全局镜像可以拉平单文档的可见配对数，但对 packed 输入需要重新计算，且按 rank 顺序复合的状态传递无法直接消费这种布局。各框架在源码里采用了四类化解方式：

<details>
<summary>展开流程图 · 混合布局的四种处理方式</summary>

```mermaid
flowchart LR
    subgraph Input["混合模型入口: 多数为 Zigzag 布局"]
        Z["GPU 0:[A0,A1|B4,B5] ... GPU 3:[A6,A7|A8,A9]"]
    end
    subgraph R1["路线 1: 层内置换恢复 (Ulysses / 自定义重排)"]
        A1["A2A 后用 perm/undo 还原因果序 -> 算完 redo 回 zigzag"]
        D1["代表: torchtitan 线性 Ulysses, AReaL, miles, pith-train"]
    end
    subgraph R2["路线 2: 模块边界可微转换"]
        A2["entering mixer: zigzag <-> contiguous; return: 逆转换"]
        D2["代表: Megatron-LM layout.py / module.py"]
    end
    subgraph R3["路线 3: 数据管线强制 contiguous"]
        A3["放弃 Full Attn 的 zigzag, 入口即连续切分"]
        D3["代表: slime --allgather-cp, miles --allgather-cp"]
    end
    subgraph R4["路线 4: 层内全序列 all-gather 回退"]
        A4["发现无 contiguous 元数据时, 拉齐全序列排序后再算"]
        D4["代表: Automodel DualChunkSwap 回退 (显存按 P 放大)"]
    end
    Z --> R1
    Z --> R2
    Z --> R3
    Z --> R4
```

</details>

| 化解路线 | 代表实现 | 额外代价 | 适用场景 |
| --- | --- | --- | --- |
| 层内置换恢复 | torchtitan 线性 Ulysses、AReaL、miles 非 `--allgather-cp`、pith-train | 每层额外的索引重排与全局文档边界元数据 | 已有 zigzag 数据管线，不想改动 Full Attention 路径 |
| 模块边界可微转换 | Megatron-LM | 布局不同的层边界各多两次可微 A2A；仅限训练、隐式 mask、无 cross-attention，且 THD 转换与 CUDA graph 互斥 | 大型预训练底座，希望布局契约显式化并可校验 |
| 数据管线强制 contiguous | slime `--allgather-cp`、miles `--allgather-cp` | Full Attention 失去 zigzag 负载均衡，换取线性层零转换 | 线性层占比较高，或 RL 接入不想改层内重排 |
| 层内全序列 gather 回退 | Automodel DualChunkSwap（无 blockdiag_cp 时） | 显存与通信按 $P$ 放大（每卡持完整序列） | 仅作缺少连续布局元数据时的安全兜底 |

混合模型的 CP 不只是「选 Ulysses 还是状态传递」，更是「决定在哪个边界为布局转换支付成本」。

---

## 五、框架全景总览

下面两张总览表把本专题覆盖的框架按功能角色放在同一个坐标系里。阅读时需区分三个边界：「仓库有 CP」不等于「线性注意力有 CP」；「有 Ulysses 注意力」不等于「有 Ulysses 线性注意力」；名称含 cp 也不等于跨卡分布式 CP（单卡 intra-card 分段是典型反例）。

### 5.1 支持分布式线性注意力 CP 的框架

下表涵盖本专题中具备跨卡分布式线性注意力 CP 实现（或透传入口）的 16 个框架，机制与约束均锚定到文末附录的固定 40 位 commit。

| 项目 | 线性注意力 CP 机制 | 支持算子族 | head 约束与 CP > H_k | 布局处理 | 主要内核与边界 | 深入阅读 |
| --- | --- | --- | --- | --- | --- | --- |
| torchtitan | Ulysses 与 Attention Gym 状态传递双路径 | GDN、KDA | Ulysses 线性路径要求 TP×CP 整除 head，无 KV 头复制；状态传递不切头，独有头分块 | contiguous；线性 Ulysses 可用 head-tail 置换，PTRR 被拒 | 外部 Attention Gym（v0.0.21）；状态传递走外部 CP 内核 | [torchtitan.md](./frameworks/torchtitan.md) |
| Megatron-LM | headwise（Ulysses 式 A2A）与 chunkwise（状态摘要 + conv halo） | GDN、KDA、GDP（双模式）；GDN2、Mamba-2（仅 headwise） | headwise 要求 head 整除；chunkwise 不切头；GDP/Mamba 另有 group 复制 | headwise 声明 zigzag，chunkwise 声明 contiguous；模块边界转换 | FLA、cuDNN Frontend、Transformer Engine、Megatron 自有 GDP summary | [megatron-lm.md](./frameworks/megatron-lm.md) |
| Megatron-Bridge | 透传 Megatron-Core 配置；Kimi K3 的 KDA 禁止 CP>1 | Qwen3.5、Kimi K3 等 | 取决于底层；Kimi K3 在模型装配层整体拒绝 | 取决于底层 | 取决于底层 | [megatron-lm.md](./frameworks/megatron-lm.md) |
| flash-linear-attention | 算子级 KCP，只做状态传递 | GDN、KDA、DPLR、RWKV-7 | 不限 head 数，要求总 token 能被 P 整除且不少于 P；GVA 仍有 HV % H 约束 | 只接受 contiguous，调用方负责切分与重排 | Triton；FlashQLA/FlashKDA 拒绝跨卡 CP；intracard_cp 是单卡伪 CP | [flash-linear-attention.md](./frameworks/flash-linear-attention.md) |
| VeOmni | 纯 Ulysses；CP 白名单覆盖 DeepSeek-V4（deepseek_v41_vision 除外）与 Qwen4 系列，本表五套里只有 Qwen4-Exp 开放 | Qwen3.5/MoE、Qwen4-Exp 的 GDN；Kimi K3、GLM-5.3 的 KDA | head 数必须被 Ulysses 大小整除；无 CP>H 回退；Qwen3.5/MoE/Kimi/GLM 的 CP 会在建模型时被拒绝 | 序列分片交换为全序列头分片；conv 无边界通信 | FLA、VeOmni 自有 ops、AscendC | [veomni.md](./frameworks/veomni.md) |
| Automodel | 状态传递为主：GDN 走 FLA KCP，Nemotron GDP 走 cuDNN summary；Mamba-2 走 Ulysses | GDN、KDA、GDP、Mamba-2 | 状态传递不切头；Mamba-2 要求 head 整除并可复制 group；无 head chunking | blockdiag contiguous 路径，否则 DualChunkSwap 全序列 all-gather 回退 | FLA、cuDNN Frontend | [automodel.md](./frameworks/automodel.md) |
| verl | 全注意力与 Ulysses SP 混合，Qwen3.5 GDN 走 FLA KCP | Qwen3.5/Qwen3.5-MoE 的 GDN | 全注意力 Ulysses 要求 head 整除；GDN 状态传递不切头 | packed 序列连续分片；conv 用前缀交换 | FLA 通信原语 + CUDA causal_conv1d_fn | [verl.md](./frameworks/verl.md) |
| AReaL | Ulysses（Megatron-Core 风格 A2A） | KDA、Lightning Attention | head 数必须被 CP 整除；无 head chunking | 始终 zigzag，A2A 后用缓存 undo/redo | Megatron-Core A2A 与 FLA chunk 内核；FSDP 只支持 softmax Ulysses | [areal.md](./frameworks/areal.md) |
| slime | 三条路线：GLM-5.3 KDA 走 FLA KCP；Qwen3.5/Qwen3-Next 默认整序列复制；megatron 透传 Megatron-Core | KDA、GDN | GLM 路线要求 TP=1；默认 Qwen 复制路径不构成真 CP | `--allgather-cp` 强制连续切分 | FLA、Megatron-Core | [slime-and-ms-swift.md](./frameworks/slime-and-ms-swift.md) |
| ms-swift | HF GDN Ulysses monkeypatch | Qwen3_5*、Qwen4* 的 GDN（直接 Qwen4Exp/Qwen4Moe loader 仅 FSDP2 分支装 patch；Jev/MiniCPM 类级 patch 另算）；无 KDA | head 必须被 sp_world_size 整除；rp_world_size>1 直接报错 | 5 路独立 All-to-All；输出门 z 留本地 | transformers + FlashAttention 路径 | [slime-and-ms-swift.md](./frameworks/slime-and-ms-swift.md) |
| unsloth | 单次打包 A2A 的 Ulysses | GDN、KDA、MiniMax Lightning | head 数必须被 CP 整除；无 head 复制 | contiguous 序列分片，一次交换到全序列头分片 | FLA/模型自带扫描内核 | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| pith-train | GDN 状态传递（SM90 CuTe / SM100 TIRx）；softmax 全注意力另有 head exchange | Qwen3.5 GDN | 状态传递不切 head；head exchange 要求可整除 | ring 的 zigzag 先重排为 contiguous；另有 zigzag ↔ contiguous 自定义算子 | CuTe、TIRx、FP32 状态摘要 | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| SkyRL | 复用 Megatron-Core A2A 的 Ulysses KDA | KDA | head 数和 TP-local head 数要能被 CP 整除 | Megatron headwise 的 zigzag/布局约束 | FLA chunk_kda | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| LlamaFactory | 6 路 SeqAllToAll4D 的 Ulysses GDN | GDN | head 数按实现需可整除，GDN 侧无独立断言 | 序列分片；输出门 z 也进通信 | FLA chunk_gated_delta_rule | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| prime-rl | Mamba-2 走 Ulysses，Qwen3.5 GDN 走 FLA 状态传递 | Mamba-2、Qwen3.5 GDN | Mamba-2 要求 head 整除；GDN 不切 head | Mamba-2 交换后全序列；GDN 用 FLA 连续分片 | Mamba SSD、FLA GDN | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| miles | Megatron zigzag 上再接 FLA KCP 状态传递 | GDN、Kimi K3 KDA（GLM-5.3 的 .kda 未接通） | 不切 head；CP 只允许 FLA 后端 | 先重排为连续分片再建 FLA context；`--allgather-cp` 时无需重排 | FLA、可选 FlashQLA（CP 下被拒） | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |

### 5.2 外部委托、单卡分段与阴性对照

| 项目 | 线性注意力 CP 机制 | 支持算子族 | head 约束与 CP > H_k | 布局处理 | 主要内核与边界 | 深入阅读 |
| --- | --- | --- | --- | --- | --- | --- |
| axolotl | 仓库内无实现，插件委托外部 axolotl-ringmaster（import 名 ringmaster） | 由 ringmaster 决定（含 recurrent/KDA mixer 适配） | 由外部包决定 | 由外部包决定 | 无本地内核 | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| FlashQLA | 审计基线 ae953932 为单卡 intra-card auto_cp（上游主线已重构出 chunk/cp/ 跨卡 CP） | GDN | 非分布式 CP，无 rank/collective | 卡内子序列分段 | TileLang SM90 | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| DeepSpeed / RL-Kernel / KDFlow / Liger-Kernel | 无线性注意力 CP | 无 | 不适用 | 不适用 | 有 softmax CP 或 kernel 基础设施，未接到线性递推 | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |

---

## 六、七个正交工程分岔：各框架的设计取舍

把不同仓库的实现放在同一张设计桌上，它们的分歧集中在七个正交维度。正文保留机制、因果与代价，具体的内部类名和配置字段集中列在附录 A.3 的速查表以及各框架分篇中。

### 6.1 机制路线：五种同名不同物的「CP」

| 路线 | 核心机制 | 代表项目 | 主要代价或误读风险 |
| --- | --- | --- | --- |
| 纯 Ulysses | 序列分片与 head 分片 All-to-All 互转 | VeOmni、AReaL、ms-swift、unsloth、LlamaFactory、SkyRL | head 整除；每卡持全序列；通信 $O(S)$ |
| 纯状态传递 | 连续序列分片 + FP32 仿射摘要前缀合成 | FLA、pith-train GDN、miles、Automodel 线性层、verl GDN、slime GLM、prime-rl Qwen3.5 GDN | 摘要 All-Gather 随 $P$ 与 head 增长；需处理卷积 halo |
| 双模式并存 | 同层提供两套实现，或跨层类型各用一套 | torchtitan、Megatron-LM、Automodel（Mamba-2）、verl（Full Attn + GDN）、prime-rl | 两套配置、两种布局、两套校验约束 |
| 整序列复制回退 | 每卡 All-Gather 出完整序列后重算整层 | slime 默认 Qwen3.5/Qwen3-Next | 计算与显存按 $P$ 放大，不构成真 CP |
| 单卡分段伪 CP | 单卡内切子序列提高 SM 利用率 | FlashQLA（ae953932）、FLA intracard_cp | 无进程组、无跨卡 collective，不应归入分布式 CP |

需要特别区分两种容易被误判为分布式 CP 的实现。第一种是 slime 的默认 Qwen3.5/Qwen3-Next 路径，它虽然接受 CP > 1，但每张卡算的是同一整条序列，只有切换到 native Megatron 模式（Qwen3.5）或走 GLM-5.3 的 FLA KCP 路径才是真 CP（Qwen3-Next 没有 native 分支）。第二种是单卡分段路径（如本次基线的 FlashQLA auto_cp 与 FLA intracard_cp），它们没有跨卡通信，仅用于提升单卡 SM 利用率。另外，Automodel 的 DualChunkSwap 回退在线性层内依然做状态传递，只是先 All-Gather 全序列并按位置排序，属于用显存兜底布局而非复制计算。

### 6.2 Ulysses 通信打包与门控载荷：集体次数与跨卡字节数

选定 Ulysses 后，总字节数由通道数 $C$ 决定，集合通信的发起次数与对齐方式则由打包策略决定：

![VeOmni 单包和 ms-swift 五包均留 z，LlamaFactory 六路连 z 一起发](pics/shared/packets.svg)

**图 23**　只计图示 GDN 投影和输出的换轴，忽略位置元数据。图只画逻辑字段，单格字节数不同。VeOmni 取 Qwen 的同 dtype 分支，混合 dtype 走分路。 [高清 PNG](pics/shared/packets.png) · [源码依据](pics/readme.md#fig-23)

| 打包策略 | 代表实现 | 输入侧 A2A 次数 | 关键取舍 |
| --- | --- | --- | --- |
| 单次融合包 | torchtitan KDA（5 项合一）、VeOmni Qwen GDN（512B 对齐）、unsloth GDN/KDA、VeOmni Kimi K3（2D 单包） | 1 | 减少 collective 启动与调度开销；要求 dtype/shape 兼容，反向需要拆包 |
| head-section 预重排 | Megatron GDN | 1 | 先按分段置换 head 维再发一次不分区 A2A，等价于分路交换；省次数但可读性差，THD/SBHD 需额外置换 |
| 按投影/按节分路 | torchtitan GDN（2 包）、Megatron KDA、AReaL、ms-swift（5 路）、LlamaFactory（6 路含 z）、Megatron GDP/Mamba-2、Automodel Mamba-2 | 2 到 6 | 支持独立 dtype 与 head 排列，但集合同步次数成倍增加 |
| 输出门留本地 | VeOmni Qwen/Kimi/GLM、ms-swift、verl、AReaL、unsloth | 随上 | 只跨卡搬递推门（decay/beta），输出门留在序列分片侧 |

递推门（KDA 逐 key 维 g 或 GDN 标量 a）参与状态更新，在头分片计算时必须跨卡。输出门（z / g_post）只作用于输出归一化之后，可以等 Output A2A 回到序列分片再算。按第 3 节 H=32, V=128 的数值算，若把输出门 4096 个通道放进输入侧 A2A，输入通道数会从 12352 增至 16448（单卡输入接收量增加约 33%），整层前向总通道数从 16448 增至 20544（增加约 24.9%）。Megatron KDA 在两阶段门控路径下因为先做 gated norm 再做输出 A2A，以及 LlamaFactory 将 z 纳入六路之一，都是「先 norm 再 A2A」与「先 A2A 再 norm」的取舍。VeOmni 则对每个 peer packet 按 512 字节对齐补齐并在 A2A 后去掉 padding（不进入序列）；由于源码没有实测带宽数据，这里只记录为尾包对齐设计。

### 6.3 序列布局与混合架构衔接：把转换放在哪个边界

第 4 节给出了四类路线的全局对比，各框架在元数据边界上的具体做法如下：

- **torchtitan**：Full Attention Ulysses 拒绝置换输入，线性 Ulysses 子类专门放行，在层内元数据里保存 head-tail 的正逆置换，交换后先还原因果序再计算、输出前映回；状态传递将每卡 fragment 上限设为 1 槽（contiguous）或 2 槽（head-tail），配置校验拒绝 PTRR。
- **Megatron-LM**：把布局写成模块契约。线性层按模式声明目标布局（headwise 为 zigzag，chunkwise 为 contiguous），模块边界在进入与离开时执行可微转换（THD 要求双布局 metadata）；但仅限训练、隐式 mask、无 cross-attention，且 THD 转换与 CUDA graph 互斥。
- **AReaL 与 miles**：AReaL 假定输入始终 zigzag，把撤销/重排索引缓存在 cu_seqlens 对象上复用（代价是 packed 总长须被 2×TP×CP 整除）；miles 在 Megatron zigzag 上先重排成连续分片再建 FLA context，开启 `--allgather-cp` 则省掉重排。
- **Automodel 与 slime**：Automodel 有连续布局状态时直接走 FLA KCP，否则退回 DualChunkSwap 全序列 All-Gather 排序；slime 的 `--allgather-cp` 直接在数据管线入口拉齐后连续切片。

### 6.4 短卷积 conv1d 的跨卡补齐：All-Gather 还是单跳 P2P

Ulysses 下每卡持有完整序列，短卷积没有边界通信；状态传递必须给非首卡补齐左侧 W - 1 个历史 token（MWE 中为 2 个）。源码里存在五种做法：

| 做法 | 代表实现 | 通信模式 | 每层代价（相对 P） | 关键边界 |
| --- | --- | --- | --- | --- |
| 无边界通信 | 各家 Ulysses、Megatron headwise、prime-rl Mamba-2 | 0 | 0 | 依赖全序列头分片 |
| 全组 All-Gather halo | FLA（Megatron chunkwise、Automodel、verl cp_context） | 内部 All-Gather 各卡尾部 | $b(P-1)(W-1)D$ | 首卡也必须参与以保集合顺序；有效长度只决定清零范围 |
| 前缀拼接 + CUDA conv | verl 前缀交换 | 复用 FLA All-Gather 原语取前驱尾部，拼到输入前运行 CUDA 卷积，输出再裁掉 | 同 All-Gather + 临时前缀显存 | 用扩展后的文档索引把前缀标为首段；本地 token 少于 W-1 会丢历史 |
| 单跳 P2P / 分裂 All-to-All | pith-train、Megatron GDP chunkwise | 仅发给后继 rank、收自前驱 rank | $b(W-1)D$（不随 P 增长） | Megatron GDP 用全局文档索引生成掩码，显式守住文档边界 |
| 左 halo + cuDNN summary | Automodel Nemotron GDP | 展开后只取前驱 rank 那一段 | 同 All-Gather 级 | rank 0 保留空 slice 保证反向集合通信对称 |

一个容易产生估算偏差的命名细节是：**FLA 卷积通信函数的名字虽然像点对点 send/recv，底层实现其实是全组 All-Gather。** 在大 $P$ 集群上估算边界开销时，应按 $P-1$ 计算，而不是按单跳计算。

### 6.5 头数约束与 CP > H_k：状态传递解耦头数

各框架的头数策略可分为四类：

- **Softmax Ulysses 的 KV 头复制**（torchtitan 普通 Ulysses、verl/AReaL 普通 Ulysses）：在 (TP×CP) 能整除 KV 头数时通过复制补头。
- **GDN/KDA Ulysses 的严格整除**（torchtitan 线性 Ulysses、Megatron headwise、VeOmni、AReaL、ms-swift、unsloth、SkyRL、LlamaFactory）：均无 key head 复制，CP 超过 H_k 即报错（LlamaFactory 无独立断言，在运行时张量切分处报错）。
- **Mamba-2 / GDP 的 group 复制**（Megatron 与 Automodel 的 Mamba CP、Megatron GDP）：当 group 数小于 CP 时复制 B/C 状态组，但这不改变注意力头数必须被 CP 整除的限制。
- **状态传递解耦头数**（FLA KCP、Megatron chunkwise、Automodel、verl、miles、slime GLM）：FLA 分片入口只要求总长整除组大小且每卡至少 1 个 token（卷积仍需前驱提供完整历史，部分框架另有额外限制），代价是第 3 节算过的 $O(P)$ FP32 摘要 All-Gather。

### 6.6 显存与数值精度控制：先回答两个关键问题

状态传递绕开了头数限制，但留下了头级工作区、FP32 摘要缓冲以及长链递推的数值稳定性问题。在看各框架的具体开关之前，先回答两个读者最容易产生误解的问题：

1. **状态以 FP32 存储，是否意味着矩阵乘法也一定使用完整 FP32 精度？** 不是。存储与通信采用 FP32 是为了避免低精度截断破坏状态动态范围，但在支持 TF32 的 NVIDIA GPU 上，Triton 的矩阵乘法默认会对 FP32 输入启用 TF32（尾数仅 10 位）以换取 Tensor Core 吞吐。只有显式开启更高精度选项，仿射链点积才会切换为 TF32x3（三次 TF32 模拟高精度）或 IEEE FP32。
2. **不同计算精度会怎样影响递推结果与运行效率？** 跨多张 GPU 做仿射复合时，每一跳的舍入误差会沿矩阵连乘累积。TF32 计算更快，但在超长链条或敏感门控下误差漂移可能更明显；TF32x3 以额外的矩阵乘指令换取更高的累积精度。同时，如果混合精度框架把衰减门控参数统一降到 BF16，指数衰减率本身就会先于矩阵乘失去精度。

带着这两个判断再看各框架的**显存与精度控制手段**，分工就很清楚：

**显存控制方面**，torchtitan 是目前唯一为线性注意力 CP 实现头分块（head chunking）的框架。它把每卡本地的 key head 连续切成 c 段串行调用 CP 内核，使单次工作区降为 1/c；但因为切分发生在外层而非 Attention Gym 内部，每段会各自触发一次摘要交换（源码已标注 TODO），所以它只降低峰值工作区，不减少通信次数。Megatron-LM 提供选择性重算，可只重算归一化、门控与 A2A，或重算含输出投影的整层前向，开启后会自动关闭两阶段注意力路径；此外，chunkwise 模式下还存在 CUDA graph、卷积填充对齐、预门控融合与 MoE 通信重叠等独立互斥约束。

**数值精度与正确性保护方面**，FLA 的状态摘要与入口状态全程使用 FP32 存储和通信，但仿射链矩阵乘默认按硬件走 TF32（不支持 TF32 的设备静默使用 IEEE）；显式开启高精度选项才切换为 TF32x3，仅在显式开启且硬件不支持 TF32 时发出告警并回退 IEEE。FLA 还会通过只保存首段序列降低反向保存开销。Automodel 则做了三层防护：一是把衰减门控参数拆进独立子模块并默认保留 FP32，防止被父模块批量降精度；二是在部分路径克隆文档边界张量，强制让按对象身份命名的缓存冷启动，避免跨 microbatch 或重算复用旧元数据（属于正确性补丁）；三是针对 Kimi K3 把文档内被 mask 的 token 稳排到行尾以防切碎分段，并用训练专用卷积绕开单 token 文档误走推理更新路径的问题。

以上手段对应的具体内部字段名、环境变量与边界约束，统一收拢在文末附录 A.3。

### 6.7 算子内核后端与生态边界：留意静默回退

同一套数学送进不同算子后端，CP 的实际支持度并不等价：

- **FLA 后端派发的静默回退（最容易被忽略）**：按优先级检查后端时，FlashQLA/FlashKDA 的校验函数见到 CP 上下文会返回拒绝，只记录一条 INFO 日志便静默退回默认 Triton 实现；预条件化变体则直接抛错拒绝。
- **Attention Gym 外部边界**：torchtitan 通过版本锁定与懒加载占位接入外部 Attention Gym 包，状态传递内核与摘要组合属于外部依赖，torchtitan 本身负责路由、元数据、校验与头分块。
- **cuDNN Frontend 与 CuTe/TIRx**：Megatron GDP chunkwise 抽象了统一的 CP 后端接口（可在 FLA 打包摘要与 cuDNN 双张量摘要之间切换）；Automodel Nemotron GDP 依赖 cuDNN 的状态摘要自定义算子或 torch 循环（选择 FLA 后端会在 CP 下因缺少 token-split 报错）；pith-train 在 SM90 CuTe 与 SM100 TIRx 上实现自研状态传递和点对点卷积边界，硬件不匹配时直接拒绝。
- **区分内核优化与 CP 编排**：Megatron 的 Transformer Engine 后端只替换递推算子，CP 仍由外层 A2A 驱动。VeOmni 的 AscendC 分头阈值 48 则是单卡训练规避超过 92 头出现非有限数值的安全余量，与分布式 CP 无关。

---

## 七、工程选型决策树、生态空白与可迁移思想

### 7.1 三种真实工程场景怎么选

下面是一棵选型参考树。头数决定能否等分，超过交叉点仅说明该模型配置下的激活字节数更多，最终性能仍需在目标栈上实测：

<details>
<summary>展开流程图 · 配置与后端的选型分支</summary>

```mermaid
flowchart TD
    Start["准备为含 GDN/KDA 的模型开启 CP"] --> Q1{"本地头数不能等分，或 S 超过字节交叉点？"}
    Q1 -->|"是 (区分硬约束与字节估算)"| State["优先评估状态传递 CP"]
    State --> S_env{"训练栈是什么?"}
    S_env -->|"Megatron-LM"| S_M["chunkwise: 切回 FLA backend, 关融合与卷积填充对齐, 接受层边界转换"]
    S_env -->|"torchtitan"| S_T["使用外部状态 CP; 工作区紧张时开头分块 (注意摘要交换次数成倍增加)"]
    S_env -->|"HF/FSDP 或 RL"| S_H["Automodel blockdiag / verl Qwen3.5 GDN / miles FLA KCP (避开全序列回退与复制路径)"]

    Q1 -->|"否 (中等 CP 4..8 且 H_k 可被 TP*CP 整除)"| Q2{"全注意力是否已是 zigzag 且需卷积零边界?"}
    Q2 -->|"是"| Uly["选 Ulysses (torchtitan / AReaL / VeOmni 白名单 / ms-swift GDN / unsloth)"]
    Q2 -->|"否 (或文档极碎 / 线性层占比高)"| State

    Uly --> Check["上线前排查: slime 复制回退 / FLA 静默回退 / KDA 漏 patch / Archon 仅 warning"]
    State --> Check
```

</details>

在 RL 后训练接入时，建议逐项排查「接受 CP 参数但不构成真线性 CP」的路径：slime 默认 Qwen3.5/Qwen3-Next（整序列复制）、FLA 启用 FlashQLA/FlashKDA（CP 下静默回退 Triton）、Automodel 缺少连续布局状态（DualChunkSwap 全序列 All-Gather）、AReaL Archon Qwen3.5（只记录 warning 并忽略 CP）、ms-swift（无 KDA、直接 Qwen4Exp/Qwen4Moe loader 仅 FSDP2 分支装 patch、rp_world_size > 1 直接报错）、unsloth（KDA/Lightning 不支持 packed varlen）、Megatron-Bridge Kimi K3（装配层禁止 CP > 1）、miles（GLM-5.3 的 .kda 未进入 .linear_attn 扫描）。

### 7.2 当前生态的七处明显空白

以下判断基于本次审计的固定 commit 静态证据（已实现与未出现属**源码事实**，工程优先级排序属**作者个人判断**）：

1. **只有 torchtitan 实现了线性注意力 CP 的头分块**，且各分块尚不能共享一次状态交换，调大分块数会将摘要交换次数同步放大。
2. **GDN/KDA 的 Ulysses 全线不支持 CP > H_k**，目前还没有实现将 Softmax 的 KV 复制方案适配到线性注意力的「卷积 + 键值 + 状态」绑定结构。
3. **状态摘要通信全部停留在 O(P) 的 All-Gather**，大 P（例如 CP = 64）场景下树形前缀合成在 18 个仓库里尚未出现。
4. **混合架构的布局转换缺少统一代价模型**，工程上只能逐个读取框架源码来判断额外多了几次 All-Gather 或重排。
5. **RL 后训练的 KDA 覆盖不完整**，选型前必须核对目标模型的具体层名是否真的被 patch 覆盖（例如 slime 的 GLM-5.3 KDA 在 CP > 1 时同时要求 `--allgather-cp` 与 TP=1，miles 的 GLM-5.3 只有 self.kda 未被扫描到）。
6. **跨卡分布式 CP 与单卡 intra-card CP 命名混用**（如 FlashQLA ae953932 的 auto_cp 与 FLA intracard_cp），容易在选型时产生误解。
7. **FP32 摘要、默认 TF32 点积与 TF32x3 缺少跨框架数值对标协议**；本文未做 GPU 数值实验，只记录哪些位置固定了 FP32。

### 7.3 可迁移的四条分布式系统设计原则

抛开 GDN/KDA 这些具体算子，这次横向调研有四条思路可以迁移到其他带串行依赖的分布式系统：

1. **把串行状态传递改写为满足结合律的摘要复合**：仿射映射 $(M_t, H_t)$ 让长链条退化为可并行计算摘要再做前缀扫描的问题，通信形状与序列长度 $S$ 解耦才是扩展超长上下文的根本杠杆。
2. **在混合工作负载里先显式化布局契约，再做局部算子优化**：Full Attention 偏好 zigzag，线性递推要求 contiguous，不能依赖隐式布局假设。把布局写成模块级契约并配双布局校验，能在建图阶段就拦住顺序错误。
3. **把通信次数、跨卡字节数和峰值工作区拆成三本独立账**：融合打包和对齐优化发起次数与尾包对齐，输出门留本地节省字节数，头分块压缩峰值工作区却可能增加交换次数。三者互相独立，调优时不能混淆。
4. **防住静默降级比优化吞吐更优先**：无论后端派发悄悄退回默认实现、复制路径冒充 CP，还是对象身份缓存跨 microbatch 误命中，最难排查的分布式故障往往不会直接报错，而是安静地沿错误路径继续训练。

---

## 附录：源码基线与参考索引

### A.1 审计边界声明

本文为**静态源码审计与教学重构**，未运行 GPU 训练、未编译内核、未执行吞吐或显存实测。文中的通信量与显存数字均为基于明确假设的公式推导，不是 benchmark。

### A.2 全专题仓库 40 位 commit 基线

本文所有源码结论均锚定到下表的固定 40 位 commit：

| 框架 | 仓库 | 固定 commit（40 位） |
| --- | --- | --- |
| torchtitan | `pytorch/torchtitan` | `e57a7673ce03815fcf08097672f6d70590c522dc` |
| Megatron-LM | `NVIDIA/Megatron-LM` | `bc01d64b3d3ad453785da8afc1675cae72950b88` |
| Megatron-Bridge | `NVIDIA-NeMo/Megatron-Bridge` | `0ccde23a411049f90314d24d2ebb05a0b1cb753c` |
| flash-linear-attention | `fla-org/flash-linear-attention` | `6ec09887145d2f51bf203304777770b041374b65` |
| VeOmni | `ByteDance-Seed/VeOmni` | `6534aae35e474e5379877a2ec7b637bbabcd3892` |
| Automodel | `NVIDIA-NeMo/Automodel` | `f902f101a7f156592e93a2598b1509bcf11f3469` |
| verl | `volcengine/verl` | `8fcf000b375835c3e759da8135e1cad11de7f29e` |
| AReaL | `inclusionAI/AReaL` | `10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7` |
| slime | `THUDM/slime` | `7acc88139631af1678dddb2abf7430c29135d26e` |
| ms-swift | `modelscope/ms-swift` | `bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63` |
| axolotl | `axolotl-ai-cloud/axolotl` | `d57914cf6cf5f5673faabe150560cfed84775c73` |
| unsloth | `unslothai/unsloth` | `67c1a8d2f94c67667eb6efeecfc9e623d9073bf5` |
| pith-train | `mlc-ai/pith-train` | `3110943ec2366365fd8d7a73f3b15ecc075b4374` |
| SkyRL | `NovaSky-AI/SkyRL` | `cda9d6dca54942acdd681c2f6871a4e05ff42381` |
| LlamaFactory | `hiyouga/LlamaFactory` | `6f0ec85c4aca070985c00aaf9f4984f6d84bc759` |
| prime-rl | `PrimeIntellect-ai/prime-rl` | `43b4e2bd1334267208fb708e830b415a24f94acc` |
| miles | `radixark/miles` | `693d7cb74c022d1805981407df33bc5cef7fc663` |

补充基线说明：
- **阴性对照 4 仓**：`DeepSpeed` `467da17cf7552a3aac316620d7e295e461f4c0eb`、`RL-Kernel` `b0bf7e8039ebb87b1d037be2903723c7e2b32a79`、`KDFlow` `e9b3ffddded106355fd3a02d4f1982df858929cd`、`Liger-Kernel` `2a42004600d54f8ba43c36740a4b05f45a36071b`。
- **FlashQLA 版本范围**：本文引用 `ae9539325893b8638421ad8387dba314195e5483`（`be5a690` 的 docs-only 子提交）；上游 `QwenLM/FlashQLA` 主线在审计时为 `0856fd584528017f1085036df32efe85e0582b1f`，已重构出 `chunk/cp/` 跨卡 CP。本专题关于单卡 `auto_cp` 的结论仅适用于 `ae953932` 基线。
- **Attention Gym 外部依赖**：本地未展开 `attn_gym` 源码；torchtitan 的 `requirements.txt`（指向 `.ci/docker/requirements.txt` 的符号链接）固定 `attn-gym[linear]==0.0.21`，相关内部行为按上游 tag `8491af2a7f3a6bc619f37f5dc4050fd76695e6ea` 引用。
- **verl 的 FLA 版本钉扎**：verl 依赖固定 `flash-linear-attention==0.5.2`，故 verl 分文档中部分 FLA 链接指向 tag `9c8e42e762fce087c27b673af4922795d9edb85e`；主文与 FLA 分文档主基线仍为 `6ec09887145d2f51bf203304777770b041374b65`。

### A.3 各框架关键内部符号与配置速查

为降低正文阅读负担，正文 6.3 至 6.7 节涉及的具体内部标识符集中归档如下：

| 框架 | 领域 | 关键类名 / 函数名 / 配置项与边界说明 |
| --- | --- | --- |
| torchtitan | 布局、头分块、外部依赖 | `UlyssesLinearAttentionMetadata`（`permutation` / `inverse_permutation`）、`ContextParallelRouting`（1 或 2 槽，拒绝 PTRR）、`UlyssesInnerAttention` vs `UlyssesInnerKDA/GDN`、`num_head_chunks`（TODO：shared state exchange）、`attn-gym[linear]==0.0.21`、`_MissingKernel`、`context_parallel_kda/gdn` |
| Megatron-LM | 打包、布局、重算与互斥 | `_GDNBase`、`prepare_module_cp_input`、`layout.py`、`in_proj_split_sections`、`two_stage_gates`、`recompute_modules`（`gdn_norm_out`、`gdn`）、`gdn_conv_pad_alignment`（注释写 without chunkwise CP，实现仅在 chunkwise 且 `CP > 1` 时拒绝）、`gdn_pre_gated_delta_rule_fusion`、`overlap_moe_expert_parallel_comm`、`gdn_kernel_backend="transformer_engine"`、`LinearAttentionCPBackend`、`causal_conv1d_cp`（`input_splits/output_splits`、`initial_state_mask`）、`MambaContextParallel` |
| flash-linear-attention | 摘要、卷积、精度与派发 | `chunk_delta_h`、`hm` / `dhm`（`[HV, K, V+K]`）、`state_v_first`、`CausalConv1dFunctionCP`、`conv_cp_send_recv_fwd`、`pre_num_conv_tokens`、`first_seq`、`tl.dot`、`AFFINE_CHAIN_PRECISION`、`use_tf32x3_affine_chain`、`compress_h0`、`copy_for_backward`（注释提 `PP_SIZE > 1`，当前无调用点）、`@tensor_cache`、`@dispatch`、`verify()`、`precond_kda` / `precond_gated_delta_rule`（`NotImplementedError`）、`intracard_cp` |
| VeOmni | 对齐交换与 NPU 边界 | `_exchange_aligned`（`512 // element_size` 对齐）、`deepseek_v41_vision`、`_KDA_MAX_FUSED_HEADS=48`（单卡 full-head sp1 规避 >92 头非有限数值的安全余量） |
| Automodel | 回退、门控隔离与缓存防护 | `blockdiag_cp`、`CPAwareGatedDeltaNet`、`SSMGate`（`A_log`/`dt_bias`，dtype 由 `mamba_ssm_dtype` 决定，未设默认 FP32）、`cu_seqlens.clone()`、`_valid_first_token_order`、`KimiTrainingShortConvolution`、`_CudnnTokenSplit.summary`（调用 `torch.ops.cudnn.gated_delta_product_summary`）、`_CudnnTokenSplit.state_gradient`（调用 `torch.ops.cudnn.gated_delta_product_summary_bwd`）、`_LoopTokenSplit.summary`、`left_halo`、`MambaContextParallel` |
| AReaL | Zigzag 缓存与 FSDP 边界 | `_get_zigzag_undo_redo_indices`、`cu_seqlens` 对象缓存、Archon Qwen3.5（仅 warning 忽略 CP） |
| verl | 卷积前缀拼接 | `_ConvPrefixExchange`、`causal_conv1d_fn`、`seq_idx`、`cp_context` |
| slime / ms-swift | 复制回退与 Patch 范围 | slime `HuggingfaceAttention`、`--qwen-gdn-implementation megatron`、`--allgather-cp`；ms-swift `_SeqAllToAll`、`sp_world_size`、`rp_world_size` |
| miles / pith-train | 重排与 P2P 卷积 | miles `zigzag_to_packed_shard`、`.kda` / `.linear_attn`；pith-train `prepend_conv_state`（`batch_isend_irecv`）、SM90 CuTe / SM100 TIRx |
| LlamaFactory / FlashQLA | 通信与伪 CP | LlamaFactory `SeqAllToAll4D`、`chunk_gated_delta_rule`；FlashQLA `auto_cp`（`ae953932`） |

### A.4 主文关键事实参考源码索引

| 主题 | 锁定 40 位 commit 的源码链接 |
| --- | --- |
| FLA 摘要 `hm` 形状与 FP32 | [chunk_delta_h.py L790-L824](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L790-L824) |
| FLA TF32x3 warning 回退分支 | [chunk_delta_h.py L771-L776](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L771-L776) |
| FLA `CausalConv1dFunctionCP` | [ops.py L29-L73](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/conv/cp/ops.py#L29-L73) |
| FLA `@dispatch` 后端派发与静默回退 | [backends/__init__.py L180-L214](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/backends/__init__.py#L180-L214) |
| FLA `@tensor_cache` 与 CP context | [_decorators.py L33-L79](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/utils/_decorators.py#L33-L79)、[context.py L62](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L62-L62) |
| Attention Gym 摘要排布约定 (`v0.0.21`) | [context_parallel.py L7-L19](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L7-L19) |
| torchtitan 线性 Ulysses 与 Routing 元数据 | [cp_linear_attention.py L33-L76](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L33-L76)、[L110-L161](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L110-L161) |
| torchtitan `chunk_heads` 与 shared exchange TODO | [cp_linear_attention.py L164-L192](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L164-L192)、[L183-L184](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L183-L184) |
| torchtitan 头数与 `num_head_chunks` 校验 | [validation.py L352-L379](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L352-L379)、[L381-L396](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L381-L396) |
| torchtitan Softmax KV 复制分支 | [cp_attention.py L494-L524](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_attention.py#L494-L524) |
| VeOmni 512B 对齐交换 | [gdn_exchange.py L91-L107](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L91-L107) |
| Megatron-LM KDA `two_stage_gates` | [kda.py L480-L522](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L480-L522) |
| Megatron-LM head-section 预重排 | [common.py L1061-L1078](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L1061-L1078) |
| Megatron-LM 模块边界布局转换 | [module.py L133-L219](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/module.py#L133-L219) |
| Megatron-LM GDP 单跳 `causal_conv1d_cp` | [causal_conv1d.py L80-L120](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/causal_conv1d.py#L80-L120) |
| AReaL zigzag undo/redo 缓存 | [kda_attention.py L310-L340](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L310-L340) |
| miles zigzag 重排与 FLA context | [linear_attn.py L504-L575](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L504-L575) |
| Automodel DualChunkSwap 回退 | [cp_linear_attn.py L629-L681](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L629-L681) |
| Automodel `SSMGate` FP32 隔离 | [cp_linear_attn.py L754-L802](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L754-L802) |
| Automodel Mamba-2 `group_repeat_count` | [mamba.py L412-L456](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/mamba.py#L412-L456) |
| Automodel GLM-5.3 `cu_seqlens.clone()` | [glm5_next/cp.py L195-L204](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/cp.py#L195-L204)、[layers.py L513-L516](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/glm5_next/layers.py#L513-L516) |
| Automodel Kimi K3 mask 重排与训练卷积 | [kimi_k3/cp.py L544-L570](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L544-L570)、[model.py L1126-L1188](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/model.py#L1126-L1188) |
| slime `--allgather-cp` 数据入口 | [data.py L69-L80](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/data.py#L69-L80) |
| verl `_ConvPrefixExchange` 前缀拼接 | [qwen3_5.py L142-L158](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L142-L158)、[L302-L315](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L302-L315) |

前置阅读：[KDA 线性注意力：从 Delta Rule 快权重到 Kimi Linear 生产内核](../../transformers/kda_linear_attention/deep-dive.md)、[同一个设计问题，五种工程答案：训练框架横向调研](../../rlhf/training-backend-landscape/readme.md)。

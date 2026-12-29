# 线性注意力的 Context Parallelism：Ulysses、状态传递与七个工程分岔

[图解索引与读图约定](pics/readme.md)

我在读 torchtitan 的 Qwen3.5 与 Kimi K3 配置时，第一次看到同一个 KDA 算子下面并排挂着两套 Context Parallelism（CP）实现：`UlyssesInnerKDA` 把序列轴换成 head 轴再算，而 `ContextParallelInnerKDA` 则稳稳握住序列分片不动，只在 GPU 之间传递状态摘要。两者都叫 CP，然而一个把激活从序列维搬到头维，另一个把递推状态压成仿射映射跨 rank 复合。为什么同一条线性递推需要两套截然不同的并行方案？顺着这个问题往 18 个训练与算子仓库的源码里挖下去，本文想回答的核心问题逐渐收敛成一句话：**当一条沿 token 方向串行递推的隐状态被切到多张 GPU 上之后，工程上到底是在搬激活、搬状态，还是在搬布局，每一种选择又由哪条硬约束买单？**

关于 KDA 的 delta rule、chunkwise 分解与 FLA 单卡内核，我已经在 [KDA 线性注意力：从 Delta Rule 快权重到 Kimi Linear 生产内核](../../transformers/kda_linear_attention/deep-dive.md) 里推导过；关于不同训练框架在分布式后端上的整体分工，也可以参照 [同一个设计问题，五种工程答案：训练框架横向调研](../../rlhf/training-backend-landscape/readme.md)。本文直接从 CP 的切分、缝合与代价账出发，不再重复单卡公式。

全文的推演路线收束为四步：

1. 先立下一组贯穿全专题的最小数据样本（`S=16`、2 条 packed 文档、`CP=4`、`W=3`、`H_k=4, H_v=8`），亲眼看着朴素切分在哪些具体 token 上算错，再推出 Ulysses 与状态传递两条主路线；
2. 算清一笔可复算的通信量与显存账，给出两条路线的定量交叉点，并把混合架构里 zigzag 与 contiguous 的布局冲突拆开看；
3. 用两张全景矩阵把本地 `PraMamba/*` fork 与上游克隆的 9 份分框架文档归位，再沿七个正交工程分岔逐一拆解各家的取舍与隐藏陷阱；
4. 收束到超长预训练、中等 CP 混合训练与 RL 后训练三种场景的决策树，点出当前生态空白与几条可迁移的分布式系统设计原则。

照理，感谢各家框架作者把校验、布局转换与内核边界明明白白写进源码；本文涉及的所有类、函数、约束、fork 差异与固定 40 位 commit 溯源，均完整收拢在文末附录里。

---

## 一、从一次算错的切分开始：全专题统一最小样本

谈并行切分最忌讳只用 `B, S, H, K, V` 空转。为了让你不用翻任何源码也能把后面所有框架的通信、置换与边界补齐看得一清二楚，本专题（主文与 9 份分框架文档）统一采用同一套**最小工作样本（Minimal Working Example, MWE）**：

- **Packed 序列**：总长度 `S = 16`，拼接 2 条长度不等的文档，`Doc A = [A0, A1, A2, A3, A4, A5, A6, A7, A8, A9]`（10 个 token）与 `Doc B = [B0, B1, B2, B3, B4, B5]`（6 个 token），全局文档边界 `cu_seqlens = [0, 10, 16]`；
- **并行规模**：`CP = 4` 张 GPU（`GPU 0` 到 `GPU 3`），连续切分（contiguous）时每卡分到 `16 / 4 = 4` 个 token；
- **短卷积核宽**：`W = 3`，即每个 token 的因果短卷积 `conv1d` 需要当前 token 与左侧 `W - 1 = 2` 个前驱 token，同时必须严守 `cu_seqlens` 文档边界，绝不能把 `Doc A` 的尾巴卷进 `Doc B` 的开头；
- **头配置**：GDN 示例采用 `H_k = 4, H_v = 8`（GVA 比例 2:1，便于同时演示非对称头数与 `CP > H_k` 时的卡死现场）；KDA 示例采用 `H = 4`（后文在需要演练超头数扩展时，再临时把 `CP` 放大到 `8` 或举例 `H=32, P=64`）。

![连续分片中 R2 的第三格是新文档 B0](pics/shared/cuts.svg)

**图 01**　横读一行，再换到下一张卡。A4、A8、B2 都要向左找历史。B0 与 A9 同卡，却不能继承它。 [高清 PNG](pics/shared/cuts.png) · [源码依据](pics/readme.md#fig-01)

现在先试最直观的朴素方案：把 16 个 token 按顺序切成 4 段塞给 4 张卡，每张卡独立跑 `conv1d` 和线性注意力扫描，不加任何跨卡通信。结果会坏在两处，而且坏得非常具体：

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

| GPU | 持有 token（Contiguous） | 真实需要的左侧 `conv1d` 历史 (`W-1=2`) | 真实需要的 RNN 入口状态 | 朴素独立运行会算错的具体 token |
| --- | --- | --- | --- | --- |
| `GPU 0` | `[A0, A1, A2, A3]` | `[0, 0]`（`Doc A` 开头） | `S = 0` | 无（唯一全对的卡） |
| `GPU 1` | `[A4, A5, A6, A7]` | `[A2, A3]`（来自 `GPU 0`） | `S(A0..A3)`（`Doc A` 累积态） | `conv1d`: `A4, A5`；递推: `A4, A5, A6, A7` |
| `GPU 2` | `[A8, A9, B0, B1]` | `[A6, A7]`（仅给 `A8, A9`）；`B0` 必须归零 | `S(A0..A7)`（仅给 `A8, A9`）；`B0` 归零 | `conv1d`: `A8, A9`（若忽略文档边界还会污染 `B0, B1`）；递推: `A8, A9` |
| `GPU 3` | `[B2, B3, B4, B5]` | `[B0, B1]`（来自 `GPU 2` 末尾） | `S(B0..B1)`（**绝不是 `Doc A` 状态**） | `conv1d`: `B2, B3`；递推: `B2, B3, B4, B5` |

这张表把线性注意力 CP 的全部难点暴露得干干净净。`GPU 2` 是整条流水线最刁钻的一张卡：它左边接的是 `Doc A` 的尾巴 `A8, A9`，右边送出去的却是 `Doc B` 的前缀 `B0, B1`。任何只按 rank 编号盲目往右传递历史与状态的朴素补丁，都会在 `B0` 上把 `Doc A` 的记忆泄漏进 `Doc B`。

既然序列切开后同时断掉了短卷积历史和 RNN 状态，工程上自然分岔出两条截然不同的修复思路：**要么干脆不切序列、改为切头（Ulysses）；要么保留序列切分、把跨越边界的递推压成可结合的代数摘要再传递（状态传递 CP）。**

---

## 二、两条主路线：同一组最小样本的两种搬运法

### 2.1 路线 A：Ulysses——用头分片换回完整序列

最干净的规避方式是问一句：既然序列一刀切下去会把卷积与递推砍断，而各个注意力头（head）之间在卷积和递推阶段彼此完全独立，那我能不能在进卷积和递推之前，**用一次 All-to-All 把「序列分片 × 全头」置换成「全序列 × 头分片」？**

用上面的 MWE 走一遍 Ulysses 前向（忽略输出门 `z`，假设只搬 GDN 递推需要的 `q, k, v, a, b`，头数 `H_k = 4, H_v = 8`，每张卡的 `H_k/CP = 1`、`H_v/CP = 2`）：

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

| 阶段 | `GPU 0` 持有内容与 Shape | `GPU 1` | `GPU 2` | `GPU 3` | 对 `A4/A8/B0/B2` 的影响 |
| --- | --- | --- | --- | --- | --- |
| 交换前 | `[A0..A3]`, shape `(4, H_k=4, H_v=8)` | `[A4..A7]`, `(4, 4, 8)` | `[A8,A9,B0,B1]`, `(4, 4, 8)` | `[B2..B5]`, `(4, 4, 8)` | 尚未计算，序列仍断开 |
| Input A2A 后 | 完整 `[A0..A9, B0..B5]`, `(16, H_k=1, H_v=2)` | 完整 16 token, `H_k=1, H_v=2..3` | 完整 16 token, `H_k=2, H_v=4..5` | 完整 16 token, `H_k=3, H_v=6..7` | `A4/A8/B2` 前驱与 `B0` 文档边界均在本地，**零 halo 通信** |
| 本地 conv+chunk | 全序列本地卷积 + 递推，输出 `(16, H_v=2)` | 同左 (`H_v=2..3`) | 同左 (`H_v=4..5`) | 同左 (`H_v=6..7`) | 只要传入全局 `cu_seqlens=[0,10,16]`，`B0` 自然清零 |
| Output A2A 后 | `[A0..A3]`, `(4, H_v=8)` | `[A4..A7]`, `(4, 8)` | `[A8,A9,B0,B1]`, `(4, 8)` | `[B2..B5]`, `(4, 8)` | 回到原序列布局，无缝接本地输出门 `z` 与 `o_proj` |

这套方案的直觉非常迷人：它把「序列上的时间依赖」完全关在单张卡内部消化掉了，所以既不需要状态摘要，也不需要卷积 halo。可是只要追问一个反事实问题，它的硬天花板就会立刻跳出来：**如果我把 `CP` 扩大到 `8`，而模型的 `H_k` 仍然只有 `4`（典型如 Qwen3.5 遇到 `H_k = 16, CP = 32`），Ulysses 会死在哪一步？**

答案是 Input All-to-All 之后的头分片：`H_k / CP = 4 / 8` 除不尽，你没办法把半个 key head 分给一张卡。有人马上会反问：**Softmax Attention 的 Ulysses 遇到 `CP > n_kv_heads` 时不是用 `repeat_interleave` 复制 KV 头就能跑吗？为什么遍读 18 个仓库，却没有一家给 GDN/KDA 的 Ulysses 做 key head 复制？** 源码事实是：torchtitan、VeOmni、AReaL、ms-swift、unsloth、SkyRL 都对线性 Ulysses 设置了显式头数整除约束，LlamaFactory 虽无独立断言但也会在张量切分时崩溃。从机制上推断，原因在于 GDN/KDA 的 key head、value head、短卷积权重和状态矩阵是成组绑定的，复制一个 key head 必须同步协调它对应的 value head、卷积通道与状态布局，不再是 Softmax 里给 K/V 做一行 `repeat_interleave` 就能等价替代的。

### 2.2 路线 B：状态传递 CP——不搬激活，搬仿射摘要

既然 Ulysses 绕不开 `H_k` 整除的红线，而且每张卡都要腾出存下完整 `S` 个 token 的显存，那我们就得正面硬解「序列切开后状态怎么续上」。

在 chunkwise 线性注意力里，每个长度固定的 chunk 或整段本地序列，不管它内部包含多少个 token，从外部看它对入口状态 $S_{[t]} \in \mathbb{R}^{K\times V}$ 的作用都严格是一个**仿射映射**（具体推导见前序 KDA 深度文章）：

$$
S_{[t+1]} = M_t S_{[t]} + H_t,\qquad M_t \in \mathbb{R}^{K\times K},\ H_t \in \mathbb{R}^{K\times V}.
$$

这里的 $M_t$ 编码「旧状态会被本段保留和线性变换多少」（KDA 的逐维衰减门或 GDN 的标量门都已吸收进 $M_t$），$H_t$ 编码「本段自己新写入了多少增量」。于是，两段连续序列的合成不需要重新扫一遍 token，只需要做一次满足结合律的**仿射复合**：

$$
(M_2, H_2) \circ (M_1, H_1) = (M_2 M_1,\ M_2 H_1 + H_2).
$$

**这就是状态传递 CP 的全部数学核心：Ulysses 交换的是激活张量，状态传递交换的是压缩后的仿射映射。** 用同一套 MWE 推演一次，你会特别清楚 `GPU 2` 这张跨文档边界卡到底是怎么处理 `Doc A` 与 `Doc B` 的：

先把一个头的状态缩成一个数。假如 R1 只交出从零起算的结果，R2 能否得到 A8 的正确入口？

![A 的两段仿射复合得到 13，B 从零开始得到 5](pics/shared/affine.svg)

**图 05**　紫格是段的入口和出口。两段按时间合成得到 13，若先跑 R1 再跑 R0 则得到 5。下半部单独计算 R2 的尾段，另一文档的 13 不进入它。系数是教学假设。 [高清 PNG](pics/shared/affine.png) · [源码依据](pics/readme.md#fig-05)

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

| 步骤 | `GPU 0` `[A0..A3]` | `GPU 1` `[A4..A7]` | `GPU 2` `[A8, A9, B0, B1]` | `GPU 3` `[B2..B5]` |
| --- | --- | --- | --- | --- |
| 1. `conv1d` halo (`W-1=2`) | 本地补 `[0,0]`（无有效前驱） | 借 `GPU 0` 末尾 `[A2, A3]` | 借 `GPU 1` 末尾 `[A6, A7]`，**只作用于 `A8, A9`**；`B0` 处按文档边界重置 | 借 `GPU 2` 末尾 `[B0, B1]` |
| 2. 本地第一遍摘要（Shape: FP32 `[H_v, K, V+K]`） | 输出 `Doc A` 的 `(M0, H0)` | 输出 `Doc A` 的 `(M1, H1)` | **关键分界**：跨文档卡只把最后一段 `Doc B` 的 `(M_{B0..B1}, H_{B0..B1})` 往后传，并标记 `ends_doc` / 段边界 | 输出 `Doc B` 的 `(M3, H3)` |
| 3. All-Gather 后前缀合成 | `entry(A0) = 0` | `entry(A4) = M0*0 + H0 = H0` | `entry(A8) = M1*H0 + H1`；**`entry(B0) = 0`** | `entry(B2) = H_{B0..B1}`（因 `GPU 2` 首段是 Doc A 尾、末段是 Doc B 头，合成在此截断） |
| 4. 省略本步会错的 token | 全对 | `A4..A7` 错失 `S(A0..A3)` | `A8, A9` 错失 `S(A0..A7)`；若不截断，`B0, B1` 会被 `Doc A` 污染 | `B2..B5` 错失 `S(B0..B1)`，或错误继承 `Doc A` 状态 |

这里有两个实现层面的小细节非常值得记牢。第一，不同框架对摘要拼接的矩阵次序约定不同：FLA 的 `hm` 形状是 `[HV, K, V+K]`（FP32，前 `V` 列是 `H`，后 `K` 列是 `M`），而 Attention Gym 使用 `[HV, V+K, K]`，字节数完全一致，只是排布转置。第二，反向传播交换的是同一形状的梯度摘要 `dhm`，只是前缀合成的方向从左向右反转为从右向左。

![FLA 横拼 H 和 M，Attention Gym 按转置约定竖拼](pics/shared/summary-axes.svg)

**图 10**　从上图 H 的右上角 3 追到下图第三行第一列。这里只把同一组系数换一个数学约定，并未在框架之间复制缓冲区。FLA 的 state_v_first 不改变 hm 的轴序。 [高清 PNG](pics/shared/summary-axes.png) · [源码依据](pics/readme.md#fig-10)

下面是一段 18 行**等价伪代码**（用于直观展示上述仿射前缀合成的文档截断逻辑，非某个框架的原样复制）：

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

逐段看这段逻辑：第 3 行一次性拉齐所有 rank 的 `(H, M)` 摘要和「是否在本卡内重启新文档」的标记；第 7 到 14 行展示了为什么 `GPU 3` 不会吃到 `Doc A` 的状态——回溯在 `start = 2`（`GPU 2` 处）撞见 `all_crosses[2] == True` 立刻停下，随后正序复合只执行 `r = 2` 这一步，算出的就是干净的 `H_{B0..B1}`。实际生产实现（例如 FLA 的 `chunk_delta_h`）用 Triton 内核在寄存器里做正向/反向仿射链并配合 `first_seq` 掩码表达同样的截断语义。

把两条路线并排看：**Ulysses 搬激活、不搬状态、不留卷积边界，但被头数整除锁死；状态传递搬 FP32 仿射映射、彻底解耦头数，但引入了摘要 All-Gather 与左卷积 halo。** 那么问题来了：它们在通信量上到底谁更省？

---

## 三、一笔可复算的通信与显存账

先明确这笔账的**全部假设与边界（公式推导，未做 GPU 实测）**：单个 packed micro-batch 总长 $S$ 个 token，CP 组大小 $P$，无 TP，单层线性注意力前向一次；activation 每元素 $b$ 字节（BF16 取 $b = 2$），状态摘要每元素 $4$ 字节（FP32）；设 $H_k = H_v = H$，key/value head 维分别为 $K, V$；忽略输出门与初始状态；反向通信约为前向的镜像倍数，故仅对比前向集合通信量。

- **Ulysses 前向单卡接收字节数**：输入侧每 token 跨 rank 的通道数为 $C_{\mathrm{in}}$，输出侧为 $C_{\mathrm{out}} = H_v V$。以带标量门 `a`、`b` 的 GDN 为例，$C_{\mathrm{in}} = 2HK + HV + 2H$（若输出门 `z` 也被塞进输入 A2A，$C_{\mathrm{in}}$ 再加 $HV$）。令 $C = C_{\mathrm{in}} + C_{\mathrm{out}}$，输入与输出各做一次 All-to-All，每张卡从其余 $P-1$ 个 peer 各收一块 $(S/P)\times(C/P)$，单卡收到量为：

$$
B_{\mathrm{ulysses}} = b \cdot \frac{(P-1) S C}{P^2}.
$$

把 $P$ 张卡加总，全组总发送量约为 $b S C (P-1)/P$，即 $O(S)$，随 $P$ 增大而趋近常数 $bSC$；单卡收到量则随 $P$ 按 $1/P$ 下降。

- **状态传递前向单卡接收字节数**：走 All-Gather 时，每卡产出 $[H_v, K, V+K]$ 的 FP32 摘要并收取 $P-1$ 份，外加宽为 $W$、通道数 $D_{\mathrm{conv}} = 2HK + HV$ 的卷积 halo（FLA 的 `CausalConv1dFunctionCP` 要求全组参与 All-Gather，即使仅前驱 rank 的 tail 有用）：

$$
B_{\mathrm{state}} = 4(P-1)H_v K(V+K), \qquad B_{\mathrm{conv}} = b(P-1)(W-1)D_{\mathrm{conv}}.
$$

**核心差异在于 $B_{\mathrm{state}}$ 与序列长度 $S$ 完全无关，却随 $P-1$ 线性上涨。** 令 $B_{\mathrm{ulysses}} = B_{\mathrm{state}}$，分别解出固定 $P$ 时的序列交叉点 $S^*$ 与固定 $S$ 时的并行度交叉点 $P^*$：

$$
S^{*} = \frac{4P^2 H_v K (V+K)}{b C}, \qquad P^{*} = \sqrt{\frac{S b C}{4 H_v K (V+K)}}.
$$

代入一组贴近真实训练的数值验算（$H=32, K=V=128, W=4$, BF16 $b=2$, 不含输出门 $z$ 时 $C_{\mathrm{in}}=12352, C_{\mathrm{out}}=4096, C=16448$）：

![P 为 8 时摘要固定 28 MiB，激活在约 8160 token 处追平](pics/shared/bytes.svg)

**图 08**　BF16，32 头，K=V=128，输入加输出 C=16448，摘要用 FP32。条长从同一零点起算。若计入 W=4、12288 通道的全组 halo，紫条还要加约 0.49 MiB。 [高清 PNG](pics/shared/bytes.png) · [源码依据](pics/readme.md#fig-08)

| 场景假设（单层前向推导，未实测） | Ulysses 单卡收到量 | 状态摘要单卡收到量 | 卷积 halo (All-Gather) | 谁更省通信 / 关键结论 |
| --- | --- | --- | --- | --- |
| $S=32768, P=8$ | **112.4 MiB** | **28.0 MiB** | 0.49 MiB | 状态传递约为 Ulysses 的 **1/4**（单份摘要 4 MiB，缓冲 32 MiB） |
| $S \approx 8{,}160, P=8$（交叉点 $S^*$） | 28.0 MiB | 28.0 MiB | 0.49 MiB | 两条路线持平；低于 4K 时反而是 Ulysses 更省 |
| $S=32768, P=16$（交叉点 $P^* \approx 16.0$） | 60.2 MiB | 60.0 MiB | 1.05 MiB | $P$ 变大让 Ulysses 摊薄、让 All-Gather 摘要膨胀，双方重新打平 |
| $S=32768, P=64$（`H=32 < CP=64`） | **不可运行**（除不尽） | **252.0 MiB** | 4.4 MiB | 状态传递能突破头数红线，但单卡收 63 份摘要，膨胀极其凶猛 |

显存账同样藏着一个容易看漏的反转。按激活总量算，两条路线在简单等分下都约为 $bSC/P$：Ulysses 是「全序列 × 头分片」，状态传递是「序列分片 × 全头」。但是状态传递多了两笔固定支出：一是 All-Gather 后保留 $P$ 份摘要的缓冲（上例 $P=8$ 时 32 MiB）；二是**每张卡在 chunk 内核里依然看到全部 $H_v$ 个头与完整的 $K\times V$ 状态数组**。任何按 head 数线性上涨的 per-head workspace 都无法靠增大 CP 再往下压，只能靠 TP 或 head chunking。

因此，我对这两条路线的判断很直接：**「状态传递一定比 Ulysses 省通信」是错的，它只在足够长的 $S$ 与不过分大的 $P$ 区间占优；它真正不可替代的结构性优势，是通信量与 $S$ 解耦以及不受 head 整除约束。**

---

## 四、混合架构的布局冲突：为什么 Zigzag 和状态传递天生打架

前两节算的都是单层线性注意力。一旦进入真实的混合架构模型（如 Qwen3.5、Kimi Linear 这样把 Full Attention 和 GDN/KDA 交替堆叠），问题立刻从「选哪条路线」升级成「怎么摆 token 布局」。

把我们前面那套 `S = 16`、`CP = 4` 的 MWE 按因果 Full Attention 最爱的 **zigzag / head-tail 布局**（切成 8 个长度 2 的半块，首尾对称配对给每张卡）摆出来，冲突瞬间肉眼可见：

![整行镜像切分后 B0 到 B5 的因果顺序是 R2、R1、R0](pics/shared/head-tail.svg)

**图 06**　上面每行是存储顺序，下面三组是文档 B 的时间顺序。R3 的两块刚好相邻，R0 的两块隔了 12 个位置。底部箭头只表示依赖。 [高清 PNG](pics/shared/head-tail.png) · [源码依据](pics/readme.md#fig-06)

| GPU | Zigzag / Head-Tail 布局（Full Attention 偏好） | 为何因果 Full Attention 喜欢它 | 为何线性状态传递在它上面直接断裂 |
| --- | --- | --- | --- |
| `GPU 0` | `[A0, A1]` + `[B4, B5]` | 最早块 `[A0,A1]` 与最晚块 `[B4,B5]` 互补，单文档有 34 对，当前双文档有 14 对 | 同时握有 `Doc A` 开头和 `Doc B` 结尾！rank 0 的尾摘要不再是 `GPU 1` 的前驱 |
| `GPU 1` | `[A2, A3]` + `[B2, B3]` | 次早块配次晚块，双文档仍为 14 对 | 两段半块分别属于 `Doc A` 与 `Doc B`，中间被挖空了 `A4..A9, B0..B1` |
| `GPU 2` | `[A4, A5]` + `[B0, B1]` | 中间块配对，双文档为 14 对，B0 只能看自己 | `B0, B1` 出现在 `GPU 2`，`B2, B3` 却跑到了 `GPU 1` 上，因果方向彻底逆序 |
| `GPU 3` | `[A6, A7]` + `[A8, A9]` | `Doc A` 后两块合计 34 对 | 前驱 `A4, A5` 在 `GPU 2`，后继 `B0, B1` 却也在 `GPU 2`，无法按 rank 序复合 |

把同一组位置分别当作一篇和两篇文档，看看每张卡究竟有多少个可见配对。

![镜像分片下单文档每卡 34 对，双文档分别为 14、14、14、34 对](pics/shared/causal-pairs.svg)

**图 07**　给每个 Q 数同文档且不晚于它的 K，按整行镜像分片加总。R0 的 1+2+5+6=14，R3 的 7+8+9+10=34。计数含对角，不能据此推算 kernel 用时。 [高清 PNG](pics/shared/causal-pairs.png) · [源码依据](pics/readme.md#fig-07)

全局镜像可以拉平单文档的可见配对数。对 packed 输入要重新计算，按 rank 顺序合成的状态传递也不能直接消费这种布局。各家框架在源码里交出了四类不同的化解路线：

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

| 化解路线 | 代表实现 | 谁付出了额外代价 | 适合场景 |
| --- | --- | --- | --- |
| 层内置换恢复 | torchtitan 线性 Ulysses、AReaL、miles 非 `--allgather-cp`、pith-train | 每层额外的索引重排与全局 `cu_seqlens` / 位置元数据 | 已有 zigzag 数据管线、不想改动 Full Attention 路径 |
| 模块边界可微转换 | Megatron-LM（`prepare_module_cp_input`） | 布局不同的层边界各多两次可微 A2A；限制在训练、隐式 mask、无 cross-attention，且 THD 转换与 CUDA graph 互斥 | 大型预训练底座，希望把布局契约显式化、可校验化 |
| 数据管线强制 contiguous | slime `--allgather-cp`、miles `--allgather-cp` | Full Attention 失去 zigzag 负载均衡，换取线性层零转换 | 线性层占比很高、或 RL 接入不想碰层内重排 |
| 层内全序列 gather 回退 | Automodel DualChunkSwap（无 `blockdiag_cp` 时） | 显存与通信按 $P$ 放大（每卡持完整序列） | 仅作缺少 contiguous 元数据时的安全兜底，绝非首选 |

看懂了布局冲突，再去看这 18 个框架的实现，就不会被五花八门的配置名绕晕：**混合模型的 CP 不是简单的「选 Ulysses 还是状态传递」，而是「你愿意在哪个边界为布局转换买单」。**

---

## 五、全量总览：PraMamba fork 与上游克隆

下面两张总览表把本专题覆盖的全部仓库放到同一个坐标系里。阅读前务必分清三个很容易混淆的边界：**「仓库有 CP」不等于「线性注意力有 CP」；「有 Ulysses 注意力」不等于「有 Ulysses 线性注意力」；「叫 `cp`」也不等于「跨卡分布式 CP」（单卡 intra-card 分段是典型反例）。**

### 5.1 本地 `PraMamba/*` fork 主矩阵

以下项目在本地 checkout 上带有仅限文档或工具配置的 fork 差异，机制与约束均锚定到文末附录列出的固定 40 位上游 commit（`FlashQLA` 单独按本次审计的 `PraMamba/FlashQLA` fork 基线描述，详见附录说明）。

| 项目 | 线性注意力 CP 机制 | 支持算子族 | head 约束与 `CP > H_k` | 布局处理 | 主要内核与边界 | 深入阅读 |
| --- | --- | --- | --- | --- | --- | --- |
| torchtitan | Ulysses 与 Attention Gym 状态传递双路径 | GDN、KDA | Ulysses 线性路径要求 `TP×CP` 整除 head，无 KV 头复制；状态传递不切头，独有 `num_head_chunks` | contiguous；线性 Ulysses 可用 head-tail permutation，PTRR 被拒 | Attention Gym（外部 `attn-gym[linear]==0.0.21`）；state CP 走 `context_parallel_kda/gdn` | [torchtitan.md](./frameworks/torchtitan.md) |
| Megatron-LM | `headwise`（Ulysses 式 A2A）与 `chunkwise`（状态摘要 + conv halo） | GDN、KDA、GDP（双模式）；GDN2、Mamba-2（仅 headwise） | headwise 要求 head 整除；chunkwise 不切头；GDP/Mamba 另有 group 复制 | headwise 声明 zigzag，chunkwise 声明 contiguous；模块边界转换 | FLA、cuDNN Frontend、Transformer Engine、Megatron 自有 GDP summary | [megatron-lm.md](./frameworks/megatron-lm.md) |
| Megatron-Bridge | 透传 Megatron-Core 配置；Kimi K3 的 KDA 禁止 `CP>1` | Qwen3.5、Kimi K3 等 | 取决于底层；Kimi K3 在模型装配层整体拒绝 | 取决于底层 | 取决于底层 | [megatron-lm.md](./frameworks/megatron-lm.md) |
| flash-linear-attention | 算子级 KCP，只做状态传递 | GDN、KDA、DPLR、RWKV-7 | 不限 head 数，只要求总 token 能被 `P` 整除且不少于 `P`；GVA 仍有 `HV % H` 约束 | 只接受 contiguous，调用方负责切分与重排 | Triton；FlashQLA/FlashKDA 拒绝跨卡 CP；`intracard_cp` 是单卡伪 CP | [flash-linear-attention.md](./frameworks/flash-linear-attention.md) |
| VeOmni | 纯 Ulysses；CP 白名单覆盖 DeepSeek-V4（`deepseek_v41_vision` 除外）与 Qwen4 系列，本表五套里只有 Qwen4-Exp 开放 | Qwen3.5/MoE、Qwen4-Exp 的 GDN；Kimi K3、GLM-5.3 的 KDA | head 数必须被 Ulysses 大小整除；无 `CP>H` 回退；Qwen3.5/MoE/Kimi/GLM 的 CP 会在建模型时被拒绝 | 序列分片交换为全序列头分片；conv 无边界通信 | FLA、VeOmni 自有 ops、AscendC | [veomni.md](./frameworks/veomni.md) |
| Automodel | 状态传递为主：GDN 走 FLA KCP，Nemotron GDP 走 cuDNN summary；Mamba-2 走 Ulysses | GDN、KDA、GDP、Mamba-2 | 状态传递不切头；Mamba-2 要求 head 整除并可复制 group；无 head chunking | blockdiag contiguous 路径，否则 DualChunkSwap 全序列 all-gather 回退 | FLA、cuDNN Frontend | [automodel.md](./frameworks/automodel.md) |
| verl | 全注意力与 Ulysses SP 混合，Qwen3.5 GDN 走 FLA KCP | Qwen3.5/Qwen3.5-MoE 的 GDN | 全注意力 Ulysses 要求 head 整除；GDN 状态传递不切头 | packed 序列连续分片；conv 用前缀交换 | FLA 通信原语 + CUDA `causal_conv1d_fn` | [verl.md](./frameworks/verl.md) |
| AReaL | Ulysses（Megatron-Core 风格 A2A） | KDA、Lightning Attention | head 数必须被 CP 整除；无 head chunking | 始终 zigzag，A2A 后用缓存 undo/redo | Megatron-Core A2A 与 FLA chunk 内核；FSDP 只支持 softmax Ulysses | [areal.md](./frameworks/areal.md) |
| slime | 三条路线：GLM-5.3 KDA 走 FLA KCP；Qwen3.5/Qwen3-Next 默认整序列复制；`megatron` 透传 Megatron-Core | KDA、GDN | GLM 路线要求 `TP=1`；默认 Qwen 复制路径不构成真 CP | `--allgather-cp` 强制连续切分 | FLA、Megatron-Core | [slime-and-ms-swift.md](./frameworks/slime-and-ms-swift.md) |
| ms-swift | HF GDN Ulysses monkeypatch | Qwen3_5*、Qwen4* 的 GDN（直接 Qwen4Exp/Qwen4Moe loader 仅 FSDP2 分支安装 patch；Jev/MiniCPM loader 的类级 patch 另算）；不支持 KDA | head 必须被 `sp_world_size` 整除；`rp_world_size>1` 直接报错 | 5 路独立 `_SeqAllToAll`；输出门 `z` 留本地 | transformers + FlashAttention 路径 | [slime-and-ms-swift.md](./frameworks/slime-and-ms-swift.md) |
| axolotl | 仓库内无实现，`ContextParallelPlugin` 委托外部 `axolotl-ringmaster`（import 名 `ringmaster`） | 由 ringmaster 决定（含 recurrent/KDA mixer 适配） | 由外部包决定 | 由外部包决定 | 无本地内核 | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| FlashQLA | 本地 `PraMamba` fork 基线的单卡 intra-card `auto_cp`（注意：上游 `QwenLM/FlashQLA` main 已重构出 `chunk/cp/` inter-card CP） | GDN | 非分布式 CP，无 rank/collective | 卡内子序列分段 | TileLang SM90 | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| DeepSpeed / RL-Kernel / KDFlow / Liger-Kernel | 无线性注意力 CP | 无 | 不适用 | 不适用 | 有 softmax CP 或 kernel 基础设施，但没有接到线性递推 | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |

### 5.2 非 `PraMamba` 上游克隆补充矩阵

以下 6 个仓库的本地 `HEAD` 与引用的上游 40 位 commit 完全一致，没有额外 fork 修改。

| 项目 | 线性注意力 CP 机制 | 支持算子族 | head 约束与 `CP > H_k` | 布局处理 | 主要内核 | 深入阅读 |
| --- | --- | --- | --- | --- | --- | --- |
| unsloth | 单次打包 A2A 的 Ulysses | GDN、KDA、MiniMax Lightning | head 数必须被 CP 整除；无 head 复制 | contiguous 序列分片，一次交换到全序列头分片 | FLA/模型自带扫描内核 | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| pith-train | GDN 状态传递（SM90 CuTe / SM100 TIRx）；softmax 全注意力另有 head exchange | Qwen3.5 GDN | 状态传递不切 head；head exchange 要求可整除 | ring 的 zigzag 先重排为 contiguous；另有 `zigzag <-> contiguous` 自定义算子 | CuTe、TIRx、FP32 状态摘要 | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| SkyRL | 复用 Megatron-Core A2A 的 Ulysses KDA | KDA | head 数和 TP-local head 数要能被 CP 整除 | Megatron headwise 的 zigzag/布局约束 | FLA `chunk_kda` | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| LlamaFactory | 6 路 `SeqAllToAll4D` 的 Ulysses GDN | GDN | head 数按实现需可整除，但 GDN 侧没有独立断言 | 序列分片；输出门 `z` 也进通信 | FLA `chunk_gated_delta_rule` | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| prime-rl | Mamba-2 走 Ulysses，Qwen3.5 GDN 走 FLA 状态传递 | Mamba-2、Qwen3.5 GDN | Mamba-2 要求 head 整除；GDN 不切 head | Mamba-2 交换后全序列；GDN 用 FLA 连续分片 | Mamba SSD、FLA GDN | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |
| miles | Megatron zigzag 上再接 FLA KCP 状态传递 | GDN、Kimi K3 KDA（GLM-5.3 的 `.kda` 未接通） | 不切 head；CP 只允许 FLA 后端 | 先 `zigzag_to_packed_shard` 再建 FLA context；`--allgather-cp` 时无需重排 | FLA、可选 FlashQLA（CP 下被拒） | [ecosystem-reference.md](./frameworks/ecosystem-reference.md) |

---

## 六、七个正交工程分岔：每一刀切在哪，又付出了什么

看完全景表之后，把不同仓库的实现拉回同一张设计桌上，它们真正的分歧集中在七个正交维度上。每个维度我只抓核心矛盾、工程答案与代价判断，具体行号和完整代码请按需点进各分篇。

### 6.1 机制路线：五种同名不同物的「CP」

| 路线 | 核心机制 | 代表项目 | 主要代价或误读陷阱 |
| --- | --- | --- | --- |
| 纯 Ulysses | 序列分片与 head 分片 All-to-All 互转 | VeOmni、AReaL、ms-swift、unsloth、LlamaFactory、SkyRL | head 整除；每卡持全序列；通信 $O(S)$ |
| 纯状态传递 | 连续序列分片 + FP32 仿射摘要前缀合成 | FLA、pith-train GDN、miles、Automodel 线性层、verl GDN、slime GLM、prime-rl Qwen3.5 GDN | 摘要 All-Gather 随 $P$ 与 head 增长；需处理卷积 halo |
| 双模式并存 | 同层提供两套实现，或跨层类型各用一套 | torchtitan、Megatron-LM、Automodel（Mamba-2）、verl（Full Attn + GDN）、prime-rl | 两套配置、两种布局、两套校验约束 |
| 整序列复制回退 | 每卡 All-Gather 出完整序列后重算整层 | slime 默认 Qwen3.5/Qwen3-Next `HuggingfaceAttention` | 计算与显存按 $P$ 放大，**不构成真 CP** |
| 单卡分段伪 CP | 单卡内切子序列提高 SM 利用率 | 本次审计基线 `PraMamba/FlashQLA` `auto_cp`、FLA `intracard_cp` | 无进程组、无跨卡 collective，别放进分布式 CP 矩阵 |

尤其要提防「整序列复制回退」和「单卡分段伪 CP」这两颗暗雷。slime 的默认 Qwen3.5/Qwen3-Next 路径确实接受 `cp_size > 1`，但每张卡算的是同一整条序列，只有切换到 `--qwen-gdn-implementation megatron`（Qwen3.5）或走 GLM-5.3 的 FLA KCP 路径才是真 CP（Qwen3-Next 没有 native 分支）。Automodel 的 DualChunkSwap 回退则是另一回事：它在线性层内依然做状态传递，只是先 All-Gather 全序列并按位置排序，显存按 $P$ 放大，属于「用显存兜底布局」而非「复制计算」。

### 6.2 Ulysses 通信打包与门控载荷：集体次数 vs 跨卡字节数

选定 Ulysses 后，总字节数由通道数 $C$ 决定，**但集体通信的发起次数与对齐方式由打包决定**。工程上分出四派：

数蓝框时先固定投影种类。相同的五个投影可以一次发完，也可以分五次发。

![VeOmni 单包和 ms-swift 五包均留 z，LlamaFactory 六路连 z 一起发](pics/shared/packets.svg)

**图 23**　只计图示 GDN 投影和输出的换轴，忽略位置元数据。图只画逻辑字段，单格字节数不同。VeOmni 取 Qwen 的同 dtype 分支，混合 dtype 走分路。 [高清 PNG](pics/shared/packets.png) · [源码依据](pics/readme.md#fig-23)

| 打包策略 | 代表实现 | 输入侧 A2A 次数 | 关键取舍 |
| --- | --- | --- | --- |
| 单次融合包 | torchtitan KDA（`q/k/v/gate/beta` 一包）、VeOmni Qwen GDN（五投影 512B 对齐）、unsloth GDN/KDA、VeOmni Kimi K3（2D 单包） | 1 | 省下 collective 启动与框架调度；要求 dtype/shape 兼容，反向要拆包 |
| head-section 预重排 | Megatron GDN | 1 | 先按 `in_proj_split_sections` 置换 head 维再做一次不分区 A2A，等价于分路交换；极省次数但可读性差，THD/SBHD 需额外置换 |
| 按投影/按节分路 | torchtitan GDN（2 包）、Megatron KDA（`qkvfg`、`beta` 等）、AReaL、ms-swift（5 路）、LlamaFactory（6 路含 `z`）、Megatron GDP/Mamba-2、Automodel Mamba-2 | 2 到 6 | 支持独立 dtype 与 head 排列，但集合同步开销翻倍 |
| 输出门留本地 | VeOmni Qwen/Kimi/GLM、ms-swift、verl、AReaL、unsloth | 随上 | 只跨卡搬递推门（decay/beta），输出门留在序列分片侧 |

**这里的带宽账很实在**：递推门（KDA 逐 key 维 `g` 或 GDN 标量 `a`）参与状态更新，在头分片计算时必须跨卡；但输出门（`z` / `g_post`）只作用于输出归一化之后，完全可以等 Output A2A 回到序列分片再算。按第 3 节 $H=32, V=128$ 的数值算，若把 $H_v V = 4096$ 通道的输出门硬塞进输入侧 A2A，$C_{\mathrm{in}}$ 会从 `12352` 涨到 `16448`（输入侧单卡接收量 **+33%**），整层前向 $C$ 从 `16448` 涨到 `20544`（**+24.9%**）。反例是 Megatron KDA 的 `two_stage_gates`（先做 gated norm 再做 Output A2A，故多搬 `raw_g` 和 `gate`）以及 LlamaFactory（把 `z` 放进六路之一）——这不是算错了，而是「先 norm 再 A2A」与「先 A2A 再 norm」的取舍。另外，VeOmni 的 `_exchange_aligned` 按 `512 // element_size` 对每个 peer packet 补齐，A2A 后去掉 padding（不进入序列）；因为源码没有附带实测带宽，这里只能如实记为减少尾包不对齐的工程设计。

### 6.3 序列布局与混合架构衔接：把转换塞在哪个边界

前文第 4 节已经画了四条路线的全局图，各家的精细差异落在元数据边界上：

- **torchtitan**：Full Attention Ulysses 拒绝 permutation，但线性 Ulysses 子类专门放行，在 `UlyssesLinearAttentionMetadata` 里存下 head-tail 的 `permutation` 与 `inverse_permutation`，A2A 后先还原再算、算完再映回；状态传递的 `ContextParallelRouting` 把每卡 fragment 限制为 1 槽（contiguous）或 2 槽（head-tail），配置校验直接拒绝 PTRR。
- **Megatron-LM**：把布局写成模块契约。`_GDNBase` 声明 `headwise -> zigzag`、`chunkwise -> contiguous`，`prepare_module_cp_input` 在层边界调用 `layout.py` 做可微转换（THD 要求双布局 metadata）；但仅限训练、隐式 mask、无 cross-attention，且 THD 转换与 attention/full CUDA graph 互斥。
- **AReaL 与 miles**：AReaL 假定输入始终 zigzag，把 `_get_zigzag_undo_redo_indices` 挂在 `cu_seqlens` 对象缓存上复用（代价是 packed 总长须被 `2*TP*CP` 整除）；miles 在 Megatron zigzag 上先调 `zigzag_to_packed_shard` 重排再建 FLA context，开 `--allgather-cp` 则省掉重排。
- **Automodel 与 slime**：Automodel 在有 `blockdiag_cp` 状态时走连续路径，否则在 `CPAwareGatedDeltaNet` 内退回 DualChunkSwap 全序列 All-Gather 排序；slime 的 `--allgather-cp` 则直接在数据管线入口拉齐再连续切片。

### 6.4 短卷积 `conv1d` 的跨卡补齐：All-Gather 还是单跳 P2P

Ulysses 下序列完整，卷积零边界通信；状态传递必须给每个 rank 的首个 token 补回左侧 $W-1$ 个历史（MWE 里即 `W - 1 = 2`）。源码里出现五种做法：

| 做法 | 代表实现 | 通信模式 | 每层代价（相对 `P`） | 关键边界 |
| --- | --- | --- | --- | --- |
| 无边界通信 | 各家 Ulysses、Megatron headwise、prime-rl Mamba-2 | 0 | `0` | 依赖全序列头分片 |
| 全组 All-Gather halo | FLA `CausalConv1dFunctionCP`（Megatron chunkwise、Automodel、verl `cp_context`） | `conv_cp_send_recv_fwd` 内部 All-Gather tails | $b(P-1)(W-1)D$ | 即使 `is_first_rank=True` 也要参会保顺序；`pre_num_conv_tokens` 只控有效长度 |
| 前缀拼接 + CUDA conv | verl `_ConvPrefixExchange` | 复用 FLA All-Gather 原语取 tail，拼到输入前跑 `causal_conv1d_fn`，输出再切掉 | 同 All-Gather + 临时前缀显存 | 借 `seq_idx` 把前缀标成首段；本地 token 少于 `W-1` 会丢历史 |
| 单跳 P2P / 分裂 `all_to_all` | pith-train `prepend_conv_state`（`batch_isend_irecv`）；Megatron GDP `causal_conv1d_cp`（`input_splits/output_splits`） | 仅发给 `(r+1)%P`、收自 `(r-1)%P` | $b(W-1)D$（不随 $P$ 涨） | Megatron GDP 用全局 `seq_idx` 算 `initial_state_mask`，更显式守住文档边界 |
| 左 halo + cuDNN summary | Automodel Nemotron GDP | `left_halo` 走 all-to-all 展开后只取 `rank-1` 段 | 同 All-Gather 级 | `rank 0` 保留空 slice 保证反向集合通信对称 |

一个值得反思的命名陷阱：**FLA 的 `conv_cp_send_recv_fwd` 名字长得像点对点，底层其实是全组 All-Gather。** 如果你在大 $P$ 集群上估算卷积边界开销，切记按 $P-1$ 乘而不是按单跳算。

### 6.5 头数约束与 `CP > H_k`：唯一能过线的只有状态传递

把 18 个项目的头约束拉成一张表，结论极其干脆：

- **Softmax Ulysses 的 KV 头复制**（torchtitan `UlyssesInnerAttention`、verl/AReaL 普通 Ulysses）：支持 `(TP*CP) % n_kv_heads == 0` 时用 `repeat_interleave` 补头。
- **GDN/KDA Ulysses 的严格整除**（torchtitan `UlyssesInnerKDA/GDN`、Megatron headwise、VeOmni、AReaL、ms-swift、unsloth、SkyRL、LlamaFactory）：均无 key head 复制，超过 `H_k` 即报错（LlamaFactory 只是缺独立断言，把崩溃推迟到了 `SeqAllToAll4D` 运行时）。
- **Mamba-2 / GDP 的 group 复制**（Megatron 与 Automodel 的 `MambaContextParallel`、Megatron GDP）：当 `n_groups < CP` 时把 B/C 状态组复制 `CP/n_groups` 份，但这倍乘的是 state group，**不改变 `num_heads % CP` 的硬红线**。
- **状态传递彻底解耦头数**（FLA KCP、Megatron chunkwise、Automodel、verl、miles、slime GLM）：FLA 的分片入口要求总长整除组大小且每卡至少 1 token。卷积还需检查前驱能否提供完整历史，框架也可能另有限制，代价是前面第 3 节算过的 $O(P)$ FP32 摘要 All-Gather。

### 6.6 长序列显存与数值精度控制：六种止血旋钮

状态传递绕开了头数红线，却留下摘要缓冲、完整 head workspace 和 FP32 稳定性三笔账，各家用了六种互补旋钮：

1. **Head chunking（全生态仅 torchtitan 独有）**：`num_head_chunks` 把 TP-local key heads 连续切成 $c$ 段串行调 CP kernel，把单次 workspace 压到 $1/c$；但它目前**不是通信旋钮**——每段都会各自触发一次状态摘要交换（源码已留 TODO 待将 shared state exchange 下沉到 Attention Gym）。
2. **选择性重算**：Megatron 的 `recompute_modules`（如 `gdn_norm_out` 只重算 norm+gate+A2A，`gdn` 重算含 `out_proj` 整层；KDA 仅原子前向）会关闭 two-stage attention；同时 chunkwise 的 CUDA graph、`gdn_conv_pad_alignment`（注释写「without chunkwise CP」，实现仅在 `chunkwise` 且 `CP > 1` 时拒绝）、`gdn_pre_gated_delta_rule_fusion` 与 `overlap_moe_expert_parallel_comm` 存在独立互斥约束，不能全归因于重算。
3. **FP32 摘要与 TF32x3 仿射链**：FLA 的 `hm`/`dhm` 与 entry state 全程 FP32，但传给 Triton `tl.dot` 的 `AFFINE_CHAIN_PRECISION` 在默认 `use_tf32x3_affine_chain=False` 且支持 TF32 时为 `None`（走 Triton TF32），非 TF32 设备默认静默回退 `"ieee"`；只有显式开启 `use_tf32x3_affine_chain=True` 才改用 TF32x3，且仅在显式开启并遇不支持 TF32 的硬件时告警并回退 `"ieee"`；`compress_h0` 仅保留首段序列减小反向保存；`copy_for_backward` 注释提 `PP_SIZE > 1` 但当前 CP 调用链无调用点。
4. **FP32 门控参数隔离**：Automodel 的 `SSMGate` 把 `A_log`/`dt_bias` 拆进独立子模块（dtype 由 `mamba_ssm_dtype` 决定，未设置时才默认 FP32），避免被父模块 bulk dtype 意外降精度。
5. **缓存身份冷启动保护**：FLA 的 `@tensor_cache` 按 tensor identity 命中，PP microbatch 或 recompute 复用同一份 `cu_seqlens` 对象会串台；Automodel 在 GLM-5.3 等路径显式 `cu_seqlens.clone()` 强行冷启动，这是**正确性补丁**而非优化。
6. **文档内 mask 重排与训练卷积防坑**：Automodel 的 Kimi K3 用 `_valid_first_token_order` 把文档内被 mask 的 token 稳排到行尾，防止夹在中间把 FLA CP 段切碎；用 `KimiTrainingShortConvolution` 绕开全 singleton 文档误走推理更新路径而返回零输出的问题。

### 6.7 算子内核后端与生态边界：小心静默回退

同一套数学送进不同后端，CP 支持度完全不对等：

- **FLA `@dispatch` 静默回退（最易中招）**：`chunk_kda` / `chunk_gated_delta_rule` 按优先级调 `verify()`，FlashQLA/FlashKDA verifier 见到 `cp_context` 后返回 `False`，仅写一条 `logger.info` 就**静默退回默认 Triton 实现**；而 `precond_kda` / `precond_gated_delta_rule` 则是硬拒，直接抛 `NotImplementedError`。
- **Attention Gym 外部边界**：torchtitan 的 `requirements.txt` 符号链接固定 `attn-gym[linear]==0.0.21`，通过懒加载 facade 与 `_MissingKernel` 把缺失导出推迟到构造期报错；状态 CP 内核与摘要组合属于外部包，torchtitan 本身负责 routing、metadata、校验与 `num_head_chunks`。
- **cuDNN Frontend 与 CuTe/TIRx**：Megatron GDP chunkwise 抽象了 `LinearAttentionCPBackend`（FLA packed summary vs cuDNN transition+update）；Automodel Nemotron GDP 通过 `_CudnnTokenSplit.summary` 调用 cuDNN 的 `torch.ops.cudnn.gated_delta_product_summary` / `gated_delta_product_summary_bwd`（或走 `_LoopTokenSplit.summary`），若把 `gated_delta_product` 配成 `fla` 会在 CP 下因缺 token-split 报错；pith-train 在 SM90 CuTe 与 SM100 TIRx 上自研状态传递与 P2P halo，硬件不匹配直接在入口返回 `False` 或抛错。
- **把内核优化和 CP 编排分清**：Megatron 的 `gdn_kernel_backend="transformer_engine"` 只换递推算子，CP 仍由外层 A2A 驱动；VeOmni 的 AscendC `_KDA_MAX_FUSED_HEADS=48` 更是单卡 full-head sp1 训练规避 >92 头非有限数值的 2 倍余量守卫，和分布式 CP 毫无关系。

---

## 七、工程选型决策树、生态空白与可迁移思想

### 7.1 三种真实工程场景怎么选

把前面的数学、布局与暗雷收束成一棵选型参考。头数决定能否等分，超过交叉点只说明该模型下的激活字节更多，最终还要按目标栈实测：

<details>
<summary>展开流程图 · 配置与后端的选型分支</summary>

```mermaid
flowchart TD
    Start["准备为含 GDN/KDA 的模型开启 CP"] --> Q1{"本地头数不能等分，或 S 超过字节交叉点？"}
    Q1 -->|"是 (区分硬约束与字节估算)"| State["优先评估状态传递 CP"]
    State --> S_env{"训练栈是什么?"}
    S_env -->|"Megatron-LM"| S_M["chunkwise: 切回 FLA backend, 关 fusion 与 conv_pad_alignment, 接受层边界转换"]
    S_env -->|"torchtitan"| S_T["ContextParallelInnerKDA/GDN; workspace 紧则开 num_head_chunks (记住通信乘 c)"]
    S_env -->|"HF/FSDP 或 RL"| S_H["Automodel blockdiag / verl Qwen3.5 GDN / miles FLA KCP (避开 DualChunkSwap 与 slime 默认复制)"]

    Q1 -->|"否 (中等 CP 4..8 且 H_k 可被 TP*CP 整除)"| Q2{"全注意力是否已是 zigzag 且需卷积零边界?"}
    Q2 -->|"是"| Uly["选 Ulysses (torchtitan / AReaL / VeOmni 白名单 / ms-swift GDN / unsloth)"]
    Q2 -->|"否 (或文档极碎 / 线性层占比高)"| State

    Uly --> Check["上线前排查: slime 复制回退 / FLA 静默回退 / KDA 漏 patch / Archon 仅 warning"]
    State --> Check
```

</details>

在 RL 后训练接入时，务必单独核对「有 CP 参数但不构成真线性 CP」的静默陷阱清单：**slime 默认 Qwen3.5/Qwen3-Next**（整序列复制）、**FLA 启用 FlashQLA/FlashKDA**（CP 下静默回退 Triton）、**Automodel 缺 `blockdiag_cp`**（DualChunkSwap 全序列 All-Gather）、**AReaL Archon Qwen3.5**（只打 warning 忽略 CP）、**ms-swift**（无 KDA、直接 Qwen4Exp/Qwen4Moe loader 仅 FSDP2 分支打 patch、`rp_world_size > 1` 抛 `NotImplementedError`）、**unsloth**（KDA/Lightning 不支持 packed varlen）、**Megatron-Bridge Kimi K3**（装配层禁止 `CP>1`）、**miles**（GLM-5.3 只有 `.kda` 没进 `.linear_attn` 扫描）。上线前排除这些陷阱，往往比调 5% 的算子吞吐更有价值。

### 7.2 当前生态的七处明显空白

以下判断均基于本次审计的固定 commit 静态证据（哪些已实现、哪些未出现为**源码事实**；对工程优先级的排序属**作者个人判断**）：

1. **只有 torchtitan 实现了线性注意力 CP 的 head chunking**，且尚缺 shared state exchange，调大 $c$ 会把摘要交换次数乘以 $c$。
2. **GDN/KDA 的 Ulysses 全线不支持 `CP > H_k`**，没有人把 Softmax 的 KV 复制适配到线性注意力的「卷积 + 键值 + 状态」绑定结构上。
3. **状态摘要通信全部停留在 $O(P)$ 的 All-Gather**，大 $P$（例如 `CP = 64`）下树形前缀合成（tree prefix-scan）在 18 个仓库里无一落地。
4. **混合架构的布局转换没有统一代价模型**，工程上只能靠读各家源码才知道多了几次 All-Gather 或排序。
5. **RL 后训练的 KDA 覆盖残缺不全**，查框架前必须先查目标模型的具体层名是否真被 monkeypatch 扫到（例如 slime 的 GLM-5.3 KDA 在 `CP > 1` 时同时要求 `--allgather-cp` 与 `TP=1`，miles 的 GLM-5.3 则只有 `self.kda` 未被 `.linear_attn` 扫到）。
6. **跨卡分布式 CP 与单卡 intra-card CP 命名混用**（如本次审计基线的 `PraMamba/FlashQLA` `auto_cp` 与 FLA `intracard_cp`），极易误导选型。
7. **FP32 摘要、TF32 默认点积与 TF32x3 缺少跨框架数值对标协议**；本文未做 GPU 数值实验，只记录哪些位置锁定了 FP32。

### 7.3 可以带走的四条分布式系统设计原则

抛开 GDN/KDA 这些具体算子，这次横向读完 18 个仓库，有四条思路可以迁移到任何带串行依赖的分布式系统：

1. **把状态传递做成「满足结合律的摘要复合」而非串行接力**：仿射映射 $(M_t, H_t)$ 让长链条退化成可并行计算摘要再做前缀扫描的问题；通信形状与序列长度 $S$ 解耦，才是真正应对超长上下文的杠杆，而不是单纯追求更快的点对点内核。
2. **在混合工作负载里，先显式化「布局契约」，再谈局部算子优化**：Full Attention 要 zigzag、线性递推要 contiguous，谁也别指望隐式假设蒙混过关。把布局写成模块级契约并配双布局校验，虽然牺牲了一点灵活度，却能把最难查的静默顺序错误消灭在建图阶段。
3. **永远把「通信次数」「跨卡字节数」和「峰值 workspace」拆成三本独立账**：融合包和对齐优化的是发起次数与尾包对齐；把输出门留在本地省的是字节数；`num_head_chunks` 压的是 workspace 却可能推高交换次数——混为一谈就一定会调反旋钮。
4. **严防「静默降级」吞掉分布式语义**：无论是 `@dispatch` 退回 Triton、`replicated` 假装 CP，还是 `cu_seqlens` identity cache 跨 microbatch 误命中，分布式系统里最贵的 bug 从来不是直接报错，而是安静地用错路径或错布局继续把 loss 降下去。

---

## 附录：源码基线与参考索引

### A.1 审计边界声明

本文为**静态源码审计与表达升级**，未运行 GPU 训练、未编译内核、未执行吞吐或显存实测。文中的通信量与显存数字均为基于明确假设的公式推导，不是 benchmark。

### A.2 全专题仓库 40 位 commit 基线与本地 fork 差异

复核方式：在对应仓库根目录执行 `git rev-parse HEAD` 与 `git diff --name-status <commit> HEAD`。以下 fork 差异均不触及本专题引用的源码路径。

| 框架 | 上游仓库 | 引用 commit（40 位） | 本地 fork 差异（`git diff --name-status`） |
| --- | --- | --- | --- |
| torchtitan | `pytorch/torchtitan` | `e57a7673ce03815fcf08097672f6d70590c522dc` | 仅新增 `.claude/` 与 `.codex/` 工具配置（62 个路径），无源码改动 |
| Megatron-LM | `NVIDIA/Megatron-LM` | `bc01d64b3d3ad453785da8afc1675cae72950b88` | 仅新增 `docs/analysis/` 下 3 份文档 |
| Megatron-Bridge | `NVIDIA-NeMo/Megatron-Bridge` | `0ccde23a411049f90314d24d2ebb05a0b1cb753c` | 仅新增 `docs/analysis/` 下 4 份文档 |
| flash-linear-attention | `fla-org/flash-linear-attention` | `6ec09887145d2f51bf203304777770b041374b65` | 本地 HEAD 与引用 commit 一致 |
| VeOmni | `ByteDance-Seed/VeOmni` | `6534aae35e474e5379877a2ec7b637bbabcd3892` | 新增 `.claude/` 工具文件与 `CLAUDE.md` 类型变更（24 个路径），无 `veomni/` 改动 |
| Automodel | `NVIDIA-NeMo/Automodel` | `f902f101a7f156592e93a2598b1509bcf11f3469` | 仅新增 `.claude/` 工具文件与工具配置（51 个路径） |
| verl | `volcengine/verl` | `8fcf000b375835c3e759da8135e1cad11de7f29e` | 新增 `.claude/`、`.codex/`，修改 `.gitignore`（仅追加 `.worktrees/`），`CLAUDE.md` 类型变更（37 个路径） |
| AReaL | `inclusionAI/AReaL` | `10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7` | 仅修改 `CLAUDE.md` |
| slime | `THUDM/slime` | `7acc88139631af1678dddb2abf7430c29135d26e` | 新增 `.claude/` 与 `CLAUDE.md`（18 个路径） |
| ms-swift | `modelscope/ms-swift` | `bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63` | 本地 HEAD 与引用 commit 一致 |
| axolotl | `axolotl-ai-cloud/axolotl` | `d57914cf6cf5f5673faabe150560cfed84775c73` | 新增 `.claude/` 工具文件与 `CLAUDE.md`（28 个路径） |
| unsloth | `unslothai/unsloth` | `67c1a8d2f94c67667eb6efeecfc9e623d9073bf5` | 本地 HEAD 与引用 commit 一致 |
| pith-train | `mlc-ai/pith-train` | `3110943ec2366365fd8d7a73f3b15ecc075b4374` | 本地 HEAD 与引用 commit 一致 |
| SkyRL | `NovaSky-AI/SkyRL` | `cda9d6dca54942acdd681c2f6871a4e05ff42381` | 本地 HEAD 与引用 commit 一致 |
| LlamaFactory | `hiyouga/LlamaFactory` | `6f0ec85c4aca070985c00aaf9f4984f6d84bc759` | 本地 HEAD 与引用 commit 一致 |
| prime-rl | `PrimeIntellect-ai/prime-rl` | `43b4e2bd1334267208fb708e830b415a24f94acc` | 本地 HEAD 与引用 commit 一致 |
| miles | `radixark/miles` | `693d7cb74c022d1805981407df33bc5cef7fc663` | 本地 HEAD 与引用 commit 一致 |

补充基线说明：
- **阴性对照 4 仓**：`DeepSpeed` `467da17cf7552a3aac316620d7e295e461f4c0eb`、`RL-Kernel` `b0bf7e8039ebb87b1d037be2903723c7e2b32a79`、`KDFlow` `e9b3ffddded106355fd3a02d4f1982df858929cd`、`Liger-Kernel` `2a42004600d54f8ba43c36740a4b05f45a36071b`。
- **FlashQLA 来源与范围**：采用 `PraMamba/FlashQLA` fork 基线 `ae9539325893b8638421ad8387dba314195e5483`（本地 HEAD 同号；为 `be5a690` 的 docs-only 子提交，不在 `QwenLM/FlashQLA` main 上）。`QwenLM/FlashQLA` main 在审计时为 `0856fd584528017f1085036df32efe85e0582b1f`，已重构出 `chunk/cp/` 的 inter-card CP；本专题关于「单卡 `auto_cp`」的结论仅描述 `PraMamba/FlashQLA` fork 基线。
- **Attention Gym 外部依赖**：本地未展开 `attn_gym` 源码；torchtitan 本地 `requirements.txt`（指向 `.ci/docker/requirements.txt` 的符号链接）固定 `attn-gym[linear]==0.0.21`，相关内部行为按上游 tag `8491af2a7f3a6bc619f37f5dc4050fd76695e6ea` 引用。
- **verl 的 FLA 版本钉扎**：verl 依赖固定 `flash-linear-attention==0.5.2`，故 verl 分文档中部分 FLA 链接指向 tag `9c8e42e762fce087c27b673af4922795d9edb85e`（位于本地 FLA 历史中）；主文与 FLA 分文档主基线仍为 `6ec09887145d2f51bf203304777770b041374b65`。

### A.3 主文关键事实参考源码索引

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

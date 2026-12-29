# 线性注意力 Context Parallel 的生态对照：12 个仓库、6 种跨卡解法与 3 个误判陷阱

[图解索引与读图约定](../pics/readme.md)

排查一个混合架构模型的长上下文训练时，最容易踩的坑不是选错了核函数，而是把「仓库里搜得到 `context_parallel`」误读成「这个仓库实现了线性注意力的分布式 CP」。在 12 个常被拿来横向比较的训练与算子仓库里，只有一半真正跑通了跨卡线性注意力 CP；另一半里，有的把实现外包给了独立包，有的只在单张卡内靠启发式切子序列提升 SM 占用率，有的甚至只有 full attention CP 而完全没接通递推状态。就算在那 6 个真实现里，也有仓库在配置说明中写着「Ulysses all-to-all」，代码却走 FLA 的状态传递；还有仓库的 Kimi K3 走通了 KDA CP，同仓库的 GLM-5.3 却因为少了一个属性名而静默退化成「只重排布局、不传状态」。

本文是 [线性注意力 Context Parallel 系列](../readme.md) 的生态横向对照篇；贯穿全专题的统一最小工作样本（MWE）与单卡/分布式基础推导已在 [主文档](../readme.md) 交代，这里只聚焦 12 个仓库的定位分界、MWE 跨卡张量对照、核心机制切片、误判陷阱与反事实追问。需要补齐 KDA 的数学推导时，可参阅 [KDA 线性注意力 deep-dive](../../../transformers/kda_linear_attention/deep-dive.md)；需要理清各训练后端在分布式体系里的整体分工时，可参阅 [训练框架横向调研](../../../rlhf/training-backend-landscape/readme.md)。

全文遵循严格的证据口径：所有实现行为均标注为**源码事实**（静态读码，未运行 GPU、未编译 kernel、未测显存或吞吐）；所有通信量与显存占比分析均标注为**公式推导（标注假设与单位，明确未做 GPU 实测）**；机制原因的延伸分析标注为**合理推断**；工程选型建议标注为**作者个人判断**。正文中不放外部长链接与本地路径，全部 12 个仓库的固定 40 位 commit、核验口径、fork 与上游边界以及 198 条去重源码定位链接均收拢在文末附录。

---

## 一、先画清边界：12 个仓库的生态分类树

按**源码事实**，这 12 个仓库可以沿「是否存在本仓库内的跨卡线性注意力 CP 实现」分成两组：A 组（A1 至 A6）是 6 个可追溯到具体源文件与跨卡通信原语的真实实现；B 组（B1 至 B3）是 6 个容易造成误读的委托、卡内并行或正交基础设施项目。B 组不是在否定这些项目本身有 CP，而是替 A 组划清边界。

<details>
<summary>展开流程图 · 十二个仓库的分类</summary>

```mermaid
flowchart TD
    Root["12 个训练与算子仓库的线性注意力 CP 分类"]

    Root --> GA["A 组: 本仓库含跨卡线性注意力 CP (6 家)"]
    Root --> GB["B 组: 边界与阴性样本 (6 家)"]

    GA --> ULY["Ulysses 族: 序列换头分片 (Seq <-> Head)"]
    GA --> SP["状态传递族: 保留序列分片, 传仿射摘要"]
    GA --> DUAL["双轨共存: 同仓库两套不同机制"]

    ULY --> A1["A1 unsloth: 单次打包 A2A (z 留本地); GDN, KDA, Lightning"]
    ULY --> A3["A3 SkyRL: 复用 Megatron-Core 6 段打包 A2A (含 gate); KDA"]
    ULY --> A4["A4 LlamaFactory: 6 路独立 SeqAllToAll4D (含 z); GDN"]

    SP --> A2["A2 pith-train: zigzag->contiguous all_to_all + 1-hop P2P conv halo + SM90 CuTe / SM100 TIRx"]
    SP --> A6["A6 miles: all_gather 重排 -> FLA cp_context; GDN + Kimi K3 KDA"]

    DUAL --> A5["A5 prime-rl: Nemotron-H Mamba-2 走 Ulysses; Qwen3.5 GDN 走 FLA 状态传递"]

    GB --> DEL["外部委托 (1 家)"]
    GB --> INTRA["单卡伪 CP (1 家)"]
    GB --> ORTHO["正交基础设施 / 无交集 (4 家)"]

    DEL --> B1["B1 axolotl: ContextParallelPlugin 委托外部 axolotl-ringmaster (import ringmaster)"]
    INTRA --> B2["B2 PraMamba/FlashQLA (ae953932): 单卡 auto_cp 启发式, 零跨卡通信"]
    ORTHO --> B3a["DeepSpeed: Ulysses SP + GLM-DSA full attn CP; GDN/KDA 仅推理"]
    ORTHO --> B3b["RL-Kernel: Megatron packed CP layout; GDN 仅 CPU reference"]
    ORTHO --> B3c["KDFlow: ring_flash_attn 工具; 无线性注意力"]
    ORTHO --> B3d["Liger-Kernel: 融合算子库; 无 CP collective"]
```

</details>

下表把 12 个仓库钉在同一条坐标轴上，分别回答「支持什么算子族」「CP 到底在哪一层发生」「短卷积 `conv1d` 在哪里算」「状态或 kernel 落在哪条路径」：

| 编号与项目 | 分组 | 支持的线性注意力算子族 | 实际 CP 模式（源码事实） | `conv1d` 执行位置 | 状态 / 内核路径 |
| --- | --- | --- | --- | --- | --- |
| **A1 `unsloth`** | A 组 | GDN、Kimi Delta（KDA）、MiniMax Lightning | Ulysses（head 维切分；有线性层时 ring 抛错） | 打包 A2A 拼出 full sequence 后，无 halo | GDN/KDA 调外部 kernel（KDA 无 FLA 时退回 PyTorch reference）；Lightning 自写 block 递推；no-cache 路径 |
| **A2 `pith-train`** | A 组 | Qwen3.5 GDN | ring 模式先 `zigzag_to_contiguous`，head 模式本就连续；均走 FLA 结构状态传递 | contiguous shard 上向前一 rank 单跳 P2P 取 `K-1` 行 | 本仓封装 SM90 CuTe-DSL 与 SM100 TIRx 两套 CP 内核 |
| **A3 `SkyRL`** | A 组 | KDA（本模块仅实现 KDA） | Megatron-Core head-wise Ulysses（`a2a_cp_to_hp` / `a2a_hp_to_cp`） | A2A 拼出 full sequence 后调 FLA `causal_conv1d` | 调 FLA `chunk_kda`，支持 `thd` packed `cu_seqlens` |
| **A4 `LlamaFactory`** | A 组 | Qwen3.5 风格 GDN | Ulysses（6 路独立 `SeqAllToAll4D`） | 6 路 A2A 后重拼 `mixed_qkv`，在 full sequence 上算，权重按 q/k/v 切片 | 调 FLA `chunk_gated_delta_rule` |
| **A5 `prime-rl`** | A 组 | Mamba-2（Nemotron-H）；Qwen3.5 GDN | 配置层均声明 `ulysses`；Mamba-2 真走 Ulysses，Qwen3.5 GDN 真走 FLA 状态传递 | Mamba 在 A2A 后 full sequence；GDN 传 `cp_context` 给 `fla_causal_conv1d` | Mamba 调 `mamba_chunk_scan_combined`；GDN 调 FLA `chunk_gated_delta_rule` |
| **A6 `miles`** | A 组 | GDN、Kimi K3 KDA（GLM-5.3 `.kda` 未接通） | Megatron zigzag 经 `all_gather_into_tensor` 重排为 contiguous，再接 FLA CP | 传 `cp_context` 与 `cu_seqlens` 给 FLA causal conv | GDN 可选 `fla`/`flashqla`（CP 下只准 `fla`）；Kimi K3 KDA 走 FLA |
| **B1 `axolotl`** | B 组 | 委托支持 GDN/KDA/Mamba | 插件做配置与能力探测，实际 CP 在外部 `axolotl-ringmaster`（import 名 `ringmaster`） | 外部 ringmaster 负责 conv halo 与状态传播 | 本仓仅算 `seq_idx` 并检查内核兼容性，无 CP kernel |
| **B2 `PraMamba/FlashQLA`** | B 组 | GDN（仅限该 fork 基线） | 单卡卡内 `auto_cp`，无 rank 与 collective | 审计文件 `cp_context.py` 不含 conv | SM90 TileLang `kkt_solve` / `fused_gdr_h` / `fused_gdr_fwd` + `correct_initial_states` |
| **B3 `DeepSpeed`** | B 组 | GDN/KDA（主要在推理/AutoTP） | 无线性注意力 CP（另有 Ulysses SP 与 GLM-DSA full attn CP） | 推理侧 `segment_ki.py`，未接入 CP group | FLA recurrent/chunk 推理调用，无 CP 参数 |
| **B3 `RL-Kernel`** | B 组 | GDN（仅 CPU reference） | 无线性注意力 CP（另有 Megatron packed CP token layout/loss） | 无分布式 conv | CPU 单 token step 与 CPU sequence loop |
| **B3 `KDFlow`** | B 组 | 未发现线性注意力实现 | 无线性注意力 CP（另有 `ring_flash_attn` 工具） | 无 | 仅 full attention ring attention |
| **B3 `Liger-Kernel`** | B 组 | 未发现线性注意力 kernel | 无 CP 入口 | 无 | Qwen3.5 monkey-patch 仅含 norm/SwiGLU/loss |

表里最容易被忽略的区分是**「配置层命名」和「数据流本质」的脱节**。同样在 A 组，`unsloth`、`SkyRL`、`LlamaFactory` 和 `prime-rl` 的 Mamba-2 都在搬激活（交换 seq 与 head 维）；`pith-train`、`miles` 和 `prime-rl` 的 Qwen3.5 GDN 却在保留 seq 分片的前提下搬状态摘要（或者连布局重排也算在通信账里）。接下来用统一的 MWE 把这 6 家放到同一张图上逐卡对比。

---

## 二、同一组最小样本（MWE），六种跨卡解法横向对照

沿用 [主文档](../readme.md) 的统一 MWE，方便逐卡对账：

- **Packed 序列**：`S = 16`，2 条文档 `Doc A = [A0..A9]`（长 10）与 `Doc B = [B0..B5]`（长 6），全局 `cu_seqlens = [0, 10, 16]`；
- **并行规模与切分**：`CP = 4`（`GPU 0..3`，每卡 4 token）。Contiguous 为 `GPU 0: [A0..A3]`、`GPU 1: [A4..A7]`、`GPU 2: [A8, A9, B0, B1]`（跨文档边界卡）、`GPU 3: [B2..B5]`；Zigzag（8 个长度为 2 的半块）为 `GPU 0: [A0,A1]+[B4,B5]`、`GPU 1: [A2,A3]+[B2,B3]`、`GPU 2: [A4,A5]+[B0,B1]`、`GPU 3: [A6,A7]+[A8,A9]`；
- **短卷积与头配置**：`W = 3`（需要左侧 `W - 1 = 2` 个前驱 token）；GDN 为 `H_k = 4, H_v = 8`（GVA 2:1），KDA 为 `H = 4`。

不加任何跨卡通信时，MWE 会坏在几个固定 token 上：`A4, A5`（`GPU 1` 缺 `A2, A3`）、`A8, A9`（`GPU 2` 缺 `A6, A7`）、`B0`（`GPU 2` 必须重置而非继承 `A9`）以及 `B2, B3`（`GPU 3` 缺 `B0, B1`）。下图把 6 个 A 组实现在进入算子核心时的通信形态并排摆开：

先拿三条 GDN 路径校准计数方式。后文 A4 对应第三行，前两行是来自同专题的参照。

![VeOmni 单包和 ms-swift 五包均留 z，LlamaFactory 六路连 z 一起发](../pics/shared/packets.svg)

**图 23**　只计图示 GDN 投影和输出的换轴，忽略位置元数据。图只画逻辑字段，单格字节数不同。VeOmni 取 Qwen 的同 dtype 分支，混合 dtype 走分路。 [高清 PNG](../pics/shared/packets.png) · [源码依据](../pics/readme.md#fig-23)

<details>
<summary>展开流程图 · 六家跨卡方案</summary>

```mermaid
flowchart LR
    subgraph G_U["Ulysses 族: 全序列换头分片 (无 conv halo)"]
        U1["A1 unsloth: 1x packed all_to_all_single (q,k,v,b,a) -> 1x out A2A; z 留本地"]
        U2["A3 SkyRL: 1x Megatron a2a_cp_to_hp (q,k,v,f,gate,beta) -> o_norm -> 1x a2a_hp_to_cp"]
        U3["A4 LlamaFactory: 6x 独立 SeqAllToAll4D (q,k,v,z,b,a) -> 1x out A2A (共 7 次)"]
    end

    subgraph G_S["状态传递族: 保持序列分片 (需重排与边界处理)"]
        S1["A2 pith-train: ring 下 all_to_all 转连续 -> 1-hop batch_isend_irecv 传 W-1=2 行 -> g=-128 文档重置 -> state all_gather"]
        S2["A6 miles: all_gather_into_tensor + index_select 转连续 -> FLA cp_context (conv + chunk) 接管边界"]
    end

    subgraph G_D["双轨共存: 同仓库两套路"]
        D1["A5 prime-rl (Mamba-2): 3 段序列换头 A2A -> full seq conv + mamba_chunk_scan_combined"]
        D2["A5 prime-rl (Qwen3.5 GDN): 零 Q/K/V A2A -> 传未切分 cu_seqlens 进 FLA build_cp_context"]
    end

    MWE["MWE: S=16, CP=4, W=3, H_k=4, H_v=8, KDA H=4"] --> U1 & U2 & U3 & S1 & S2 & D1 & D2
```

</details>

### 2.1 六种上游实现的 MWE 逐项快照表

下面按五个核心问题（每卡持有什么、执行什么 op、中间状态与张量形状如何变化、输出是什么、漏掉哪个步骤会毁掉哪些 token）展开横向对照。表里假设 `GPU 0..3` 输入已处于该框架期望的入口布局，GDN 头数 `H_k=4, H_v=8`、KDA `H=4`、`W=3`。

| 框架与路线 | 1. 四张卡入口持有内容 | 2. 关键通信与算子 op | 3. 中间状态 / 张量形状变化 | 4. 出口布局 | 5. 漏掉哪步会算错 `A4/A8/B0/B2` |
| --- | --- | --- | --- | --- | --- |
| **A1 `unsloth`**（GDN / KDA / Lightning） | Contiguous `[B, 4, H]`（`GPU 0:[A0..A3]`, `GPU 1:[A4..A7]`, `GPU 2:[A8,A9,B0,B1]`, `GPU 3:[B2..B5]`） | `_exchange_mixer_inputs` 把 `q,k,v,b,a`（KDA 为 `q,k,v,f,b`；Lightning 为 `qkv`）拼成 `[B,4,4,Σw]` 做 **1 次** `all_to_all_single`；full seq 上跑 conv1d + scan；出口 `_AllToAll.apply(..., 1, 2)` | 输入后每卡持有完整 16 token 与本地头（GDN `H_k=1, H_v=2`；KDA `H=1`），**`z` / `gate` 留在本地 `[B,4,H]` 不进 A2A**；no-cache 路径 `initial_state=None` | `[B, 4, H_v]` 回原序列切片后再接本地 `z` 做 gated norm | 若跳过 `seq_idx` / `cu_seqlens=[0,10,16]`，`B0` 会错误吃进 `A9`（且 KDA/Lightning 本就不支持 packed varlen） |
| **A2 `pith-train`**（Qwen3.5 GDN，ring 模式） | Zigzag 半块（`GPU 0:[A0,A1]+[B4,B5]` 等；head 模式入口已连续，省去重排） | `_relayout` 用 `all_to_all` 执行 `zigzag_to_contiguous`；`prepend_conv_state` 用 `batch_isend_irecv` 向前一 rank 要 `W-1=2` 行；SM90 `gdr_cp_*` / SM100 `chunk_gdr_cp_*` + state `all_gather` | 连续后 `GPU 1` 收 `[A2,A3]`、`GPU 2` 收 `[A6,A7]`、`GPU 3` 收 `[B0,B1]`；SM90 state map 为 `(HV,K,V+K)` 仿射映射，SM100 为每 value head fp32 payload；**`cp_plan` 固定 `cu_seqlens=[0, seq_len]`，靠文档起点 `g=-128` 重置状态** | 计算后 `contiguous_to_zigzag`（`all_to_all`）回到 zigzag 布局 | 漏 `prepend_conv_state` 则 `A4,A5,A8,A9,B2,B3` 卷积全错；漏 `g=-128` 与 position-aware conv 则 `B0` 被 `A9` 污染；MWE 中 `Doc A(10), Doc B(6)` 在 `CP=4` 下还不满足 `2*CP=8` 文档对齐约束，见下文 Gotchas |
| **A3 `SkyRL`**（KDA，Megatron `thd`） | Contiguous / Megatron 分片，每卡 4 token，`H=4`（假设 TP=1） | 把 `q,k,v,f,gate,beta` 拼成 6 段送 `a2a_cp_to_hp`（`sections=[local_proj]*5 + [local_heads]`）；本地切片 conv 权重后跑 FLA `causal_conv1d` 与 `chunk_kda`；head-wise 做 `o_norm`；`a2a_hp_to_cp`（带 `thd_cp_a2a_inv`）还原 | 交换后每卡持有完整 16 token、`H/4=1` 个头；**`gate` 也进 A2A**，因为 `o_norm` 在回到序列分片之前执行 | 回到 `[B, 4, H]` 序列分片（`thd` 逆序恢复） | 漏传全局 `cu_seqlens=[0,10,16]` 则 `B0` 跨文档泄漏；`local_num_heads` 若不能被 CP 整除直接失败 |
| **A4 `LlamaFactory`**（GDN） | Contiguous `[B, 4, H]` | 先拆 q/k/v 防均匀 hidden-split 错位，再对 `q,k,v,z,b,a` 各发 **1 次** `SeqAllToAll4D(cp_group, x, 2, 1)`（共 6 次输入）；full seq 重拼 `mixed_qkv` 做 conv（权重按 `[key_dim, key_dim, value_dim]` 切）；调 `chunk_gated_delta_rule`；出口 1 次 A2A | 每张卡维护 6 次独立 `[B, 16, H/4, d]` 通信；packed 且 `B=1` 时还要先 `all_gather` `position_ids` | 回到 `[B, 4, H_v, d_v]` 序列分片 | 若强行合并 qkv 做均匀 hidden-split，按其源码注释会出现 rank 0 拿 `[Q+K]`、rank 1 拿 `[V]`；若无 `causal_conv1d_fn` 却带 `cu_seqlens` 则直接抛 `RuntimeError` |
| **A5 `prime-rl`**（Nemotron-H Mamba-2） | Contiguous `[B, 4, D]` | `sequence_to_head_parallel` 把 `[B,4,D]` reshape 为 `[4,B,4,D/4]` 后发 A2A（gate、time_step、conv 输入三段）；按切片取 conv 权重；`causal_conv1d` + `mamba_chunk_scan_combined` | 交换后每卡持有完整 16 token 与 `D/4` 通道（`num_heads`, `num_groups`, `intermediate_size` 均除以 `world_size`）；`seq_idx` 来自 `prepare_sequence_ids(cu_seqlens)` | `head_to_sequence_parallel` 回到 `[B, 4, D]` | 若总 head/group 数不能被 CP 整除，`//=` 阶段无显式断言直接出错；漏 `seq_idx` 则 `B0` 吃进 `A9` |
| **A5 `prime-rl`**（Qwen3.5 GDN） | Contiguous `[B, 4, H]` | **零 Q/K/V A2A**；用未切分的全局 `cu_seqlens=[0,10,16]` 调 FLA `build_cp_context`；将 `cp_context` 同时传给 `fla_causal_conv1d` 与 `chunk_gated_delta_rule` | 序列保持 4 token/卡不动，跨卡边界与状态摘要全部封装在外部 FLA `cp_context` 内 | 原地 `[B, 4, H_v]` 输出 | 若传入切分后的 local `cu_seqlens` 而非 pre-shard 全局边界（`_build_cp_context` 要求 `cu_seqlens_are_pre_shard` 为真），直接抛错且 `GPU 2/3` 边界全乱 |
| **A6 `miles`**（GDN / Kimi K3 KDA） | Megatron zigzag 半块（若 `--allgather-cp` 已给连续分片则跳过重排） | `zigzag_to_packed_shard` 调 `all_gather_into_tensor` 拼出全部 16 token 再 `index_select` 本卡 4 token；`build_fla_cp_context` 构造上下文；FLA `causal_short_conv` + `chunk_gated_delta_rule` / `chunk_kda` | 转换瞬间每卡短暂持有全部 16 token；随后切回 4 token/卡连续切片，由 FLA `cp_context` 处理 conv halo 与状态传递 | 反向逆映射回 zigzag 布局 | `Doc A(10), Doc B(6)` 若不能被 `cp_size=4` 整除会在 `_zigzag_maps` 直接 `assert` 失败；**GLM-5.3 的 `.kda` 未被写入 `cp_group`，虽做重排却无状态传递，导致 `A4/A8/B2` 状态全断** |

从表里能一眼看出 Ulysses 族的三家在细节上的微妙分岔：同样是把序列换到头维，`unsloth` 只打包递推必需的 5 个张量而把输出门 `z` 留在本地；`SkyRL` 把 6 段（含 `gate`）打包成 **1 次** A2A，换取在 head-wise 布局上就地做完 `o_norm`；`LlamaFactory` 则拆成 **6 次** 独立 A2A 且连 `z` 也送了过去。这个差异在第五节的反事实追问里会直接变成通信量账单。

### 2.2 同样面对 Zigzag：`pith-train` 与 `miles` 的两套重排与边界路径

混合架构里，full attention 偏爱 zigzag 负载均衡，线性注意力却要求每张卡拿到连续切片。`pith-train` 和 `miles` 都面对同一个「zigzag 进、contiguous 算、zigzag 出」的矛盾，但两家的通信原语和边界职责分道扬镳：

先把 A、B 暂时合成一篇，隔离布局转换本身。下方流程图中的 10+6 只示意全局块归属，不能直接通过两家的逐文档校验。

![R3 直接接收两块或先收齐八块再选 6、7](../pics/ecosystem-reference/relayout.svg)

**图 21**　单文档满足两家对齐约束。上图只画 R3 的接收，下面的全组缓冲按发送卡排列。换成两篇各 8 行时，miles 的镜像下标须在每篇内重新计算。 [高清 PNG](../pics/ecosystem-reference/relayout.png) · [源码依据](../pics/readme.md#fig-21)

<details>
<summary>展开流程图 · 两套布局还原路径</summary>

```mermaid
flowchart TD
    subgraph PT["A2 pith-train (ring 模式): all_to_all + 本仓显式 halo & kernel"]
        P0["Zigzag 入口: G0=[A0,A1,B4,B5], G1=[A2,A3,B2,B3], G2=[A4,A5,B0,B1], G3=[A6,A7,A8,A9]"]
        P1["all_to_all (_relayout): 仅交换 half-block 归属, 不聚合全流"]
        P2["Contiguous: G0=[A0..A3], G1=[A4..A7], G2=[A8,A9,B0,B1], G3=[B2..B5]"]
        P3["1-hop batch_isend_irecv: G0->G1 [A2,A3], G1->G2 [A6,A7], G2->G3 [B0,B1]"]
        P4["position-aware conv + g=-128 reset at B0 + SM90 CuTe / SM100 TIRx state all_gather"]
        P5["all_to_all (contiguous_to_zigzag): 回到 Zigzag 布局"]
        P0 --> P1 --> P2 --> P3 --> P4 --> P5
    end

    subgraph MI["A6 miles: all_gather + index_select + 委托 FLA cp_context"]
        M0["Zigzag 入口 (若 --allgather-cp 为假)"]
        M1["all_gather_into_tensor: 每卡短暂持有完整 16 token 全流"]
        M2["index_select: 挑出本卡连续 4 token"]
        M3["build_fla_cp_context: 接收全局 cu_seqlens"]
        M4["FLA causal_short_conv + chunk_gated_delta_rule / chunk_kda (无本地 halo 代码)"]
        M5["反向 _Relayout (all_gather + 逆索引) 回到 Zigzag"]
        M0 --> M1 --> M2 --> M3 --> M4 --> M5
    end
```

</details>

这里有一个极其关键的**源码事实**，专门纠正很多人对 `pith-train` 的直觉误判：`pith-train` 的 `cp_plan` 固定构造 `cu_seqlens = [0, seq_len]`，也就是说它的 GDN CP kernel 看到的其实是 **rank-local 单一序列**，并没有为每个 packed 文档单独建 CP context；跨文档的状态归零是靠在文档起点把门控 `g` 置成 `-128`（以及在 packed 卷积里走纯 PyTorch 的 position-aware conv，用 `positions >= K-1-i` 屏蔽跨文档 tap）来实现的。

另外，MWE 里刻意用了不等长文档 `Doc A(10)` 与 `Doc B(6)`，在 `CP=4` 时它们正好撞上了两家的整除门槛：`pith-train` 要求每个文档长度是 `2*cp_size = 8` 的倍数；`miles` 的 `_zigzag_maps` 断言每个文档长度能被 `cp_size = 4` 整除（且要能被 `2*cp_size = 8` 整除才真正走 zigzag 映射，否则按 contiguous 处理）。若把 MWE 的文档改成 `[Doc A=8, Doc B=8]` 就能同时满足两家；保留 `[10, 6]` 恰恰暴露了「为什么工程代码里经常在 packing 阶段强行对齐文档边界」。

---

## 三、两个决定成败的核心机制切片（简化伪代码）

由于本文以静态源码审计报告为唯一事实锚点，下面两段均为**示意伪代码（据源码审计契约简化，非逐字源码摘录）**，用来把最关键的张量边界变化钉死。

### 3.1 切片一：`pith-train` 的 `prepend_conv_state`（1-hop P2P conv halo）

在 `pith-train` 里，因为没有通过 Ulysses 把序列拼回完整长度，contiguous shard 上的短卷积必须自己跨卡借 `K - 1` 行（本文 MWE 中 `W = K = 3`，所以借 2 行）。前向借左侧尾巴，反向则把梯度的前 `K - 1` 行送回前一 rank 并累加到它的尾部：

```python
# 示意伪代码：据 pith-train cp_sequence.py 审计契约简化 (非逐字源码)
class PrependConvState(autograd.Function):
    @staticmethod
    def forward(ctx, x_local, k_minus_1, cp_group):
        # x_local: [B, S_local, C], 必须已处于 contiguous 序列分片
        # MWE (W=3 -> k_minus_1=2): GPU 1 收 GPU 0 的 [A2, A3]
        halo = p2p_shift_right_batch_isend_irecv(x_local[:, -k_minus_1:, :], cp_group)
        if cp_rank == 0:
            halo = torch.zeros_like(halo)      # GPU 0 左侧补 0 ([0, 0])
        ctx.k_minus_1, ctx.cp_group = k_minus_1, cp_group
        return torch.cat([halo, x_local], dim=1)  # 输出 [B, S_local + 2, C], 后续 conv 配 offset=2

    @staticmethod
    def backward(ctx, grad_out):
        k = ctx.k_minus_1
        grad_halo, grad_local = grad_out[:, :k, :], grad_out[:, k:, :]
        # 镜像回传：把本卡前 2 行梯度送给前一 rank，加回其最后 2 行
        recv_from_next = p2p_shift_left_batch_isend_irecv(grad_halo, ctx.cp_group)
        if cp_rank != cp_size - 1:
            grad_local[:, -k:, :] += recv_from_next
        return grad_local, None, None
```

![A6 的本地与跨卡梯度是 2 和 1，A7 则是 1 和 2](../pics/shared/halo-gradient.svg)

**图 31**　每个蓝框给对应输入贡献 1。R2 把 [1,2] 送回 R1，和 R1 已有的 [2,1] 相加。只看卷积，未加激活函数。FLA 用全组收集，pith-train 用邻居通信。 [高清 PNG](../pics/shared/halo-gradient.png) · [源码依据](../pics/readme.md#fig-31)

这段逻辑走完之后，**变化前** `GPU 1` 只有 `[A4, A5, A6, A7]`（长 4），**变化后**变成 `[A2, A3, A4, A5, A6, A7]`（长 6），随后带 `offset = K - 1 = 2` 喂给 `causal_conv1d`，输出再切回 4 token。漏掉这一步，`A4, A5`（`GPU 1`）、`A8, A9`（`GPU 2`）和 `B2, B3`（`GPU 3`）全部算错；而**跨文档卡 `GPU 2` 内部**从 `A9` 切到 `B0` 时，必须配合 position-aware conv 的 `positions >= K-1-i` 掩码，才能防止 `A8, A9` 污染 `B0, B1`。

### 3.2 切片二：`miles` 的 `detect_and_setup_hybrid_cp` 与 `zigzag_to_packed_shard`

下面这段伪代码把 `miles` 里最容易引发静默 bug 的两条机制放在一起：为什么 Kimi K3 的 KDA 走通了 CP，而 GLM-5.3 的 `.kda` 却没有拿到 `cp_group`？

```python
# 示意伪代码：据 miles hf_attention.py / cp_utils.py / glm5_next/kda.py 审计契约简化
def detect_and_setup_hybrid_cp(model, cp_group, cp_rank, cp_world_size) -> int:
    for mod in model.modules():
        # 关键过滤：只扫描 HuggingfaceAttention 实例，且只认 .linear_attn 属性！
        if isinstance(mod, HuggingfaceAttention) and hasattr(mod, "linear_attn"):
            mod.linear_attn.cp_group = cp_group
            mod.linear_attn.cp_rank = cp_rank
            mod.linear_attn.cp_world_size = cp_world_size
            mod.hybrid_cp = True
        # Glm5NextKDAAttention 继承 HuggingfaceAttention 但只有 self.kda (无 .linear_attn)
        # -> 跳过！cp_group 保持 None，build_gdn_cp_context() 返回 None，却自带 hybrid_cp=True

def zigzag_to_packed_shard(x_zigzag, cu_seqlens, cp_group):
    # _zigzag_maps 先断言每个文档长度 % cp_size == 0 且 cu[-1] == total
    full = all_gather_into_tensor(x_zigzag, group=cp_group)  # 每卡短暂持有完整 S token!
    idx = build_contiguous_indices_for_rank(cu_seqlens, cp_rank, cp_size)
    return full.index_select(dim=0, index=idx)               # 挑出本卡连续切片 [S/cp, ...]
```

**变化前**，`Glm5NextKDAAttention` 拿着 zigzag 分片且自标 `hybrid_cp=True`；**变化后**，它绕过了 `HuggingfaceAttention` 的默认全流重复计算并完成了布局重排，却因为 `cp_group` 为 `None` 拿不到 FLA `cp_context`，于是在连续切片上做了一次**没有状态传递的本地扫描**。相反，Kimi K3 的 `KimiK3KDAAttention` 根本不经过 `detect_and_setup_hybrid_cp`，它直接继承 `LinearAttentionLayer`，从构造函数参数 `pg_collection.cp` 拿到进程组并直接构造 `cp_context`。

---

## 四、三个最容易误判的生态陷阱

读这 12 个仓库时，最值得画一张独立警示图的是下面三处「名字与行为彻底错位」的陷阱：

<details>
<summary>展开流程图 · 三组实现与声明的差异</summary>

```mermaid
flowchart LR
    subgraph T1["陷阱 A: FlashQLA fork 与主线错位"]
        F1["PraMamba/FlashQLA @ ae953932"] --> F1a["含 cp_context.py (auto_cp=True); 零 rank/collective; 仅单卡内切子序列"]
        F2["QwenLM/FlashQLA main @ 0856fd58"] --> F2a["无 cp_context.py; 已重构出 chunk/cp/ 跨卡 CP"]
        F1 -.->|"两者不是同一套 CP!"| F2
    end

    subgraph T2["陷阱 B: prime-rl 文档说明与实现错位"]
        P1["CPSupport.reason 说明串"] --> P1a["声称: ulysses all-to-all on Q/K/V leaves kernel unchanged"]
        P2["Qwen3_5MoeGatedDeltaNet.forward"] --> P2a["实际: 零 Q/K/V A2A; 调用 FLA build_cp_context + cp_context"]
        P1 -.->|"说明写 Ulysses, 实际跑状态传递"| P2
    end

    subgraph T3["陷阱 C: miles 的 GLM-5.3 静默失配"]
        M1["KimiK3KDAAttention (继承 LinearAttentionLayer)"] --> M1a["构造时直取 pg_collection.cp -> FLA cp_context 正常"]
        M2["Glm5NextKDAAttention (继承 HuggingfaceAttention)"] --> M2a["只有 self.kda 无 .linear_attn -> 跳过扫描 cp_group=None"]
        M2a --> M2b["且 hybrid_cp=True -> 只重排布局, 无跨卡状态传递!"]
    end
```

</details>

| 陷阱 | 表面看到什么 | 实际源码事实 | 若误判会导致什么后果 |
| --- | --- | --- | --- |
| **陷阱 A：`FlashQLA` 版本/fork 错位** | 文件名 `cp_context.py`、参数 `auto_cp=True`、函数名 `intra_card_cp_preprocess` | 在 `PraMamba/FlashQLA@ae953932`（`be5a690` 的 docs-only 子提交，代码树相同，不在 `QwenLM` main 上），只有基于 `MULTI_PROCESSOR_COUNT` 的单卡启发式分段，无 `torch.distributed`、无 CP group、无 rank。同时 `QwenLM/FlashQLA` main 在审计时为 `0856fd58`，已重构出 `chunk/cp/` 跨卡 CP 且删去了 `cp_context.py` | 把单卡 SM 占用率优化当成分布式长序列方案，或者把 fork 基线的阴性结论错误套到 QwenLM main 上 |
| **陷阱 B：`prime-rl` `CPSupport.reason` 错位** | `Qwen3_5MoePreTrainedModel.cp_support` 与 dense `modeling_qwen3_5.py` 的 `CPSupport.reason` 均写「ulysses' all-to-all on Q/K/V leaves the linear-attention kernel unchanged」 | 严格说它不是 Python `"""` docstring，而是承担文档职责的 `CPSupport.reason` 字段。实际 `Qwen3_5MoeGatedDeltaNet.forward` 没有对 Q/K/V 做 all-to-all，而是把未切分的全局 `cu_seqlens` 传给 FLA `build_cp_context` 走状态传递。此外 `mamba.py` 顶层「每个 rank 需要完整序列」的注释仅对 Mamba-2 准确，不适用于 Qwen3.5 GDN | 误以为 Qwen3.5 在 `prime-rl` 里受限于 Ulysses 头数整除与全序列显存，或按 Ulysses 估算其通信带宽 |
| **陷阱 C：`miles` KDA 两路径分化** | 仓库里能搜到 `KimiK3KDAAttention` 和 `Glm5NextKDAAttention`，都挂着 KDA 与 CP 相关标志 | Kimi K3 继承 `LinearAttentionLayer`，`cp_group` 来自 `pg_collection.cp`，不经过 `detect_and_setup_hybrid_cp`；GLM-5.3 继承 `HuggingfaceAttention`，只有 `self.kda` 没有 `.linear_attn`，扫描时被跳过导致 `cp_group=None`、`build_gdn_cp_context()` 返回 `None`，但又设了 `hybrid_cp=True`，结果做布局重排却没有状态传递 | 拿 Kimi K3 的 CP 能力外推 GLM-5.3，训练时在 `A4/A8/B2` 等分片边界产生难以察觉的数值断层 |

顺带补两个容易混为一谈的 B 组边界：
- **`axolotl` 的外部委托**：仓库里有 `ContextParallelPlugin`、`recurrent_plan`（区分 `mixers` / `kda_mixers` / `mamba_mixers`）、`fla_mamba_mixers` 和 `wire_recurrent_layers`，但文档写明「backed by the standalone `ringmaster` package」，运行时构造 `RingmasterConfig` 并调用 `rm.setup`；安装入口为 `axolotl[ringmaster]` 或 `axolotl-ringmaster`，import 名是 `ringmaster`。核验仓库内实现时不能把外部 `ringmaster` 的 kernel 当作 `axolotl` 本体代码。
- **四家正交基础设施**：`DeepSpeed` 的 Ulysses SP 与 GLM-DSA full attention CP 均未接通 `segment_ki.py` 推理侧 GDN；`RL-Kernel` 的 `canonical_cp.py` 只处理 packed token layout 与 loss，GDN 仅为 CPU reference；`KDFlow` 的 `ring_attn_utils.py` 只包装 `ring_flash_attn`；`Liger-Kernel` 是算子库，无分布式 collective。

---

## 五、约束、隐藏边界与阴性搜索证据

这一节集中保留 A1 至 A6 与 B1 至 B3 的全部核验边界与易踩坑清单，方便选型或读源码时逐项排雷。

### 5.1 A 组（6 个真实现）的硬约束与 Gotchas

| 项目 | 关键约束与隐藏边界（源码事实） |
| --- | --- |
| **A1 `unsloth`** | ① **cache 不支持**：三条 forward（GDN/KDA/Lightning）在 `cache_params`/`cache` 非空时直接抛错；② **head 整除**：分别检查 `num_k_heads`/`num_v_heads`（GDN）、`num_heads`（KDA）、`num_attention_heads`（Lightning）；③ **packing 不一致**：GDN 支持 packing 但要求 conv 接受 `seq_idx`、scan 接受 `cu_seqlens`，**KDA 与 Lightning 直接拒绝 packing**；④ **ring 不能兜底**：存在线性 mixer 时 ring 分支抛 `NotImplementedError`，`backend=auto` 优先 Ulysses；⑤ **输入形状**：CP manager 只接受 `input_ids`（拒 `inputs_embeds`），packed 必须 `batch=1`；⑥ **no-cache**：`initial_state` 恒为 `None`，不输出 final state |
| **A2 `pith-train`** | ① **序列与文档对齐**：ring 模式要求 `sequence_length % (2*cp_size) == 0` 且每个 packed 文档长度均为 `2*cp_size` 倍数（`zigzag_varlen_index` / `cp_position_ids` 依赖它）；head 模式仅要求 `% cp_size`，但 full attention 的 `cp_head` 要求 head 数能被 CP 整除；② **GDN 几何限制**：`SUPPORTED_GEOMETRY` 只接受 q/k/v bf16、gate fp32、`K=V=128`、value heads 为 key heads 整数倍，仅 SM90（CuTe-DSL，FLA 0.5.2 结构，unrepeated key heads，`(HV,K,V+K)` affine map）与 SM100（TIRx，q/k repeat 到 value heads，每 value head 一份 fp32 payload）；③ **单跳 conv 假设**：`prepend_conv_state` 要求连续布局，仅从前一 rank 取 `K-1` 行；④ **文档 reset 机制**：`cp_plan` 固定构造 `cu_seqlens=[0, seq_len]`，靠文档起点 `g=-128` 重置状态；packed conv 走纯 PyTorch position-aware 实现（`positions >= K-1-i`） |
| **A3 `SkyRL`** | ① **KDA 几何与 TP/CP**：q/k 与 v 头数相等、head dim 相等；总头数被 TP 整除、`local_num_heads` 再被 CP 整除；② **packed 与配置**：`qkv_format == "thd"` 用全局 `cu_seqlens` 且要求 `batch=1`；配置字段包含 `linear_num_value_heads`、`linear_num_key_heads`、`linear_key_head_dim`、`linear_value_head_dim`、`linear_conv_kernel_dim`、`kda_gate_lower_bound`；③ **禁用项**：`inference_context` 直接 raise，`attention_mask` 被丢弃，`cp_comm_type` 被 `del`；④ **参数复制、计算切片**：conv 权重、`A_log`、`dt_bias` 在每个 CP rank 留整份（forward 切片、梯度由 DP×CP all-reduce 求和；checkpoint 按 head 维切分），不是 CP 参数分片 |
| **A4 `LlamaFactory`** | ① **缺少显式 head 断言**：`apply_gdn_attention` 只替换 forward，reshape/`tensor_split` 隐含要求 `num_k_heads`/`num_v_heads` 被 CP 整除，但没有全注意力那样的显式 `assert`；② **packing 依赖 FLA conv**：有 `cu_seqlens` 无 `causal_conv1d_fn` 时直接 `RuntimeError`；位置边界来自 all-gather 后的 `position_ids`；③ **通信次数易漏算**：6 输入 + 1 输出 = 7 次独立 `SeqAllToAll4D`，packed 且 `B=1` 带 `position_ids` 时前面还多 1 次 all-gather；④ **mask 边界**：GDN 分支不全局重建 2D padding mask（全注意力 Ulysses 仍留着 q/k/v 合并 TODO） |
| **A5 `prime-rl`** | ① **Mamba-2 隐式整除**：`NemotronHMamba2.forward` 直接 `num_heads //= world_size`、`num_groups //= world_size`，无显式断言；② **文档冲突**：`CPSupport.reason` 误写 Q/K/V all-to-all（见第四节陷阱 B）；③ **pre-shard 边界**：Qwen3.5 的 `_build_cp_context` 要求 `cu_seqlens_are_pre_shard` 为真，否则 raise；④ **入口协议**：`setup_model_cp` 要求模型实现 `set_context_parallel_attributes`，`cp_support` 拒绝 ring |
| **A6 `miles`** | ① **后端限制**：`gdn_kernel` 虽有 `fla`/`flashqla`，但 `cp_context is not None` 时非 `fla` 抛 `NotImplementedError`；KDA 固定走 `fla.ops.kda.chunk_kda`（传 `transpose_state_layout=True`；Blackwell 反向默认 `FLA_TILELANG=0` 仅属 kernel 选择）；② **整除门槛**：`_zigzag_maps` 断言每个文档长度被 `cp_size` 整除且 `cu[-1] == total`，能被 `2*cp_size` 整除才走 zigzag，否则按 contiguous；③ **重排显存峰值**：`_Relayout` 调 `all_gather_into_tensor` + `index_select`，每卡短暂持全流，仅 `--allgather-cp`（默认 `False`）由数据管线直给 contiguous 时跳过；④ **GLM-5.3 失配**：见第四节陷阱 C |

### 5.2 B 组委托、单卡基线与阴性搜索证据

- **B1 `axolotl`**：`ContextParallelConfig` 含 `size`、`backend`、`ulysses_size`、`ring_size`、`rotate_method`、`load_balance`、`ring_impl`、`shard_in_collator`，并同步平铺字段 `context_parallel_size`；`post_trainer_create` 调 `ringmaster` setup（`RingmasterMesh` 仅在 `ulysses_size > 1 and ring_size > 1` 时组合子 mesh）。硬条件：`micro_batch_size == 1` 或 `batch_flattening: true`；检测到 recurrent layer 时将 `config.use_cache` 临时置为 `False` 并在 unload 恢复；`cfg.deepspeed` 为真时禁用该插件（交回 Accelerate DeepSpeed Ulysses 轴）。版本口径差异：README 写 `torch >= 2.13`，插件调 `require_torch()` 的注释写 `hard gate: torch >= 2.11`，实际门槛在外部 `ringmaster.compat.require_torch` 中。
- **B2 `PraMamba/FlashQLA`（仅限 fork `ae953932`）**：高层 `chunk_gated_delta_rule` -> `ChunkGatedDeltaRuleFunction` -> `chunk_gated_delta_rule_fwd`（默认 `auto_cp=True`，高层 API 未暴露关闭开关）。启发式阈值：`batch_size > 1` 直接返回原状；仅当 `Be * H <= 40` 或 `Be * H <= 56 and max(num_chunks) >= 128` 才按 `MULTI_PROCESSOR_COUNT` 估算 `max_local_chunks` 并切分 `cp_cu_seqlens` 与映射 `seq_map_c2r`/`seq_map_r2c`，随后用 `warmup_threshold = -10.0`、`fallback_mask`、`fused_gdr_h`、`correct_initial_states` 修正初始态。另有一处 README 与代码差异：本地 README 写支持「SM90 or above」，但该 HEAD 的 import gate 只接受 `9.0`。

四家阴性仓库的源码搜索（`rg` 排除 `docs/` 与 `*.md`，分别搜 CP 组 `context_parallel|cp_size|ulysses` 与线性注意力组 `linear_attn|gated_delta|kda` 并检查文件交集）结果如下：

| 项目 | 源码搜索命中（源码事实） | 为什么不是线性注意力 CP |
| --- | --- | --- |
| **`DeepSpeed`** | `context_parallel` 命中 `GlmMoeDsaAttention`（`set_context_parallel_group`）；`ulysses` 命中 `ulysses_sp.py`；`linear_attn`、`gated_delta` 命中推理侧 `segment_ki.py` 与 tests；`kda` 仅出现于 tests | DSA 与 Ulysses SP 面向 full/通用 attention；`segment_ki.py` 的 FLA `fused_recurrent_gated_delta_rule` / `chunk_gated_delta_rule` 属于推理路径，文件内无 `sequence_parallel`/`context_parallel`，两组代码无交集 |
| **`RL-Kernel`** | `context_parallel`、`cp_size` 命中 `canonical_cp.py`（`packed_gather_indices`、`CPLayout`）及 config/validation；`linear_attn`、`gated_delta` 命中 `GatedDeltaRuleRecurrentStepOp` CPU reference | `canonical_cp` 只服务于 GPT 的 packed token layout 与 loss 缩放；线性注意力代码是 CPU 单 token/sequence 循环，无跨文件交集 |
| **`KDFlow`** | 六个关键词在源码中均无命中；`ring attention` 命中 `ring_attn_utils.py`（`update_ring_attn_params`、`get_tensor_in_current_ring_attn_rank`）与 `fsdp_strategy.py`（`setup_ring_attn`） | 只用 `ring_flash_attn` 替换 HF full attention 并按 rank 切 shard，没有 GDN/KDA 状态传递 |
| **`Liger-Kernel`** | `context_parallel`、`cp_size`、`linear_attn`、`gated_delta`、`kda` 无命中；`ulysses` 仅命中 `LigerTiledMLPFunction` 注释、benchmark 脚本外链与测试语料 | 纯算子库，无分布式 collective；`apply_liger_kernel_to_qwen3_5` 只补 norm/SwiGLU/loss，且注释说明 hybrid attention 的 RoPE 尚未支持 |

---

## 六、三个反事实追问：把直觉逼到公式与边界上

### 6.1 如果 `LlamaFactory` 把 `z` 踢出 6 路 `SeqAllToAll4D` 留在本地，通信量和复杂度怎么变？

以下为**公式推导（标注假设与单位，明确未做 GPU 实测）**。

设 batch 为 $B$、全局序列长度为 $S$、`CP = N`、key/value head dim 为 $d_k = d_v = 128$、头数为 $H_k$ 与 $H_v$，总宽度 $D_k = H_k d_k$、$D_v = H_v d_v$，所有交换张量元素字节数统一取 $e$（如 bf16 下 $e = 2$ bytes；即便 `a, b` 实际用 fp32，因为 $H_v = D_v/128$ 很小，对百分比的影响也在小数点后 1% 量级）。对于一个本地形状 $[B, S/N, H, d]$ 的张量，单 rank 在 `SeqAllToAll4D` 中的真实跨卡发送字节数为：

$$
\text{Bytes}_{\text{rank}}(\text{tensor}) = B \cdot \frac{S}{N} \cdot (H d) \cdot e \cdot \frac{N-1}{N}\quad [\text{bytes}]
$$

`LlamaFactory` 在 GDN 前向中分别交换 `q`（宽 $D_k$）、`k`（宽 $D_k$）、`v`（宽 $D_v$）、`z`（宽 $D_v$）、`b`（宽 $H_v$）、`a`（宽 $H_v$），返回时再交换 `out`（宽 $D_v$）。由于每个张量的公共因子 $B \cdot \frac{S}{N} \cdot e \cdot \frac{N-1}{N}$ 完全相同，直接比较每 token 的通信宽度即可：

| 头配置场景 | 含 `z` 输入宽度 | 去掉 `z` 输入宽度 | **输入 A2A 降幅** | **前向总 A2A 降幅（含 `out`）** | collective 次数变化（不含可选 `position_ids` AG） |
| --- | --- | --- | --- | --- | --- |
| **GVA 2:1（本文 MWE：$H_k=4, H_v=8, D_k=512, D_v=1024$）** | $512+512+1024+1024+16 = 3088$ | $2064$ | **$-33.16\%$**（省近 1/3） | **$-24.90\%$**（省近 1/4） | `6 + 1 = 7` 次 -> `5 + 1 = 6` 次 |
| **对称头（$H_k=H_v, D_k=D_v$）** | $4 D_v + 2 D_v/128 = 4.0156\,D_v$ | $3.0156\,D_v$ | **$-24.90\%$** | **$-19.94\%$** | `6 + 1 = 7` 次 -> `5 + 1 = 6` 次 |

反向传播对称地省掉一次 `grad_z` 的 `SeqAllToAll4D`，所以前反向总 A2A 字节降幅同样是 GVA 2:1 场景下约 **24.90%**、对称头场景下约 **19.94%**。

代码复杂度上（**合理推断**），改动非常小：`z` 只在 gated output norm 阶段与 `out` 相乘，而 `unsloth` 已经验证了「把 `z` 留在本地、等 `out` 回到 `[B, S/N, H_v, d_v]` 后再做 gated norm」完全等价。只有当你想把 `o_norm` 融合在 head-sharded 区域内部（如 `SkyRL` 把 `gate` 放进 A2A，在 `a2a_hp_to_cp` 之前算完 `o_norm`）时，才需要把 `gate`/`z` 一起送过去。另外，把 `z` 踢出后 `q, k, v, b, a` 仍然是 5 次独立 collective；若想进一步消减 NCCL launch 延迟，还得像 `unsloth` 或 `SkyRL` 那样做通道打包（从 6 次降到 2 次）。

### 6.2 同名都叫「CP」，为什么 `PraMamba/FlashQLA` 的单卡 `auto_cp` 与分布式 CP 是两个物种？

基于**源码事实**，可以把两者沿四个正交维度拉开：

| 对比维度 | 分布式 CP（A 组 6 家；以及 `QwenLM/FlashQLA` 主线 `chunk/cp/`） | 单卡 `auto_cp`（`PraMamba/FlashQLA @ ae953932`） |
| --- | --- | --- |
| **显存容量** | 激活按 `CP` 张 GPU 分片，突破单卡显存墙（状态传递全程每卡只持 `S/CP`；Ulysses 投影阶段为 `S/CP`） | 全程位于**同一张 GPU**；完整 `S` token 激活与参数全在单卡，还额外增加 `cp_cu_seqlens`、`seq_map_c2r`/`seq_map_r2c` 及修正态缓冲 |
| **跨设备通信** | 依赖 NVLink/IB 上的 `All-to-All`、`All-Gather` 或 1-hop `batch_isend_irecv` | **零** `torch.distributed`、**零** CP group、**零** rank 间通信；代价是卡内 HBM 读写与额外 warmup/修正 kernel |
| **扩展目标** | 用多卡算力与多卡显存换取更长上下文与更高吞吐 | 仅在单卡 `Be * H <= 40`（或 `Be * H <= 56` 且最长 chunk 数 `>= 128`）时，用重复 warmup 算力换取更高的 **SM 占用率**（`MULTI_PROCESSOR_COUNT`） |
| **工程误用风险** | 真正的分布式限制（head 整除、文档对齐、跨卡带宽瓶颈） | 拿它做长上下文扩容规划会直接 OOM；拿它与分布式 CP 对比吞吐或把它当成 `QwenLM` main 的现状，会得出完全错误的结论 |

### 6.3 同样把 Megatron zigzag 转成 contiguous，`miles` 与 `pith-train` 的通信和峰值显存差在哪里？

以下为**公式推导（标注假设与单位，明确未做 GPU 实测）**。设全局 token 数为 $S$、hidden 维为 $D$、`CP = N`、元素字节数为 $e$（每卡本地分片大小 $M = \frac{S}{N} D e$ bytes）。

- **`pith-train`（`_relayout` 的 `all_to_all`）**：仅在 rank 之间交换需要搬家的 half-block 归属。以均匀 zigzag（每卡前后各 1 个半块，大小 $M/2$）为例，单卡发送上限不超过本地分片 $M$（如本文 `CP=4` 的 MWE 中，`GPU 0/2` 各有 1 个半块原地不动、各发 $M/2$，而 `GPU 1/3` 各发 $M$，全组平均发送量为 $0.75 M$；对更大偶数 $N$，全组最多仅 2 个半块原地不动，平均发送量接近 $M$），**无需在单卡上同时物化完整 $N \cdot M = S D e$ 的激活张量**。
- **`miles`（`zigzag_to_packed_shard` 的 `all_gather_into_tensor` + `index_select`）**：每张卡先收集全部 $N$ 张卡的本地分片，通信量约为 $\frac{N-1}{N} (N M) = (N-1) M$ bytes，**瞬时显存峰值必须腾出完整 $S D e$ 字节**，再 `index_select` 回 $M$ 字节。

按上述假设，当 `CP = N = 4` 时，`miles` 的单次重排平均发送量（$3M$）是 `pith-train`（$0.75M$）的 **$4$ 倍**；对一般偶数 $N$，`miles` 约是 `pith-train` 的 $N-1$ 至 $N$ 倍（且多出整条序列的瞬时显存峰值）。这正是 `miles` 提供 `--allgather-cp` 参数让数据管线直接吐出 contiguous shard 以跳过该重排的工程动机（**合理推断**）；同时，由于 `all_gather_into_tensor` 配合 `index_select` 实现简单、不依赖对称 half-block 的复杂点对点下标计算，它在小 `CP`、非对称文档场景下的代码维护成本更低（**作者个人判断**）。

---

## 七、四条可迁移的分布式系统设计原则

1. **按「状态切没切」分类，不要按「名字叫什么」分类。** `unsloth`、`SkyRL`、`LlamaFactory`、`prime-rl`(Mamba-2) 在搬激活，`pith-train`、`miles`、`prime-rl`(GDN) 在搬状态，`PraMamba/FlashQLA` 压根没跨卡。评估任何框架的 CP 能力，先看 `conv1d` 发生在 full sequence 还是 shard 上：要不要 halo，直接暴露了真相。
2. **输出门 `z` 的归属位置，应该跟着 `o_norm` 走而不是跟着 `q/k/v` 走。** 在 Ulysses 方案里，如果 gated norm 在输出 A2A 之后执行（`unsloth`），把 `z` 留在本地能白省约 1/4 到 1/3 的前向通信；只有把 `o_norm` 推进 head-sharded 区域时（`SkyRL`），才值得打包携带 `gate`。
3. **跨层隐式约定是静默 bug 的温床。** `miles` 的 GLM-5.3 只因继承 `HuggingfaceAttention` 且叫 `.kda` 不叫 `.linear_attn`，就同时踩中了「跳过 `cp_group` 注入」和「保留 `hybrid_cp=True` 跳过兜底」两个条件。分布式注入应采用显式接口契约或启动期断言（类似 `prime-rl` 的 `set_context_parallel_attributes`），而不是靠 `hasattr(mod, "linear_attn")` 做 duck-typing。
4. **文档、fork 与主线基线必须随结论一起锁死。** `prime-rl` 的 `CPSupport.reason`、`axolotl` 的 `torch >= 2.13 vs 2.11`、`PraMamba/FlashQLA` 的 `SM90 or above vs 9.0` 以及它与 `QwenLM/FlashQLA` main 的架构分叉，都说明「静态读码」只有绑定到确切 40 位 commit 和实现行号，才不会在三个月后变成误导人的二手传闻。

---

## 附录：参考源码与核验口径

### A. 核验口径与证据边界

- **审计方法**：全篇结论均来自静态源码阅读与本地 `rg` 搜索（排除 `docs/` 与 `*.md`），**未运行 GPU、未编译 kernel、未验证数值等价性、未做显存/吞吐 benchmark**。源码注释/说明串与实际实现冲突时，一律以实现代码为准并在正文显式记录。
- **A 组（6 个非 PraMamba 上游克隆仓库）**：本地 `HEAD` 与下表引用 commit 逐一核对一致，无源码修改（工作树仅可能含未跟踪分析文件/`docs/`/`CLAUDE.md`）。
- **B 组（委托、fork 与阴性边界）**：
  - `axolotl`：公开链接固定到上游可达 commit `d57914cf6cf5f5673faabe150560cfed84775c73`；本地审计 HEAD 为 `ab4aece2e2d69f98f950ecdded194f80326ddc3d`，`git diff --name-status d57914cf6cf5f5673faabe150560cfed84775c73..HEAD` 仅涉及 `.claude/**` 与 `CLAUDE.md`，源码树与上游审计基线一致。此外，README 写「Requires torch >= 2.13」，插件注释写「hard gate: torch >= 2.11」，实际校验位于外部依赖 `ringmaster.compat.require_torch`；实际 CP kernel 与通信均在外部 `axolotl-ringmaster`（import 名 `ringmaster`）中，不在本仓。
  - `FlashQLA`：本文链接固定到 **`PraMamba/FlashQLA`** fork commit `ae9539325893b8638421ad8387dba314195e5483`（本地 HEAD 同号；它是 `be5a690...` 的 docs-only 子提交，代码树相同，**不在 `QwenLM` main 上**）。本次审计时 `QwenLM/FlashQLA` main 为 `0856fd584528017f1085036df32efe85e0582b1f`，已重构出 `chunk/cp/` 跨卡 CP 且不存在 `cp_context.py`；本篇 B2 结论不代表 `QwenLM` main 现状。本地 README 写「SM90 or above」，但 `ae953932` 的 import gate 仅接受 `9.0`。
  - `DeepSpeed` / `RL-Kernel` / `KDFlow` / `Liger-Kernel`：结论为「在这些本地基线上未找到线性注意力 CP」，不是数学证明，也不排除外部插件或后续提交补齐。
- **外部依赖边界**：`SkyRL`、`LlamaFactory`、`prime-rl`（Qwen3.5）、`miles` 均依赖外部 FLA（及 `mamba_ssm`）内核，`SkyRL` 还复用 Megatron-Core 的 `a2a_cp_to_hp` / `a2a_hp_to_cp` / `get_parameter_local_cp`；`pith-train` 的底层 CUDA/CuTe/TIRx 实现细节不在本仓核验范围内，本文仅记录 Python 侧分发与形状契约。

### B. 12 个仓库固定 40 位 Commit 基线

| 编号与仓库 | 固定 40 位 commit | 备注 |
| --- | --- | --- |
| A1 `unslothai/unsloth` | [`67c1a8d2f94c67667eb6efeecfc9e623d9073bf5`](https://github.com/unslothai/unsloth/commit/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5) | 上游 HEAD 一致 |
| A2 `mlc-ai/pith-train` | [`3110943ec2366365fd8d7a73f3b15ecc075b4374`](https://github.com/mlc-ai/pith-train/commit/3110943ec2366365fd8d7a73f3b15ecc075b4374) | 上游 HEAD 一致 |
| A3 `NovaSky-AI/SkyRL` | [`cda9d6dca54942acdd681c2f6871a4e05ff42381`](https://github.com/NovaSky-AI/SkyRL/commit/cda9d6dca54942acdd681c2f6871a4e05ff42381) | 上游 HEAD 一致 |
| A4 `hiyouga/LlamaFactory` | [`6f0ec85c4aca070985c00aaf9f4984f6d84bc759`](https://github.com/hiyouga/LlamaFactory/commit/6f0ec85c4aca070985c00aaf9f4984f6d84bc759) | 上游 HEAD 一致 |
| A5 `PrimeIntellect-ai/prime-rl` | [`43b4e2bd1334267208fb708e830b415a24f94acc`](https://github.com/PrimeIntellect-ai/prime-rl/commit/43b4e2bd1334267208fb708e830b415a24f94acc) | 上游 HEAD 一致 |
| A6 `radixark/miles` | [`693d7cb74c022d1805981407df33bc5cef7fc663`](https://github.com/radixark/miles/commit/693d7cb74c022d1805981407df33bc5cef7fc663) | 上游 HEAD 一致 |
| B1 `axolotl-ai-cloud/axolotl` | [`d57914cf6cf5f5673faabe150560cfed84775c73`](https://github.com/axolotl-ai-cloud/axolotl/commit/d57914cf6cf5f5673faabe150560cfed84775c73) | 本地 HEAD `ab4aece2e2d69f98f950ecdded194f80326ddc3d`（仅 `.claude/**` 与 `CLAUDE.md` 差异） |
| B2 `PraMamba/FlashQLA` | [`ae9539325893b8638421ad8387dba314195e5483`](https://github.com/PraMamba/FlashQLA/commit/ae9539325893b8638421ad8387dba314195e5483) | `be5a690...` 的 docs-only 子提交；`QwenLM/FlashQLA` main 审计时为 `0856fd584528017f1085036df32efe85e0582b1f` |
| B3 `deepspeedai/DeepSpeed` | [`467da17cf7552a3aac316620d7e295e461f4c0eb`](https://github.com/deepspeedai/DeepSpeed/commit/467da17cf7552a3aac316620d7e295e461f4c0eb) | 本地 HEAD 一致 |
| B3 `RL-Align/RL-Kernel` | [`b0bf7e8039ebb87b1d037be2903723c7e2b32a79`](https://github.com/RL-Align/RL-Kernel/commit/b0bf7e8039ebb87b1d037be2903723c7e2b32a79) | 本地 HEAD 一致 |
| B3 `songmzhang/KDFlow` | [`e9b3ffddded106355fd3a02d4f1982df858929cd`](https://github.com/songmzhang/KDFlow/commit/e9b3ffddded106355fd3a02d4f1982df858929cd) | 本地 HEAD 一致 |
| B3 `linkedin/Liger-Kernel` | [`2a42004600d54f8ba43c36740a4b05f45a36071b`](https://github.com/linkedin/Liger-Kernel/commit/2a42004600d54f8ba43c36740a4b05f45a36071b) | 本地 HEAD 一致 |

### C. 完整参考源码索引（按仓库分组，全部固定 40 位 Commit）

> 下方完整保留了审计锚点中全部 198 条去重后的 40 位 commit 源码行号链接，按仓库与文件分组归档。

#### A1 unsloth（`unslothai/unsloth`）

- `unsloth/context_parallel.py`：[`L108-L127`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/context_parallel.py#L108-L127)、[`L279-L307`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/context_parallel.py#L279-L307)、[`L1019-L1032`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/context_parallel.py#L1019-L1032)、[`L1025-L1032`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/context_parallel.py#L1025-L1032)、[`L1089-L1100`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/context_parallel.py#L1089-L1100)、[`L1173-L1200`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/context_parallel.py#L1173-L1200)
- `unsloth/utils/ulysses.py`：[`L24-L52`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses.py#L24-L52)、[`L108-L115`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses.py#L108-L115)
- `unsloth/utils/ulysses_hybrid.py`：[`L46-L76`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L46-L76)、[`L79-L100`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L79-L100)、[`L116-L135`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L116-L135)、[`L152-L164`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L152-L164)、[`L167-L172`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L167-L172)、[`L167-L291`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L167-L291)、[`L168-L172`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L168-L172)、[`L175-L291`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L175-L291)、[`L185-L186`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L185-L186)、[`L198-L215`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L198-L215)、[`L218-L262`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L218-L262)、[`L229-L240`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L229-L240)、[`L229-L262`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L229-L262)、[`L264-L291`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L264-L291)、[`L288-L288`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L288-L288)、[`L349-L386`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L349-L386)、[`L413-L419`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L413-L419)、[`L415-L419`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L415-L419)、[`L445-L447`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L445-L447)、[`L450-L453`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L450-L453)、[`L455-L465`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L455-L465)、[`L462-L462`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L462-L462)、[`L483-L488`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L483-L488)、[`L485-L488`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L485-L488)、[`L499-L502`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L499-L502)、[`L513-L531`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L513-L531)、[`L531-L531`](https://github.com/unslothai/unsloth/blob/67c1a8d2f94c67667eb6efeecfc9e623d9073bf5/unsloth/utils/ulysses_hybrid.py#L531-L531)

#### A2 pith-train（`mlc-ai/pith-train`）

- `pithtrain/kernels/gated_delta_rule_cp.py`：[`L7-L25`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/kernels/gated_delta_rule_cp.py#L7-L25)、[`L39-L45`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/kernels/gated_delta_rule_cp.py#L39-L45)、[`L39-L50`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/kernels/gated_delta_rule_cp.py#L39-L50)、[`L39-L90`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/kernels/gated_delta_rule_cp.py#L39-L90)、[`L75-L90`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/kernels/gated_delta_rule_cp.py#L75-L90)、[`L161-L174`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/kernels/gated_delta_rule_cp.py#L161-L174)
- `pithtrain/models/qwen35_moe.py`：[`L188-L196`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/models/qwen35_moe.py#L188-L196)、[`L188-L213`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/models/qwen35_moe.py#L188-L213)、[`L197-L202`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/models/qwen35_moe.py#L197-L202)、[`L206-L209`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/models/qwen35_moe.py#L206-L209)、[`L210-L213`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/models/qwen35_moe.py#L210-L213)、[`L515-L520`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/models/qwen35_moe.py#L515-L520)
- `pithtrain/modules/training.py`：[`L141-L145`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/modules/training.py#L141-L145)、[`L347-L350`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/modules/training.py#L347-L350)、[`L347-L353`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/modules/training.py#L347-L353)
- `pithtrain/operators/cp_head.py`：[`L56-L66`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/cp_head.py#L56-L66)
- `pithtrain/operators/cp_sequence.py`：[`L77-L84`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/cp_sequence.py#L77-L84)、[`L165-L189`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/cp_sequence.py#L165-L189)、[`L245-L258`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/cp_sequence.py#L245-L258)、[`L245-L266`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/cp_sequence.py#L245-L266)、[`L261-L266`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/cp_sequence.py#L261-L266)、[`L275-L282`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/cp_sequence.py#L275-L282)、[`L302-L310`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/cp_sequence.py#L302-L310)
- `pithtrain/operators/gated_delta_rule.py`：[`L54-L57`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/gated_delta_rule.py#L54-L57)、[`L66-L78`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/gated_delta_rule.py#L66-L78)、[`L81-L109`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/gated_delta_rule.py#L81-L109)、[`L112-L124`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/gated_delta_rule.py#L112-L124)、[`L112-L160`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/gated_delta_rule.py#L112-L160)、[`L320-L353`](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/gated_delta_rule.py#L320-L353)

#### A3 SkyRL（`NovaSky-AI/SkyRL`）

- `skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py`：[`L19-L25`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L19-L25)、[`L23-L25`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L23-L25)、[`L27-L30`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L27-L30)、[`L39-L43`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L39-L43)、[`L102-L102`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L102-L102)、[`L104-L110`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L104-L110)、[`L112-L115`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L112-L115)、[`L112-L129`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L112-L129)、[`L120-L129`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L120-L129)、[`L124-L129`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L124-L129)、[`L231-L242`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L231-L242)、[`L244-L248`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L244-L248)、[`L250-L261`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L250-L261)、[`L263-L341`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L263-L341)、[`L275-L277`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L275-L277)、[`L289-L305`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L289-L305)、[`L294-L305`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L294-L305)、[`L310-L311`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L310-L311)、[`L319-L334`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L319-L334)、[`L336-L340`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L336-L340)、[`L338-L340`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L338-L340)、[`L343-L371`](https://github.com/NovaSky-AI/SkyRL/blob/cda9d6dca54942acdd681c2f6871a4e05ff42381/skyrl/backends/skyrl_train/patches/megatron/mcore_ext/kda.py#L343-L371)

#### A4 LlamaFactory（`hiyouga/LlamaFactory`）

- `src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py`：[`L78-L84`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L78-L84)、[`L78-L255`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L78-L255)、[`L94-L117`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L94-L117)、[`L105-L117`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L105-L117)、[`L125-L147`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L125-L147)、[`L131-L147`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L131-L147)、[`L149-L170`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L149-L170)、[`L149-L203`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L149-L203)、[`L172-L196`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L172-L196)、[`L181-L185`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L181-L185)、[`L229-L240`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L229-L240)、[`L248-L250`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L248-L250)、[`L258-L271`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L258-L271)
- `src/llamafactory/v1/plugins/model_plugins/parallelization/seq_comm.py`：[`L25-L59`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/seq_comm.py#L25-L59)
- `src/llamafactory/v1/plugins/model_plugins/parallelization/sequence_parallel.py`：[`L37-L44`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/sequence_parallel.py#L37-L44)、[`L42-L42`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/sequence_parallel.py#L42-L42)
- `src/llamafactory/v1/plugins/model_plugins/parallelization/ulysses.py`：[`L127-L134`](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/ulysses.py#L127-L134)

#### A5 prime-rl（`PrimeIntellect-ai/prime-rl`）

- `src/prime_rl/trainer/models/nemotron_h/mamba.py`：[`L1-L7`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/nemotron_h/mamba.py#L1-L7)、[`L19-L34`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/nemotron_h/mamba.py#L19-L34)、[`L19-L52`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/nemotron_h/mamba.py#L19-L52)、[`L127-L135`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/nemotron_h/mamba.py#L127-L135)、[`L137-L247`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/nemotron_h/mamba.py#L137-L247)、[`L156-L186`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/nemotron_h/mamba.py#L156-L186)、[`L156-L205`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/nemotron_h/mamba.py#L156-L205)、[`L176-L205`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/nemotron_h/mamba.py#L176-L205)、[`L207-L213`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/nemotron_h/mamba.py#L207-L213)、[`L224-L238`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/nemotron_h/mamba.py#L224-L238)
- `src/prime_rl/trainer/models/nemotron_h/modeling_nemotron_h.py`：[`L136-L140`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/nemotron_h/modeling_nemotron_h.py#L136-L140)
- `src/prime_rl/trainer/models/qwen3_5/modeling_qwen3_5.py`：[`L141-L150`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/qwen3_5/modeling_qwen3_5.py#L141-L150)
- `src/prime_rl/trainer/models/qwen3_5_moe/modeling_qwen3_5_moe.py`：[`L130-L147`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L130-L147)、[`L149-L228`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L149-L228)、[`L162-L183`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L162-L183)、[`L176-L183`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L176-L183)、[`L176-L208`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L176-L208)、[`L197-L208`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L197-L208)、[`L602-L611`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L602-L611)、[`L665-L673`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/trainer/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L665-L673)
- `src/prime_rl/utils/cp.py`：[`L41-L56`](https://github.com/PrimeIntellect-ai/prime-rl/blob/43b4e2bd1334267208fb708e830b415a24f94acc/src/prime_rl/utils/cp.py#L41-L56)

#### A6 miles（`radixark/miles`）

- `miles/utils/args/configs/train.py`：[`L215-L215`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles/utils/args/configs/train.py#L215-L215)
- `miles_plugins/models/cp_utils.py`：[`L39-L48`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/cp_utils.py#L39-L48)、[`L65-L68`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/cp_utils.py#L65-L68)、[`L75-L80`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/cp_utils.py#L75-L80)、[`L103-L121`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/cp_utils.py#L103-L121)、[`L103-L130`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/cp_utils.py#L103-L130)、[`L124-L131`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/cp_utils.py#L124-L131)
- `miles_plugins/models/glm5_next/kda.py`：[`L131-L149`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/glm5_next/kda.py#L131-L149)
- `miles_plugins/models/hf_attention.py`：[`L48-L50`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/hf_attention.py#L48-L50)、[`L100-L113`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/hf_attention.py#L100-L113)、[`L184-L197`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/hf_attention.py#L184-L197)、[`L184-L201`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/hf_attention.py#L184-L201)
- `miles_plugins/models/kimi_k3/layers.py`：[`L248-L263`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/kimi_k3/layers.py#L248-L263)
- `miles_plugins/models/linear_attn.py`：[`L62-L117`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L62-L117)、[`L82-L93`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L82-L93)、[`L96-L101`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L96-L101)、[`L96-L117`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L96-L117)、[`L120-L141`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L120-L141)、[`L174-L199`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L174-L199)、[`L309-L317`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L309-L317)、[`L467-L478`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L467-L478)、[`L504-L506`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L504-L506)、[`L504-L566`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L504-L566)、[`L504-L575`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L504-L575)、[`L508-L521`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L508-L521)、[`L554-L566`](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/linear_attn.py#L554-L566)

#### B1 axolotl（`axolotl-ai-cloud/axolotl`）

- `src/axolotl/integrations/context_parallel/README.md`：[`L9-L10`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/README.md#L9-L10)、[`L73-L78`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/README.md#L73-L78)、[`L85-L91`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/README.md#L85-L91)
- `src/axolotl/integrations/context_parallel/args.py`：[`L16-L67`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/args.py#L16-L67)、[`L80-L103`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/args.py#L80-L103)
- `src/axolotl/integrations/context_parallel/plugin.py`：[`L9-L17`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/plugin.py#L9-L17)、[`L54-L60`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/plugin.py#L54-L60)、[`L69-L75`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/plugin.py#L69-L75)、[`L77-L77`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/plugin.py#L77-L77)、[`L79-L87`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/plugin.py#L79-L87)、[`L89-L160`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/plugin.py#L89-L160)、[`L100-L108`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/plugin.py#L100-L108)、[`L124-L160`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/plugin.py#L124-L160)、[`L140-L160`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/plugin.py#L140-L160)、[`L153-L160`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/plugin.py#L153-L160)、[`L219-L234`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/plugin.py#L219-L234)、[`L267-L277`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/plugin.py#L267-L277)、[`L279-L293`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/integrations/context_parallel/plugin.py#L279-L293)
- `src/axolotl/monkeypatch/models/mamba_utils.py`：[`L16-L31`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/monkeypatch/models/mamba_utils.py#L16-L31)、[`L21-L31`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/monkeypatch/models/mamba_utils.py#L21-L31)、[`L49-L70`](https://github.com/axolotl-ai-cloud/axolotl/blob/d57914cf6cf5f5673faabe150560cfed84775c73/src/axolotl/monkeypatch/models/mamba_utils.py#L49-L70)

#### B2 FlashQLA fork 基线（`PraMamba/FlashQLA`，非 `QwenLM` main）

- `flash_qla/ops/gated_delta_rule/chunk/__init__.py`：[`L17-L64`](https://github.com/PraMamba/FlashQLA/blob/ae9539325893b8638421ad8387dba314195e5483/flash_qla/ops/gated_delta_rule/chunk/__init__.py#L17-L64)、[`L113-L142`](https://github.com/PraMamba/FlashQLA/blob/ae9539325893b8638421ad8387dba314195e5483/flash_qla/ops/gated_delta_rule/chunk/__init__.py#L113-L142)、[`L181-L235`](https://github.com/PraMamba/FlashQLA/blob/ae9539325893b8638421ad8387dba314195e5483/flash_qla/ops/gated_delta_rule/chunk/__init__.py#L181-L235)
- `flash_qla/ops/gated_delta_rule/chunk/cp_context.py`：[`L11-L14`](https://github.com/PraMamba/FlashQLA/blob/ae9539325893b8638421ad8387dba314195e5483/flash_qla/ops/gated_delta_rule/chunk/cp_context.py#L11-L14)、[`L17`](https://github.com/PraMamba/FlashQLA/blob/ae9539325893b8638421ad8387dba314195e5483/flash_qla/ops/gated_delta_rule/chunk/cp_context.py#L17)、[`L17-L163`](https://github.com/PraMamba/FlashQLA/blob/ae9539325893b8638421ad8387dba314195e5483/flash_qla/ops/gated_delta_rule/chunk/cp_context.py#L17-L163)、[`L32-L103`](https://github.com/PraMamba/FlashQLA/blob/ae9539325893b8638421ad8387dba314195e5483/flash_qla/ops/gated_delta_rule/chunk/cp_context.py#L32-L103)、[`L82-L103`](https://github.com/PraMamba/FlashQLA/blob/ae9539325893b8638421ad8387dba314195e5483/flash_qla/ops/gated_delta_rule/chunk/cp_context.py#L82-L103)、[`L106-L115`](https://github.com/PraMamba/FlashQLA/blob/ae9539325893b8638421ad8387dba314195e5483/flash_qla/ops/gated_delta_rule/chunk/cp_context.py#L106-L115)、[`L106-L163`](https://github.com/PraMamba/FlashQLA/blob/ae9539325893b8638421ad8387dba314195e5483/flash_qla/ops/gated_delta_rule/chunk/cp_context.py#L106-L163)、[`L121-L131`](https://github.com/PraMamba/FlashQLA/blob/ae9539325893b8638421ad8387dba314195e5483/flash_qla/ops/gated_delta_rule/chunk/cp_context.py#L121-L131)、[`L121-L134`](https://github.com/PraMamba/FlashQLA/blob/ae9539325893b8638421ad8387dba314195e5483/flash_qla/ops/gated_delta_rule/chunk/cp_context.py#L121-L134)、[`L136-L163`](https://github.com/PraMamba/FlashQLA/blob/ae9539325893b8638421ad8387dba314195e5483/flash_qla/ops/gated_delta_rule/chunk/cp_context.py#L136-L163)

#### B3 DeepSpeed（`deepspeedai/DeepSpeed`）

- `deepspeed/models/glm_moe_dsa/attention.py`：[`L29-L34`](https://github.com/deepspeedai/DeepSpeed/blob/467da17cf7552a3aac316620d7e295e461f4c0eb/deepspeed/models/glm_moe_dsa/attention.py#L29-L34)、[`L29-L54`](https://github.com/deepspeedai/DeepSpeed/blob/467da17cf7552a3aac316620d7e295e461f4c0eb/deepspeed/models/glm_moe_dsa/attention.py#L29-L54)
- `deepspeed/module_inject/segment_ki.py`：[`L667-L690`](https://github.com/deepspeedai/DeepSpeed/blob/467da17cf7552a3aac316620d7e295e461f4c0eb/deepspeed/module_inject/segment_ki.py#L667-L690)、[`L856-L861`](https://github.com/deepspeedai/DeepSpeed/blob/467da17cf7552a3aac316620d7e295e461f4c0eb/deepspeed/module_inject/segment_ki.py#L856-L861)、[`L1484-L1491`](https://github.com/deepspeedai/DeepSpeed/blob/467da17cf7552a3aac316620d7e295e461f4c0eb/deepspeed/module_inject/segment_ki.py#L1484-L1491)
- `deepspeed/runtime/sequence_parallel/ulysses_sp.py`：[`L49-L57`](https://github.com/deepspeedai/DeepSpeed/blob/467da17cf7552a3aac316620d7e295e461f4c0eb/deepspeed/runtime/sequence_parallel/ulysses_sp.py#L49-L57)

#### B3 RL-Kernel（`RL-Align/RL-Kernel`）

- `rl_engine/distributed/algorithms/canonical_cp.py`：[`L30-L75`](https://github.com/RL-Align/RL-Kernel/blob/b0bf7e8039ebb87b1d037be2903723c7e2b32a79/rl_engine/distributed/algorithms/canonical_cp.py#L30-L75)
- `rl_engine/reference/linear_attn/gated_delta_rule.py`：[`L4-L18`](https://github.com/RL-Align/RL-Kernel/blob/b0bf7e8039ebb87b1d037be2903723c7e2b32a79/rl_engine/reference/linear_attn/gated_delta_rule.py#L4-L18)
- `rl_engine/reference/linear_attn/sequence.py`：[`L34-L35`](https://github.com/RL-Align/RL-Kernel/blob/b0bf7e8039ebb87b1d037be2903723c7e2b32a79/rl_engine/reference/linear_attn/sequence.py#L34-L35)

#### B3 KDFlow（`songmzhang/KDFlow`）

- `kdflow/backend/fsdp/fsdp_strategy.py`：[`L114-L126`](https://github.com/songmzhang/KDFlow/blob/e9b3ffddded106355fd3a02d4f1982df858929cd/kdflow/backend/fsdp/fsdp_strategy.py#L114-L126)
- `kdflow/models/ring_attn_utils.py`：[`L42-L53`](https://github.com/songmzhang/KDFlow/blob/e9b3ffddded106355fd3a02d4f1982df858929cd/kdflow/models/ring_attn_utils.py#L42-L53)、[`L87-L93`](https://github.com/songmzhang/KDFlow/blob/e9b3ffddded106355fd3a02d4f1982df858929cd/kdflow/models/ring_attn_utils.py#L87-L93)

#### B3 Liger-Kernel（`linkedin/Liger-Kernel`）

- `src/liger_kernel/ops/tiled_mlp.py`：[`L12-L15`](https://github.com/linkedin/Liger-Kernel/blob/2a42004600d54f8ba43c36740a4b05f45a36071b/src/liger_kernel/ops/tiled_mlp.py#L12-L15)
- `src/liger_kernel/transformers/monkey_patch.py`：[`L3057-L3070`](https://github.com/linkedin/Liger-Kernel/blob/2a42004600d54f8ba43c36740a4b05f45a36071b/src/liger_kernel/transformers/monkey_patch.py#L3057-L3070)

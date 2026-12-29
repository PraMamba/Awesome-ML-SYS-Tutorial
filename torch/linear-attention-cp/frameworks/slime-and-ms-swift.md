# slime 与 ms-swift：当「CP」一个把状态切开，一个把序列搬回来

[图解索引与读图约定](../pics/readme.md)

把线性注意力接入训练框架的 Context Parallelism（CP）时，最先碰壁的不是某个 CUDA kernel，而是配置命名带来的错觉：你在两个仓库里都打开了 CP 参数、都看到训练顺利跑通且数值对齐，结果掀开源码一看，各自干的根本不是同一件事。

在 **slime** 里，`--context-parallel-size` 同时管着 full attention 和线性注意力，却劈出了三条完全不同的路径：**GLM-5.3 Flash KDA** 要求 `TP=1` 并打开 `--allgather-cp`，把 packed token 流连续切成 `CP` 份，由 FLA 的 CP context 交换卷积 halo 和递归状态；**Qwen3.5** 加上 `--qwen-gdn-implementation megatron` 才把线性层交给 Megatron-Core 的 native GDN；而默认的 `replicated` 路线（含 **Qwen3-Next** 全部路线）则在 `HuggingfaceAttention` 里直接把完整序列 `all_gather` 回来，让每张卡把整段序列重算一遍，最后只切回自己的输出块。那是一个数值完全正确、却不省算力也不省激活显存的「假 CP」。

在 **ms-swift** 里，没有「复制还是 native」的分岔，但也不做跨卡状态传递。它的 `sequence_parallel_size` 把 Qwen3.5/Qwen4 的 HF GDN 类打上 monkeypatch，通过**五路独立 `_SeqAllToAll`**（`q/k/v/b/a`）把序列分片置换成「完整序列 + 本地头分片」，把输出门 `z` 留在本地序列侧，算完再用 `head_to_seq_shard` 搬回来。代价是必须满足纯 Ulysses（`rp_world_size == 1`）、全注意力 KV 头与 GDN 键值头双重整除，而且 KDA 模型根本没有接入这套并行协议。

驱动本文的问题由此收束：**面对同一条沿时间轴递推的线性注意力，slime 和 ms-swift 分别把通信、计算和校验关卡放在了哪里？在哪些看似合法的配置下，系统会悄悄退化成全序列复制、静默吞掉 patch，或者干脆在运行期拒绝执行？**

> 本文沿用专题主文 [线性注意力的 Context Parallelism](../readme.md) 约定的统一最小工作样本（MWE：`S=16`、`Doc A=[A0..A9]`、`Doc B=[B0..B5]`、`cu_seqlens=[0,10,16]`、`CP=4`、`W=3`、`H_k=4, H_v=8`、KDA `H=4`）与基础符号。KDA 数学背景见 [KDA 线性注意力：从 Delta Rule 快权重到 Kimi Linear 生产内核](../../../transformers/kda_linear_attention/deep-dive.md)，训练框架后端成本见 [训练后端横向调研](../../../rlhf/training-backend-landscape/readme.md)，同组框架对照见 [torchtitan 对照](./torchtitan.md)。
>
> **证据口径**：本文全部实现结论均基于静态源码审计（未启动 GPU 训练或内核测试），涉及显存与计算放大倍数的推导会显式标注「公式推导（未做 GPU 实测）」，涉及未写注释的设计动机标注「合理推断」，选型评价标注「作者个人判断」。

---

## 一、为什么朴素 CP 在两家框架里走上了三条岔路

用专题统一的 MWE 先看问题现场：一条 16-token 的 packed 序列包含 `Doc A = [A0..A9]`（长 10）与 `Doc B = [B0..B5]`（长 6），全局边界 `cu_seqlens = [0, 10, 16]`，短卷积核宽 `W = 3`（需要左侧 `W-1 = 2` 个历史 token），`CP = 4` 张 GPU。

如果直接把序列切给 4 张卡却什么都不修：
- 连续切分时，`GPU 1` 的 `A4, A5` 缺卷积历史 `[A2, A3]`、`A4..A7` 缺 `Doc A` 状态；`GPU 2` 同时装着 `Doc A` 尾巴 `[A8, A9]` 和 `Doc B` 开头 `[B0, B1]`，既缺 `[A6, A7]` 与 `S(A0..A7)`，又绝不能把 `Doc A` 泄漏给 `B0`；`GPU 3` 的 `B2, B3` 缺 `[B0, B1]`，`B2..B5` 缺 `S(B0..B1)`。
- 混合架构默认喜欢的 zigzag 切分把 8 个半块首尾配对（`GPU 0:[A0,A1]+[B4,B5]` 到 `GPU 3:[A6,A7]+[A8,A9]`），因果顺序更是彻底打散。

面对这道题，slime（偏重 Megatron 体系的 RL 训练框架）和 ms-swift（偏重 HF 生态的 SFT/RLHF 训练框架）交出了截然不同的工程答案。

### 1.1 slime 的三条路由与「假 CP 复制陷阱」

slime 的 `--spec` 插件机制允许不同模型家族走完全不同的并行路径。下图把启动校验、布局切分、线性层执行路径与「假 CP 陷阱」画在同一张路由图里（均为**源码事实**）：

<details>
<summary>展开流程图 · 按模型分派</summary>

```mermaid
flowchart TD
    Entry["slime 训练入口: --context-parallel-size CP"] --> Route{"选择模型 --spec 与参数"}

    Route -->|"GLM-5.3 Flash (KDA)"| GCheck["启动与 spec 校验: TP==1 且 CP>1 必须 --allgather-cp"]
    GCheck --> DSA["_validate_allgather_cp_supported: 仅放行 DSA 架构白名单"]
    DSA --> Contig["data.py: 全局流补齐到 cp_size*pad_size 并连续切 CP 份"]
    Contig --> KDA["KimiDeltaAttention: 本地 q/k/v 投影 + FLA build_cp_context"]
    KDA --> KDAOut["真 CP: causal_conv1d 补 halo + chunk_kda 传递归状态"]

    Route -->|"Qwen3.5 + --qwen-gdn-implementation megatron"| NCheck["spec 与构造校验: backend==fla, apply-layernorm-1p, TP>1 须开 SP"]
    NCheck --> Native["Qwen3_5NativeAttention: 继承 Megatron-Core GatedDeltaNet"]
    Native --> NOut["真 CP: 由所装 Megatron-Core 的 TP/CP 实现负责"]

    Route -->|"Qwen3.5 默认 replicated / Qwen3-Next"| Zig["data.py: 按样本 zigzag 切 2*CP 块"]
    Zig --> HFWrap["HuggingfaceAttention: dist_nn.all_gather 拉齐全序列并重排"]
    HFWrap --> Trap["假 CP 陷阱: 每卡用完整序列和全部头重算整层 GDN"]
    Trap --> Slice["输出端只切回本 rank 对应的 zigzag 输出块"]
```

</details>

这张图里藏着一个极易让人踩坑的落差：**同样是 `CP > 1`，只有 GLM-5.3 的 FLA KCP 路径和 Qwen3.5 的 `megatron` 分支真正把序列计算切开了；默认的 Qwen3.5/Qwen3-Next `HuggingfaceAttention` 路径不报错、不告警，只是用一次 `all_gather` 把整条序列拼回来重算。**

并且，`--allgather-cp` 这个开关在全局参数校验 `_validate_allgather_cp_supported` 里只放行 DSA 架构白名单（`DeepseekV32ForCausalLM`、`GlmMoeDsaForCausalLM`、`Glm5NextForCausalLM`、`Glm5NextForConditionalGeneration`）。其他架构在 `CP > 1` 时开启会直接报错，防止「flag 开了但 backend 仍是 zigzag」导致 token 顺序静默错乱。同时，参数定义里 `--allgather-cp` 还是一个没有 help 文本的 `store_true`，非常容易被忽略。

### 1.2 全景能力与陷阱矩阵：slime vs ms-swift

把两个框架横跨 Qwen3.5、Qwen3-Next、Qwen4、GLM-5.3、KDA 和 Full Attention 的支持边界与校验时机拉到同一张表里（**源码事实**）：

| 模型 / 能力维度 | slime | ms-swift |
| --- | --- | --- |
| **GLM-5.3 Flash / KDA** | 原生 `KimiDeltaAttention` 走 FLA `cp_context`（真 CP）；`CP>1` 强制 `--allgather-cp`、`TP=1` | 有 `Glm5NextLoader`，但仅做视觉 embedding 修补，无 KDA SP monkeypatch |
| **其他 KDA 模型（如 Ling3）** | 静态检索无 Ling3 KDA 专项 spec | `ling3_compat.py` 用 `chunk_kda` 重写前向但不接 `cp_context`；普通 padding 路径遇 `cp_context` 反抛错 |
| **Qwen3.5 GDN** | 默认 `replicated` 走 `HuggingfaceAttention`（假 CP 复制）；加 `--qwen-gdn-implementation megatron` 走 Megatron-Core native GDN | `Qwen3_5GatedDeltaNet` / `Qwen3_5MoeGatedDeltaNet`（含 `Qwen3.5Emb` loader）无条件挂载五路 `_SeqAllToAll` monkeypatch（纯 Ulysses）；拒绝 `rp_world_size > 1` |
| **Qwen3-Next GDN** | 同一套 `HuggingfaceAttention` 复制路线（无 native 分支） | 有模型注册，但不在四类 GDN SP patch 列表中，不走这套序列 A2A |
| **Qwen4 GDN** | 静态检索未发现 Qwen4 spec | `Qwen4ExpTextGatedDeltaNet` / `Qwen4MoeTextGatedDeltaNet` 在 patch 列表中；**直接** `Qwen4ExpLoader`/`Qwen4MoeLoader` 只在 FSDP2 分支安装 patch（`JevModelLoader`/`MiniCPMV4_6Loader` 另行调用同一类级 patch） |
| **Full Attention CP** | 沿用 Megatron 的 CP 实现 | Ulysses（3 路 A2A + 输出 1 路）加可选 zigzag ring attention |
| **线性注意力内核** | GLM5 用 FLA `chunk_kda`；Qwen replicated 用 FLA `chunk_gated_delta_rule` 或 `flashqla`；native 仅限 `fla` | 优先 FLA（`causal_conv1d` + `chunk_gated_delta_rule`）；缺 FLA 时退回 Transformers torch fallback，但多序列 packed 会抛 `ImportError` |
| **TP / Head 约束** | GLM5 强制 `TP=1`（spec 构造报 `ValueError`）；Qwen replicated 线性层在 TP>1 时也全量复制；native 在 TP>1 时强制 `--sequence-parallel` | `sp_world_size = gcd(num_heads, sequence_parallel_size)` 取自全注意力 KV 头，GDN forward 再硬校验整除 `linear_num_key_heads` 与 `linear_num_value_heads` |
| **主要校验落点** | 启动参数校验（DSA 白名单）与 spec/模块构造期（`TP=1`、`--allgather-cp`、`--apply-layernorm-1p`） | 延迟到模型 forward 执行期（`rp_world_size > 1`、`decode`、头整除、多序列缺 FLA） |
| **推理 decode / cache** | 聚焦 RL 训练阶段 | 检测到 `cache_params.has_previous_state`、`seq_len == 1` 且 `cache_position is not None` 时抛 `NotImplementedError` |

一眼能看出两边的核心错位：ms-swift 只在 Qwen3.5/Qwen4 GDN 上接入 Ulysses 头分片，KDA 只有模型加载没有并行接入；slime 显式自研 CP 状态核接入的是 GLM-5.3 KDA，默认 Qwen3.5/Qwen3-Next 只是复制包装，native Qwen3.5 则把 CP 语义委托给了外部安装的 Megatron-Core。因此「两边都只在 Qwen GDN 上实现线性层并行」的说法并不准确。

---

## 二、用 MWE 逐卡走一遍：slime 的连续切分 vs 复制重算

为了把 slime 里「真 CP」和「假 CP」的区别钉死在具体 token 上，下面直接用专题统一的 MWE（`S=16`、`Doc A=[A0..A9]`、`Doc B=[B0..B5]`、`cu_seqlens=[0,10,16]`、`CP=4`、`W=3`、KDA `H=4`）做一次 4-GPU 推演。

> **对齐生产细节的说明**：在真实 slime `data.py` 里，`--allgather-cp` 会把全局流补到 `cp_size * pad_size`（`pad_size = TP * pad_multiplier`，默认 128），并把补出来的长度追加为一条新的 `cu_seqlens` 边界；而默认 zigzag 的 `slice_with_cp` 是**逐样本**按 `chunk_size = ceil(token_len / (2 * cp_size))` 切分再补齐 `pad_size`。为了跨专题对齐，下图与下表直接沿用 `S=16` 的 8 个等长半块（每块 2 token）来演示两种机制的数据流；真实的 1000-token 填充算例紧随其后。

![同为每卡保留四行，复制路线每卡另算十二行](../pics/slime-and-ms-swift/replication.svg)

**图 22**　从左至右是位置 0…15，按整层的输出 token 计数。下图四卡各自计算全头全序列。这里只比较覆盖范围，计算图不同，不能把格数之比当作速度比。 [高清 PNG](../pics/slime-and-ms-swift/replication.png) · [源码依据](../pics/readme.md#fig-22)

<details>
<summary>展开流程图 · 两条路径的概念对照</summary>

```mermaid
flowchart LR
    subgraph ContigPath["GLM-5.3 KDA: --allgather-cp 连续切分 (真 CP)"]
        direction LR
        C0["GPU 0: A0..A3"]
        C1["GPU 1: A4..A7"]
        C2["GPU 2: A8,A9 | B0,B1 (跨文档)"]
        C3["GPU 3: B2..B5"]
        C0 -->|"halo A2,A3 + S(A0..A3)"| C1
        C1 -->|"halo A6,A7 + S(A0..A7) 仅给 A8,A9"| C2
        C2 -->|"halo B0,B1 + S(B0..B1) B0处归零"| C3
    end

    subgraph RepPath["Qwen3.5 默认 / Qwen3-Next: zigzag + all_gather (假 CP)"]
        direction LR
        Z0["GPU 0: A0,A1 + B4,B5"]
        Z1["GPU 1: A2,A3 + B2,B3"]
        Z2["GPU 2: A4,A5 + B0,B1"]
        Z3["GPU 3: A6,A7 + A8,A9"]
        AG["dist_nn.all_gather 还原完整 16 token"]
        Full["4 张卡各自重算整条 A0..A9 + B0..B5"]
        Cut["丢弃 12 个 token, 仅取回本卡 4 个输出"]
        Z0 & Z1 & Z2 & Z3 --> AG
        AG --> Full
        Full --> Cut
    end
```

</details>

| 对比维度 | `GPU 0` | `GPU 1` | `GPU 2` | `GPU 3` |
| --- | --- | --- | --- | --- |
| **GLM5 `--allgather-cp` 持有的 token** | `[A0, A1, A2, A3]`（4） | `[A4, A5, A6, A7]`（4） | `[A8, A9, B0, B1]`（4，跨文档边界） | `[B2, B3, B4, B5]`（4） |
| **GLM5 执行原语与状态变化** | 本地 `q/k/v` 投影，构造 `cp_context`（`W=3`），`causal_conv1d` 无需左历史，`chunk_kda` 产 `Doc A` 摘要 | 向左借 `[A2, A3]` 补 `conv1d`；`chunk_kda` 接 `S(A0..A3)` | 向左借 `[A6, A7]` 仅给 `A8, A9`；`B0` 按 `cu_seqlens=[0,10,16]` 归零重启，只向后传 `Doc B` 摘要 | 向左借 `[B0, B1]` 补 `conv1d`；`chunk_kda` 接 `S(B0..B1)`（绝非 `Doc A`） |
| **GLM5 输出 & 省略 CP 会错的 token** | `[Out_A0..A3]`（全对） | `[Out_A4..A7]`（缺 halo 错 `A4, A5`；缺态错 `A4..A7`） | `[Out_A8, Out_A9, Out_B0, Out_B1]`（错 `A8, A9`；不reset错 `B0, B1`） | `[Out_B2..B5]`（缺 halo 错 `B2, B3`；缺态或串台错 `B2..B5`） |
| **Qwen 默认 `replicated` 入口 token** | `[A0, A1] + [B4, B5]`（4） | `[A2, A3] + [B2, B3]`（4） | `[A4, A5] + [B0, B1]`（4） | `[A6, A7] + [A8, A9]`（4） |
| **Qwen 默认 `all_gather` 后视图** | **完整 16 token** `[A0..A9, B0..B5]` | **完整 16 token** `[A0..A9, B0..B5]` | **完整 16 token** `[A0..A9, B0..B5]` | **完整 16 token** `[A0..A9, B0..B5]` |
| **Qwen 默认输出（切块后）** | 仅留 `[Out_A0,A1,B4,B5]`，丢弃其余 12 个 | 仅留 `[Out_A2,A3,B2,B3]`，丢弃其余 12 个 | 仅留 `[Out_A4,A5,B0,B1]`，丢弃其余 12 个 | 仅留 `[Out_A6,A7,A8,A9]`，丢弃其余 12 个 |

现在恢复 10+6 两篇文档，先用小的对齐倍数数清填充位置。再看后面的千行算例。

![先按样本补后切和全局先拼后切得到不同的 cu](../pics/slime-and-ms-swift/padding.svg)

**图 28**　为看清格子，取 TP=1、pad_multiplier=8。上方两篇先补成 16、8，再每卡追加两个 P。下方全局追加 16 个 P，当作独立段。两边每卡都是 8 行。 [高清 PNG](../pics/slime-and-ms-swift/padding.png) · [源码依据](../pics/readme.md#fig-28)

把 **真实生产填充算例** 也算清楚（**源码事实**，按 `data.py` 逻辑推导，不代表性能）：假设只有一条 `1000`-token 样本、`CP=4`、`TP=1`、`pad_multiplier=128`（即 `pad_size=128`）：
- 默认 zigzag：`chunk_size = ceil(1000 / (2*4)) = 125`，每卡先拿到 `2 * 125 = 250` token，但随后 `get_batch` 还要把拼好的本地流补到 `pad_size = 128` 的倍数，所以 `250 -> 256`。
- `--allgather-cp`：先把全局流补到 `cp_size * pad_size = 512` 的倍数，即 `1000 -> 1024`，再均切成 4 段 `256`-token 连续区间，并在 `cu_seqlens` 末尾追加那 `24` 个 pad token 的独立边界。

两条路线的单卡最终长度碰巧都是 `256`，但内部内容与边界语义完全不同：一个是两段不相邻的 zigzag 块，一个是一段连续区间（GLM5 在 `CP>1` 时只允许后者，上面的 zigzag 算术仅用于说明 `data.py` 的另一条分支）。

### 2.1 核心源码摘录：slime 的复制回退 vs KDA 真 CP

下面两段均**精简自 slime 固定 commit 的真实源码**。先看 `HuggingfaceAttention.forward` 的默认复制回退核心：

```python
# 精简自真实源码：slime_plugins/models/hf_attention.py (L94-L140, replicated 路径)
if cp_size > 1:
    cu_seqlens = getattr(packed_seq_params, "cu_seqlens_q_cpu", None)
    if cu_seqlens is None:
        cu_seqlens = packed_seq_params.cu_seqlens_q.tolist()
    hidden_states_list = dist_nn.all_gather(
        hidden_states, group=mpu.get_context_parallel_group()
    )
    whole_hidden_states_list = []
    for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:], strict=True):
        seqlen = end - start
        chunk_size = seqlen // 2 // cp_size
        local_start, local_end = start // cp_size, end // cp_size
        whole_hidden_states_list.extend(
            [hidden_states_list[r][local_start : local_start + chunk_size] for r in range(cp_size)]
            + [hidden_states_list[r][local_start + chunk_size : local_end] for r in range(cp_size)][::-1]
        )
    hidden_states = torch.cat(whole_hidden_states_list, dim=0)

output = self.hf_forward(hidden_states.permute(1, 0, 2), packed_seq_params).permute(1, 0, 2)
if cp_size > 1:
    cp_rank = mpu.get_context_parallel_rank()
    output = torch.cat([
        seg for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:], strict=True)
        for chunks in (torch.chunk(output[start:end], 2 * cp_size, dim=0),)
        for seg in (chunks[cp_rank], chunks[2 * cp_size - 1 - cp_rank])
    ], dim=0)
```

读懂前后两半的执行逻辑，就能一眼看出它的代价结构：
- **调用 `hf_forward` 之前**：`dist_nn.all_gather` 把 `[T_local, B, H]` 收集齐，再按样本把每个 rank 的前半块顺排、后半块逆排，还原出完整的 `[T, B, H]`；这一步如果调用方没有挂 `cu_seqlens_q_cpu`，每层都要走一次 `.tolist()` 触发 GPU->CPU 同步。
- **调用 `hf_forward` 之后**：每张卡各自用完整序列和全部头跑完卷积、门控与 `chunk_gated_delta_rule`，最后丢掉其余 `(CP-1)/CP` 的输出，只留本 rank 的两块 zigzag。反向时 `dist_nn.all_gather` 自动做 `reduce-scatter`，把各个 rank 对同一个输入 token 贡献的梯度求和归约。若再开了 TP 且 `--sequence-parallel`，函数入口还会在 TP 组内执行 `gather_from_sequence_parallel_region(..., tensor_parallel_output_grad=False)`（线性层同样在 TP 间复制，反向用 split 防止梯度放大 TP 倍）。

作为鲜明对照，再看 `glm5_next/attention.py` 的真 CP 核心（同样精简自真实源码）：

```python
# 精简自真实源码：slime_plugins/models/glm5_next/attention.py (L64-L99, GLM-5.3 KDA 真 CP)
cp_context = None
if self.cp_group is not None and self.cp_group.size() > 1:
    cp_context = build_cp_context(cu, self.cp_group, conv1d_kernel_size=self.q_conv1d.kernel_size[0])
qkv = []
for name in ("q", "k", "v"):
    projected = getattr(self, f"{name}_proj")(x)
    conv = getattr(self, f"{name}_conv1d")
    convolved, _ = (
        conv(projected, cu_seqlens=cu) if cp_context is None
        else causal_conv1d(projected, conv.weight.squeeze(1), activation=conv.activation, cp_context=cp_context)
    )
    qkv.append(convolved.unflatten(-1, (self.heads, self.head_dim)))
gate = self.f_b_proj(self.f_a_proj(x)).unflatten(-1, (self.heads, self.head_dim))
output, _ = chunk_kda(
    *qkv, g=gate, beta=self.b_proj(x).sigmoid(),
    use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
    safe_gate=self.lower_bound is not None, lower_bound=self.lower_bound,
    A_log=self.A_log, dt_bias=self.dt_bias, cu_seqlens=cu, cp_context=cp_context,
)
output_gate = self.g_b_proj(self.g_a_proj(x)).reshape(-1, self.head_dim)
output = self.o_norm(output.reshape(-1, self.head_dim), output_gate).reshape(*x.shape[:-1], self.heads * self.head_dim)
return self.o_proj(output).transpose(0, 1).contiguous(), None
```

这段代码的执行边界非常干净：投影、`gate`、`beta`、输出门 `g_b_proj(g_a_proj(x))` 与 `o_norm` 全都留在本地连续分片上算，只有 `causal_conv1d` 和 `chunk_kda` 借 `cp_context` 跨越 rank 补历史和传递递归状态；同时 `_apply` 会把 `A_log` 与 `dt_bias` 强制保持在 FP32。

---

## 三、用 MWE 逐卡走一遍：ms-swift 的五路 `_SeqAllToAll` 与本地门控 `z`

转到 ms-swift，它没有调用 FLA 的 `cp_context`，而是用 Ulysses 思想把 GDN 的「序列分片 × 全头」置换成「全序列 × 本地头」。下图画出 MWE（`S=16`、`sp=4`、`H_k=4`、`H_v=8`、`W=3`）在 ms-swift 补丁里的完整张量流，同时点出它与 **VeOmni 单包对齐**、**LlamaFactory 六路（含 `z`）** 的差别以及 `rp_world_size > 1` 的硬拒出口：

![R2 发出 B0 的 v2、v3，R1 持有整列及 k1](../pics/shared/head-exchange.svg)

**图 03**　列头是接收卡。每格含发送方的全部 4 行，只列出 V 头号，同行 Q/K 按列上方的 k 分组。B0 的 v2 从 R2 到 R1，换 v6 就去 R3。 [高清 PNG](../pics/shared/head-exchange.png) · [源码依据](../pics/readme.md#fig-03)

![四卡各交回 B0 两个输出头，R2 的本地 z 与八头逐一对应](../pics/shared/gate-return.svg)

**图 04**　输出格的数字是头号。对照两处蓝框，O 与 z 都已回到 [1,4,8,Dᵥ]。仅适用于输出门在逆交换后使用的实现，如 ms-swift 的 GDN。 [高清 PNG](../pics/shared/gate-return.png) · [源码依据](../pics/readme.md#fig-04)

<details>
<summary>展开流程图 · 五路 A2A 和拒绝条件</summary>

```mermaid
flowchart LR
    In["序列分片输入: GPU r 持 4 token, 全头"] --> Gate{"rp_world_size > 1 ?"}
    Gate -->|"是 (派生 ring)"| Err["硬拒: NotImplementedError 提示降 SP 到 sp_world_size"]
    Gate -->|"否 (纯 Ulysses)"| Div{"sp 整除 H_k=4 且 H_v=8 ?"}
    Div -->|"否"| RErr["RuntimeError"]
    Div -->|"是"| Proj["本地线性投影: q/k/v/b/a 与 z"]

    Proj --> A1["5 路独立 _SeqAllToAll (seq_to_head_shard): q, k, v, b, a"]
    Proj --> KeepZ["输出门 z 留在本地 (B, 4, Hv=8, Dv) 不通信"]

    A1 --> Local["全序列 + 本地头: (B, 16, Hk=1 或 Hv=2, D)"]
    Local --> Conv["本地头 causal_conv1d + chunk_gated_delta_rule (cu_seqlens 来自 position_ids)"]
    Conv --> A2["输出 _SeqAllToAll (head_to_seq_shard): (B,16,2,Dv) 到 (B,4,8,Dv)"]
    A2 --> Norm["gated RMSNorm + out_proj (与本地 z 对齐)"]
    KeepZ --> Norm
```

</details>

用 **4-GPU 张量快照表** 把每张卡在五个时间点上的具体内容、Shape 与对 `A4/A8/B0/B2` 的影响列死（`S=16, sp=4, H_k=4, H_v=8, B=1`）：

| 阶段 | `GPU 0` | `GPU 1` | `GPU 2` | `GPU 3` | 对 `A4/A8/B0/B2` 的影响 |
| --- | --- | --- | --- | --- | --- |
| **1. 本地投影后（A2A 前）** | `[A0..A3]`: `q/k (1,4,4,Dk)`, `v (1,4,8,Dv)`, `b/a (1,4,8,1)`, `z (1,4,8,Dv)` | `[A4..A7]`: 同 shape | `[A8,A9,B0,B1]`: 同 shape | `[B2..B5]`: 同 shape | 序列断开，但全头都在本地 |
| **2. 五路 `seq_to_head_shard` 后** | **完整 16 token** `[A0..A9,B0..B5]`: `q/k (1,16,1,Dk)` (`Hk=0`), `v (1,16,2,Dv)` (`Hv=0..1`), `b/a (1,16,2)` | 完整 16 token: `Hk=1`, `Hv=2..3` | 完整 16 token: `Hk=2`, `Hv=4..5` | 完整 16 token: `Hk=3`, `Hv=6..7` | `A4/A8/B2` 历史全在本地，零 halo 通信；`z` 仍留在 `[1,4,8,Dv]` |
| **3. 本地 `conv1d` + GDN 核** | `mixed_qkv` 按 `sp_rank=0` 切本地卷积权重，GVA repeat 2x 后跑 `chunk_gated_delta_rule` | 同左（`sp_rank=1` 卷积权重切片） | 同左（`sp_rank=2`） | 同左（`sp_rank=3`） | 传入由 `position_ids` 算出的 `cu_seqlens=[0,10,16]`，`B0` 处归零（若丢 `cu_seqlens`，`Doc A` 串进 `B0,B1`） |
| **4. `head_to_seq_shard` 后** | `[A0..A3]`: `core_attn_out (1,4,8,Dv)` | `[A4..A7]`: `(1,4,8,Dv)` | `[A8,A9,B0,B1]`: `(1,4,8,Dv)` | `[B2..B5]`: `(1,4,8,Dv)` | 序列维度复原，恰好与本地 `z (1,4,8,Dv)` 逐 token 对齐 |
| **5. 门控 RMSNorm + `out_proj`** | 输出 `Out[A0..A3]` | 输出 `Out[A4..A7]` | 输出 `Out[A8,A9,B0,B1]` | 输出 `Out[B2..B5]` | 最终输出与单卡全序列严格等价 |

再补一组贴近真实尺寸的算例（**源码事实**，仅作形状示意，不代表性能）：若 `S_global=1024`、`sp=4`、`Hk=8`、`Hv=16`，则 `q/k` 从 `[B,256,8,Dk]` 变为 `[B,1024,2,Dk]`，`v` 从 `[B,256,16,Dv]` 变为 `[B,1024,4,Dv]`，`b/a` 从 `[B,256,16]` 变为 `[B,1024,4]`，`z` 全程停留在 `[B,256,16,Dv]`。

### 3.1 为什么 ms-swift 选择「5 路」，而不是 VeOmni 的「1 路」或 LlamaFactory 的「6 路」？

把三家同样走 Ulysses 的 GDN 框架放在一起看（**源码事实**，跨篇对照见专题主文）：

![VeOmni 单包和 ms-swift 五包均留 z，LlamaFactory 六路连 z 一起发](../pics/shared/packets.svg)

**图 23**　只计图示 GDN 投影和输出的换轴，忽略位置元数据。图只画逻辑字段，单格字节数不同。VeOmni 取 Qwen 的同 dtype 分支，混合 dtype 走分路。 [高清 PNG](../pics/shared/packets.png) · [源码依据](../pics/readme.md#fig-23)

| 框架 | 输入侧 `_SeqAllToAll` 次数 | 哪些张量跨卡 | 输出门 `z` 是否通信 | 代价与原因 |
| --- | --- | --- | --- | --- |
| **VeOmni**（Qwen GDN 白名单） | **1 次**融合包 | `q/k/v/a/b` 打包并按 512B 对齐 | 否（留本地） | 省下 4 次 collective 启动，但需打包/对齐/拆包逻辑 |
| **ms-swift**（Qwen3.5/Qwen4） | **5 次**独立串行 | `q`、`k`、`v`、`b`、`a` 各发一次 | 否（留本地） | 每层前向 6 次 A2A（5 进 + 1 出）、反向 6 次；比 full attn（3 进 + 1 出）多出 `b/a` |
| **LlamaFactory** | **6 次**独立 | `q`、`k`、`v`、`b`、`a`、`z` | **是**（多传 `Hv*Dv`） | 语义最直白，但在输入侧白白多搬一份巨大的输出门 `z` |

源码没有写注释解释 ms-swift 为什么不把五路合并。从 `single_all_to_all` 的 4D 布局约束作**合理推断**：它把 dim 2 固定当作头维，在 `scatter_idx>=2` 时要求头数被 `seq_world_size` 整除；而 `q/k` 用 `Hk` 个头、`v/b/a` 用 `Hv` 个头（GQA/GVA 下 `Hk != Hv`），且 `b/a` 头维为 1、`q/k/v` 头维为 `Dk/Dv`。强行拼成单包必须补 padding、对齐、拆包并保住 GQA 展开前的头顺序。ms-swift 选择保留五路语义清晰的串行 A2A，换取代码简单，代价是每层多出 4 次 collective 启动同步。

### 3.2 核心源码摘录：ms-swift 五路 `_SeqAllToAll` 与本地 `z`

```python
# 精简自真实源码：swift/model/models/qwen.py (L1396-L1478, GDN SP 重写核心)
if mod.num_k_heads % sp_world_size != 0 or mod.num_v_heads % sp_world_size != 0:
    raise RuntimeError(
        'Qwen3.5 linear attention sequence parallel requires sp_world_size to divide both '
        f'linear_num_key_heads ({mod.num_k_heads}) and linear_num_value_heads ({mod.num_v_heads}).')
local_num_k_heads, local_num_v_heads = mod.num_k_heads // sp_world_size, mod.num_v_heads // sp_world_size
q_proj, k_proj, v_proj = torch.split(mixed_qkv, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
q_proj = seq_to_head_shard(q_proj.reshape(batch_size, seq_len, mod.num_k_heads, mod.head_k_dim))
k_proj = seq_to_head_shard(k_proj.reshape(batch_size, seq_len, mod.num_k_heads, mod.head_k_dim))
v_proj = seq_to_head_shard(v_proj.reshape(batch_size, seq_len, mod.num_v_heads, mod.head_v_dim))
b = seq_to_head_shard(b.reshape(batch_size, seq_len, mod.num_v_heads, 1)).squeeze(-1)
a = seq_to_head_shard(a.reshape(batch_size, seq_len, mod.num_v_heads, 1)).squeeze(-1)
mixed_qkv = torch.cat((q_proj.flatten(2), k_proj.flatten(2), v_proj.flatten(2)), dim=-1)
conv_weight, conv_bias = _get_local_conv_weights(mod, sp_rank=sp_rank, ...)
# ... _run_qwen3_5_causal_conv1d -> FP32 g/beta -> selected_chunk_gated_delta_rule (FLA 时传 cu_seqlens)
if sp_enabled:
    core_attn_out = head_to_seq_shard(core_attn_out)
core_attn_out = mod.norm(core_attn_out.reshape(-1, mod.head_v_dim), z.reshape(-1, mod.head_v_dim))
return mod.out_proj(core_attn_out.reshape(batch_size, seq_len, mod.value_dim))
```

按前后顺序理清这段代码的关键细节：
- **A2A 之前**：先硬查 `sp_world_size` 同时整除 `num_k_heads` 与 `num_v_heads`；然后对 `q/k/v/b/a` 分别调 `seq_to_head_shard`（即 `_SeqAllToAll.apply`，`scatter_idx=2, gather_idx=1`），`b/a` 因为原本是 3D 需要先补 `1` 变成 4D 再 `squeeze(-1)`。
- **A2A 之后与内核执行**：把本地头拼接回 `mixed_qkv`，用 `_get_local_conv_weights` 按 `sp_rank` 切出本卡头对应的卷积权重和 bias。卷积优先走 FLA `causal_conv1d`（传 `cu_seqlens`），无 FLA 时退回 `F.conv1d` 左 padding + `silu`（但多序列 packed 会抛 `ImportError`）。衰减门 `g = -mod.A_log[head_slice].float().exp() * F.softplus(a.float() + mod.dt_bias[head_slice])` 在 FP32 里算，`beta = b.sigmoid()` 留在激活精度；`cu_seqlens` 仅在选中的状态核确实是 FLA 的 `chunk_gated_delta_rule` 时才传入（避免 `transformers==5.2` 的 `torch_chunk_gated_delta_rule` 不接收 `**kwargs`）。
- **回到序列分片**：`head_to_seq_shard`（`1, 2`）把核心输出还原为 `[B, S_local, Hv, Dv]`，直接与全程未通信的本地 `z` 送入 `mod.norm` 和 `mod.out_proj`。反向时每个 `_SeqAllToAll` 自动对称执行一次逆向 all-to-all。

---

## 四、两条路线的入口校验、卷积核与 FP32 精度明细

把 slime 与 ms-swift 的入口、内核和精度控制并排收成两张速查表（均为**源码事实**），方便查配置时直接对照：

### 4.1 入口与并行参数

| 框架 / 路线 | 入口与关键参数 | 校验逻辑 |
| --- | --- | --- |
| **slime GLM5 KDA** | `--spec slime_plugins.models.glm5_next.model get_glm5_next_model_provider`、`--context-parallel-size`、`--allgather-cp` | `get_glm5_next_spec` 检查 `tensor_model_parallel_size != 1`（抛 `ValueError`，提示用 CP/PP/EP 分担 300B）及 `CP>1` 无 `--allgather-cp`；按 `linear_attn_config["kda_layers"]` + pipeline offset 替换 KDA 层 |
| **slime Qwen3.5 replicated** | `--spec slime_plugins.models.qwen3_5 get_qwen3_5_spec`、`--qwen-gdn-implementation replicated`（默认）、`--qwen-gdn-backend fla\|flashqla` | `get_chunk_gated_delta_rule` 校验 backend；按 `layer_types`（缺失时用 `full_attention_interval` 推断）替换线性层；Qwen3.5 `in_proj_qkv` + 独立 `in_proj_z` |
| **slime Qwen3.5 native** | 同上，加 `--qwen-gdn-implementation megatron` | 强制 `--qwen-gdn-backend fla`、`--apply-layernorm-1p`（输入 layernorm 为 `(1+weight)`）、TP>1 强制 `--sequence-parallel`；修正 `out_norm.zero_centered_gamma=False`、设 `partition_sections`，并覆写 `_resolve_cu_seqlens` 按 tensor version 缓存校验结果 |
| **slime Qwen3-Next** | `--spec slime_plugins.models.qwen3_next get_qwen3_next_spec` | 共用 `HuggingfaceAttention`；使用合并的 `in_proj_qkvz` 与 `in_proj_ba`，在 `fix_query_key_value_ordering` 里拆分 |
| **ms-swift SFT/CPT & RLHF** | `--sequence_parallel_size`、`--padding_free` | `SequenceParallel.prepare` 算 `sp_world_size = gcd(num_heads, size)` 与 `rp_world_size = size / sp_world_size`（`rp>1` 非 padding-free 直接拒绝）；RLHF 当前仅放行 `grpo`、`dpo` |

### 4.2 卷积、状态核与 FP32 精度对照

| 维度 | slime GLM5 KDA | slime Qwen 默认（`replicated`） | ms-swift Qwen3.5/Qwen4 GDN |
| --- | --- | --- | --- |
| **短卷积 `conv1d`** | q/k/v 各建 `ShortConvolution`（`activation="silu"`）；CP 下调用 FLA `causal_conv1d` + `cp_context` | `ShortConvolution` 跑在完整序列上 | A2A 后按本地头做 FLA `causal_conv1d`（缺 FLA 且单序列时退回 `F.conv1d` 左 pad + `silu`） |
| **状态核** | `chunk_kda`（`use_qk_l2norm_in_kernel=True`、`use_gate_in_kernel=True`、`safe_gate`/`lower_bound` 来自 checkpoint） | `chunk_gated_delta_rule`；`flashqla` 后端先要求 q/k/v/g/beta `contiguous()` | 优先 FLA `chunk_gated_delta_rule`，否则退回 `torch_chunk_gated_delta_rule` |
| **packed 边界来源** | 全局 `cu_seqlens` + FLA `cp_context`（pad 段追加独立边界） | `cu_seqlens` 传全序列 | SP 开启时 `_get_qwen3_5_cu_seqlens_q` 仅在 `padding_free=True`、2D `real_position_ids`、`batch==1` 时从 `position_ids` 构造 |
| **输出门** | 本地 `g_b_proj(g_a_proj(x))` + `o_norm`，不走 `cp_context` | 完整序列上计算 | 核心输出 `head_to_seq_shard` 回序列分片后与本地 `z` 进 `mod.norm` |
| **FP32 精度控制** | `_apply` 强制 `A_log`、`dt_bias` 保持 FP32 | `g = -A_log.float().exp() * softplus(a.float() + dt_bias)` | `g` 在 FP32 计算；`beta` 留激活精度；`_get_qwen3_5_keep_in_fp32_modules` 读 safetensors 条件式交给 `_keep_in_fp32_modules_strict` 保留 `linear_attn.A_log` 与 `linear_attn.norm.weight` |

---

## 五、隐藏约束与易踩坑清单（Gotchas）

两家源码里最危险的不是直接抛错，而是「看起来跑通了，但语义悄悄变了」。下面把审计核实过的全部暗雷逐条列出（均为**源码事实**）：

### slime 侧 9 条暗雷

1. **静默复制回退（Qwen3.5/Qwen3-Next）**：`CP > 1` 下 `HuggingfaceAttention` 不报错也不告警，每卡 `all_gather` 出完整 `[T, B, H]` 并重算整层，只保留自己的输出块。
2. **TP>1 时线性层同样全量复制**：Qwen replicated 路线开了 TP 也只做 `gather_from_sequence_parallel_region`，源码注释直写 gather 后的线性注意力是 `NOT TP-sharded (duplicated on all ranks)`；反向用 split 而非 reduce-scatter。
3. **TP=1 硬校验只在 GLM5 KDA**：`get_glm5_next_spec` 的 `ValueError` 不是 Megatron 通用断言；不能因为 Qwen replicated 允许 TP>1 就误以为 GLM5 也能改 TP。
4. **packed 长度整除链**：默认 zigzag 按 `ceil(token_len / (2*cp_size))` 补到 `2*cp_size*chunk_size`；`--allgather-cp` 将全局流补到 `cp_size * pad_size`（`pad_size = TP * 128`），满足 FLA `cp_context` 的 `total_tokens >= world_size` 与整除要求。绕过 `get_batch` 自建 `PackedSeqParams` 会破坏整除。
5. **`--allgather-cp` 白名单与帮助文本空白**：参数本身无 help 文本；校验器只放行 DSA 架构名，Qwen3.5 在 `CP > 1` 时开它会被启动期拒绝。
6. **文档表述窄于实际代码**：仓库文档把 `--allgather-cp` 概括为「DSA backend 收集所需远端 attention/index 数据」，但 GLM5 实现里它同时是 KDA 通过 `cp_context` 交换卷积 halo 和递归状态的前提。
7. **Qwen native 三条额外门槛**：`--qwen-gdn-backend fla`、`--apply-layernorm-1p`、TP>1 必开 `--sequence-parallel`，缺一会在构造或检查处失败。
8. **缺 CPU 侧偏移引发每层同步**：`HuggingfaceAttention` 重排依赖 `PackedSeqParamsWithCPUOffsets.cu_seqlens_q_cpu`；传普通 `PackedSeqParams` 会每层 `.tolist()` 做设备到主机同步。
9. **pad 必须追加 `cu_seqlens` 边界**：`get_batch` 补完 pad 后把 `cu_seqlens[-1] + pad` 追加进列表，防止 pad token 混入最后一条样本的递归状态。

### ms-swift 侧 9 条暗雷

1. **`rp_world_size > 1` 直接拒 GDN**：full attention 支持 Ulysses + zigzag ring，但 GDN 的 `sp_linear_forward` 遇 `rp_world_size > 1` 直接抛 `NotImplementedError`，提示把 `--sequence_parallel_size` 降到 `sp_world_size`。
2. **两套头数口径错位**：`sp_world_size` 取自全注意力 `num_key_value_heads`（无则退 `num_attention_heads`），但 GDN 额外要求整除 `linear_num_key_heads` 和 `linear_num_value_heads`。全注意力通过不代表 GDN 能开。
3. **Qwen4 补丁安装是条件式的**：直接 `Qwen4ExpLoader` 只在 `fsdp2` 分支调用 `_patch_qwen3_5_linear_attention_sequence_parallel()`（`Qwen4MoeLoader` 继承它），非 FSDP2 分支没有这行；但 `JevModelLoader` 和 `MiniCPMV4_6Loader` 会调用同一个类级 patch，可能顺带给 Qwen4 类装上。
4. **Qwen3-Next 不在四类 GDN patch 中**：模型虽已注册，但开 `sequence_parallel_size > 1` 不会走这套五路 A2A 重写。
5. **拒绝 decode/cache**：`cache_params.has_previous_state`、`seq_len == 1` 且 `cache_position is not None` 时抛 `NotImplementedError`，只支持 training/prefill。
6. **`keep_in_fp32` 静默退化为空 tuple**：`_get_qwen3_5_keep_in_fp32_modules` 读取 safetensors，对 `linear_attn.A_log` 与 `linear_attn.norm.weight` 分别要求全部线性层为 F32；任一模块名在某层非 F32 就剔除该名，文件缺失/越界/解析异常也会静默返回空 tuple，没有任何告警。
7. **`head_dim == 256` 进程级关闭 cuDNN SDPA**：Qwen3.5 loader 检测到 `text_config.head_dim == 256` 会全局调用 `torch.backends.cuda.enable_cudnn_sdp(False)`（注释理由是短序列下 cuDNN backward 产生 NaN query 梯度），影响整个进程。
8. **patch 导入失败被吞掉**：四个 GDN 类的导入包在 `try/except Exception: pass` 中，Transformers 版本不匹配时补丁列表会静默变短；并且 `sp_linear_forward` 在「SP 关闭但属 padding-free 多序列 packed」时也会进入。
9. **SP 下 packed 边界与 FLA 硬依赖**：`sp_enabled` 时 `cu_seqlens` 只从 `padding_free=True`、2D `real_position_ids`、`batch==1` 推出，否则为 `None`（把多文档混成一条）；只要 `cu_seqlens` 含多条序列，缺 FLA 直接抛 `ImportError`。

---

## 六、三个反事实追问：把设计约束逼到墙角

### Q1：为什么 slime 默认 Qwen3.5 / Qwen3-Next 路径选择静默复制整条序列而不报错？在 `CP = 8` 时会多花多少计算与显存？

- **原因分析（源码事实 + 合理推断）**：从源码看，slime 复用 Megatron 的 `--context-parallel-size` 入口来给混合模型里的 **full attention** 降显存和提速，而 Qwen3.5/Qwen3-Next 的线性层最初直接复用 Hugging Face 实现（`HuggingfaceAttention`）。给 HF 模块补跨卡 `conv_halo` 与递归状态协议需要重写底层内核并同步改动数据切分（类似 GLM5 的 `--allgather-cp`），因此默认路径选择了最容易保证数值等价和梯度正确的包装方案：前向 `all_gather` 还原全序列、输出只切本 rank 块、反向 `reduce-scatter` 求和。**合理推断**其不报错的原因是：工程上优先让混合模型的 full attention 吃上 CP 红利并保持 HF 线性层即插即用，却没有把「线性层已退化为全序列复制」升级成显式告警或硬校验。
- **在 `CP = 8` 时的额外开销（公式推导，未做 GPU 实测）**：设单层线性注意力、总 packed 序列长度 $S$、隐藏维 $D$、元素字节数 $b$（BF16 取 $b=2$）、`TP = 1`、忽略重算与优化器状态，对比「理想真 CP（每卡只算 $S/P$ token，$P=8$）」：
  - **计算量（FLOPs）**：线性注意力的投影、卷积、门控与 chunkwise 递推复杂度均为 $O(S)$。每张卡从处理 $S/8$ token 变成处理完整 $S$ token，**单卡线性层前向 FLOPs 为真 CP 的 $8\times$**；全组 8 张卡合计重复算了 $7\times$ 的冗余前向（反向亦然）。
  - **层内激活显存**：每卡须驻留完整 `hidden_states`（$bSD$ 字节）、全序列 `q/k/v/z/a/b` 投影、卷积结果及全头 chunk 中间态，**该线性层保存给反向的激活显存同样按 $8\times$ 放大**（注意：这里仅指该线性层本身，不能外推为整网总显存翻 8 倍，因为参数、嵌入、FFN 与 full attention 不走这条复制路径）。
  - **额外通信量**：前向多一次覆盖全序列隐藏状态的 `all_gather`，每卡接收 $\frac{P-1}{P} bSD = \frac{7}{8} bSD$ 字节；反向对称执行一次 `reduce-scatter`，每卡发送 $\frac{7}{8} bSD$ 字节。若同时开启 `TP > 1` 与 `--sequence-parallel`，TP 组内还会再多一次全序列复制 gather。

### Q2：为什么 ms-swift 的直接 Qwen4Exp/Qwen4Moe loader 只在 FSDP2 分支安装 monkeypatch，而又为什么在 `rp_world_size > 1` 时直接抛 `NotImplementedError`？

- **关于 Qwen4 FSDP2 分支与类级 patch 的分离（源码事实 + 合理推断）**：源码事实是，`Qwen4ExpLoader` 仅在 FSDP2 分支调用 `_patch_qwen3_5_linear_attention_sequence_parallel()`（`Qwen4MoeLoader` 继承它），而 `JevModelLoader` 和 `MiniCPMV4_6Loader` 会独立调用同一个类级 monkeypatch 函数。这个函数直接改写四个 HF 类的 `forward` 方法（而非仅改当前模型实例），所以只要任一调用方执行过一次，进程内对应类就会被全局改写。**合理推断**直接 Qwen4 loader 仅放在 FSDP2 分支，属于接入演进过程中优先为 FSDP2 训练路径补齐序列并行验证、暂未把 patch 提升为无条件调用的历史边界；这也埋下了一个隐蔽的顺序依赖：同一个 Qwen4 模型在非 FSDP2 路径下是否走 SP，取决于同进程里有没有先跑过 Jev/MiniCPM 等 loader。
- **关于 `rp_world_size > 1` 硬拒（源码事实 + 合理推断）**：`rp_world_size` 是 ms-swift 的 `SequenceParallel.prepare` 在 `sequence_parallel_size` 无法完全被全注意力 KV 头整除时，拆给 **zigzag ring attention** 的派生并行度。Full attention（`DistributedAttention`）已经实现了 ring 路径，因此 `rp_world_size > 1` 合法。但 GDN 这段 monkeypatch 的实现思路是纯 Ulysses（五路 A2A 拿回完整序列后本地调 `chunk_gated_delta_rule`），源码里**既没有 ring 状态传递、也没有跨 rank 卷积 halo 通信**。如果放行 `rp_world_size > 1`，每个 Ulysses 子组只会拿到 `1/rp` 的 zigzag 序列残片，不仅顺序打散，而且卷积边界和递归状态都会算错。因此与其静默算错，不如在 `sp_linear_forward` 入口直接抛 `NotImplementedError` 并提示降到当前的 `sp_world_size`。

### Q3：如果绕过框架默认数据管线或关闭 `padding_free`，两家各自会在哪个最隐蔽的地方退化？

- **slime**：若自建 `PackedSeqParams` 而不挂 `cu_seqlens_q_cpu`，`HuggingfaceAttention` 会在每一层执行 `cu_seqlens_q.tolist()`，悄悄把每层切分变成一次 GPU->CPU 同步；若在 `--allgather-cp` 下忘记给末尾 pad 追加 `cu_seqlens` 边界，pad token 会并入最后一条样本污染递归状态。
- **ms-swift**：若开了 `sp_enabled` 但 `padding_free=False`（或 `real_position_ids` 不是 2D 且 `batch==1`），`_get_qwen3_5_cu_seqlens_q` 会静默返回 `None`，A2A 后的卷积和 GDN 会把多条拼接文档当成同一条序列计算，只有在单样本未拼接的 batch 上才会「看起来没问题」。

---

## 七、可迁移的分布式系统设计原则

从 slime 与 ms-swift 的对照里，可以抽出四条超越具体框架的分布式系统设计原则（**作者个人判断**）：

1. **同名参数必须显式绑定语义，绝不要让「数值正确的全量复制」伪装成「并行切分」**：一个能跑通、能过单测的 `CP > 1` 开关，如果没有把 `replicated` 回退打成醒目告警或硬校验，上线后会在显存和吞吐上产生按 `P` 放大的隐性账单。
2. **类级 monkeypatch 的作用范围极易失控**：ms-swift 的四类全局 patch 既可能因 `try/except: pass` 静默漏装，也可能被无关 loader（Jev/MiniCPM）顺带装进同进程。面向并行协议的改造，优先走显式模块替换或可审计的 spec（如 slime 的 `--spec`），少依赖隐式导入顺序。
3. **混合架构里「并行度整除」要取所有层类型的交集，而不是只看主导层**：ms-swift 用全注意力的 `num_key_value_heads` 算 `sp_world_size`，却忽略了 GDN 有自己的 `linear_num_key_heads`/`linear_num_value_heads`。统一配置层必须在启动期一次性校验全模型所有异构层的约束，而不是等到 forward 跑进某一层才炸。
4. **把校验前移到构造期，而不是延迟到 forward 甚至静默吞掉**：slime 的 `get_glm5_next_spec` 与 `_validate_allgather_cp_supported` 在真正分配大模型显存和跑训练前就拦住了 `TP!=1` 与非 DSA `--allgather-cp`；相比之下，ms-swift 的 `rp_world_size > 1`、多序列缺 FLA 和 `keep_in_fp32` 静默返回空 tuple，都把风险推迟到了更晚、更难定位的阶段。

---

## 附录：参考源码与核验口径

### 1. 版本基线、Fork 差异与审计边界

- **slime**：上游仓库 `THUDM/slime`，本文全部源码引用锚定固定 commit `7acc88139631af1678dddb2abf7430c29135d26e`。本地 checkout 相对该 commit 仅多了 `.claude/` 下的一批 agent/command 配置与 `CLAUDE.md`，源代码文件无差异；本地工作树另含未跟踪的 `.worktrees/` 及未提交的 `.gitignore` 修改，均不参与本文结论。
- **ms-swift**：上游仓库 `modelscope/ms-swift`，本文全部源码引用锚定固定 commit `bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63`。本地 HEAD 与该上游 commit 完全一致，`git diff --name-status` 为空；本地工作树另含未跟踪的 `.worktrees/`，不参与本文结论。
- **外部依赖（FLA）**：slime 的 GLM5 KDA 状态核调用了 `fla-org/flash-linear-attention`（固定 commit `6ec09887145d2f51bf203304777770b041374b65`）的 `build_cp_context`、`causal_conv1d` 与 `chunk_kda`。
- **审计方法与未验证边界**：本文为纯静态源码审计，未启动 GPU 训练、通信 benchmark 或内核测试。具体 checkpoint 的 `linear_num_key_heads`、`linear_num_value_heads`、`num_key_value_heads` 能否让 `sp_world_size` 成立取决于实际 config；slime Qwen3.5 `megatron` native 分支内部按 `linear_cp_mode` 选择的 headwise/chunkwise 布局取决于所装 Megatron-Core 版本，均未在本文实测运行。第六节的 `CP = 8` 开销分析为公式推导，未做实测。

复核 fork 差异的参考命令：

```bash
git -C "$SLIME_REPO" diff --name-status 7acc88139631af1678dddb2abf7430c29135d26e HEAD
git -C "$MS_SWIFT_REPO" diff --name-status bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63 HEAD
```

### 2. 对应测试用例覆盖面（slime）

| 测试文件与行号 | 覆盖的断言 |
| --- | --- |
| `tests/test_glm5_next_cp.py` L19-L26 | GLM5 在 `CP>1` 且无 `--allgather-cp` 时抛 `ValueError` |
| `tests/test_megatron_argument_validation.py` L318-L348 | `--allgather-cp` 拒绝非 DSA 架构、允许 DSA、`CP=1` 时忽略 |
| `tests/test_qwen3_linear_attention_cu_seqlens.py` L206-L300 | `HuggingfaceAttention` 的 CP 复制与取块、梯度往返 |
| `tests/test_qwen3_5_native_weights.py` L193-L198 | native Qwen GDN 的 `--sequence-parallel` 与 `--apply-layernorm-1p` 检查 |

### 3. 参考源码链接索引（已去重，锁定 40 位 commit）

#### A. slime 入口、参数校验、数据切分与脚本

- [slime/utils/arguments.py#L121-L132](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/utils/arguments.py#L121-L132)（`--qwen-gdn-backend`、`--qwen-gdn-implementation`）
- [slime/utils/arguments.py#L323-L327](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/utils/arguments.py#L323-L327)（`--allgather-cp` 参数定义）
- [slime/backends/megatron_utils/arguments.py#L28-L61](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/arguments.py#L28-L61)（`_validate_allgather_cp_supported` DSA 白名单）
- [slime/backends/megatron_utils/arguments.py#L47-L61](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/arguments.py#L47-L61)（非 DSA 拒绝校验）
- [slime/backends/megatron_utils/arguments.py#L213-L224](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/arguments.py#L213-L224)（`megatron_parse_args` 调用点）
- [slime/backends/megatron_utils/data.py#L15-L25](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/data.py#L15-L25)（`PackedSeqParamsWithCPUOffsets`）
- [slime/backends/megatron_utils/data.py#L61-L86](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/data.py#L61-L86)（`allgather_cp` 连续切分与 padding）
- [slime/backends/megatron_utils/data.py#L61-L100](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/data.py#L61-L100)（连续与 zigzag 两条分支）
- [slime/backends/megatron_utils/data.py#L61-L146](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/data.py#L61-L146)（`get_batch` 完整切片逻辑）
- [slime/backends/megatron_utils/data.py#L69-L86](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/data.py#L69-L86)（全局流拼接与 `chunk`）
- [slime/backends/megatron_utils/data.py#L78-L85](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/data.py#L78-L85)（追加 pad 边界到 `cu_seqlens`）
- [slime/backends/megatron_utils/cp_utils.py#L194-L224](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/cp_utils.py#L194-L224)（CP 切分与偏移辅助函数）
- [slime/backends/megatron_utils/cp_utils.py#L214-L224](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/cp_utils.py#L214-L224)（`slice_with_cp`）
- [scripts/run-glm5.3-flash-300B.sh#L82-L85](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/scripts/run-glm5.3-flash-300B.sh#L82-L85)
- [scripts/models/glm5.3-flash-300B.sh#L6-L6](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/scripts/models/glm5.3-flash-300B.sh#L6-L6)
- [docs/zh/advanced/parallelism-memory.md#L83-L83](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/docs/zh/advanced/parallelism-memory.md#L83-L83)（文档对 `--allgather-cp` 的窄口径概括）

#### B. slime GLM-5.3 Flash / KDA 与外部 FLA CP context

- [slime_plugins/models/glm5_next/glm5_next.py#L84-L89](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/glm5_next/glm5_next.py#L84-L89)（`TP=1` 与 `CP>1` 需 `--allgather-cp`）
- [slime_plugins/models/glm5_next/glm5_next.py#L96-L106](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/glm5_next/glm5_next.py#L96-L106)（按 `kda_layers` 替换层）
- [slime_plugins/models/glm5_next/glm5_next.py#L84-L106](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/glm5_next/glm5_next.py#L84-L106)
- [slime_plugins/models/glm5_next/attention.py#L38-L53](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/glm5_next/attention.py#L38-L53)（q/k/v `ShortConvolution` 初始化）
- [slime_plugins/models/glm5_next/attention.py#L55-L59](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/glm5_next/attention.py#L55-L59)（`_apply` 保持 `A_log`/`dt_bias` FP32）
- [slime_plugins/models/glm5_next/attention.py#L61-L69](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/glm5_next/attention.py#L61-L69)（`build_cp_context`）
- [slime_plugins/models/glm5_next/attention.py#L64-L94](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/glm5_next/attention.py#L64-L94)（`causal_conv1d` 与 `chunk_kda`）
- [slime_plugins/models/glm5_next/attention.py#L81-L99](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/glm5_next/attention.py#L81-L99)（门控与本地输出门 `o_norm`）
- [slime_plugins/models/glm5_next/attention.py#L55-L99](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/glm5_next/attention.py#L55-L99)
- [slime_plugins/models/glm5_next/README.md#L19-L23](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/glm5_next/README.md#L19-L23)
- [slime_plugins/models/glm5_next/README.md#L127-L128](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/glm5_next/README.md#L127-L128)
- [FLA fla/ops/cp/context.py#L85-L93](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L85-L93)（`total_tokens >= world_size` 与整除校验）

#### C. slime Qwen3.5 / Qwen3-Next 复制与 native 分支

- [slime_plugins/models/hf_attention.py#L81-L145](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/hf_attention.py#L81-L145)
- [slime_plugins/models/hf_attention.py#L84-L92](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/hf_attention.py#L84-L92)（TP 复制与 `tensor_parallel_output_grad=False`）
- [slime_plugins/models/hf_attention.py#L84-L145](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/hf_attention.py#L84-L145)
- [slime_plugins/models/hf_attention.py#L94-L101](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/hf_attention.py#L94-L101)（`cu_seqlens_q_cpu` 避免 `.tolist()`）
- [slime_plugins/models/hf_attention.py#L94-L140](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/hf_attention.py#L94-L140)（全序列 `all_gather` + 重排 + 切回输出块）
- [slime_plugins/models/qwen3_5.py#L88-L153](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/qwen3_5.py#L88-L153)（Qwen3.5 GDN 实现）
- [slime_plugins/models/qwen3_5.py#L223-L225](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/qwen3_5.py#L223-L225)（native 分支 `backend==fla` 检查）
- [slime_plugins/models/qwen3_5.py#L223-L245](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/qwen3_5.py#L223-L245)（`get_gated_delta_net_module_spec`）
- [slime_plugins/models/qwen3_5.py#L247-L263](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/qwen3_5.py#L247-L263)（`layer_types` 与 `full_attention_interval`）
- [slime_plugins/models/qwen3_5.py#L255-L263](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/qwen3_5.py#L255-L263)
- [slime_plugins/models/qwen3_5_native.py#L9-L31](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/qwen3_5_native.py#L9-L31)
- [slime_plugins/models/qwen3_5_native.py#L9-L43](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/qwen3_5_native.py#L9-L43)
- [slime_plugins/models/qwen3_5_native.py#L10-L20](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/qwen3_5_native.py#L10-L20)（`_resolve_cu_seqlens` 缓存）
- [slime_plugins/models/qwen3_5_native.py#L23-L43](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/qwen3_5_native.py#L23-L43)
- [slime_plugins/models/qwen3_5_native.py#L27-L31](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/qwen3_5_native.py#L27-L31)（`--apply-layernorm-1p` 与 `--sequence-parallel` 检查）
- [slime_plugins/models/qwen3_next.py#L59-L118](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/qwen3_next.py#L59-L118)（`in_proj_qkvz`/`in_proj_ba` 与重排）
- [slime_plugins/models/qwen_gdn_backend.py#L12-L46](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/qwen_gdn_backend.py#L12-L46)（`fla` / `flashqla` 后端校验）

#### D. slime 对应测试用例

- [tests/test_glm5_next_cp.py#L19-L26](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/tests/test_glm5_next_cp.py#L19-L26)
- [tests/test_megatron_argument_validation.py#L318-L348](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/tests/test_megatron_argument_validation.py#L318-L348)
- [tests/test_qwen3_linear_attention_cu_seqlens.py#L206-L300](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/tests/test_qwen3_linear_attention_cu_seqlens.py#L206-L300)
- [tests/test_qwen3_5_native_weights.py#L193-L198](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/tests/test_qwen3_5_native_weights.py#L193-L198)

#### E. ms-swift 序列并行调度与 Ulysses 通信原语

- [swift/sequence_parallel/sequence_parallel.py#L347-L354](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/sequence_parallel/sequence_parallel.py#L347-L354)
- [swift/sequence_parallel/sequence_parallel.py#L347-L380](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/sequence_parallel/sequence_parallel.py#L347-L380)（`SequenceParallel.prepare`）
- [swift/sequence_parallel/sequence_parallel.py#L349-L354](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/sequence_parallel/sequence_parallel.py#L349-L354)（`num_heads` 取全注意力 KV 头）
- [swift/sequence_parallel/sequence_parallel.py#L649-L670](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/sequence_parallel/sequence_parallel.py#L649-L670)
- [swift/sequence_parallel/ulysses.py#L10-L27](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/sequence_parallel/ulysses.py#L10-L27)（`single_all_to_all` 4D 约束）
- [swift/sequence_parallel/ulysses.py#L10-L92](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/sequence_parallel/ulysses.py#L10-L92)
- [swift/sequence_parallel/ulysses.py#L17-L27](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/sequence_parallel/ulysses.py#L17-L27)（`scatter_idx>=2` 头数整除检查）
- [swift/sequence_parallel/ulysses.py#L56-L92](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/sequence_parallel/ulysses.py#L56-L92)（`_SeqAllToAll` autograd）
- [swift/sequence_parallel/ulysses.py#L74-L92](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/sequence_parallel/ulysses.py#L74-L92)
- [swift/sequence_parallel/ulysses.py#L110-L145](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/sequence_parallel/ulysses.py#L110-L145)（`DistributedAttention` full attention 路径）
- [swift/sequence_parallel/ulysses.py#L115-L143](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/sequence_parallel/ulysses.py#L115-L143)（3 路 + 输出 1 路对照）
- [swift/arguments/rlhf_args.py#L720-L725](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/arguments/rlhf_args.py#L720-L725)（RLHF 仅允许 `grpo`/`dpo`）

#### F. ms-swift Qwen3.5 / Qwen3-Next / Qwen4 GDN monkeypatch 与精度控制

- [swift/model/models/qwen.py#L661-L688](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L661-L688)（Qwen3-Next 模型注册，无 SP patch）
- [swift/model/models/qwen.py#L1228-L1239](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1228-L1239)（`seq_to_head_shard` / `head_to_seq_shard`）
- [swift/model/models/qwen.py#L1228-L1478](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1228-L1478)
- [swift/model/models/qwen.py#L1275-L1282](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1275-L1282)（`_get_qwen3_5_cu_seqlens_q`）
- [swift/model/models/qwen.py#L1311-L1335](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1311-L1335)（`_get_linear_attention_kernels`）
- [swift/model/models/qwen.py#L1323-L1335](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1323-L1335)（多序列 packed 强制 FLA）
- [swift/model/models/qwen.py#L1338-L1361](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1338-L1361)（`_run_qwen3_5_causal_conv1d` 与 torch fallback）
- [swift/model/models/qwen.py#L1381-L1386](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1381-L1386)（拒绝 decode/cache）
- [swift/model/models/qwen.py#L1388-L1410](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1388-L1410)（五路 A2A 形状）
- [swift/model/models/qwen.py#L1393-L1399](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1393-L1399)（键值头整除检查）
- [swift/model/models/qwen.py#L1396-L1401](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1396-L1401)
- [swift/model/models/qwen.py#L1428-L1469](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1428-L1469)（仅 FLA 传 `cu_seqlens`）
- [swift/model/models/qwen.py#L1430-L1431](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1430-L1431)
- [swift/model/models/qwen.py#L1450-L1452](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1450-L1452)（FP32 `g` 与激活精度 `beta`）
- [swift/model/models/qwen.py#L1481-L1568](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1481-L1568)（`_get_qwen3_5_keep_in_fp32_modules`）
- [swift/model/models/qwen.py#L1524-L1568](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1524-L1568)（静默返回空 tuple 条件）
- [swift/model/models/qwen.py#L1592-L1609](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1592-L1609)（`head_dim==256` 关闭 cuDNN SDPA）
- [swift/model/models/qwen.py#L1612-L1619](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1612-L1619)
- [swift/model/models/qwen.py#L1612-L1629](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1612-L1629)（四类 GDN patch 清单）
- [swift/model/models/qwen.py#L1612-L1679](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1612-L1679)
- [swift/model/models/qwen.py#L1614-L1619](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1614-L1619)
- [swift/model/models/qwen.py#L1620-L1629](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1620-L1629)（`try/except Exception: pass`）
- [swift/model/models/qwen.py#L1648-L1676](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1648-L1676)（`sp_linear_forward` 绕过条件）
- [swift/model/models/qwen.py#L1658-L1666](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1658-L1666)（`rp_world_size > 1` 抛 `NotImplementedError`）
- [swift/model/models/qwen.py#L1685-L1696](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1685-L1696)（Qwen3.5 loader）
- [swift/model/models/qwen.py#L1731-L1740](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1731-L1740)（Qwen3.5Moe loader）
- [swift/model/models/qwen.py#L1900-L1925](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1900-L1925)（`Qwen4ExpLoader`）
- [swift/model/models/qwen.py#L1913-L1923](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1913-L1923)（FSDP2 分支安装 patch）
- [swift/model/models/qwen.py#L1969-L1977](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1969-L1977)（`Qwen4MoeLoader` 继承）
- [swift/model/models/qwen.py#L2028-L2045](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L2028-L2045)（Qwen3.5Emb loader）

#### G. ms-swift 跨模型 loader 与 KDA 边界

- [swift/model/models/decision.py#L106-L134](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/decision.py#L106-L134)（`JevModelLoader` 类级 patch）
- [swift/model/models/minicpm.py#L202-L209](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/minicpm.py#L202-L209)（`MiniCPMV4_6Loader` 类级 patch）
- [swift/model/models/ling3_compat.py#L366-L378](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/ling3_compat.py#L366-L378)（Ling3 `chunk_kda` 无 `cp_context`）
- [swift/model/models/ling3_compat.py#L366-L474](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/ling3_compat.py#L366-L474)
- [swift/model/models/ling3_compat.py#L415-L474](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/ling3_compat.py#L415-L474)（普通路径拒绝 `cp_context`）
- [swift/model/models/glm.py#L526-L537](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/glm.py#L526-L537)（`Glm5NextLoader` 仅修补视觉 embedding）

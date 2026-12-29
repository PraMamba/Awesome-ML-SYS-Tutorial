# Megatron-LM 的线性注意力 CP：一次投影融合通信、双布局边界与三套卷积后端

[图解索引与读图约定](../pics/readme.md)

在单算子研究仓库里，给线性注意力加 Context Parallelism（CP）往往只需要回答一个问题：选头并行（Ulysses）还是选序列分片加状态摘要。但 Megatron-LM 面对的是混合模型堆栈的工程困局：同一套 `TransformerConfig` 下面同时挂着 `GatedDeltaNet`（GDN）、`GatedDeltaNet2`（GDN2）、`KimiDeltaAttention`（KDA）、`MambaMixer`（Mamba-2）、`GatedDeltaProductMixer`（GDP），中间还穿插着需要 `zigzag` 负载均衡的 `Full Attention` 和 `MoE`；上层的 `Megatron-Bridge` 又带着不同版本的子模块 pin（如 `935fd60` 与主线基线 `bc01d64`）透传配置。这就逼出三个单算子仓库不用操心的难题：如何在 `headwise` 下把 `in_proj` 的多段投影折叠成一次 all-to-all；如何在层边界可微地切换 `contiguous` 与 `zigzag` 而不弄坏残差流和 THD 变长计划；以及如何在同一个配置框架下收容三套互不兼容的 `conv1d` 与状态后端。

本文沿用主文 [线性注意力的 Context Parallelism](../readme.md) 的统一最小工作样本（MWE：`S=16`、`Doc A=[A0..A9]`、`Doc B=[B0..B5]`、`cu_seqlens=[0, 10, 16]`、`CP=4`、短卷积宽 `W=3`、GDN `H_k=4, H_v=8`、KDA `H=4`），单卡递推公式见前序 [KDA 线性注意力深度文](../../../transformers/kda_linear_attention/deep-dive.md)；同系列框架对照可参见 [torchtitan](./torchtitan.md)、[Flash Linear Attention](./flash-linear-attention.md) 与 [训练后端横向对比](../../../rlhf/training-backend-landscape/readme.md)。

> **核验口径说明**：本文属于静态源码审计，未在 GPU 上运行任何训练、推理或微基准。文中严格区分四类表述：**源码事实**（锚定文末附录的固定 commit）、**公式推导**（显式写明形状、dtype 与单位，未做 GPU 实测）、**合理推断**（基于代码结构的机制解释）与**作者个人判断**。版本基线、fork 差异与全部 40 位 commit 源码链接统一收拢在文末附录。

---

## 一、先看支持矩阵：同一个 `linear_cp_mode`，五种算子给出三种答案

按 MWE 把 16 个 token 朴素切成 4 段连续分片（`GPU 0: [A0..A3]`、`GPU 1: [A4..A7]`、`GPU 2: [A8,A9,B0,B1]`、`GPU 3: [B2..B5]`）且不加跨卡通信时，算错的具体位置很清楚：`GPU 1` 的 `A4, A5` 缺卷积左 halo `[A2, A3]`、`A4..A7` 缺 `S(A0..A3)`；跨文档边界卡 `GPU 2` 的 `A8, A9` 缺 `[A6, A7]` 与 `S(A0..A7)`，同时 `B0` 必须在文档边界归零而绝不能继承 `A9`；`GPU 3` 的 `B2, B3` 缺 `[B0, B1]`，`B2..B5` 缺 `S(B0..B1)`。

在 Megatron-LM 中，`linear_cp_mode` 提供两条修复路径，默认值为 `"headwise"`，`chunkwise` 必须显式打开。**Headwise 是 head 并行**：CP rank 用 all-to-all 把「序列分片 × 全头」置换成「全序列 × 头分片」，把因果卷积与递推完整关在单卡内执行。**Chunkwise 是序列并行加状态摘要**：每个 rank 保留连续序列分片和全部 TP-local head，通过左边界 `K-1` token halo 和可结合的仿射摘要 `S_out = M S_in + delta_S` 跨卡续接状态。

### 1.1 五类算子的双路径支持面与三层分派

| 算子（类） | `headwise`（默认） | `chunkwise` | 内核 / 后端 | 关键约束与分派落点 |
| --- | --- | --- | --- | --- |
| `GatedDeltaNet`（GDN） | 支持，CP 切 TP-local K/V head | 支持，仅允许 FLA 且非 fused | `gdn_kernel_backend`：`fla`（默认）/ `torch` / `transformer_engine` | 构造层与运行层均限制 chunkwise 只能走非 fused FLA |
| `GatedDeltaNet2`（GDN2） | 支持 | **不支持** | `chunk_gdn2` / `torch_chunk_gdn2`，无 TE | 构造与运行两处显式拒绝 chunkwise |
| `KimiDeltaAttention`（KDA） | 支持 | 支持 | 始终调用 FLA `chunk_kda` | chunkwise 构造 FLA `cp_context` 并与 `deterministic_mode` 互斥 |
| `MambaMixer`（Mamba-2） | 支持 | **显式拒绝** | `mamba_ssm` 融合内核或 cuDNN | 构造时拒绝 chunkwise（报错文本仅提及 GDP，见第五节差异） |
| `GatedDeltaProductMixer`（GDP） | 支持 | 支持，Megatron 自有仿射摘要 | `gdp_backend`：`cudnn`（默认）/ `fla` | chunkwise 另配 FLA / cuDNN summary 后端，必须 `contiguous` |

除了支持面不同，**headwise 对物理布局的接受面也不对称**（源码事实）：GDN / GDN2 / KDA 在 `_GDNBase` 中把 `headwise -> zigzag`、`chunkwise -> contiguous` 写成硬声明，KDA 在 headwise 运行层还会再核对一次；而 GDP 与 Mamba-2 通过 `sequence_is_contiguous` 布尔标志决定是否执行 `_undo_attention_load_balancing`，因此能同时接受 `contiguous` 与 `zigzag`。

这套分派不是单个 if/else，而是三层叠加：

| 层级 | 代码入口 | 职责 | 典型拦截条件 |
| --- | --- | --- | --- |
| 配置层 | `TransformerConfig.__post_init__` -> `_validate_cp_layouts` | 解析默认布局、检查别名冲突、校验 dynamic CP 与 SP/奇 TP | 别名冲突、非 `dsv4_hybrid` 的 contiguous attn + dynamic CP、混合布局 + SP + 奇 TP |
| 构造层 | 各层 `__init__` / `_setup_variant_attrs` / `KDALayerConfig.validate_kda` | 检查 `HAVE_FLA`、backend、head 整除性与模式互斥 | GDN2/Mamba-2 拒绝 chunkwise、KDA 要求 `H_k==H_v` 且 `d_k==d_v`、chunkwise + deterministic |
| 运行层 | 各层 `forward` / `_validate_runtime_cp_size` | 针对 runtime CP group 复核几何、batch、varlen 与布局 | `CP > H_k`、SBHD 缺省 packed 且 `batch > 1`、`gdn_conv_pad_alignment` + chunkwise |

### 1.2 双路径总览与 `in_proj` 门控归属

<details>
<summary>展开流程图 · headwise 和 chunkwise</summary>

```mermaid
flowchart LR
    subgraph HW["headwise: 序列聚齐, head 切开"]
        H0["hidden (T/(CP*SP), B, H)"] --> H1["in_proj (T/CP, B, D_proj/TP)"]
        H1 --> H2["CP all-to-all (T, B, D_section/(TP*CP))"]
        H2 --> H3["conv1d + 递推 (本地完整序列, 切片权重)"]
        H3 --> H4["CP all-to-all 还原 (T/CP, B, D_out/TP)"]
        H4 --> H5["out_proj / 残差"]
    end
    subgraph CW["chunkwise: 连续 shard 留本地, 交换 halo 与摘要"]
        C0["hidden (T/(CP*SP), B, H)"] --> C1["in_proj (T/CP, B, D_proj/TP)"]
        C1 --> C2["contiguous shard (T/CP, B, H_head/TP, d)"]
        C2 --> C3["conv1d 左边界 halo (K-1 token)"]
        C3 --> C4["FP32 仿射摘要 all-gather (FLA 或 GDP)"]
        C4 --> C5["out_proj / 残差"]
    end
```

</details>

要看清哪些门控进入了通信、哪些留在了本地，只需对齐 `in_proj` 输出分段顺序（设全局 token 数 `T`、batch `B`、隐藏维 `H`，`SP = TP` 仅当 `sequence_parallel=True`；`ColumnParallelLinear` 的 SP 路径在 GEMM 前先 all-gather 序列，因此 GDN 用 `seq_len * sp_size * cp_size` 还原全局长度）：

| 变体 | `in_proj` 输出分段（按顺序） | 额外门控投影 | headwise 是否随 `in_proj` 一起通信 |
| --- | --- | --- | --- |
| GDN | `q(k), k(k), v(v), z(v), beta(H_v), alpha(H_v)` | 无 | 是，`q/k/v/z/beta/alpha` 打包为一次 A2A |
| GDN2 | `q, k, v, z, f(k), b(k), w(v)` | 无（`f/b/w` 为通道级 decay/erase/write） | 是，同样打包为一次 A2A |
| KDA（direct gates） | `q(k), k(k), v(v), g(k), gate(v)` | `beta_proj`（输出 `H_k` 个 `beta`） | `qkvfg` 一次、`beta` 单独一次 |
| KDA（two-stage gates） | `q, k, v` | `beta_proj`、`f_a/f_b`（raw decay）、`g_a/g_b`（output gate） | `qkv`、`beta`、`raw_g`、`gate` 分路（再加 2 次） |
| GDP | `z(d_inner), V(M*d_inner), K(M*groups*d_state), Q(groups*d_state), b(M*nheads), a(nheads)` | 无（`M = num_householder`） | 6 段分别做输入 A2A；开 rmsnorm 时输出侧 `z` 再过一次 hp->cp |

这组表格给出了一个清晰的边界：**headwise** 下，`z`、raw `g`、GDN2 的 `f/b/w`、`beta`、`alpha` 这些激活列都会随 CP all-to-all 切开，真正的 log-decay 在 all-to-all 之后用本地切片后的 `A_log`/`dt_bias` 计算；参数 `A_log`/`dt_bias` 本身用 `get_parameter_local_cp` 按 CP head 切分。**chunkwise** 下，上述 `in_proj` 投影列和 `A_log`/`dt_bias` 均不按 CP 切分或通信，跨卡通信只发生在 `conv1d` 的 `K-1` token halo 与 FP32 仿射状态摘要上。

| 流水位置 | headwise 每卡形状 | chunkwise 每卡形状 |
| --- | --- | --- |
| 层输入 hidden states | `[T/(CP*SP), B, H]` | `[T/(CP*SP), B, H]` |
| `in_proj` 输出 | `[T/CP, B, D_proj/TP]` | `[T/CP, B, D_proj/TP]` |
| 通信后 / kernel 输入 | `q/k/v` 为 `[T, B, H_head/(TP*CP), d]`，完整序列 | `[T/CP, B, H_head/TP, d]`，全部 TP-local head |
| 输出投影前 | 经 `a2a_hp_to_cp` 还原为 `[T/CP, B, D_out/TP]` | 保持 `[T/CP, B, D_out/TP]`，无 head->seq 换手 |

---

## 二、核心机制一：Head-Section 预置换，把 6 段 A2A 折叠成 1 次

在 headwise 模式下，朴素做法很诱人：既然 `in_proj` 输出是 6 个独立语义段 `q, k, v, z, beta, alpha`，那就调用 `torch.split` 拆成 6 份，逐段做 `tensor_a2a_cp2hp(..., split_sections=...)` 再拼回来（GDP 的输入侧 6 次 A2A、Mamba-2 的输入侧 5 次 A2A 正是这样写的）。缺点也很直接：6 次独立的 NCCL `all_to_all` 会付 6 份通信启动延迟，而且把原本连续的投影矩阵打碎。

GDN 的突破思路是**用一次本地索引置换换掉 5 次集体通信启动**。`all_to_all_sp2hp` 底层做的是等长 split（把最后一维均切成 `CP` 份拼到 token 维），直接切 `qkvzba` 会把不同段混在一个 rank 桶里；但只要在通信前按 `in_proj_split_sections` 把每一段各自 reshaped 成 `(cp_size, section_size // cp_size)`，再沿最后一维拼接并展平，那么每个 rank 对应的连续大块就恰好装着「所有 6 段中属于该 rank 的 head」。于是 **1 次不分区 A2A 在数学上严格等价于 6 次逐段 A2A**。

### 2.1 MWE 可视化：`in_proj` 6 段预置换与 THD / SBHD 分岔

在 MWE（`CP=4, TP=1, H_k=4, H_v=8`，设每头维为 `d`）下，`in_proj_split_sections` 为 `(4d, 4d, 8d, 8d, 8, 8)`，总宽度 `24d + 16`，每个 rank 应拿到的切片大小为 `(d, d, 2d, 2d, 2, 2)`，合计 `6d + 4`。

![六段各切四份，选中列拼成发往 R1 的 6d+4 个通道](../pics/megatron-lm/sections.svg)

**图 17**　格内数字是头号，向量头宽 d，β、α 每头只有一个标量。先在每段内部切，再拼同一目标卡。若直接平分原始通道，第一桶甚至拿不全 k。 [高清 PNG](../pics/megatron-lm/sections.png) · [源码依据](../pics/readme.md#fig-17)

<details>
<summary>展开流程图 · THD 和 SBHD 的分支</summary>

```mermaid
flowchart TD
    subgraph P0["1. in_proj 本地输出 (T/4, B, 24d+16)"]
        S0["q: 4d (hk0..3) | k: 4d (hk0..3) | v: 8d (hv0..7) | z: 8d (hv0..7) | beta: 8 | alpha: 8"]
    end
    PERM["_build_head_perm_for_split_sections: 每段 reshape (CP=4, s/4) 后沿 dim=-1 拼接展平"]
    subgraph P1["2. 预置换后特征桶 (qkvzba.index_select(-1, head_perm))"]
        B0["Bucket r0 (6d+4): q[hk0], k[hk0], v[hv0..1], z[hv0..1], b[0..1], a[0..1]"]
        B1["Bucket r1 (6d+4): q[hk1], k[hk1], v[hv2..3], z[hv2..3], b[2..3], a[2..3]"]
        B2["Bucket r2 (6d+4): q[hk2], k[hk2], v[hv4..5], z[hv4..5], b[4..5], a[4..5]"]
        B3["Bucket r3 (6d+4): q[hk3], k[hk3], v[hv6..7], z[hv6..7], b[6..7], a[6..7]"]
    end
    A2A["3. 单次不分区 tensor_a2a_cp2hp (等价 6 次逐段 A2A, 等长 split)"]
    subgraph P2["4. 序列维还原分岔 (THD vs SBHD)"]
        SBHD["SBHD 路径: undo_attention_load_balancing=True (直接撤销全局 zigzag)"]
        THD["THD 路径: undo_attention_load_balancing=False, 再执行 index_select(0, thd_cp_a2a_idx)"]
    end
    INV["5. 计算后反向 a2a_hp_to_cp: THD 先 index_select(0, thd_cp_a2a_inv) 再 A2A (redo=False); SBHD 直接 A2A (redo=True)"]
    S0 --> PERM
    PERM --> B0 & B1 & B2 & B3
    B0 & B1 & B2 & B3 --> A2A
    A2A --> SBHD
    A2A --> THD
    SBHD --> INV
    THD --> INV
```

</details>

| 阶段 | `GPU 0` 内容与 Shape | `GPU 1` | `GPU 2` | `GPU 3` | 若省略该步会错在哪 |
| --- | --- | --- | --- | --- | --- |
| 1. `in_proj` 后 | 本地 4 token（全 6 段 `24d+16`） | 本地 4 token（全 6 段） | 本地 4 token（全 6 段） | 本地 4 token（全 6 段） | 序列断开，缺跨卡历史 |
| 2. 预置换后 | 特征维重排为 `[Bucket r0, r1, r2, r3]` | 同左 | 同左 | 同左 | 直接不分区 A2A 会让 `GPU 0` 拿到整个 `q` 和半个 `k`，丢掉 `v/z/beta/alpha`，所有 head 语义错乱 |
| 3. 单次 A2A 后（特征） | 全序列 `T` token，仅持 `r0`: `hk0, hv0..1, b0..1, a0..1`（宽 `6d+4`） | 全序列，`r1`: `hk1, hv2..3` | 全序列，`r2`: `hk2, hv4..5` | 全序列，`r3`: `hk3, hv6..7` | 不做特征置换则需拆成 6 次独立 A2A |
| 4. 序列维换序后 | SBHD：全局自然序 `[0..T-1]`；THD：每条文档独立撤销 zigzag 后拼接 | 同左（`r1`） | 同左（`r2`） | 同左（`r3`） | THD 若跳过 `thd_cp_a2a_idx`，`Doc A` 与 `Doc B` 的前半段与后半段仍处于 zigzag 混排，**`A4/A8/B0/B2` 递推顺序全错** |
| 5. `a2a_hp_to_cp` 后 | 恢复本地 4 token × 全部 `v/z` head | 同左 | 同左 | 同左 | THD 若丢 `thd_cp_a2a_inv`，输出写回错误的文档位置 |

> **MWE 对齐提示（源码事实）**：`_build_thd_cp_a2a_perm` 按每条文档计算 `halves = seq_lens // (2 * cp_size)`。当 `CP=4` 时 `2*CP = 8`，因此原始 MWE 的 `Doc A`（长 10）与 `Doc B`（长 6）在真实 Megatron-LM THD `layout.py` / headwise 路径中**必须先按文档补齐到 8 的倍数**（如 `10 -> 16`、`6 -> 8`，总长 `S_pad = 24`）才能完成逐文档 half-chunk 置换。表格用「`T` token」区分了这一对齐要求与原始 `S=16` 全局示意。

### 2.2 精简真实源码摘录：`common.py`（基于 `bc01d64`）

下面是 `common.py` 中 head-section 预置换与 `a2a_cp_to_hp` 分岔的精简真实源码摘录（保留核心逻辑，省去 docstring 与断言文本）：

```python
@lru_cache(maxsize=8)
def _build_head_perm_for_split_sections(split_sections, cp_size, device):
    offset, parts = 0, []
    for s in split_sections:
        parts.append(torch.arange(offset, offset + s, device=device, dtype=torch.long).view(cp_size, -1))
        offset += s
    return torch.cat(parts, dim=-1).view(-1)

def a2a_cp_to_hp(qkvzba, in_proj_split_sections, cp_size, cp_group, cu_seqlens_q, seq_len, packed_seq_params):
    if cp_size > 1:
        head_perm = _build_head_perm_for_split_sections(in_proj_split_sections, cp_size, qkvzba.device)
        qkvzba = qkvzba.index_select(-1, head_perm)
    thd_cp_a2a_inv = None
    if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
        qkvzba = tensor_a2a_cp2hp(qkvzba, seq_dim=0, head_dim=-1, cp_group=cp_group, undo_attention_load_balancing=False)
        if cp_size > 1:
            thd_cp_a2a_idx, thd_cp_a2a_inv = _build_thd_cp_a2a_perm(cu_seqlens_q, cp_size, seq_len)
            qkvzba = qkvzba.index_select(0, thd_cp_a2a_idx)
    else:
        qkvzba = tensor_a2a_cp2hp(qkvzba, seq_dim=0, head_dim=-1, cp_group=cp_group)
    return qkvzba, thd_cp_a2a_inv
```

**代码前后衔接**：进入前，`qkvzba` 已由 `ColumnParallelLinear` 产出，形状 `[T/CP, B, D_proj/TP]`，并通过 `lru_cache(maxsize=8)` 缓存固定形状的置换索引；`index_select(-1, head_perm)` 把 6 段交错打包成 `CP` 个连续桶；随后的 `tensor_a2a_cp2hp` 内部走等长 `all_to_all_sp2hp`。注意 THD 分支显式关闭了 `undo_attention_load_balancing`，因为 `_build_thd_cp_a2a_perm` 已经把「撤销逐文档 zigzag」和「模拟逐文档 A2A」折叠进了同一个 `index_select(0, thd_cp_a2a_idx)`，并返回逆置换 `thd_cp_a2a_inv` 交给 `a2a_hp_to_cp` 在反向换回前执行。

各变体在 headwise 下的 A2A 调用次数汇总如下（均基于等长 split，分路的是调用次数与各段 head 排列，不是不等长 split）：

| 模块（headwise） | 输入侧 cp->hp | 输出侧 hp->cp | 备注 |
| --- | --- | --- | --- |
| GDN | **1 次**（整块 `in_proj`，预置换） | 1 次 | `z/beta/alpha` 都在输入块内 |
| GDN2 | **1 次** | 1 次 | 门更多，同样一次打包 |
| KDA（direct） | 1 次 `qkvfg` + 1 次 `beta` | 1 次 | `beta_proj` 独立投影导致分路 |
| KDA（two-stage gates） | 1 次 `qkv` + 1 次 `beta` + 2 次（`raw_g`、`gate`） | 1 次 | `f_a/f_b`、`g_a/g_b` 独立于 `in_proj` |
| Mamba-2 | 5 次（`z, x, B, C, dt`） | 1 次 `y` + 1 次 `z`（rmsnorm） | 经 `MambaContextParallel` |
| GDP | 6 次（`z, V, K, Q, b, a`） | 1 次 `y` + 1 次 `z`（rmsnorm） | 输入输出两侧 `z` 都过通信 |

---

## 三、核心机制二：混合堆栈的布局契约与可微 `contiguous <-> zigzag` 转换

打开 `chunkwise` 后，第二个难题立刻浮现：chunkwise 的状态摘要按因果顺序把前缀 rank 的变换复合起来，要求输入是 `contiguous`；而全注意力层为了均衡因果掩码的三角形计算量，默认要求输入是 `zigzag`。把两者放进同一个 HybridStack，总有一方拿到错的物理顺序。

### 3.1 `TransformerConfig` 默认派生规则（`bc01d64` vs `935fd60`）

在 MCore 主线基线 `bc01d64` 中，`TransformerConfig` 定义了 `linear_cp_mode`、`linear_attention_cp_layout`、`attention_cp_layout`、`global_cp_layout` 以及两个兼容别名 `linear_cp_layout`、`cp_partition_mode`（别名不能传 `"auto"`，且与主字段冲突直接报错）。`_validate_cp_layouts` 的默认值推导如下：

```python
defaults = {
    "linear_attention_cp_layout": (
        "contiguous" if self.linear_cp_mode == "chunkwise" else "zigzag"
    ),
    "attention_cp_layout": (
        "contiguous" if self.experimental_attention_variant == "dsv4_hybrid" else "zigzag"
    ),
}
```

随后 `global_cp_layout` 的 `"auto"` 继承已经解析好的 `linear_attention_cp_layout`，而 `attention_cp_layout` 的 `"auto"` 不继承 `global_cp_layout`。于是 chunkwise 模式下（非 `dsv4_hybrid`）天然形成混合布局：**边界与线性层是 `contiguous`，全注意力层是 `zigzag`**。

这里必须特别标注一个 **Bridge 子模块 pin 差异**（源码事实）：`Megatron-Bridge` 在 `0ccde23` 中延迟执行 MCore 的 `__post_init__` 到 `finalize()`，并用 `_preserve_inferred_cp_inputs` 仅在字段仍是上一轮 MCore 推断值且用户未显式重设时将其置回 `None`，以区分「未设置」与「显式值」。而它锁定的 `3rdparty/Megatron-LM` gitlink `935fd60` 中，字段名是 `linear_cp_layout`/`attention_cp_layout`，**不再从 `linear_cp_mode` 自动派生布局，但 `_validate_cp_layouts` 仍然保留了对 attention contiguous / dynamic CP 以及混合布局 / SP / 奇 TP 的校验**。复核 Bridge recipe 的报错点时，必须以 `935fd60` 而非 `bc01d64` 为准。

### 3.2 层边界可微转换：`GDN (contiguous) -> Full Attn (zigzag) -> GDN (contiguous)`

Megatron-LM 没有把布局转换塞进注意力算子内部，而是放在层边界：`HybridBlock` 把边界布局定为 `global_cp_layout`；`TransformerLayer` 在读入残差之后、执行 `self_attention` 之前调用 `prepare_module_cp_input`，结束后调用 `cp_reverse.restore_output`；`MambaLayer` 同样在 mixer 前后按 `cp_input_layout` 对称调用。只有 `source != target` 且 `CP > 1` 时，两条边才会真正触发可微的 `all-to-all-v`：

在全局切法下，只跟两块数据穿过 Full Attention 的入口。下面的箭头省去其他目标卡，逐文档 THD 另查分段计划。

![连续转镜像时 R1 接收 R0 的块 1 和 R3 的块 6](../pics/megatron-lm/relayout.svg)

**图 18**　块号 b 覆盖全局位置 [2b,2b+2)。跟着 R1 读，输入仍是 4 行，来源已全部换掉。图示全局切法，THD 要按实际 plan 逐段查表。 [高清 PNG](../pics/megatron-lm/relayout.png) · [源码依据](../pics/readme.md#fig-18)

<details>
<summary>展开流程图 · 层边界的前后向转换</summary>

```mermaid
flowchart LR
    subgraph L1["GDN 层 (chunkwise: compute=contiguous)"]
        G1["残差 boundary=contiguous | 0 次转换"]
    end
    subgraph L2["Full Attention 层 (compute=zigzag)"]
        R_IN["残差 boundary=contiguous"]
        FWD_IN["prepare_module_cp_input: contiguous -> zigzag (可微 all-to-all-v)"]
        ATTN["Full Attention 计算 (zigzag)"]
        FWD_OUT["cp_reverse.restore_output: zigzag -> contiguous (可微 all-to-all-v)"]
        R_OUT["写回残差 / BDA / MLP-MoE (boundary=contiguous)"]
        R_IN -->|"fwd"| FWD_IN
        FWD_IN -->|"fwd"| ATTN
        ATTN -->|"fwd"| FWD_OUT
        FWD_OUT -->|"fwd"| R_OUT
        R_OUT -.->|"bwd: dL/dx 经 contiguous -> zigzag 镜像 A2A-v"| ATTN
        ATTN -.->|"bwd: dL/dx 经 zigzag -> contiguous 镜像 A2A-v"| R_IN
    end
    subgraph L3["下一 GDN 层 (chunkwise: compute=contiguous)"]
        G2["残差 boundary=contiguous | 0 次转换"]
    end
    G1 -->|"fwd (boundary=contiguous)"| R_IN
    R_OUT -->|"fwd (boundary=contiguous)"| G2
    G2 -.->|"bwd"| R_OUT
    R_IN -.->|"bwd"| G1
```

</details>

用专题统一的 MWE（全局 `S=16`、`Doc A=[A0..A9]`、`Doc B=[B0..B5]`、`CP=4`，按 8 个长 2 的 half-chunk 组成全局 zigzag）做 4 卡快照追踪，正好能看清每张卡上的 token 搬运与错位后果：

| 阶段 / 布局 | `GPU 0` | `GPU 1` | `GPU 2` | `GPU 3` | 若省略转换会错在哪 |
| --- | --- | --- | --- | --- | --- |
| GDN 层输入（`contiguous`） | `[A0,A1,A2,A3]` | `[A4,A5,A6,A7]` | `[A8,A9,B0,B1]` | `[B2,B3,B4,B5]` | GDN 期望因果前缀顺序，匹配 |
| Full Attn `prepare_module_cp_input` 后（`zigzag`） | `[A0,A1]+[B4,B5]` | `[A2,A3]+[B2,B3]` | `[A4,A5]+[B0,B1]` | `[A6,A7]+[A8,A9]` | 若漏掉转换，Full Attn 负载不均且位置掩码/RoPE 分片与 `zigzag` 协议错位 |
| Full Attn `cp_reverse.restore_output` 后（`contiguous`） | `[A0,A1,A2,A3]` | `[A4,A5,A6,A7]` | `[A8,A9,B0,B1]` | `[B2,B3,B4,B5]` | 若漏掉恢复，后续残差相加与下一层 GDN 拿到混排 token，**`A4, A8, B0, B2` 前缀状态彻底错乱** |
| Backward 梯度流 | 经 `restore_output` 反向（`contiguous->zigzag`）回流到 attn，再经 `prepare_module_cp_input` 反向（`zigzag->contiguous`）回流到 GDN | 同左 | 同左 | 同左 | 两次转换均为可微 collective，前向与反向各发生 2 次 |

> **THD 实际对齐与 segment 规则（源码事实）**：表中的 `S=16` 为专题统一的全局 zigzag 示意；在 Megatron-LM 的 `layout.py` 实际 THD 转换里，每条 packed 文档需先补到 `2*CP`（此处为 8）的整数倍，最后一条再按 TP 对齐补一次，转换使用 producer 预先通过 `get_batches_on_this_cp_rank` 构建的 `CPLayoutViews`（包含 `forward_input_split_sizes` 与 `forward_output_split_sizes`），不会懒建。物理段数方面：纯 CP 转换每 rank 为 2 个 segment；开启 `sequence_parallel` 且 TP 为偶数时为 1 个 segment；**TP 为奇数直接报错**。

### 3.3 精简真实源码摘录：`module.py`（基于 `bc01d64`）

```python
def prepare_module_cp_input(module, hidden_states, packed_seq_params, *,
                            target_layout, attention_mask=None, attention_bias=None, inference_context=None):
    config = module.config
    if isinstance(getattr(module, "self_attention", None), IdentityOp):
        return hidden_states, packed_seq_params, None
    source = getattr(packed_seq_params, "cp_partition_mode", None) or getattr(module, "cp_boundary_layout", None) or get_cp_boundary_layout(config)
    if source == target_layout:
        return hidden_states, packed_seq_params, None
    groups = module.pg_collection
    cp_group = resolve_cp_group(groups.cp, packed_seq_params)
    if cp_group is None or cp_group.size() == 1:
        return hidden_states, packed_seq_params, None
    # 拒绝 cross_attention / inference_context / 显式 attention_mask 或 bias（略）
    plan, target_params = None, packed_seq_params
    if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
        views = packed_seq_params.cp_layout_views  # None 直接 raise ValueError，不做懒建
        plan, target_params = views.plan, views.get(target_layout)
    # 拒绝带 THD plan 的 CUDA graph 或捕捉 attn/mamba/full/full_iteration 的 graph（略）
    tp_cp_group = resolve_tp_cp_group(getattr(groups, "tp_cp", None), packed_seq_params, sequence_parallel=config.sequence_parallel, tp_group=groups.tp)
    converted = convert_cp_partition_mode(hidden_states, source_partition_mode=source, target_partition_mode=target_layout, cp_group=cp_group, tp_group=groups.tp, tp_cp_group=tp_cp_group, sequence_parallel=config.sequence_parallel, thd_plan=plan)
    reverse = CPPartitionModeConverter(target_layout, source, cp_group, groups.tp, tp_cp_group, config.sequence_parallel, plan)
    return converted, target_params, reverse
```

**代码前后衔接**：`prepare_module_cp_input` 先走完所有无操作快路径（`IdentityOp`、`source == target_layout`、`cp_size == 1`），再把不支持的训练边界全部显式拦下（cross-attention、inference、显式 mask/bias、缺失 `CPLayoutViews`、涉及 attention/mamba/full 的 CUDA graph；SBHD 仅允许 MLP-only graph）。最后返回一个 `CPPartitionModeConverter` 句柄 `reverse`，调用方必须在 BDA、残差写回和 MLP/MoE 之前调用 `reverse.restore_output`。

### 3.4 通信账（公式推导，未做 GPU 实测）

单次布局转换的 token-major 逻辑载荷（含本地保留块）等于本地 slice 元素数 `T/(CP*SP) * B * H` 乘 dtype 字节数。以 `T=131072, CP=8, SP=1, B=1, H=4096, BF16 (2 B)` 为例（仅计前向单向发送，不含反向镜像与带宽损耗）：

- 单次转换的逻辑载荷，实际远端字节取决于 split：`131072 / 8 * 4096 * 2 B = 128 MiB / rank`；
- 一个需要转换的全注意力层（前向进出各 1 次）：`256 MiB / rank`。

| 配置 | linear layout | attention layout | global layout | 转换次数（前向） |
| --- | --- | --- | --- | --- |
| headwise 默认 | `zigzag` | `zigzag` | `zigzag` | 0 次 |
| chunkwise 默认（非 `dsv4_hybrid`） | `contiguous` | `zigzag` | `contiguous` | 全注意力层 2 次，线性层 0 次 |
| chunkwise + attention 显式 `contiguous` | `contiguous` | `contiguous` | `contiguous` | 0 次，但另撞 `Attention` RoPE / `GPTModel` 禁令 |

---

## 四、核心机制三：三套 Conv1d 与状态后端的工程分野

决定 `conv1d` 实现方式的，不是算子偏好，而是当前 rank 究竟持有「完整序列 + 切片 head」还是「连续分片 + 全部 head」。在 Megatron-LM 里，这直接分化出**三套截然不同的 Conv1d 与状态后端**：

<details>
<summary>展开流程图 · 三套卷积后端</summary>

```mermaid
flowchart TD
    IN["输入张量进入 Conv1d 与状态核"]
    IN --> A["路径 A: headwise 参数切片"]
    IN --> B["路径 B: GDN / KDA chunkwise (委托 FLA)"]
    IN --> C["路径 C: GDP chunkwise (Megatron 自有)"]

    subgraph PA["A: 全序列本地, 零 halo 通信"]
        A1["get_parameter_local_cp 按 q/k/v section 与 CP 切权重"]
        A2["Mamba-2/GDP 在 head 可除前提下支持 cp_rank // group_repeat_count"]
        A3["非确定性走 FLA causal_conv1d; 确定性回退 F.conv1d"]
        A1 --> A2 --> A3
    end

    subgraph PB["B: 协议委托 (FLA 内部黑盒)"]
        B1["Megatron 只调 build_cp_context(cu_seqlens, group, conv1d_kernel_size)"]
        B2["把 cp_context 传给 FLA causal_conv1d 与 chunk_gated_delta_rule / chunk_kda"]
        B3["具体 halo 与 hm/dhm collective 顺序在 FLA 内部, 本仓库不可见"]
        B1 --> B2 --> B3
    end

    subgraph PC["C: 显式单跳 halo + 自有 FP32 仿射摘要"]
        C1["causal_conv1d_cp: 仅打包末尾 W-1 token"]
        C2["单跳 ring all_to_all (稀疏 input_splits/output_splits) + initial_state_mask + rank0 zero"]
        C3["LinearAttentionCPBackend: AG FP32 summary (FLA packed [delta_S|M] 或 cuDNN 双张量 coalescing)"]
        C1 --> C2 --> C3
    end

    A --> PA
    B --> PB
    C --> PC
```

</details>

### 4.1 MWE 四卡追踪：GDP `causal_conv1d_cp` 单跳环交换

以专题 MWE（`S=16, CP=4, W=3 -> state_len=2, local_T=4 >= state_len=2, B=1`，`global_seq_idx = [0,0,0,0, 0,0,0,0, 0,0,1,1, 1,1,1,1]` 为 `int32`、shape `(1, 16)` 且各卡复制一份）追踪 `_exchange_initial_states`：

![FLA 收齐四份再取前卡，GDP 稀疏环只收一份并清零回绕](../pics/megatron-lm/halo-ring.svg)

**图 14**　按列读接收者。左图含本地副本，右图用稀疏 split 的 all_to_all。若上一片的尾部跨文档，GDP 还要按 global_seq_idx 逐行过滤。图中只计卷积。 [高清 PNG](../pics/megatron-lm/halo-ring.png) · [源码依据](../pics/readme.md#fig-14)

| Rank | 本地 token & `local_seq_idx` | 发送 `tail`（末尾 2 token）与 `input_splits` | 接收 `previous_tail` 与 `output_splits` | `previous_seq_idx` 与 `initial_state_mask` | 最终入口状态 & 若省略会错的 token |
| --- | --- | --- | --- | --- | --- |
| `GPU 0` | `[A0..A3]`, `[0,0,0,0]` | `[A2,A3]` -> rank 1（`[0,2,0,0]`） | 来自 rank 3（`[0,0,0,2]`） | 不计算（`cp_rank == 0`） | `.clone().zero_()` 清零（保留 autograd 路径） |
| `GPU 1` | `[A4..A7]`, `[0,0,0,0]` | `[A6,A7]` -> rank 2（`[0,0,2,0]`） | `[A2,A3]` <- rank 0（`[2,0,0,0]`） | `[0,0] == 0` -> `[True, True]` | 保留 `[A2,A3]`；省略则 **`A4, A5` 错** |
| `GPU 2` | `[A8,A9,B0,B1]`, `[0,0,1,1]` | `[B0,B1]` -> rank 3（`[0,0,0,2]`） | `[A6,A7]` <- rank 1（`[0,2,0,0]`） | `[0,0] == 0` -> `[True, True]` | 保留 `[A6,A7]` 给 `A8,A9`；`B0` 由 `causal_conv1d_fn(seq_idx=local_seq_idx)` 重置；省略则 **`A8, A9` 错** |
| `GPU 3` | `[B2..B5]`, `[1,1,1,1]` | `[B4,B5]` -> rank 0（`[2,0,0,0]`） | `[B0,B1]` <- rank 2（`[0,0,2,0]`） | `[1,1] == 1` -> `[True, True]` | 保留 `[B0,B1]`；省略则 **`B2, B3` 错** |

再看一个紧挨着 MWE 的边界切换：若 `cu_seqlens = [0, 8, 16]`（文档边界恰好落在卡界上），`GPU 2` 的 `local_seq_idx` 变为 `[1,1,1,1]`，而 `previous_seq_idx = [0,0]`，此时 `initial_state_mask = [False, False]`，`masked_fill` 会在进 `causal_conv1d_fn` 前就把 `[A6, A7]` 整段归零，彻底挡住 `Doc A` 的尾巴污染 `B0, B1`。

在状态摘要侧，GDP 由 Megatron 自己的 `LinearAttentionCPBackend` 负责 FP32 且 contiguous 的 summary `all_gather`、以及按 `preceding_rank_start` / `following_rank_stop` 切片：

- **FLA summary backend**：每次 forward 只 `all_gather` 一个 packed summary `[delta_S | M]`，形状约 `[H_v, K, V+K]`（带 batch 时多一维）。以 `H_v=32, K=V=128, FP32` 示意（**公式推导，未做 GPU 实测**）：单卡 summary 为 `32 * 128 * 256 * 4 B = 4 MiB`；`CP=8` 时 `all_gather` 输出 `32 MiB`，按扩散模型单卡发送约 `(8-1) * 4 MiB = 28 MiB`（不含 checkpoint 与激活）。
- **cuDNN summary backend**：`all_gather` 两个状态阶张量（transition、state_update），`_all_gather_unpacked_summary` 用 `_coalescing_manager` 把两次通信放进同一个通信窗口。

### 4.2 `varlen` / `cu_seqlens`、内核派发、重算与 FP32 控制

**`varlen` 与 `SBHD` 约束**：

- **GDN**：packed THD 要求 `batch=1`、`cu_seqlens_q == cu_seqlens_kv`，优先用 `cu_seqlens_q_padded`。`_resolve_cu_seqlens` 对 headwise 传 `CP`，对 chunkwise 传 `1`，因此 **GDN 的 chunkwise shard 可以切穿单条文档**。SBHD 非 packed 时 chunkwise 要求 `micro_batch_size == 1`。
- **KDA**：packed THD 分支的两种模式**都把 `cp_size_runtime` 传给 `_resolve_cu_seqlens`**，因此 chunkwise KDA 仍要求每条文档长度被 CP 整除（与 GDN 存在可见差异，见第五节）。SBHD 非 packed 且 `batch > 1` 报错。
- **GDP**：chunkwise 不要求文档整除 CP，只要求全局 token 数整除 CP，并由 `global_seq_idx` 构造 rank-local `local_cu_seqlens` 与 `preceding_rank_start` / `following_rank_stop`；cuDNN chunkwise 要求 `batch_size == 1`，packed 时需要 `seq_idx` 与 HybridStack 预构造的 `PackedSequenceCPMetadata`。
- **`gdn_conv_pad_alignment`**：只允许 packed THD 且与 chunkwise CP（`cp_size > 1`）互斥，因为 padding 会改变后续 chunk 看到的卷积输入。

**内核派发**：所有 GDN 变体归一到 `GatedDeltaRuleInterface`（必选 `q/k/v/g`，各自追加 `beta` 或 `b/w`）：

| 组件 | 内核选择 | CP 下的核心限制 |
| --- | --- | --- |
| GDN | FLA `chunk_gated_delta_rule`（默认）/ torch / TE `TEGatedDeltaNetAttention` | chunkwise 仅 FLA 且非 fused；deterministic 仅 torch / TE（TE 要求 `nvidia-cudnn-frontend >= 1.33.0`，新版要求 `key_head_dim` 为 64 的倍数） |
| GDN2 | FLA `chunk_gdn2` / torch `torch_chunk_gdn2`，无 TE | headwise-only；deterministic 要求 torch |
| KDA | 仅 FLA `chunk_kda`（`use_gate_in_kernel=True`，可选 `safe_gate`/`lower_bound`） | chunkwise 传 `cp_context`，headwise 传 `None` |
| Mamba-2 | `mamba_ssm` fused SSD / cuDNN | 不支持 chunkwise；headwise 走 `MambaContextParallel` |
| GDP | cuDNN FE（默认）/ FLA；chunkwise 走 `FLAGatedDeltaProductCPBackend` / `CuDNNGatedDeltaProductCPBackend` | chunkwise 必须 `contiguous`，不支持 chunkwise 推理 |

**选择性重算与 `supports_two_stage_attention` 交互**（注意区分于 KDA 低秩门控开关 `two_stage_gates`）：

- GDN 家族的 `recompute_modules` 支持两个粒度：`gdn_norm_out`（重算归一化 + 门控 + A2A）与 `gdn`（把含 `out_proj` 的整个层前向包进 checkpoint）。**开启任一重算都会让 `supports_two_stage_attention` 返回 `False`**，因为两阶段路径无法与原子前向重算对齐。
- **KDA 只有原子前向**（`supports_two_stage_attention` 恒为 `False`），`recompute_gdn` 包住整个 `_forward_compute`（FP8/FP4 用 `te_checkpoint`，否则用 `tensor_parallel.checkpoint`）。
- GDP 提供更细的 `gdp_in_proj` 与 `gdp_qkv`；若开 fine-grained offload，还会在 `qkv_manager` 下卸载 VKQ。

**三层 FP32 数值控制**：

1. **门控参数与门控算术**：KDA 与 GDP 将 `A_log`、`dt_bias` 标记为 keep-in-FP32，KDA 的 gate 参数计算 dtype 设为 FP32；GDN 的 `g`/`beta` 以 FP32 交给内核；GDN2 仅 decay 前置项显式转 FP32，`b.sigmoid()`/`w.sigmoid()` 留在输入 dtype；GDP 的 `beta` 在 FP32 sigmoid 后 `.to(b.dtype)` 落回。
2. **归并**：GDP 的 merge kernel 与 cuDNN checkpoint 在 FP32 下做仿射复合；GDN/KDA 走 FLA 时 `hm`/`dhm` 也为 FP32。
3. **确定性与精度对齐**：deterministic 下 `l2norm` 切换为自带 FP32 前后向实现，且后向使用 FLA 保存的已舍入到输入 dtype 的输出。KDA 另提供 `kda_disable_fp8`，把投影强制回 BF16 以对齐 rollout checkpoint。

**状态形状与维序差异**：训练前向均传入 `initial_state=None, output_final_state=False`，不在层间持久返回最终状态。以 GDN 默认形状 `H_v=32, K=V=128, TP=1, CP=2` 为例（**公式推导，未做 GPU 实测**），headwise 单卡单序列 recurrent state 元素数为 `16 * 128 * 128 = 262,144`（BF16 约 `0.5 MiB`，FP32 约 `1 MiB`）。推理/缓存接口（CP=1，用于 headwise 训练时 head 数需再除 CP）暴露出**三类模块的状态维序并不统一**：

| 模块 | `conv_state` | `recurrent_state` |
| --- | --- | --- |
| Mamba-2 | `(conv_dim, d_conv)` | `(nheads_local_tp, headdim, d_state)` |
| GDN | `(conv_dim_local_tp, conv_kernel_dim)` | `(num_v_heads_local_tp, key_head_dim, value_head_dim)` |
| GDP | `(conv_dim, d_conv)` | `(nheads_local_tp, d_state, headdim)`（batch-invariant 时改为 `GDPCache` 大小） |

---

## 五、约束、Gotchas 与注释-实现差异

以下 19 条拒绝条件均来自固定上游 commit 的源码事实，覆盖配置层、构造层、运行层与 Bridge 集成层。

### 5.1 硬约束与常见报错（19 条）

1. **head 数整除是 headwise 硬门槛**：GDN 要求 `H_v` 是 `H_k` 的整数倍，headwise 时二者都要被 `TP * CP` 整除，运行层也要求 TP-local head 数为正且整除每个 runtime CP；因此 **`CP > H_k` 必然失败**。GDP / Mamba-2 的 `group_repeat_count` 仅在 head 整除 CP 之后才启用。想突破头数上限只能切 `chunkwise`。
2. **KDA 要求 head 数与 head 维双相等**：`validate_kda` 强制 `linear_num_key_heads == linear_num_value_heads` 且 `linear_key_head_dim == linear_value_head_dim`，且 TP 始终必须整除 head 数。
3. **模式互斥由各层自行拦截**：GDN2 在构造与运行两处拒绝 chunkwise；Mamba-2 在构造时拒绝 chunkwise；GDN chunkwise 要求 FLA 且非 fused；GDP chunkwise 仅接受 `contiguous`。
4. **chunkwise 不是单一开关**：GDN 还要求非 fused、非 CUDA graph、THD 或 SBHD `batch=1`、无 `gdn_conv_pad_alignment`；KDA 要求 `causal_conv1d` 可用、非 deterministic、无 padding alignment、SBHD 非 packed 时 `batch=1`；GDP 要求 cuDNN 时 `batch=1`、packed 时有 `seq_idx` 与预构造 metadata。
5. **布局转换入口约束硬**：THD 转换必须有 producer 预构造的 `CPLayoutViews`；带 THD plan 或捕捉 attn/mamba/full 的 CUDA graph 不支持转换；cross-attention、显式 mask/bias、inference 均不支持；非 `dsv4_hybrid` 时 contiguous attn 与 dynamic CP 互斥，混合布局 + SP + 奇 TP 报错。
6. **headwise 布局要求不对称**：`_GDNBase` 强制 `headwise -> zigzag`（KDA 运行层再查一次），而 GDP / Mamba-2 借 `sequence_is_contiguous` 同时接受 `contiguous` 与 `zigzag`。显式覆盖布局时须逐类核对。
7. **GDN 家族构造期强依赖 `HAVE_FLA`**：即便选 `gdn_kernel_backend="torch"` 或 `"transformer_engine"`，`_GDNBase.__init__` 开头仍检查 `HAVE_FLA`。
8. **TE 与 deterministic 存在版本门槛**：deterministic 只接受 `torch` 与 `transformer_engine`，后者要求 `nvidia-cudnn-frontend >= 1.33.0` 才有确定性 autotune，新版 frontend 还要求 `linear_key_head_dim` 为 64 的倍数。
9. **`cu_seqlens` 的 q/kv 边界必须严格相等**：GDN / GDN2 用 `assert torch.equal(cu_seqlens_q, cu_seqlens_kv)`，KDA 同样要求相等。
10. **推理路径 CP 支持面各异**：GDN dynamic inference 不支持 CP 且要求 `gdn_kernel_backend="fla"`；KDA 尚未实现推理；GDP chunkwise 不支持推理，static decode 要求 `cp=1`。
11. **recompute 会改变调度器看到的层类型**：GDN 开启 `gdn_norm_out` 或 `gdn` 会关闭 `supports_two_stage_attention`；KDA 始终为 `False`。
12. **`overlap_moe_expert_parallel_comm` 与混合布局 / chunkwise CP 互斥**：不支持 `compute_layout != global_layout`，也不支持 `linear_cp_mode='chunkwise'` 且 `CP > 1`。
13. **Bridge Qwen3.5 GB200 recipe 与 chunkwise 互斥**：recipe 固定 `context_parallel_size=8`、`gdn_kernel_backend="transformer_engine"`、`gdn_pre_gated_delta_rule_fusion=True` 并把序列长度对齐为 `16`（`2 * CP`）。在 Bridge pin `935fd60` 与 MCore 主线 `bc01d64` 上会撞上不同报错点（详见第六节 Q1）。
14. **Kimi K3 的 CP 禁令落在模型装配层，而非仅 KDA 层**：Bridge 的 `KimiK3Attention` 不复用 MCore `KimiDeltaAttention`，其 `kda()` 只传 `cu_seqlens`、无 `cp_context`。真正的拦截点在 `kimi_k3_stack_spec`（`KimiK3ModelConfig.hybrid_stack_spec` 默认值），在 stack 解析阶段直接拒绝 `context_parallel_size > 1` 或 `dynamic_context_parallel`，**作用于整个 Kimi K3 模型**。单层 `KimiK3Attention.__init__` 另有一处仅限 `is_kda` 的检查，MLA 分支虽保留 `cp_comm_type`，但被 stack 级禁令拦在门外。
15. **`linear_cp_mode` 仅在 `CP > 1` 时生效于运行层**：GDN / GDP 的运行层 chunkwise 检查都带 `cp_size > 1` 条件；`CP = 1` 时不报错也无 chunkwise 通信，但 `bc01d64` 的布局默认值仍解析为 `contiguous`。
16. **`GPTModel` 对 contiguous attention CP 与 MTP 更保守**：`Attention` 在 contiguous 下拒绝 rotary embeddings；`GPTModel` 在 `CP > 1` 时直接拒绝 contiguous attention CP，且 MTP 在 `CP > 1` 时要求 `global_cp_layout == attention_cp_layout`。混搭线性层与全注意力层时需走 `HybridModel` 并避开需 RoPE 的 contiguous attention。
17. **`gdn_pre_gated_delta_rule_fusion` 仅 GDN 实现**：KDA 直接抛 `NotImplementedError`；GDN 的 fused 路径与 deterministic 互斥，且在 chunkwise CP 下被禁止。
18. **输出侧 A2A 未必只有一次**：Mamba-2 与 GDP 开启 rmsnorm 时，会分别对 `y` 与 `z` 执行 hp->cp；GDN / KDA 的 `z` 已随输入打包切过，输出侧仅 1 次主 A2A。
19. **跨 SSM 类的状态维序不统一**：见第四节表格，复用 state buffer 时不能只按 head 数断言。

### 5.2 注释与实现的差异（3 处）与未确认点

- **GDN vs KDA 的 `cu_seqlens` 整除要求**：GDN 注释明确称 chunkwise shard 可以切穿文档，代码也给 `_resolve_cu_seqlens` 传 `cp_size=1`；但 KDA 在 packed THD 分支的两种模式下都传 `cp_size_runtime`，仍要求每条文档整除 CP。是否为 FLA KDA CP 上下文的额外必需约束，单靠本仓库无法确定。
- **Mamba-2 报错文本范围过窄**：Mamba-2 拒绝 chunkwise 时的报错信息称「只被 GatedDeltaProductMixer 支持」，但实际上 GDN 与 KDA 也实现了 chunkwise。
- **`gdn_conv_pad_alignment` 注释比实现更严**：配置注释写「only valid without chunkwise CP」，运行层实际只在 `chunkwise` 且 `cp_size > 1` 时才拒绝，因此 `chunkwise + CP=1 + padding alignment` 可以通过构造。

**未确认点**：FLA 内部 `cp_context` 的具体 collective 顺序与 split sizes 不在 Megatron-LM 仓库内；KDA chunkwise 逐文档整除是否为 FLA 内核硬需求；若移除 Bridge Kimi K3 的 stack 级禁令，MLA 配合自定义 AttnRes 路径能否跑通 CP，均保留为未确认。

---

## 六、三个反事实追问

### Q1：为什么不能在 Megatron-Bridge 的 Qwen3.5 recipe 上只改一行 `linear_cp_mode="chunkwise"`？

把这一行改下去，会沿着 **pin 版本 -> 后端 -> 融合算子 -> 对齐 -> MoE 调度 -> 布局/图模式** 一路撞墙（源码事实）：

1. **在 Bridge 自带子模块 pin `935fd60` 上**：`TransformerConfig` 不再从 `linear_cp_mode` 自动派生布局，配置层先要求显式设置 `linear_cp_layout="contiguous"`；即便补上，该 pin 的 GDN 根本没有 chunkwise CP 分支，只有 packed-sequence 断言。
2. **即便升级到主线基线 `bc01d64` 上**：该 recipe 预设了 `gdn_kernel_backend="transformer_engine"` 与 `gdn_pre_gated_delta_rule_fusion=True`。运行层立刻会因「chunkwise 仅允许 FLA」与「chunkwise 禁止 pre-GDR fusion」双双拒绝。
3. **继续往外拆链条**：如果开了 `gdn_conv_pad_alignment`，chunkwise（`CP > 1`）拒绝；如果开了 `overlap_moe_expert_parallel_comm`，`fine_grained_callables` 同时拒绝「计算布局 != 全局布局」和「chunkwise 且 `CP > 1`」；如果开启 CUDA graph 捕捉 attention/mamba/full 或带 THD views，层边界转换 `prepare_module_cp_input` 拒绝；若模型侧误落到 `GPTModel + MTP` 而非 `HybridModel`，`global_cp_layout != attention_cp_layout` 再次拒绝。

因此这份 `CP=8` 食谱是围绕 `headwise + TE + fusion + 2*CP=16 对齐` 整体编排的，绝不是改一个模式字段就能切换。

### Q2：为什么 GDP chunkwise 的 `causal_conv1d_cp` 能用单跳 `all_to_all`，而不像 FLA 那样封装 `cp_context`？依赖了哪些假设？

首先保持证据边界：FLA 的 `cp_context` 内部 collective 顺序不在本仓库可见，因此这里对比的是**接口层可见差异**，即 Megatron GDP 自己实现的显式单跳 ring `all_to_all`（稀疏 `input_splits/output_splits`）vs FLA 封装的 `build_cp_context` 黑盒。

GDP 之所以只需要**单跳**就能精确补齐 `conv1d` 历史，依赖了三个源码里显式校验的前置假设（源码事实）：

1. **连续因果分片（`contiguous`）**：只有按因果顺序排布，rank `r` 所需的全部左边界才一定在 rank `r-1` 的末尾（如果是 `zigzag`，邻居不再对应物理前驱）。
2. **`local_T >= W - 1`**：`causal_conv1d_cp` 显式检查 `x.shape[1] >= state_len`。若某张卡分到的 token 数少于卷积核宽减一，单跳不够，必须向更左侧多跳汇总。
3. **全局复制的 `int32` `global_seq_idx`（且 THD 时 `B=1`）**：因为每张卡本地都拿着完整 `(1, S)` 的 `global_seq_idx`，`previous_seq_idx == local_seq_idx[:, :1]` 可以在**零额外元数据通信**的前提下算出 `initial_state_mask`，把跨文档的脏 halo 当场清零。

代价也写在假设反面：一旦序列极短导致 `local_T < W - 1`、或者调用方未预先广播 `global_seq_idx`、或者处于 `zigzag` 布局，这套单跳设计就会直接抛 `ValueError`。

### Q3：当 `CP=8` 而模型只有 `H_k=4` 时，Mamba-2 / GDP 的 `group_repeat_count` 能不能绕过头数整除限制？

**不能。** Mamba-2 与 GDP 的 `group_repeat_count` 解决的是 `CP > groups`（B/C 或 K/Q 的 group 数少于 CP）的重复问题，而且源码里把**head 数整除 CP 放在 group 重复之前校验**。对于 `CP=8, H_k=4`，GDN / KDA / GDP 的 `headwise` 路径在构造层或运行层都会因为 `H_k % CP != 0` 直接失败。想跑 `CP > H_k`，唯一出口是切换到 `chunkwise`，让全部 TP-local head 留在本地、只切序列。

---

## 七、可迁移的分布式系统设计原则

1. **用廉价本地置换合并多次集合通信**（源自 GDN `a2a_cp_to_hp`）：面对 `in_proj` 打包多段语义的场景，通信前按段重排进 rank 桶，能用一次等长 `all_to_all` 取代 6 次独立集体启动，在延迟敏感的小消息或大 CP 规模下尤具价值（作者个人判断）。
2. **把物理布局契约放在层边界，并拒绝隐式懒建元数据**（源自 `prepare_module_cp_input`）：算子只声明自己需要的 `compute_layout`，混合堆栈在残差边界统一做可微 `all-to-all-v` 并强制返回反向句柄 `reverse`；THD `CPLayoutViews` 由 producer 一次性构建、缺失即报错，避免了层内偷偷通信或重复计算 split plan。
3. **显式区分「黑盒协议委托」与「自有抽象后端」**（源自 GDN/KDA vs GDP）：委托 FLA `cp_context` 降低了维护成本，却也放弃了内部 collective 的可见性与可控性；GDP 通过 `LinearAttentionCPBackend` 把局部算子与跨卡 summary 通信解耦，代价是需要自己维护 `causal_conv1d_cp`、`PackedSequenceCPMetadata` 与 coalescing 窗口。
4. **长链路配置框架的校验必须贴近最终消费层**（源自 Bridge pin `935fd60` 与 Kimi K3）：当默认值派生、延迟 `finalize()` 与子模块 gitlink 并存时，「单一模式开关」很容易制造错觉；把禁令与互斥条件写进真正决定执行路径的装配层与运行层（如 `kimi_k3_stack_spec` 与 `forward` 校验），比在顶层注释里提醒可靠得多。

---

## 附录：参考源码与核验口径

### 版本基线与 Fork 差异

本文所有主分析行号均固定在以下上游 commit；本地 fork 的 HEAD 仅在此之上新增分析文档，`git diff --name-status` 确认**源码文件零差异**：

- **Megatron-LM** 上游基线：`bc01d64b3d3ad453785da8afc1675cae72950b88`（本地 fork HEAD `fe7913a1a` 相对上游仅新增 `docs/analysis/kernelwiki-training-expansion-report.md`、`docs/analysis/megatron-precision-alignment-full-report.md`、`docs/analysis/megatron-precision-alignment-infrastructure.md`）。
- **Megatron-Bridge** 上游基线：`0ccde23a411049f90314d24d2ebb05a0b1cb753c`（本地 fork HEAD `6caa9ed50` 相对上游仅新增 `docs/analysis/PROJECT_DESIGN_PHILOSOPHY.md`、`docs/analysis/kernelwiki-training-expansion-report.md`、`docs/analysis/megatron-bridge-source-walkthrough.md`、`docs/analysis/parallelism-aware-conversion.md`）。
- **Bridge 子模块 gitlink 对照基线**：Bridge `0ccde23` 的 `3rdparty/Megatron-LM` 指向 `935fd60fc6234ab98c92437e20f91296e3be5e6a`（下方第五组单独列出全部 4 条对照链接）。

### 外部依赖与静态审计边界

- 未在 GPU 上执行训练、推理或微基准；文中通信量（`128 MiB`/`256 MiB`、`4 MiB`/`32 MiB`/`28 MiB`）与状态大小（`0.5 MiB`/`1 MiB`）均为给定形状与 dtype 下的公式推导值，假设与单位已在正文标注。
- **外部依赖边界**：`flash-linear-attention`（FLA，内部 `cp_context` collective 不可见，GDN/GDN2/KDA 构造期均检查 `HAVE_FLA`）、`causal-conv1d`、`nvidia-cudnn-frontend`（TE 确定性 autotune 要求 `>= 1.33.0`，新版要求 `linear_key_head_dim` 为 64 倍数）、`TransformerEngine`（`TEGatedDeltaNetAttention`）、`mamba_ssm`（Mamba-2 fused SSD）。
- **静态审计复现方式**：在对应仓库执行 `git diff --name-status <上游commit> HEAD` 确认源码无改动，再用 `nl -ba` / `grep -n` 对照以下固定 commit 链接核对行号。

### 全量固定 Commit 源码索引（215 条唯一链接）

#### 一、配置解析与并行布局边界（Megatron-LM @ `bc01d64`）

- `megatron/core/transformer/transformer_config.py`：[L548-L551](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L548-L551)、[L1433-L1434](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L1433-L1434)、[L1433-L1451](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L1433-L1451)、[L2153-L2208](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L2153-L2208)、[L2155-L2168](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L2155-L2168)、[L2169-L2177](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L2169-L2177)、[L2178-L2184](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L2178-L2184)、[L2187-L2194](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L2187-L2194)、[L2187-L2208](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L2187-L2208)、[L2195-L2208](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L2195-L2208)、[L2388-L2395](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L2388-L2395)、[L2540-L2542](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L2540-L2542)、[L2584-L2587](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L2584-L2587)、[L2649-L2663](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L2649-L2663)、[L4182-L4184](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L4182-L4184)
- `megatron/core/context_parallel/layout.py`：[L27-L41](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/layout.py#L27-L41)、[L71-L80](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/layout.py#L71-L80)、[L71-L100](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/layout.py#L71-L100)、[L83-L100](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/layout.py#L83-L100)、[L380-L392](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/layout.py#L380-L392)、[L380-L544](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/layout.py#L380-L544)、[L457-L487](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/layout.py#L457-L487)、[L547-L595](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/layout.py#L547-L595)、[L598-L671](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/layout.py#L598-L671)、[L647-L671](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/layout.py#L647-L671)
- `megatron/core/context_parallel/module.py`：[L133-L219](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/module.py#L133-L219)、[L133-L227](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/module.py#L133-L227)、[L155-L163](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/module.py#L155-L163)、[L164-L199](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/module.py#L164-L199)、[L174-L183](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/module.py#L174-L183)
- `megatron/core/transformer/transformer_layer.py`：[L747-L776](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_layer.py#L747-L776)、[L985-L993](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_layer.py#L985-L993)
- `megatron/core/transformer/attention.py`：[L1552-L1561](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/attention.py#L1552-L1561)
- `megatron/core/models/gpt/gpt_model.py`：[L176-L184](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/models/gpt/gpt_model.py#L176-L184)、[L187-L188](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/models/gpt/gpt_model.py#L187-L188)
- `megatron/core/models/hybrid/hybrid_block.py`：[L422-L435](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/models/hybrid/hybrid_block.py#L422-L435)
- `megatron/core/models/hybrid/fine_grained_callables.py`：[L132-L148](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/models/hybrid/fine_grained_callables.py#L132-L148)
- `megatron/core/tensor_parallel/layers.py`：[L794-L804](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/tensor_parallel/layers.py#L794-L804)
- `megatron/core/tensor_parallel/mappings.py`：[L600-L626](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/tensor_parallel/mappings.py#L600-L626)

#### 二、GDN / GDN2 / KDA 家族与 A2A 工具（Megatron-LM @ `bc01d64`）

- `megatron/core/ssm/gated_delta_net/common.py`：[L67-L92](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L67-L92)、[L127-L147](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L127-L147)、[L202-L202](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L202-L202)、[L202-L203](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L202-L203)、[L202-L303](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L202-L303)、[L242-L246](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L242-L246)、[L398-L403](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L398-L403)、[L426-L428](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L426-L428)、[L448-L458](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L448-L458)、[L518-L543](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L518-L543)、[L620-L622](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L620-L622)、[L673-L697](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L673-L697)、[L836-L851](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L836-L851)、[L857-L901](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L857-L901)、[L1035-L1082](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L1035-L1082)、[L1035-L1116](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L1035-L1116)、[L1061-L1066](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L1061-L1066)、[L1069-L1078](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L1069-L1078)、[L1085-L1116](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L1085-L1116)
- `megatron/core/ssm/gated_delta_net/gdn.py`：[L50-L76](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L50-L76)、[L94-L101](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L94-L101)、[L94-L167](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L94-L167)、[L102-L107](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L102-L107)、[L109-L123](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L109-L123)、[L135-L167](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L135-L167)、[L188-L193](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L188-L193)、[L243-L390](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L243-L390)、[L246-L247](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L246-L247)、[L249-L283](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L249-L283)、[L255-L264](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L255-L264)、[L272-L275](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L272-L275)、[L286-L292](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L286-L292)、[L286-L294](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L286-L294)、[L286-L300](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L286-L300)、[L286-L319](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L286-L319)、[L286-L341](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L286-L341)、[L291-L292](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L291-L292)、[L293-L294](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L293-L294)、[L295-L298](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L295-L298)、[L306-L317](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L306-L317)、[L383-L389](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L383-L389)、[L383-L390](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L383-L390)、[L437-L460](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L437-L460)、[L491-L496](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L491-L496)、[L615-L701](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L615-L701)、[L630-L644](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L630-L644)、[L630-L647](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L630-L647)、[L648-L672](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L648-L672)、[L663-L672](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L663-L672)、[L675-L691](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L675-L691)、[L723-L747](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L723-L747)
- `megatron/core/ssm/gated_delta_net/gdn2.py`：[L73-L76](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn2.py#L73-L76)、[L73-L95](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn2.py#L73-L95)、[L73-L130](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn2.py#L73-L130)、[L75-L76](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn2.py#L75-L76)、[L103-L119](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn2.py#L103-L119)、[L148-L176](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn2.py#L148-L176)、[L192-L195](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn2.py#L192-L195)、[L192-L339](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn2.py#L192-L339)、[L194-L195](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn2.py#L194-L195)、[L229-L232](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn2.py#L229-L232)
- `megatron/core/ssm/gated_delta_net/kda.py`：[L135-L151](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L135-L151)、[L153-L156](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L153-L156)、[L153-L200](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L153-L200)、[L202-L223](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L202-L223)、[L224-L226](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L224-L226)、[L296-L298](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L296-L298)、[L313-L326](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L313-L326)、[L313-L355](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L313-L355)、[L335-L340](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L335-L340)、[L342-L346](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L342-L346)、[L356-L369](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L356-L369)、[L374-L406](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L374-L406)、[L386-L406](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L386-L406)、[L410-L455](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L410-L455)、[L480-L522](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L480-L522)、[L480-L576](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L480-L576)、[L489-L497](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L489-L497)、[L524-L527](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L524-L527)、[L529-L533](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L529-L533)、[L529-L544](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L529-L544)、[L534-L544](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L534-L544)、[L540-L544](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L540-L544)、[L566-L576](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L566-L576)、[L646-L807](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L646-L807)、[L677-L697](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L677-L697)、[L719-L730](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L719-L730)、[L735-L744](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L735-L744)、[L749-L807](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L749-L807)、[L809-L826](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/kda.py#L809-L826)
- `megatron/core/ssm/kda_layer_config.py`：[L16-L18](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/kda_layer_config.py#L16-L18)、[L29-L82](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/kda_layer_config.py#L29-L82)、[L58-L75](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/kda_layer_config.py#L58-L75)、[L58-L82](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/kda_layer_config.py#L58-L82)、[L62-L70](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/kda_layer_config.py#L62-L70)
- `megatron/core/ssm/gdn_kernel_backend.py`：[L21-L34](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gdn_kernel_backend.py#L21-L34)、[L21-L101](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gdn_kernel_backend.py#L21-L101)、[L47-L101](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gdn_kernel_backend.py#L47-L101)
- `megatron/core/ssm/utils.py`：[L76-L116](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/utils.py#L76-L116)

#### 三、GDP / Mamba-2 与 Conv1d / 仿射摘要后端（Megatron-LM @ `bc01d64`）

- `megatron/core/ssm/gated_delta_product.py`：[L317-L342](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L317-L342)、[L317-L382](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L317-L382)、[L324-L326](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L324-L326)、[L324-L342](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L324-L342)、[L355-L368](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L355-L368)、[L457-L495](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L457-L495)、[L590-L594](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L590-L594)、[L590-L618](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L590-L618)、[L590-L795](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L590-L795)、[L651-L654](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L651-L654)、[L710-L715](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L710-L715)、[L711-L715](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L711-L715)、[L756-L866](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L756-L866)、[L786-L795](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L786-L795)、[L894-L968](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L894-L968)、[L944-L968](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L944-L968)、[L1171-L1204](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L1171-L1204)、[L1206-L1230](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L1206-L1230)、[L1246-L1249](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L1246-L1249)、[L1610-L1623](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_product.py#L1610-L1623)
- `megatron/core/ssm/gdp_context_parallel.py`：[L124-L146](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gdp_context_parallel.py#L124-L146)、[L124-L255](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gdp_context_parallel.py#L124-L255)、[L165-L201](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gdp_context_parallel.py#L165-L201)、[L165-L255](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gdp_context_parallel.py#L165-L255)、[L252-L265](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gdp_context_parallel.py#L252-L265)、[L267-L355](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gdp_context_parallel.py#L267-L355)、[L311-L355](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gdp_context_parallel.py#L311-L355)
- `megatron/core/ssm/causal_conv1d.py`：[L63-L100](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/causal_conv1d.py#L63-L100)、[L63-L177](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/causal_conv1d.py#L63-L177)、[L103-L177](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/causal_conv1d.py#L103-L177)
- `megatron/core/ssm/context_parallel/chunkwise.py`：[L84-L154](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/context_parallel/chunkwise.py#L84-L154)、[L198-L248](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/context_parallel/chunkwise.py#L198-L248)、[L198-L283](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/context_parallel/chunkwise.py#L198-L283)、[L251-L275](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/context_parallel/chunkwise.py#L251-L275)、[L278-L283](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/context_parallel/chunkwise.py#L278-L283)
- `megatron/core/ssm/context_parallel/gdp.py`：[L125-L261](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/context_parallel/gdp.py#L125-L261)、[L130-L192](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/context_parallel/gdp.py#L130-L192)、[L476-L533](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/context_parallel/gdp.py#L476-L533)
- `megatron/core/ssm/context_parallel/gdp_cudnn.py`：[L65-L192](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/context_parallel/gdp_cudnn.py#L65-L192)、[L73-L162](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/context_parallel/gdp_cudnn.py#L73-L162)、[L103-L119](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/context_parallel/gdp_cudnn.py#L103-L119)
- `megatron/core/ssm/context_parallel/gdp_common.py`：[L45-L103](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/context_parallel/gdp_common.py#L45-L103)、[L45-L157](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/context_parallel/gdp_common.py#L45-L157)
- `megatron/core/ssm/mamba_layer.py`：[L105-L108](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/mamba_layer.py#L105-L108)、[L297-L311](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/mamba_layer.py#L297-L311)
- `megatron/core/ssm/mamba_mixer.py`：[L438-L443](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/mamba_mixer.py#L438-L443)、[L1015-L1022](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/mamba_mixer.py#L1015-L1022)、[L1734-L1738](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/mamba_mixer.py#L1734-L1738)
- `megatron/core/ssm/mamba_context_parallel.py`：[L116-L146](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/mamba_context_parallel.py#L116-L146)、[L130-L146](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/mamba_context_parallel.py#L130-L146)、[L175-L244](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/mamba_context_parallel.py#L175-L244)、[L175-L321](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/mamba_context_parallel.py#L175-L321)、[L231-L244](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/mamba_context_parallel.py#L231-L244)、[L288-L321](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/mamba_context_parallel.py#L288-L321)、[L392-L466](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/mamba_context_parallel.py#L392-L466)

#### 四、Megatron-Bridge 透传、Qwen3.5 Recipe 与 Kimi K3（Bridge @ `0ccde23`）

- `src/megatron/bridge/models/transformer_config.py`：[L187-L205](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/transformer_config.py#L187-L205)、[L187-L303](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/transformer_config.py#L187-L303)、[L247-L263](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/transformer_config.py#L247-L263)、[L272-L303](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/transformer_config.py#L272-L303)
- `src/megatron/bridge/recipes/qwen/gb200/qwen35.py`：[L43-L70](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/recipes/qwen/gb200/qwen35.py#L43-L70)、[L43-L96](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/recipes/qwen/gb200/qwen35.py#L43-L96)、[L63-L64](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/recipes/qwen/gb200/qwen35.py#L63-L64)、[L90-L96](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/recipes/qwen/gb200/qwen35.py#L90-L96)
- `src/megatron/bridge/models/qwen/modeling_qwen35/hybrid.py`：[L68-L107](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/qwen/modeling_qwen35/hybrid.py#L68-L107)
- `src/megatron/bridge/models/kimi/kimi_k3_config.py`：[L91-L100](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/kimi/kimi_k3_config.py#L91-L100)、[L91-L128](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/kimi/kimi_k3_config.py#L91-L128)、[L99-L100](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/kimi/kimi_k3_config.py#L99-L100)、[L145-L150](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/kimi/kimi_k3_config.py#L145-L150)
- `src/megatron/bridge/models/kimi/kimi_k3_layers.py`：[L95-L132](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/kimi/kimi_k3_layers.py#L95-L132)、[L126-L128](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/kimi/kimi_k3_layers.py#L126-L128)、[L172-L221](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/kimi/kimi_k3_layers.py#L172-L221)、[L303-L340](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/kimi/kimi_k3_layers.py#L303-L340)
- `src/megatron/bridge/models/kimi/kimi_k3_ops.py`：[L39-L73](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/kimi/kimi_k3_ops.py#L39-L73)

#### 五、Bridge 子模块 Pin 对照链接（Megatron-LM @ `935fd60`）

- `megatron/core/transformer/transformer_config.py`：[L1382-L1389](https://github.com/NVIDIA/Megatron-LM/blob/935fd60fc6234ab98c92437e20f91296e3be5e6a/megatron/core/transformer/transformer_config.py#L1382-L1389)、[L1986-L2009](https://github.com/NVIDIA/Megatron-LM/blob/935fd60fc6234ab98c92437e20f91296e3be5e6a/megatron/core/transformer/transformer_config.py#L1986-L2009)、[L1988-L1989](https://github.com/NVIDIA/Megatron-LM/blob/935fd60fc6234ab98c92437e20f91296e3be5e6a/megatron/core/transformer/transformer_config.py#L1988-L1989)
- `megatron/core/ssm/gated_delta_net/gdn.py`：[L229-L231](https://github.com/NVIDIA/Megatron-LM/blob/935fd60fc6234ab98c92437e20f91296e3be5e6a/megatron/core/ssm/gated_delta_net/gdn.py#L229-L231)

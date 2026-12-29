# verl 的混合注意力 CP：同一把 Ulysses 开关如何同时驱动全注意力与 GDN 状态传递

[图解索引与读图约定](../pics/readme.md)

打开 verl 里 Qwen3.5 的 FSDP 补丁时，最容易让人愣住的工程反差是：配置文件里自始至终只有一个 `ulysses_sequence_parallel_size`，它给人的第一印象是经典的 DeepSpeed-Ulysses（序列维 all-to-all 换成 head 维）；但同一个 decoder block 堆栈里交替跑着两种截然不同的层，`full_attention` 确实在做 Ulysses head 分片，紧挨着它的 `linear_attention`（GDN）却死守着本地序列分片不动，一边在短卷积前借用相邻 rank 的尾部 token，一边通过 FLA 的 `cp_context` 把跨 rank 的递推状态摘要 all-gather 回来。

**verl 面临的独特工程困境在于：Qwen3.5 是全注意力与 GDN 交替堆叠的混合架构，FSDP 引擎却只维护一个序列并行组 `ulysses_parallel_group`。** 每一层的内部通信布局可以完全不同，但每一层吐出的 hidden state 必须原封不动回到同一份本地序列分片。本文基于静态源码事实，沿「朴素失败 → 架构分流 → 统一小样本逐步演练 → 边界与反事实追问」拆解这套混合 CP 实现；系列统一的最小工作样本（MWE）与单卡基础推导见主文 [线性注意力的 Context Parallelism](../readme.md)，KDA 算子与单卡原理见 [KDA 线性注意力：从 Delta Rule 快权重到 Kimi Linear 生产内核](../../../transformers/kda_linear_attention/deep-dive.md)，另一套实现与训练后端全景分别见 [AutoModel 篇](./automodel.md) 与 [同一个设计问题，五种工程答案](../../../rlhf/training-backend-landscape/readme.md)。

> **证据口径提示**：本文为静态源码审计，**未执行 GPU 实测或分布式测试**。涉及通信字节数与显存占用处均标明为**公式推导（未实测）**；涉及设计动机的推测标明为**合理推断**；工程取舍评价标明为**作者个人判断**。固定 commit 基线、本地工作树差异及全部源码行号链接统一收拢于文末附录。

---

## 一、同一个块里的两套 CP：为什么不能只靠一种并行语义

如果把 Qwen3.5 的 packed 序列直接切给多张卡、每张卡独立前向，两种层会同时算错：`full_attention` 看不到其他 rank 的 K/V，`linear_attention`（GDN）则同时丢失了短卷积 `conv1d` 左侧 `W-1` 个 token 的局部窗口和 GDN 递推的入口隐状态。

反过来，如果强迫 GDN 也去走 DeepSpeed-Ulysses 的「全序列 × 头分片」，虽然能消除跨 rank 历史依赖，却会立刻撞上 GDN 的头数整除约束与额外 activation all-to-all 通信账单。**源码事实**是：verl 的 FSDP 补丁在单层维度上做了分流，让两类层共享同一个 SP 进程组，却各自使用最贴合自己算子结构的 CP 算法：

<details>
<summary>展开流程图 · 同一个并行组中的两类层</summary>

```mermaid
flowchart TD
    IN["FSDP Engine 切片后输入: packed hidden [1, T/sp, H], 全局 cu_seqlens"] --> BLK["Qwen3.5 decoder layer (qwen3_5_decoder_layer_forward)"]
    BLK -->|"pop cu_seqlens, cu_seqlens_cpu 仅喂给 linear_attn"| DISP{"按 block_type 或 layer_type 分流"}

    DISP -->|"full_attention (不带 cu_seqlens)"| FA1["self_attn: QKV 投影 (序列分片 x 全头)"]
    FA1 --> FA2["Ulysses all-to-all (seq 与 head 互换, KV 按需 repeat_kv)"]
    FA2 --> FA3["flash_attn + all-gather position_ids ([3, 1, T/sp] 拼回 [3, 1, T])"]
    FA3 --> FA4["Output all-to-all 还原 [1, T/sp, H]"]

    DISP -->|"linear_attention / GDN"| TRIG{"隐式触发检查: cu_seqlens 非空 且 total_seq_len != seq_len?"}
    TRIG -->|"否: 视作完整单卡序列"| LOC["本地 conv1d + 本地 chunk_gated_delta_rule (无 CP 通信)"]
    TRIG -->|"是: 构造 cp_context (NOT 检查 use_ulysses_sp!)"| GDN1["in_proj_qkv 转置得 mixed_qkv [1, D_conv, T/sp]"]
    GDN1 --> GDN2["_ConvPrefixExchange: all_gather_into_tensor 取前 rank 尾 W-1 token 并清零无效前缀"]
    GDN2 --> GDN3["causal_conv1d_fn (带扩展 seq_idx) 后切掉前 W-1 位"]
    GDN3 --> GDN4["FLA chunk_gated_delta_rule(cp_context): all-gather FP32 hm [HV, K_h, V_h+K_h] 并链式 merge"]
    GDN4 --> GDN5["本地 gated RMSNorm (乘本地 z) + out_proj 输出 [1, T/sp, H]"]

    subgraph GRP["共享同一个全局 SP 组: ulysses_parallel_group (由 EngineEval/TrainModeCtx 注入)"]
        COMM["Ulysses 交换 Q/K/V/Out 与 position_ids; GDN 交换 conv tails 与 FP32 (S_ext, M)"]
    end
    FA2 <--> COMM
    FA3 <--> COMM
    GDN2 <--> COMM
    GDN4 <--> COMM

    FA4 --> OUT["统一回到本地分片 [1, T/sp, H] -> 引擎 Gather + unpad 还原 [1, T]"]
    GDN5 --> OUT
```

</details>

这张图里藏着三个非常关键的**源码事实**，读代码时很容易误判：

1. **CP 的触发开关是隐式的长度对比，而不是 `use_ulysses_sp`。** `qwen3_5_gated_delta_net_forward` 并不读取 `use_ulysses_sp`，只在 `cu_seqlens is not None` 且 `total_seq_len != seq_len` 时才构造 `cp_context`。这意味着只要调用方切了输入却漏传全局 `cu_seqlens`，GDN 会静默退化成本地序列计算，彻底跳过前缀和状态传递。
2. **`cu_seqlens` 只进入 GDN，不进入 `full_attention`。** `qwen3_5_decoder_layer_forward` 会从 `**kwargs` 里把 `cu_seqlens` 与 `cu_seqlens_cpu` pop 出来只传给 `linear_attn`；`full_attention` 分支走 HF 的 `self_attn`，靠 `position_ids` 识别变长文档边界，所以全局 flash attention 补丁必须额外 all-gather `position_ids`。
3. **门控张量 `z`、`g`、`beta` 从不跨 rank 通信。** `z` 只在递推结束后与本地 gated RMSNorm 相乘；`g` 与 `beta` 只在本地参与递推。真正跨 rank 的对象只有两个：卷积前的 `W-1` 个 token 前缀，以及经门控影响后的 FP32 状态汇总张量 `hm`（即 `(S_ext, M)`）。

### 模型支持矩阵与 GDN vs KDA 边界

从补丁覆盖范围看，**源码事实**划出的支持边界非常清晰：

| 模型或层 | `full_attention` 的 CP | GDN / 线性层的 CP | 进入补丁的条件 | 实际结论 |
| --- | --- | --- | --- | --- |
| Qwen3.5、Qwen3.5-text | 全局 flash attention 补丁内的 Ulysses | FLA `chunk_gated_delta_rule` + `cp_context` | `qwen3_5`、`qwen3_5_text` | 支持混合 CP |
| Qwen3.5-MoE、Qwen3.5-MoE-text | 同上 | 同上 | `qwen3_5_moe`、`qwen3_5_moe_text` | 支持混合 CP，MoE MLP 仍走本地路由 |
| Qwen3-Next | 通用 Ulysses 补丁可能覆盖其全注意力层 | 无 Qwen3.5 式的 packed/CP 补丁 | 无 `qwen3_next` 分支 | GDN 状态传递未接入 |
| Kimi Linear 等 KDA 模型 | 本基线的 FSDP 补丁无 KDA 分支 | 未接入 | 无 | 未接入 |
| 其他 HF causal LM | 通用 flash attention 补丁提供 Ulysses | 无线性注意力层 | 通用路径 | 仅有全注意力 Ulysses |

最容易被混淆的是「FLA 支持 KDA」和「verl 接入了 KDA」这两件事。**源码事实**是：在 FLA CP 文档中，GDN 的衰减门是 per-head 标量，CP pre-process 走 `USE_G`；KDA 的衰减门是 per-dimension 向量，需要预先生成 `kg`、`qg` 并走 `USE_GK`。verl 的 `qwen3_5.py` 只调用 `chunk_gated_delta_rule`，传入原始 `q`、`k`、`g`、`beta`，全文没有 `kda`、`chunk_kda`、`use_kda` 或预门控 `kg`/`qg` 分支。因此 verl 这条路径是纯 GDN 实现，不含 KDA。

同样要注意 Qwen3-Next：`apply_monkey_patch` 的分发列表里只有上述 4 个 Qwen3.5 名称，`qwen3_5.py` 里也没有 `qwen3_next` 分支；`npu_patch.py` 针对 `qwen3_next` 只替换 sparse MoE、RMSNorm、RoPE 与可选的 sync-before-state 逻辑，不注入 `cp_context`。虽然仓库里的 `run_qwen3_next_80b_a3b_fsdp.sh` 示例确实把 `SP_SIZE=8` 传给了 `ulysses_sequence_parallel_size`，但这只表明其全注意力层可能走通用 Ulysses，并不能证明 GDN 层的 CP 正确（作者未运行该脚本）。

---

## 二、入口链：补丁分派、进程组与最易踩错的配置名

在张量真正进入 decoder 之前，入口链完成了四件事：模型类级补丁安装、进程组构建、packed 序列补齐切片、以及启动校验。

### 两层分派与共享进程组

**源码事实**表明，补丁分派分为两层：

1. **模型级分派**：`FSDPEngine._build_module` 在加载 HF 模型后调用 `apply_monkey_patch`（传入 `use_remove_padding=self.use_remove_padding`、`ulysses_sp_size=self.ulysses_sequence_parallel_size` 与 fused kernel 选项）。`apply_monkey_patch` 依次执行 `validate_ulysses_heads`、拒绝 `use_remove_padding=False`、调用 `patch_vlm_model` 处理多模态混合 batch、命中 4 个 Qwen3.5 `model_type` 时调用 `patch_qwen3_5_linear_attention` 并在成功后给顶层模型打上 `_verl_accepts_packed_cu_seqlens` 标记、最后调用 `patch_flash_attention_for_ulysses` 替换全局 `_flash_attention_forward` 并处理 fused LM head。随后 `FSDPEngine._build_model_optimizer` 用 `supports_packed_cu_seqlens` 把该标记（辅以模型链与签名检查）读成 `self.pass_packed_cu_seqlens`。模型侧注册入口是 `FSDPEngineWithLMHead`（`model_type="language_model"`，`backend=["fsdp", "fsdp2"]`，`device=["cuda", "npu"]`）。
2. **层类型分派**：`FSDPEngine` 自己不认识 Qwen3.5，它只负责生成 packed 输入并把 `cu_seqlens` 透传下去；真正决定走 GDN 还是 full attention 的是 `qwen3_5_decoder_layer_forward`。

进程组方面，`_init_device_mesh` 先按 `fsdp_size` 建 FSDP mesh，再在 `ulysses_sequence_parallel_size > 1` 时建 `(dp_size, ulysses_sequence_parallel_size)` 的 2D mesh（维名 `dp` 与 `sp`），把 `sp` 组存为 `self.ulysses_parallel_group`。`EngineEvalModeCtx` 与 `EngineTrainModeCtx` 进入时调用 `set_ulysses_sequence_parallel_group`，退出时恢复原值；GDN 的 `_build_fla_cp_context` 直接调用 `get_ulysses_sequence_parallel_group()` 读取同一个全局组。因此 Ulysses 的 all-to-all 与 GDN 的 all-gather 必然落在同一批 rank 上，无法分开配置。

**配置项辨析（源码事实）**：

- `self.use_ulysses_sp` 是 `ulysses_sequence_parallel_size > 1` 的**运行时派生属性**，不是配置字段。真正的 FSDP 配置字段是 `FSDPEngineConfig.ulysses_sequence_parallel_size`（默认值为 `1`）。
- `McoreEngineConfig.sequence_parallel` 是 Megatron 的 TP sequence parallel 开关（默认 `True`，`TP=1` 时被强制关闭）。它在 FSDP 路径上完全不被读取，也不是 `use_ulysses_sp` 的开关。
- VeOmni 引擎另有一套 `ulysses_parallel_size`、`context_parallel_size` 以及类似 `chunk_gated_delta_rule_implementation` 的三个内核选择器；FSDP 没有这些字段，切勿跨引擎混用。

### 关键张量形状、通信点与启动校验

`T` 为全局 packed 长度，`T/sp` 为单卡本地长度：

| 阶段 / 张量 | 每 rank Shape | 方向与通信方式 | 频率 / 备注 |
| --- | --- | --- | --- |
| 本地 hidden | `[1, T/sp, H]` | 无通信（切片后进入 decoder） | 每层入口与出口 |
| `position_ids` all-gather | `[3, 1, T/sp]`（Qwen3.5 文本 mRoPE，5.24.1 需复核） | SP 组内 all-gather 成 `[3, 1, T]` | 每个 full attention 层 |
| Ulysses Q all-to-all | `[1, T/sp, n_heads, D]` | `seq` ↔ `head`，变成 `[1, T, n_heads/sp, D]` | 每个 full attention 层 |
| Ulysses K/V all-to-all | `[1, T/sp, n_kv_heads*max(sp//n_kv_heads,1), D]` | 先 `repeat_kv` 再 `seq` ↔ `head` | 每个 full attention 层 |
| Ulysses 输出 all-to-all | `[1, T, n_heads/sp, D]` | 还原为 `[1, T/sp, n_heads, D]` | 每个 full attention 层 |
| `mixed_qkv` / `z` / `g` / `beta` | `[1, D_conv, T/sp]` / `[1, T/sp, HV, V_h]` / `[1, T/sp, HV]` | 纯本地投影；`g=-exp(A_log)*softplus(a+dt_bias)`，`beta=sigmoid(b)` | 不跨 rank 通信 |
| 卷积前缀 forward / backward | `[1, D_conv, W-1]`（激活 dtype） | 全量 `all_gather_into_tensor`，分别取前/后相邻 rank | 每个 GDN 层 |
| FLA 状态 `hm` forward / backward | `[HV, K_h, V_h+K_h]`（FP32） | 全量 all-gather，分别按 `pre_num_ranks` / `post_num_ranks` 链式合并 | 每个 GDN 层 |
| FLA 初始状态 | `[N_local, HV, K_h, V_h]`（FP32） | 仅第一段本地序列可能接上一 rank | GDN 内部 |
| 引擎输出 gather | `[T/sp]`（log_probs / entropy 等） | 拼回 `[T]` 后 unpad | 每次 forward 结束 |

入口链会提前报错的硬校验汇总如下：

| 校验内容 | 触发阶段 | 关键细节 |
| --- | --- | --- |
| FSDP 强制要求 `use_remove_padding=True` | engine 初始化与 `apply_monkey_patch` | 两处均直接拒绝 `False` |
| `validate_ulysses_heads` 检查 `n_heads` 与 `n_kv_heads` 整除关系 | 模型构建 | 要求 `num_attention_heads % sp == 0`，且 `num_key_value_heads % sp == 0` 或 `sp % num_key_value_heads == 0`；**不检查 GDN 头数** |
| packed Qwen3.5 要求 `batch_size == 1` | 进入 GDN 且存在 `cu_seqlens` | 多样本靠 packed，不靠 batch 维 |
| `total_seq_len % sp == 0` 且 `seq_len == total_seq_len // sp` | 进入 GDN 且 `total_seq_len != seq_len` | 否则直接抛 `ValueError` |
| GDN kernel 必须接受 `cp_context` | 构造出 `cp_context` 后 | 用 `_call_accepts_kwarg` 检查，不接受则抛 `NotImplementedError` |
| packed GDN 禁用 cached forward | `cu_seqlens` 与 `cache_params` 共存 | 仅支持训练/无缓存前向 |

此外，`utils/ulysses.py` 里躺着一个 `validate_ulysses_config`（仅检查 `num_heads % ulysses_sequence_size`），但当前 FSDP 路径上没有任何调用方；真正的 KV head 重复规则位于 `models/ulysses.py` 的 `validate_ulysses_heads` 与 `_ulysses_flash_attention_forward`。

---

## 三、核心拆解：在统一 MWE 上追踪 `_ConvPrefixExchange` 与 `seq_idx`

GDN 的递推发生在短卷积之后。如果直接把本地分片丢进 depthwise `conv1d`（核宽 `W`），每张非零 rank 的第 0 到 `W-2` 个 token 会吃到卷积自带的左侧零填充，而不是上一 rank 末尾的真实 token。这个误差会立刻污染 `q/k/v`，再沿 FLA 递推放大到后续所有 token；**递推状态传递救不了卷积窗口的缺口，因为两者处于流水线的不同位置。**

verl 没有直接调用 FLA 的 Triton `causal_conv1d_cp`，而是选择自己包一层 `_ConvPrefixExchange` + `_prepend_cp_conv_prefix`，把上一 rank 的末尾 `W-1` 个 token **物理拼接到本地 `mixed_qkv` 的最前面**，再交给 CUDA 的 `causal_conv1d_fn` 一次算完，最后把前 `W-1` 位输出切片丢弃。

### 核心实现摘录

先看 `_prepend_cp_conv_prefix` 的**精简真实源码摘录**（完整逻辑来自 `qwen3_5.py`）：

```python
# 真实源码摘录：verl/workers/engine/fsdp/models/qwen3_5.py (L142-L157)
prefix_len = max(int(cp_context.conv1d_kernel_size or 0) - 1, 0)
if prefix_len == 0:
    return mixed_qkv, 0

if mixed_qkv.shape[-1] >= prefix_len:
    tails = mixed_qkv[..., -prefix_len:]
else:
    tails = F.pad(mixed_qkv, (prefix_len - mixed_qkv.shape[-1], 0))

prefix = _ConvPrefixExchange.apply(tails, cp_context.group)
valid_prefix_len = min(prefix_len, int(cp_context.pre_num_conv_tokens or 0))
if valid_prefix_len < prefix_len:
    prefix = prefix.clone()
    prefix[..., : prefix_len - valid_prefix_len] = 0
return torch.cat((prefix, mixed_qkv), dim=-1), prefix_len
```

这段代码的三个关键动作依次是：（1）如果 `W == 1` 直接短路返回，零通信；（2）取本地最后 `W-1` 个 token 作为 `tails`，若本地长度不足 `W-1` 则左侧补零；（3）拿到交换回来的 `prefix` 后，用 `valid_prefix_len = min(prefix_len, cp_context.pre_num_conv_tokens)` 把不属于第一段本地序列的历史位置清零，防止跨文档泄漏，最后执行 `torch.cat((prefix, mixed_qkv), dim=-1)`。

它调用的 `_ConvPrefixExchange` 是一个标准 `torch.autograd.Function`，**按已核验源码语义概括的核心伪代码如下**（非逐字粘贴）：

```python
# 伪代码示意：概括 _ConvPrefixExchange (qwen3_5.py L109-L121) 的前/反向接口语义
class _ConvPrefixExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tails, group):
        ctx.group = group
        # 底层调用 FLA all_gather_into_tensor，rank 0 返回全零，其余返回 gathered[rank - 1].clone()
        return conv_cp_send_recv_fwd(tails.contiguous(), group)

    @staticmethod
    def backward(ctx, grad_prefix):
        # 底层调用 FLA all_gather_into_tensor，末 rank 返回全零，其余返回 gathered[rank + 1]
        return conv_cp_send_recv_bwd(grad_prefix.contiguous(), ctx.group), None
```

前向里 `rank r` 借来 `rank r-1` 的尾巴；反向里 `causal_conv1d_fn` 对这段借来的前缀位置产生 `grad_prefix`，autograd 沿 `torch.cat` 切片把它送入 `_ConvPrefixExchange.backward`，后者通过 `conv_cp_send_recv_bwd` 传回 `rank r-1` 的 `tails` 参数位置，再经 `mixed_qkv[..., -prefix_len:]` 自动与 `rank r-1` 本地卷积自己的尾部梯度相加，不需要手写 `.add_`。被清零的无效前缀位置在前向和反向中贡献均为零，不会把下一 rank 的梯度误传回更早的文档。

### 统一 MWE 逐步演练：4 张 GPU 上的前缀拼接、`seq_idx` 隔离与梯度回传

套用系列统一 MWE：**`S = 16`**，两条 packed 文档 `Doc A = [A0..A9]`（长 10）与 `Doc B = [B0..B5]`（长 6），全局 `cu_seqlens = [0, 10, 16]`；**`CP = 4`**（contiguous 切分，每卡 4 个 token）；短卷积核宽 **`W = 3`**（`prefix_len = W - 1 = 2`）；GDN 头数 `H_k = 4, H_v = 8`。

![R2 拼接 A6 A7 后把 seq_idx 扩到六格，再裁回四格](../pics/verl/prefix.svg)

**图 12**　蓝框是前卡的副本，扩展段沿用首个局部段号。B0 的窗口只保留编号 1。反向时，前缀两格的梯度经反向集合通信归还 R1，对原尾部累加。 [高清 PNG](../pics/verl/prefix.png) · [源码依据](../pics/readme.md#fig-12)

<details>
<summary>展开流程图 · 四卡前缀与梯度</summary>

```mermaid
flowchart LR
    subgraph S1["Step 1: 本地 tails 抽取与全量 All-Gather"]
        T0["GPU 0: local [A0,A1,A2,A3], tails=[A2,A3]"]
        T1["GPU 1: local [A4,A5,A6,A7], tails=[A6,A7]"]
        T2["GPU 2: local [A8,A9,B0,B1], tails=[B0,B1]"]
        T3["GPU 3: local [B2,B3,B4,B5], tails=[B4,B5]"]
    end

    AG["conv_cp_send_recv_fwd (all_gather_into_tensor, 实为全量而非 P2P)"]

    subgraph S2["Step 2: 前缀拼接 + valid_prefix_len 掩码 + 本地 seq_idx 扩展"]
        P0["GPU 0: pre=0 -> [0,0 | A0,A1,A2,A3], seq_idx=[0,0 | 0,0,0,0]"]
        P1["GPU 1: pre=2 -> [A2,A3 | A4,A5,A6,A7], seq_idx=[0,0 | 0,0,0,0]"]
        P2["GPU 2 (跨文档卡!): pre=2 -> [A6,A7 | A8,A9,B0,B1], seq_idx=[0,0 | 0,0,1,1]"]
        P3["GPU 3: pre=2 -> [B0,B1 | B2,B3,B4,B5], seq_idx=[0,0 | 0,0,0,0]"]
    end

    subgraph S3["Step 3: CUDA causal_conv1d_fn + 切掉前 2 位 + 反向 grad_prefix 归还"]
        O0["GPU 0: 输出 [A0..A3]; 收 GPU 1 的 d([A2,A3]) 加回自身 A2,A3"]
        O1["GPU 1: 输出 [A4..A7]; 收 GPU 2 的 d([A6,A7]) 加回自身 A6,A7"]
        O2["GPU 2: 输出 [A8,A9,B0,B1] (B0 在 seq_idx=1 处归零隔离 A9!); 收 GPU 3 的 d([B0,B1])"]
        O3["GPU 3: 输出 [B2..B5]; 末 rank 反向收全零"]
    end

    T0 & T1 & T2 & T3 --> AG
    AG --> P0 & P1 & P2 & P3
    P0 --> O0
    P1 --> O1
    P2 --> O2
    P3 --> O3
```

</details>

下面这张 4-GPU 逐步快照表直接回答 MWE 的五个核心问题（每卡持有数据、执行算子、中间态与 shape 变化、输出结果、省略某步会导致哪个具体 token 出错）：

| 维度 / 阶段 | `GPU 0`（`[A0..A3]`） | `GPU 1`（`[A4..A7]`） | `GPU 2`（`[A8, A9, B0, B1]`，**跨文档边界卡**） | `GPU 3`（`[B2..B5]`） |
| --- | --- | --- | --- | --- |
| **本地 `cu_seqlens`**（经 FLA `get_cp_cu_seqlens` clamp 并平移） | `[0, 4]`（仅 `Doc A` 段 0） | `[0, 4]`（仅 `Doc A` 段 0） | **`[0, 2, 4]`**（段 0 为 `A8,A9`，段 1 为 `B0,B1`） | `[0, 4]`（仅 `Doc B` 段 0） |
| **`pre_num_conv_tokens` / `valid_prefix_len`** | `0` / `0`（`Doc A` 本地开头） | `4` / `2`（`4 - 0 >= 2`） | `8` / `2`（`8 - 0 >= 2`） | `2` / `2`（`12 - 10 = 2`，`Doc B` 起点在 GPU 2） |
| **Step 1：抽取 `tails`**（shape `[1, D_conv, 2]`） | `[A2, A3]` | `[A6, A7]` | `[B0, B1]`（**属于 `Doc B`**） | `[B4, B5]` |
| **Step 2：收 `prefix` + 清零 + `cat`**（shape `[1, D_conv, 6]`） | `[0, 0, A0, A1, A2, A3]`（rank 0 强制全零） | `[A2, A3, A4, A5, A6, A7]` | `[A6, A7, A8, A9, B0, B1]` | `[B0, B1, B2, B3, B4, B5]` |
| **Step 2：扩展 `seq_idx`**（长度 `2 + 4 = 6`） | `[0, 0, 0, 0, 0, 0]` | `[0, 0, 0, 0, 0, 0]` | **`[0, 0, 0, 0, 1, 1]`**（前缀继承段 0；`B0` 跳变为段 1） | `[0, 0, 0, 0, 0, 0]` |
| **Step 3：`causal_conv1d_fn` 后切片 `[..., -4:]`** | 丢弃前 2 位，得 `Out[A0..A3]`（`[1, D_conv, 4]`） | `A4` 看到 `[A2,A3,A4]`，`A5` 看到 `[A3,A4,A5]` | `A8` 看到 `[A6,A7,A8]`；**`B0` 因 `seq_idx` 从 `0` 变 `1` 重置窗口，绝不看到 `A8,A9`**；`B1` 只看 `[B0,B1]` | `B2` 看到 `[B0,B1,B2]`，`B3` 看到 `[B1,B2,B3]` |
| **Step 4：反向 `grad_prefix`**（shape `[1, D_conv, 2]`） | 从 `GPU 1` 收 `d([A2,A3])` 并经 autograd 加到 `A2,A3` | 从 `GPU 2` 收 `d([A6,A7])` 并加到 `A6,A7` | 从 `GPU 3` 收 `d([B0,B1])` 并加到 `B0,B1` | 末 rank 返回全零 |
| **省略前缀交换/隔离会算错的 token** | 无（全对） | `A4, A5`（缺 `A2, A3`） | 若无前缀：`A8, A9` 错；**若无 `seq_idx` 分段：`B0` 被 `A8, A9` 跨文档污染、`B1` 被 `A9` 污染** | `B2, B3`（缺 `B0, B1`）；若 `GPU 2` 错传或 `valid_prefix_len` 未清零则污染 `Doc B` |

这里再补一个非常精妙的边界验证：假设 `Doc A` 延长到 11 个 token（`[A0..A10]`），`Doc B` 不是从 `GPU 2` 的索引 10 开始，而是从 `GPU 2` 的最后一个位置（索引 11）开始，那么 `GPU 2` 的 `tails` 就是 `[A10, B0]`，而 `GPU 3` 的 `pre_num_conv_tokens` 只有 `12 - 11 = 1`，此时 `valid_prefix_len = min(2, 1) = 1`。`_prepend_cp_conv_prefix` 会执行 `prefix[..., :1] = 0`，只保留 `prefix` 最后 1 位（`B0`），把前 1 位（`A10`）强行清零！如果删掉这三行清零逻辑，`seq_idx` 会把 `A10` 和 `B0` 都标记成 `0`，`B1` 就会把 `A10` 当成自己的合法历史卷进去，错误极其隐蔽。

如果环境里没有 CUDA `causal_conv1d_fn`，verl 会退回 `_packed_causal_conv1d_fallback`：有 CP 前缀时先把本地 `cu_seqlens` 每个端点加 `prefix_len`、首项设回 `0`，使第一段长度覆盖前缀，再按段循环调用 PyTorch `self.conv1d` 并切掉前缀输出。两条路径对外保持相同的分段语义。

### 与 FLA 原生 `CausalConv1dFunctionCP` 的机制对比

![FLA 把历史右对齐写入首段的初态，verl 把历史接到时间轴左侧](../pics/shared/halo-storage.svg)

**图 32**　FLA 的初态第一维是局部段数。B 段虽与 A 同卡，三格仍全为零。verl 扩长的是卷积输入，位置从扩长后重新计数，注意两条路径 D 轴的位置。 [高清 PNG](../pics/shared/halo-storage.png) · [源码依据](../pics/readme.md#fig-32)

<details>
<summary>展开流程图 · 原生初态与拼接路径</summary>

```mermaid
flowchart LR
    subgraph VERL["verl 方案: Prefix-Prepend + Autograd 切片"]
        V1["tails [1, D_conv, W-1] 经 _ConvPrefixExchange all-gather"] --> V2["torch.cat 拼成 [1, D_conv, T/sp + W-1]"]
        V2 --> V3["CUDA causal_conv1d_fn + 扩展 seq_idx"]
        V3 --> V4["切片 [..., -T/sp:] 丢弃前缀输出"]
        V4 -.->|"反向: autograd 自动把 grad_prefix 送回 bwd all-gather 并累加至 tails"| V1
    end

    subgraph FLA["FLA 原生方案: CausalConv1dFunctionCP (Triton)"]
        F1["tails 作卷积 initial_state"] --> F2["Triton causal_conv1d_cp 原位消费 initial_state"]
        F2 --> F3["无需扩长输入张量, 无需构造扩展 seq_idx"]
        F3 -.->|"反向: 显式通信 d_initial_state 并用 dx.add_ 写回"| F1
    end
```

</details>

简言之：**源码事实**上，verl 选择把 `tails` 拼进输入张量，换取直接复用 HF 绑定的 CUDA `causal_conv1d_fn` 和 PyTorch 原生 autograd 图；代价是每次卷积多一份 `[1, D_conv, T/sp + W-1]` 的拼接缓冲、需要构造扩展 `seq_idx`，且在 `T_local < W-1` 时仍受单跳限制。

### 卷积之后的 FLA 状态核、精度控制与量化账

卷积切片完成后，`q/k/v` 与本地 `g`、`beta` 进入 `chunk_gated_delta_rule(..., cp_context=cp_context)`。在 GDN 侧，若 `num_v_heads // num_k_heads > 1`，先对 `q`/`k` 做 head repeat，再送入内核。FLA 的 CP 分支先在本地以零初始状态算出 FP32 汇总张量 `hm`（layout `[HV, K_h, V_h + K_h]`），组内 all-gather 后按 `pre_num_ranks` 把前面 rank 的 `M`、`S_ext` 链式合并成第一段本地序列的 `initial_state`（其余本地序列初值均为 0）；反向对称计算 `dhm`、all-gather 后按 `post_num_ranks` 链回 `dht`。FLA 还用 `compress_h0` / `expand_h0` 把多序列 `initial_state` 压成第一段，避免反向保存整份 `[N_local, HV, K_h, V_h]`。

**精度控制（源码事实）**共有四处：
1. GDN 衰减门用 `self.A_log.float()` 与 `a.float()` 计算 `g`，防止 fp16 下指数与 `softplus` 溢出；`beta = b.sigmoid()` 保持激活 dtype。
2. FLA 的 `hm`/`dhm` 与初始状态强制 FP32，避免链式复合时反复转 bf16 累积误差。
3. `_ConvPrefixExchange` 不做 dtype 转换，`tails`、`prefix`、`grad_prefix` 均为激活 dtype（FSDP 默认 `mixed_precision` 为 bf16 param、fp32 reduce、fp32 buffer，forward 跑在 autocast 下，故通常为 bf16）。
4. 卷积后端可回退到 Torch 循环，但 GDN 递推后端**硬性要求**接受 `cp_context`（否则抛 `NotImplementedError`）；只装 `causal_conv1d` 而退回 HF Torch GDN 实现无法运行 CP。

用 verl 分布式测试里的参数算一笔**公式推导量级账（按 shape × dtype 换算，未做 GPU 实测）**：测试配置为 `hidden_size=512`、`linear_num_key_heads=2`、`linear_num_value_heads=4`、`linear_key_head_dim=128`、`linear_value_head_dim=128`、`linear_conv_kernel_dim=4`。此时 `D_conv = 2*(2*128) + 4*128 = 1024`，`W-1 = 3`：
- 卷积 tails（bf16）：每 rank `1024 * 3 * 2 = 6 KiB`；`sp=8` 时 all-gather 输出为 `48 KiB`。
- FLA 状态汇总 `hm`（fp32）：每 rank `4 * 128 * (128 + 128) * 4 = 512 KiB`；`sp=8` 时 all-gather 输出为 `4 MiB`。
- 不含 NCCL 协议开销时，在这个配置里 `hm` 字节数约是卷积前缀的 **85 倍**。

---

## 四、两个容易被测试漏掉的边界：`padded_total` 独立段与 `< W-1` 静默截断

![单跳只送来零、t2、t3，t4 的正确前驱还需要 R0 的 t1](../pics/verl/short-shard.svg)

**图 13**　全组收集后只选择相邻的一片。若 tᵢ 取 i+1 且四个权重都为 1，t4 的和应为 14，实际按这段前缀只能算到 12。 [高清 PNG](../pics/verl/short-shard.png) · [源码依据](../pics/readme.md#fig-13)

<details>
<summary>展开流程图 · 补齐和短分片的例外</summary>

```mermaid
flowchart TD
    subgraph PAD["机制 A: pad_size 追加为独立 cu_seqlens 段 (保护真实文档尾部)"]
        P_IN["原始 MWE: Doc A (10) + Doc B (6), cu_seqlens = [0, 10, 16]"]
        P_EX["假设 pad_to_length / SP 对齐补 pad_size = 4 (共 20 token)"]
        P_CU["prepare_model_inputs: padded_total = 16 + 4 = 20 -> cu_seqlens = [0, 10, 16, 20]"]
        P_OK["GDN 视 [16, 20) 为独立序列 2: 绝不把 pad 卷进 Doc B, 也不混入 B5 的状态"]
        P_UN["_gather_and_unpad_packed: 输出 gather 回全局后剥离最后 4 个 pad token"]
        P_IN --> P_EX --> P_CU --> P_OK --> P_UN
    end

    subgraph SHORT["机制 B: 反事实短分片 (W=4 即 W-1=3, 但单卡仅 T_local=2 token)"]
        S_G0["GPU 0: [t0, t1] (长 2) -> tails 左侧补 1 个 0 得 [0, t0, t1]"]
        S_G1["GPU 1: [t2, t3] (长 2) -> tails 左侧补 1 个 0 得 [0, t2, t3]"]
        S_G2["GPU 2: [t4, t5] (长 2) -> 算 t4 真实需要 [t1, t2, t3]"]
        S_FAIL["单跳交换只拿到 GPU 1 的 tails [0, t2, t3]: t1 彻底丢失且被静默置 0!"]
        S_G0 -.->|"t1 无法跨 2 跳抵达 GPU 2"| S_G2
        S_G1 -->|"仅回看 1 个 rank"| S_FAIL
        S_G2 --> S_FAIL
    end
```

</details>

上面两张子图分别展示了一个「做得对的防御」和一个「隐藏的边界漏洞」（均基于**源码事实**推导）：

1. **`padded_total` 作为独立段追加。** `FSDPEngineWithLMHead.prepare_model_inputs` 先把 nested `input_ids` 摊平成 `[1, total]`，若启用 `pad_to_length` 先按 bucket 尾部补 `static_pad_size`，再在 `use_ulysses_sp` 下调 `ulysses_pad_and_slice_inputs` 补齐到 `sp` 的倍数再切成 `T/sp`（VLM 则先只补齐、等 embedding 后再切）。传给模型的全局 `cu_seqlens` 会显式计算 `padded_total = int(model_cu_seqlens[-1]) + pad_size` 并 `torch.cat` 成新的结尾端点。因此上图中 `pad` token 自己构成一段独立序列，不会污染最后一条真实文档 `Doc B`，最终在 `_gather_and_unpad_packed` 里被切掉。
2. **单跳前缀交换在 `T_local < W-1` 时静默丢历史。** `_prepend_cp_conv_prefix` 在本地 token 少于 `W-1` 时只做左补零，并且**只和相邻前驱 rank 交换一次**。当某条长序列横跨 3 张及以上 GPU 且 `T_local < W-1`（例如上图 `W=4, T_local=2`）时，`GPU 2` 的 `t4` 真实需要的 `t1` 躺在 `GPU 0` 上，一跳交换永远拿不到，代码既不报错也不链式回溯，而是用补来的 `0` 静默截断历史。verl 的测试在 `sp=2/4` 时本地长度为 `8`、`sp=8` 时为 `128`，且 `W=4`，因此**完全没有覆盖 `T_local < W-1` 这个边界**。作为对比，FLA 的状态通道靠 `pre_num_ranks` 支持跨多 rank 链式合并，没有这个单跳限制。

---

## 五、易踩坑的 Gotchas 与隐藏约束清单

按排查优先级汇总所有已核验的**源码事实**与陷阱（无 GPU 实测）：

| # | 陷阱 / 约束 | 实际行为与排查要点 |
| --- | --- | --- |
| 1 | `validate_ulysses_heads` **只管 full attention** | 检查 `num_attention_heads % sp == 0` 与 `num_key_value_heads` 整除/repeat 关系；GDN 的 `linear_num_key_heads`/`linear_num_value_heads` 不参与。测试只构造 `linear_attention` 单层（4 头、2 KV 头），绕过了该校验，不能证明完整模型在 `sp=8` 时可过。 |
| 2 | **`use_ulysses_sp` 不是配置项；`sequence_parallel` 不是 FSDP 开关** | 前者是 `ulysses_sequence_parallel_size > 1` 的运行时派生值；后者是 Megatron 的 TP SP 字段。改 FSDP SP 请改 `fsdp_config.ulysses_sequence_parallel_size`。`utils/ulysses.py` 的 `validate_ulysses_config` 未被调用。 |
| 3 | **packed 总长须整除 SP，且 `padded_total` 为独立段** | `total_seq_len % sp == 0` 且 `seq_len == total_seq_len // sp`，否则抛 `ValueError`；`pad` 段通过追加 `padded_total` 与真实序列隔离，gather 后由 `_gather_and_unpad_packed` 去除。 |
| 4 | **CP 触发条件是隐式长度不等** | GDN 仅检查 `cu_seqlens is not None and total_seq_len != seq_len`，不检查 `use_ulysses_sp`。单独复用补丁时若漏传全局 `cu_seqlens`，会静默跳过状态传递。 |
| 5 | **卷积前缀单跳限制（`T_local < W-1` 静默丢历史）** | 只回看一个相邻 rank，本地不足 `W-1` 时左补零截断，无报错。测试未覆盖此场景。 |
| 6 | **无效前缀必须清零** | `valid_prefix_len = min(W-1, pre_num_conv_tokens)`，其中 `pre_num_conv_tokens = rank_start - first_seq_global_start`；删掉清零会让第一段本地序列把前 rank 的其他文档 token 卷进去，且 `seq_idx` 无法分辨。 |
| 7 | **`send_recv_fwd`/`send_recv_bwd` 名为 P2P，实为全量 All-Gather** | 二者均调用 `all_gather_into_tensor`，再各自切片 `gathered[rank - 1]` / `gathered[rank + 1]`。峰值缓冲区随 `sp` 线性上涨；且所有 rank 必须同步调用，否则组内挂死。 |
| 8 | **Qwen3-Next 与 KDA 均未接入** | `apply_monkey_patch` 只识别 4 个 Qwen3.5 名称；`npu_patch.py` 的 `qwen3_next` 补丁无 `cp_context`；`run_qwen3_next_80b_a3b_fsdp.sh` 的 `SP_SIZE=8` 不代表 GDN CP 生效；全文无 `chunk_kda` / `use_kda` / `kg` / `qg`。 |
| 9 | **`_is_hub_kernel_fallback` 脆弱的闭包探测** | 该函数顺着 `__closure__`、`forward`、`__func__`、`__wrapped__` 搜索内部变量 `is_new_implementation`，供 `_call_accepts_kwarg` 判断是否跳过 packed `seq_idx`/`cu_seqlens`。verl 将 `transformers` 锁在 `5.24.1`；升级版本后若闭包结构变动，可能引发「把 `seq_idx` 传给不支持它的 fallback」或「误退回 Torch」的静默分派变化。 |
| 10 | **两处注释/定义与实际实现不一致** | （a）`transformer_impl.py` 注释写「只传 `input_ids` 和 `position_ids`」，紧接着代码就为 packed 模型追加了 `cu_seqlens`/`cu_seqlens_cpu`；（b）`qwen3_5.py` 定义了 `QWEN3_5_MODEL_TYPES` 却无人调用，模型类型列表实际在 `monkey_patch.py` 与 `patch_qwen3_5_linear_attention` 分支里重复硬编码，新增变体需同步改 3 处。 |

---

## 六、两个反事实追问

### 反事实 1：既然 verl 已经依赖 FLA（`0.5.2`），为什么不直接调用 FLA 的 Triton `causal_conv1d_cp`，而要用 `_ConvPrefixExchange` + CUDA `causal_conv1d_fn`？

从**源码事实**看，两者的边界非常清楚：verl 已经导入了 FLA 的 `conv_cp_send_recv_fwd` / `conv_cp_send_recv_bwd` 和 `get_cp_cu_seqlens`，却刻意没有调用 FLA 的 `CausalConv1dFunctionCP`，而是手写了 `_ConvPrefixExchange` + `_prepend_cp_conv_prefix` 去喂给 HF 实例绑定的 `self.causal_conv1d_fn`（CUDA kernel）或 `_packed_causal_conv1d_fallback`（Torch 回退）。

**合理推断**其动机在于减少内核绑定耦合与反向维护复杂度：HF 的 `Qwen3_5GatedDeltaNet` 在安装了 `causal_conv1d` 与 FLA 时默认已将 `self.causal_conv1d_fn` 绑定为 CUDA kernel，未安装时绑定 Torch 回退；把 `prefix` 拼到输入前面，可以无侵入地沿用 HF 的模块属性与 CUDA 内核，且反向直接交给 PyTorch autograd 的 `torch.cat` 切片完成，无需像 `CausalConv1dFunctionCP` 那样手动维护 `d_initial_state` 和 `dx.add_`。

但它为此多付出了三笔明确代价：
1. **额外显存与拷贝**：每次卷积前需执行 `torch.cat((prefix, mixed_qkv), dim=-1)`，生成一份长度 `T/sp + W-1` 的新张量（`valid_prefix_len < prefix_len` 时还要先 `prefix.clone()`）；卷积后需切片丢弃前 `W-1` 位。
2. **额外的控制与元数据结构**：必须额外构造扩展版 `seq_idx`（或 fallback 下修改本地 `cu_seqlens`），并依赖脆弱的 `_is_hub_kernel_fallback` 闭包探测来防止向不支持 `seq_idx` 的 fallback 传参。
3. **通信量级并未省下**：底层依然复用 FLA 的 `conv_cp_send_recv_fwd`/`bwd`，所以仍然执行全量 `all_gather_into_tensor`（按 `sp` 线性占用缓冲），而且依然存在单跳 `T_local < W-1` 截断。

**作者个人判断**：当 `T/sp` 远大于 `W-1`（例如测试中 `128` 对 `3`）且 CUDA `causal_conv1d_fn` 已在生产环境验证稳定时，这套包装是用极小的 `W-1` 拼接成本换工程解耦，是非常务实的胶水设计；但随着 FLA 自身内核成熟、以及 `transformers` 跨版本升级风险增大，长期继续维护 `_is_hub_kernel_fallback` 闭包探测的性价比会越来越低。

### 反事实 2：如果某张 GPU 分到的极短 packed 分片少于 `W-1` 个本地 token，单跳前缀交换会发生什么静默错误？

把 `W = 4`（`prefix_len = 3`）、`T_local = 2` 代入 `_prepend_cp_conv_prefix` 的源码逻辑即可逐步看到失效过程：
1. 每张卡的 `mixed_qkv.shape[-1] == 2 < 3`，因此触发 `else` 分支 `F.pad(mixed_qkv, (1, 0))`，把自己的 `tails` 左侧补了一个 `0`。
2. `GPU 2` 通过 `_ConvPrefixExchange` 从 `GPU 1` 收到的 `prefix` 内容是 `[0, t2, t3]`，而不是真实全序列里 `t4` 前面的 3 个 token `[t1, t2, t3]`。
3. 更致命的是 `valid_prefix_len` 掩码**抓不住这个错误**：因为 `rank_start - first_seq_global_start >= 3`，`valid_prefix_len` 会被算成 `3`，代码以为收到的 3 个槽位全部有效，直接把那个被伪造出来的 `0` 喂进了 `causal_conv1d_fn` 的窗口。
4. 整个过程**不触发任何 assert 或异常**，最终静默算出错误的 `q/k/v` 并污染整条后续递推链；而在反向里，`0` 位置的梯度虽然不污染 `GPU 1`，但 `GPU 0` 上真正的 `t1` 永远收不到来自 `GPU 2` 的 `d(t4)` 梯度。

回到 W=3 的正常长度，沿相反方向算一次梯度，检查前缀梯度该加在哪里。

![A6 的本地与跨卡梯度是 2 和 1，A7 则是 1 和 2](../pics/shared/halo-gradient.svg)

**图 31**　每个蓝框给对应输入贡献 1。R2 把 [1,2] 送回 R1，和 R1 已有的 [2,1] 相加。只看卷积，未加激活函数。FLA 用全组收集，pith-train 用邻居通信。 [高清 PNG](../pics/shared/halo-gradient.png) · [源码依据](../pics/readme.md#fig-31)

为什么 FLA 的递推状态通道不会踩同样的坑？因为 FLA 的 `chunk_delta_h` 使用 `pre_num_ranks` 与 `post_num_ranks` 把多个连续 rank 的 FP32 汇总 `hm`（与 `dhm`）在组内 all-gather 后**链式复合**，即便中间某张卡只有 1 个 token，信息依然能从 `GPU 0` 跨越 `GPU 1` 传递到 `GPU 2`。这恰恰暴露了混合拼接方案里的不对称性：递推状态做的是全局多跳结合律合并，短卷积前缀做的却只是单跳邻居拷贝。

---

## 七、可迁移的分布式系统设计原则

1. **按算子语义拆解混合模型 CP，但尽量共享进程组与边界契约。** 全注意力与线性注意力不需要强行统一通信算法，但只要所有层入口出口都锚定在同一份 `[1, T/sp, H]` 布局和同一个 `ulysses_parallel_group` 上，外层 FSDP 引擎就可以对模型内部差异保持无感知。
2. **用数据契约显式表达语义，慎用隐式长度推断与跨版本闭包探测。** 像 `total_seq_len != seq_len` 这种隐式 CP 触发条件、以及靠 `__closure__` 探测 `is_new_implementation` 的做法，在单仓库集成时能跑通，但极易在独立复用或上游库小版本升级时制造静默错误。
3. **跨文档边界的隔离必须在输入端和掩码端成对闭环。** `padded_total` 追加独立段、`seq_idx` 分段重置、`valid_prefix_len` 清零无效前缀，这三件事共同保证了「不把 pad 卷进真实文档、不把上一文档尾巴漏进下一文档」。少任何一环，错位都是无声的。
4. **不要相信通信函数的命名，要看集合原语的真实复杂度。** 叫 `send_recv_fwd`/`send_recv_bwd`，底层却可能是 `all_gather_into_tensor`：这意味着显存随 `sp` 线性膨胀，并且任何条件分支跳过调用都会立刻引发死锁。

---

## 附录：参考源码与核验口径

### 版本基线、依赖差异与验证边界

- **verl 固定基线**：`volcengine/verl` commit `8fcf000b375835c3e759da8135e1cad11de7f29e`。核验时本地工作树 HEAD 为 `42580b2d4cc129fedc461b55c74ff7461d67838d`；两者之间 37 个差异路径仅为新增 `.claude/`、`.codex/`、修改 `.gitignore` 及将 `CLAUDE.md` 由符号链接改为文本文件，`verl/` 目录下无差异，行号完全对齐。工作树另有未跟踪文件 `.claude/settings.local.json`，未作修改。
- **FLA 固定基线**：`fla-org/flash-linear-attention` tag `v0.5.2`，commit `9c8e42e762fce087c27b673af4922795d9edb85e`（verl 依赖版本）。核验时本地 FLA 工作树 HEAD 处于 `0.6.0` 开发线（含额外总长度校验与 `use_tf32x3_affine_chain` 字段），本文所有 FLA 行号均严格对齐 `v0.5.2`（`9c8e42e...`）。
- **transformers 依赖差异**：verl 的 `pyproject.toml` 将 `transformers` 锁在 `5.24.1`；核验时本地安装为 `5.3.0`。本文仅借助本地版本确认 Qwen3.5 的 GDN 类名与 FLA/HF 绑定机制，未将 `5.3.0` 行号充作 `5.24.1` 事实。Qwen3.5 在 `5.24.1` 下是否仍走 `_flash_attention_forward` 与被替换的 `causal_conv1d_fn` hub kernel 路径，以及 text mRoPE `position_ids` 形状，仍需拿到 `5.24.1` 源码或跑一次分布式验证最终确认。
- **测试与实测边界**：本文未执行 GPU 实测，也未运行 `tests/special_distributed/test_qwen35_linear_attention_ulysses_sp.py`。该测试仅构造 `layer_types=["linear_attention"]` 单层，不覆盖完整 Qwen3.5 模型、full attention 的 Ulysses 路径、`T_local < W-1` 短分片以及 Qwen3-Next。`run_qwen3_next_80b_a3b_fsdp.sh` 示例在真实集群上的行为未经验证。文中所有字节数与倍率均为按 shape × dtype 的公式推导，不含 NCCL 协议开销。

### 固定 Commit 源码链接汇总（按模块分组）

#### 1. verl：`qwen3_5.py`（GDN 补丁、前缀交换、CP 校验与层分派）

- Hub kernel fallback 探测与 kwarg 检查：[qwen3_5.py L45-L67](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L45-L67)、[L70-L75](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L70-L75)
- `_ConvPrefixExchange`、FLA CP context 与 `_prepend_cp_conv_prefix`：[L109-L157](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L109-L157)、[L117-L121](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L117-L121)、[L124-L139](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L124-L139)、[L147-L152](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L147-L152)、[L153-L156](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L153-L156)
- `seq_idx` 扩展、conv fallback 与 `_packed_chunk_gated_delta_rule`：[L166-L175](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L166-L175)、[L178-L187](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L178-L187)、[L190-L224](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L190-L224)、[L203-L207](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L203-L207)
- `qwen3_5_gated_delta_net_forward` 主路径与精度/校验：[L227-L389](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L227-L389)、[L235-L236](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L235-L236)、[L240-L251](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L240-L251)、[L257-L271](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L257-L271)、[L258-L259](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L258-L259)、[L260-L268](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L260-L268)、[L269-L271](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L269-L271)、[L278-L285](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L278-L285)、[L318-L318](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L318-L318)、[L319-L331](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L319-L331)、[L350-L351](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L350-L351)、[L352-L354](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L352-L354)、[L356-L367](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L356-L367)、[L383-L386](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L383-L386)
- `qwen3_5_decoder_layer_forward`、`QWEN3_5_MODEL_TYPES` 与补丁入口：[L392-L457](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L392-L457)、[L401-L418](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L401-L418)、[L407-L427](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L407-L427)、[L441-L441](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L441-L441)、[L441-L456](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L441-L456)、[L446-L451](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L446-L451)

#### 2. verl：`monkey_patch.py`、`models/ulysses.py`、`utils/ulysses.py` 与 `npu_patch.py`

- `monkey_patch.py`（补丁编排、packed 支持探测、4 个 Qwen3.5 名称）：[L52-L107](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/monkey_patch.py#L52-L107)、[L52-L73](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/monkey_patch.py#L52-L73)、[L92-L107](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/monkey_patch.py#L92-L107)、[L93-L94](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/monkey_patch.py#L93-L94)、[L99-L103](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/monkey_patch.py#L99-L103)、[L99-L99](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/monkey_patch.py#L99-L99)
- `models/ulysses.py`（full attention Ulysses、head 校验、KV 重复与 `position_ids` all-gather）：[L32-L137](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/ulysses.py#L32-L137)、[L44-L51](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/ulysses.py#L44-L51)、[L99-L116](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/ulysses.py#L99-L116)、[L102-L104](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/ulysses.py#L102-L104)
- `utils/ulysses.py`（SP 组读写、集合通信、未调用的 `validate_ulysses_config`）：[L31-L167](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/utils/ulysses.py#L31-L167)、[L249-L336](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/utils/ulysses.py#L249-L336)、[L339-L343](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/utils/ulysses.py#L339-L343)
- `npu_patch.py`（`qwen3_next` 补丁边界，无 `cp_context`）：[L405-L426](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/npu_patch.py#L405-L426)、[L518-L524](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/npu_patch.py#L518-L524)

#### 3. verl：`transformer_impl.py`、配置、示例与测试

- `transformer_impl.py`（FSDP 初始化、SP mesh、混合精度、上下文、`prepare_model_inputs`、`padded_total`、gather 与注释差异）：[L158-L160](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L158-L160)、[L248-L265](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L248-L265)、[L265-L265](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L265-L265)、[L341-L347](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L341-L347)、[L408-L418](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L408-L418)、[L561-L561](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L561-L561)、[L641-L650](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L641-L650)、[L1092-L1101](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L1092-L1101)、[L1118-L1127](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L1118-L1127)、[L1133-L1134](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L1133-L1134)、[L1135-L1287](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L1135-L1287)、[L1185-L1186](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L1185-L1186)、[L1200-L1208](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L1200-L1208)、[L1213-L1244](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L1213-L1244)、[L1251-L1268](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L1251-L1268)、[L1257-L1268](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L1257-L1268)、[L1402-L1409](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L1402-L1409)、[L1429-L1471](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L1429-L1471)、[L1439-L1449](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/transformer_impl.py#L1439-L1449)
- 配置项与依赖锁定：[engine.py L220](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/config/engine.py#L220-L220)、[L260-L262](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/config/engine.py#L260-L262)、[L309-L321](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/config/engine.py#L309-L321)、[L438-L453](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/config/engine.py#L438-L453)、[L466-L467](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/config/engine.py#L466-L467)、[L500-L502](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/config/engine.py#L500-L502)、[fsdp.yaml L47-L48](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/trainer/config/engine/fsdp.yaml#L47-L48)、[pyproject.toml L100-L102](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/pyproject.toml#L100-L102)
- Qwen3-Next 示例与 Qwen3.5 单层分布式测试：[run_qwen3_next_80b_a3b_fsdp.sh L46](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/examples/grpo_trainer/run_qwen3_next_80b_a3b_fsdp.sh#L46-L46)、[L99](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/examples/grpo_trainer/run_qwen3_next_80b_a3b_fsdp.sh#L99-L99)、[test_qwen35_linear_attention_ulysses_sp.py L42-L67](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/tests/special_distributed/test_qwen35_linear_attention_ulysses_sp.py#L42-L67)、[L42-L68](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/tests/special_distributed/test_qwen35_linear_attention_ulysses_sp.py#L42-L68)、[L87-L110](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/tests/special_distributed/test_qwen35_linear_attention_ulysses_sp.py#L87-L110)、[L113-L195](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/tests/special_distributed/test_qwen35_linear_attention_ulysses_sp.py#L113-L195)、[L168-L195](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/tests/special_distributed/test_qwen35_linear_attention_ulysses_sp.py#L168-L195)

#### 4. FLA `v0.5.2`（`9c8e42e762fce087c27b673af4922795d9edb85e`）

- CP 文档与 GDN/KDA 差异：[fla/ops/cp/README.md L112-L164](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/README.md#L112-L164)、[L142-L164](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/README.md#L142-L164)、[L154-L164](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/README.md#L154-L164)、[L379-L390](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/README.md#L379-L390)
- `context.py`（本地 `cu_seqlens`、`pre_num_conv_tokens`、`pre/post_num_ranks`）：[L60-L172](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/context.py#L60-L172)、[L80-L114](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/context.py#L80-L114)、[L119-L125](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/context.py#L119-L125)、[L120-L125](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/context.py#L120-L125)
- `comm.py`（实为 `all_gather_into_tensor`）：[L19-L169](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/comm.py#L19-L169)、[L64-L99](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/comm.py#L64-L99)、[L86-L86](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/comm.py#L86-L86)、[L102-L137](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/comm.py#L102-L137)、[L124-L124](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/comm.py#L124-L124)
- `chunk_delta_h.py`、`chunk.py` 与 FLA 原生卷积 CP 算子：[chunk_delta_h.py L739-L740](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/chunk_delta_h.py#L739-L740)、[L747-L935](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/chunk_delta_h.py#L747-L935)、[L777-L781](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/chunk_delta_h.py#L777-L781)、[L777-L828](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/chunk_delta_h.py#L777-L828)、[L808-L827](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/chunk_delta_h.py#L808-L827)、[L864-L920](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/chunk_delta_h.py#L864-L920)、[L923-L935](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/chunk_delta_h.py#L923-L935)、[chunk.py L538-L588](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/gated_delta_rule/chunk.py#L538-L588)、[fla/modules/conv/cp/ops.py L15-L118](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/modules/conv/cp/ops.py#L15-L118)

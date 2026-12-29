# Flash Linear Attention 的 Context Parallel：仿射摘要、算子级接入与静默回退

[图解索引与读图约定](../pics/readme.md)

把一条线性注意力序列切到多张 GPU 上，训练框架通常掌握着进程组、数据打包与层间调度，而算子库 Flash Linear Attention（FLA）只看得见眼前的张量与一段局部的 `cu_seqlens`。这给 FLA 带来了一个和 torchtitan、Megatron-LM 截然不同的工程难题：**如何在不接管模型网格、不改写 `nn.Module` 层接口的前提下，让 chunkwise 递推状态、短卷积历史与 token shift 都能跨卡精确缝合？**

本文聚焦 FLA 仓库的独立 CP 实现（仓库将其称为 Context Parallel of Linear Attention，Moonshot 内部称为 KCP；不涉及 Moonshot 内部版本）。全专题共享的最小工作样本（MWE）与两条 CP 主路线总览见 [../readme.md](../readme.md)；单卡 chunkwise 仿射推导见 [KDA 线性注意力 deep-dive](../../../transformers/kda_linear_attention/deep-dive.md)；训练框架如何封装与调用 CP 可对照 [torchtitan](./torchtitan.md)、[Megatron-LM](./megatron-lm.md) 以及 [训练后端横向调研](../../../rlhf/training-backend-landscape/readme.md)。

全文按一次静态源码审计展开，**未运行 GPU 实测**；所有字节数均为带明确假设的公式推导，不是实测吞吐、时延或峰值显存。文中严格区分四类陈述：**源码事实**、**公式推导**、**合理推断**与**作者个人判断**；固定 commit 基线与完整行号索引统一收拢在文末附录。

---

## 一、朴素切分为何断裂，以及 FLA 的支持边界

沿用本专题统一的 MWE：总长 `S = 16` 的 packed 序列拼接两条文档，`Doc A = [A0..A9]`（长 10）与 `Doc B = [B0..B5]`（长 6），全局边界 `cu_seqlens = [0, 10, 16]`；`CP = 4` 做连续等长切分（每卡 4 个 token）；短卷积核宽 `W = 3`（左侧 halo `W - 1 = 2`）。头部配置上，GDN 取 `H_k = 4, H_v = 8`（GVA 比例 `2:1`），KDA 取 `H = 4`。

如果四张卡各自独立运行局部 `causal_conv1d` 与 `chunk_*`，`GPU 0` 唯一全对；`GPU 1` 的 `A4, A5` 会算错卷积、`A4..A7` 会丢失 `S(A0..A3)`；跨文档的 `GPU 2` 最棘手，它的 `A8, A9` 缺少 `[A6, A7]` 与 `S(A0..A7)`，而 `B0` 必须把卷积历史和递推初态同时归零，绝不能继承 `A9`；`GPU 3` 的 `B2, B3` 会算错卷积、`B2..B5` 会丢失 `S(B0..B1)`。

在单卡推导里，每个 chunk 对入口状态 $S_{[t]} \in \mathbb{R}^{K\times V}$ 的更新是一个仿射变换：块内 delta 修正被 WY/UT transform 吸收后，$S_{[t+1]} = M_t S_{[t]} + S_{\text{ext}, t}$。这个式子把跨卡同步的目标压缩成了一个很干净的问题：**每张卡只要把整段本地序列压成一份仿射摘要 $(S_{\text{ext}}, M)$，再与前面的 rank 复合，就能在不搬运全量 `q/k/v` 的前提下算出自己真正的初始状态。**

从**源码事实**看，FLA 把这套能力严格落在算子层。支持矩阵如下：

| 算子族 | 入口符号 | CP 形态 | 主要限制与断言 |
| --- | --- | --- | --- |
| GDN | `chunk_gated_delta_rule`（别名 `chunk_gdn`） | 状态链前向、反向，可训练 | `initial_state` 必须为 `None`，`output_final_state` 必须为 `False`；`chunk_size` 为 `16/32/64` |
| KDA | `chunk_kda` | 状态链前向、反向，可训练 | 同样关闭外部状态 I/O；`chunk_size` 为 `32/64`；`K <= 256`，GVA 要求 `HV % H == 0` |
| DPLR | `chunk_dplr_delta_rule` | 状态链前向、反向，可训练 | 状态 I/O 关闭；CP 摘要走 `bg` 分支；TileLang 后端条件性支持 |
| RWKV-7 | `chunk_rwkv7` | 参数换名后薄封装复用 DPLR 的 CP 路径 | 同样关闭外部状态 I/O；layer 层仍调用普通 `token_shift` |
| precond KDA / GDN | `chunk_precond_kda`、`chunk_precond_gated_delta_rule` | 显式拒绝 | 传入 `cp_context` 时直接抛 `NotImplementedError` |
| FlashQLA | GDN 的 `flash_qla` backend | 拒绝跨卡 CP | verifier 检测到 `cp_context is not None` 即返回 `False` |
| FlashKDA | KDA 的 `flash_kda` backend | 拒绝 CP | 仅无梯度推理路径受理；检测到 `cp_context` 直接拒绝 |
| intracard CP | `chunk_gated_delta_rule_fwd_h` 的单卡分段 backend | 非分布式 CP | 仅在 `FLA_INTRACARD_CP` 开启、`torch.inference_mode()` 且 varlen 下启用 |

表中「关闭外部状态 I/O」是入口硬断言，不是口头约定：GDN、KDA、DPLR 都会检查 `initial_state is None` 与 `output_final_state is False`，因为本 rank 的初态和跨卡终态必须由内部通信重建，不允许调用方从外部注入或取出。

另一条容易误判的边界是：**当前版本的 CP 没有接进 layer 与 model。** `GatedDeltaNet`、`KDA`、`RWKV-7` 的 layer 类依然在调用普通的 `token_shift`、`causal_conv1d` 和 `chunk_*`，没有暴露 `cp_context` 形参。因此工程上「启用 FLA 的 CP」意味着调用方必须自己切分张量、构造 `FLACPContext`，并把同一个 context 分别传给前面的 conv/token shift 与后面的 chunk。

---

## 二、`FLACPContext`：4 卡最小样本的元数据与跨文档切分

既然 layer 不接管并行切分，配置 CP 就收缩为两步：把全局 `cu_seqlens` 转成 rank-local 的 `FLACPContext`，再由调用方沿 token 维把 `q/k/v/g/beta` 等张量切成等长片段。

`FLACPContext` 是一个纯 dataclass，字段定义如下（**源码事实**）：

| 字段 | 类型 / 默认值 | 语义 |
| --- | --- | --- |
| `group` | `ProcessGroup \| None` | CP 进程组；`None` 表示未启用 CP |
| `cu_seqlens` | `Tensor \| None` | rank-local 的 `cu_seqlens`（源码实际为 `int32`，见后文文档冲突） |
| `cu_seqlens_cpu` | `Tensor \| None` | 同一份局部元数据的 CPU 副本，供 host 侧索引 |
| `is_last_rank` | `bool \| None` | 当前 rank 是否为其最后一条局部序列的结束 rank |
| `pre_num_ranks` | `int \| None` | 当前 rank 第一条局部序列需要向前复合多少个 rank |
| `is_first_rank` | `bool \| None` | 当前 rank 是否为其第一条局部序列的起始 rank |
| `post_num_ranks` | `int \| None` | 当前 rank 最后一条局部序列还会向后影响多少个 rank |
| `conv1d_kernel_size` | `int \| None` | 短卷积核宽 `W`，仅 conv CP 路径使用 |
| `pre_num_conv_tokens` | `int \| None` | 当前 rank 第一条局部序列在本 rank 起点之前已有的 token 数 |
| `use_tf32x3_affine_chain` | `bool = False` | 是否将仿射链的 FP32 `tl.dot` 切换到 `"tf32x3"` |

`num_seqs` 返回 `len(cu_seqlens) - 1`，`is_cp_enabled` 仅判断 `group is not None`。`copy_for_backward()` 会复制上述字段并 `clone` 两个 `cu_seqlens` 张量，注释标注「useful when PP_SIZE > 1」，但**当前 CP 调用链内没有任何调用点**，因此只能记为预留接口，不能当作已验证的流水线并行兼容性证据。

构造入口 `build_cp_context` 内部调用了被 `@tensor_cache` 装饰的 `get_cp_cu_seqlens`。以下是精简后的真实源码节选（反映连续切分与前置校验逻辑）：

```python
# 精简自 get_cp_cu_seqlens（实际源码含 CPU 转换与 searchsorted 交集裁剪）
total_tokens = cu_seqlens_cpu[-1].item()
if total_tokens < world_size:
    raise ValueError(...)
if total_tokens % world_size != 0:
    raise ValueError(...)
part_len = total_tokens // world_size
rank_start = part_len * rank
rank_end = rank_start + part_len
```

切分之后，代码在 CPU 上用 `searchsorted` 找出与 `[rank_start, rank_end)` 相交的全局序列，把端点 clamp 到该区间并减去 `rank_start`，再经过 `unique_consecutive` 去重，显式转成 `torch.int32` 异步拷到设备。这带来三条硬约束：

1. 只支持**连续等长**切分，不存在 zigzag、stripe 或按文档均衡；
2. 要求 `total_tokens >= world_size` 且 `total_tokens % world_size == 0`，不要求单文档长度或 rank 边界与 `chunk_size` 对齐（每个 rank 从自己的起点重新分 chunk）；
3. 因为 `cp_context.cu_seqlens` 必然非空，GDN/KDA/DPLR 入口会用它覆盖调用方传入的 `cu_seqlens`，随后强制走 `B == 1` 的 varlen packed 校验。

注意一个关键的**源码事实**与文档冲突：FLA 内部 CP README 称 `FLACPContext.cu_seqlens` 在 GPU 上是 `int64`，但 `get_cp_cu_seqlens` 实际将其显式转成 `torch.int32`；下游若直接检查 `dtype` 应以 `int32` 为准。

另外，`get_cp_cu_seqlens` 挂着 `@tensor_cache`：该装饰器维护一个有界队列（默认长度 `FLA_TENSOR_CACHE_SIZE = 4`，可通过 `FLA_DISABLE_TENSOR_CACHE=1` 旁路），**命中条件是参数的 Python 对象身份 `is` 完全一致，而不是张量内容相等**。这也是为什么下游框架（例如同目录 [automodel](./automodel.md) 中的部分路径）会在流水线或重算路径上显式执行 `cu_seqlens.clone()` 以强制触发冷启动。

把共享 MWE（`S = 16`, `Doc A = [A0..A9]`, `Doc B = [B0..B5]`, `cu_seqlens = [0, 10, 16]`, `CP = 4`, `W = 3`）代入 `get_cp_cu_seqlens`，四张卡的元数据切分与卷积 halo 流转如下：

![全局 10 在 R2 变成局部 2，得到边界 0、2、4](../pics/flash-linear-attention/local-cu.svg)

**图 09**　位置标在格缝上。四张卡的片首分别已有 0、4、8、2 个同文档前驱 token。取 min(已有数量, W−1) 才是卷积要读的长度。 [高清 PNG](../pics/flash-linear-attention/local-cu.png) · [源码依据](../pics/readme.md#fig-09)

<details>
<summary>展开流程图 · 四卡完整元数据</summary>

```mermaid
flowchart LR
    subgraph G0["GPU 0: rank 0, [0, 4)"]
        T0["Tokens: A0, A1, A2, A3"]
        M0["local cu: [0, 4] (N=1) | pre_conv=0 | first=T, last=F"]
    end
    subgraph G1["GPU 1: rank 1, [4, 8)"]
        T1["Tokens: A4, A5, A6, A7"]
        M1["local cu: [0, 4] (N=1) | pre_conv=4 | first=F, last=F"]
    end
    subgraph G2["GPU 2: rank 2, [8, 12) 跨文档"]
        T2["Tokens: A8, A9 | B0, B1"]
        M2["local cu: [0, 2, 4] (N=2) | pre_conv=8 | first=F, last=F"]
    end
    subgraph G3["GPU 3: rank 3, [12, 16)"]
        T3["Tokens: B2, B3, B4, B5"]
        M3["local cu: [0, 4] (N=1) | pre_conv=2 | first=F, last=T"]
    end
    G0 -->|"conv tail [A2, A3] -> valid_len=2 (仅填 A4,A5)"| G1
    G1 -->|"conv tail [A6, A7] -> valid_len=2 (仅填 A8,A9; B0 归零)"| G2
    G2 -->|"conv tail [B0, B1] -> valid_len=2 (仅填 B2,B3)"| G3
```

</details>

对照上面的结构，用 MWE 的 5 个具体问题把四张卡的快照摊开：

| 字段 / 问题 | `GPU 0` (`rank=0`) | `GPU 1` (`rank=1`) | `GPU 2` (`rank=2`, 跨文档) | `GPU 3` (`rank=3`) |
| --- | --- | --- | --- | --- |
| 1. 持有 token 与 `rank_start..end` | `[A0..A3]`, `[0, 4)` | `[A4..A7]`, `[4, 8)` | `[A8, A9, B0, B1]`, `[8, 12)` | `[B2..B5]`, `[12, 16)` |
| 局部 `cu_seqlens` (`int32`) | `[0, 4]` (`N_local=1`) | `[0, 4]` (`N_local=1`) | `[0, 2, 4]` (`N_local=2`) | `[0, 4]` (`N_local=1`) |
| `pre_num_conv_tokens` | `0` | `4` | `8` | `2` |
| `pre_num_ranks` / `is_first_rank` | `0` / `True` | `1` / `False` | `2` / `False` | `1` / `False` |
| `post_num_ranks` / `is_last_rank` | `2` / `False` | `1` / `False` | `1` / `False` | `0` / `True` |
| 2. 卷积执行动作 | 仍发送 `[A2, A3]` 参与 AG；丢弃接收值，`initial_state=None` | 收 `[A2, A3]`，填 `initial_state[0, :, -2:]`；发 `[A6, A7]` | 收 `[A6, A7]`，只填 `initial_state[0, :, -2:]`，`initial_state[1]` 全零；发 `[B0, B1]` | 收 `[B0, B1]`，填 `initial_state[0, :, -2:]`；发 `[B4, B5]` |
| 3. `initial_state` 形状 | `None` | `[1, D, 3]` | `[2, D, 3]`（仅索引 `0` 非零） | `[1, D, 3]` |
| 4. 输出正确区间 | `A0..A3` | `A4..A7` | `A8, A9`（接 Doc A），`B0, B1`（新文档归零） | `B2..B5`（接 Doc B） |
| 5. 若漏掉该卡同步会坏的 token | 若不发 `[A2, A3]`：`GPU 1` 的 `A4, A5` 算错 | 若不填 halo：`A4, A5` 错；若不发：`GPU 2` 的 `A8, A9` 错 | 若未按 `cu=[0,2,4]` 重置：`B0, B1` 被 `A9` 污染；若漏发：`GPU 3` 的 `B2, B3` 错 | 若不填 halo：`B2, B3` 算错 |

`GPU 2` 与 `GPU 3` 的组合正好展示了 `pre_num_conv_tokens` 的价值：在 `W = 3` 时，`GPU 3` 的 `valid_len = min(W - 1, pre_num_conv_tokens) = min(2, 2) = 2`；假如把卷积核换成 `W = 4`（需 3 个左 halo），`GPU 2` 发出的末尾 3 个 token 是 `[A9, B0, B1]`，此时 `GPU 3` 正是靠 `valid_len = min(3, 2) = 2` 把属于 `Doc A` 的 `A9` 挡在门外，只截取 `[B0, B1]`。

顺便记下 `first/last` 的准确含义：**它们是相对于当前 rank 的局部第一/最后一条序列而言的，不是全局 rank 0 或 `world_size - 1`。** 如果某个 rank 恰好装下完整序列，它完全可以同时满足 `is_first_rank=True` 与 `is_last_rank=True`。

---

## 三、KCP 仿射摘要：用 `[HV, K, V+K]` 把递推变成可并行复合的链

只交换零初态结束状态 $S_{\text{ext}}$ 是走不通的。假如 `GPU 1` 不知道 `GPU 0` 传过来的 $S_{\text{in}}$，它算完本地 chunk 后只能给出 $S_{\text{ext}}$，却没有办法把 $S_{\text{in}}$ 乘过自己内部所有的衰减与 delta 更新矩阵再加进来；如果等 `GPU 0` 算完再串行传给 `GPU 1`，CP 就退化回单卡串行。

FLA 的解法是把每个 rank 对状态的整段作用压成**单个 FP32 仿射摘要张量 `hm`**，形状为 `[HV, K, V + K]`：前 `V` 列存放零初态输出 $S_{\text{ext}}$，后 `K` 列存放复合转移矩阵 $M$。面对未知初态 $S_{\text{in}}$，它的真实输出永远满足：

$$
S_{\text{out}} = M S_{\text{in}} + S_{\text{ext}}.
$$

以下是**源码事实**中所有与摘要、状态和反向相关的张量契约：

| 张量 | 形状 | dtype | 说明 |
| --- | --- | --- | --- |
| `hm` | `[HV, K, V + K]` | FP32 | 单 rank 前向仿射摘要：`hm[:, :, :V]` 为 $S_{\text{ext}}$，`hm[:, :, V:]` 为 $M$ |
| `ag_hm` | `[P, HV, K, V + K]` | FP32 | `all_gather_into_tensor` 输出，`P` 为 CP 进程组大小 |
| `initial_state` | `[N_local, HV, K, V]` 或 `[N_local, HV, V, K]` | FP32 | 内部重建的初态，仅索引 `0`（第一条局部序列）可能非零 |
| 反向保存初态 | `[1, HV, K, V]`（`state_v_first` 时 `[1, HV, V, K]`） | FP32 | 由 `compress_h0` 压缩，**只保留第一条局部序列** |
| `dhm` / `dht` | `dhm` 同 `hm`；`dht` 同 `initial_state` | FP32 | 反向梯度摘要与重建终态梯度，仅 `dht[-1]` 可能非零 |

![FLA 横拼 H 和 M，Attention Gym 按转置约定竖拼](../pics/shared/summary-axes.svg)

**图 10**　从上图 H 的右上角 3 追到下图第三行第一列。这里只把同一组系数换一个数学约定，并未在框架之间复制缓冲区。FLA 的 state_v_first 不改变 hm 的轴序。 [高清 PNG](../pics/shared/summary-axes.png) · [源码依据](../pics/readme.md#fig-10)

一个极容易踩的布局陷阱：`state_v_first` 只翻转状态张量（`initial_state`、`dht` 以及主状态核里的 `h`）的 `K/V` 排列；**`hm` 和 `ag_hm` 永远保持 `[HV, K, V + K]` 布局不变**，由 `merge_fwd_bwd_kernel` 在读入后按需转置。

三个算子族在摘要公式上只有微小但关键的差异：

- **GDN / KDA**：`pre_process_fwd_kernel_merged` 未收到 `v` 时令 `v = u`，块内递推 `u - w @ h`；转移矩阵连乘使用减号，$M \leftarrow (\operatorname{Diag}(\gamma^C) - K^\top W) M$。区别在于 GDN 传原始 `k, g`（`USE_G` 标量门），KDA 传已乘衰减的 `kg, gk`（`USE_GK` 逐维门）。
- **DPLR / RWKV-7**：显式传入原始 `v` 和 `u` 与 `bg`，块内算 `v2 = w @ h + u`，转移矩阵走 `USE_BG` 加号分支，$M \leftarrow (\operatorname{Diag}(\gamma^C) + B_g^\top W) M$。

前向与反向是一对镜像。特别要注意 **varlen 多文档场景的切片规则**：因为 packed 文档之间不传状态，跨 rank 向后延续的链只能出自本 rank 的**最后一条局部序列**，所以前向 pre-process 只读取 `cu_seqlens[-2:]`；跨 rank 向前传回梯度的链只能出自本 rank 的**第一条局部序列**，所以反向 pre-process 只读取 `cu_seqlens[:2]`。下面这张双流图把前向与反向完整对齐：

![R2 前向发 B0、B1 摘要而反向发 A8、A9 梯度摘要](../pics/flash-linear-attention/two-directions.svg)

**图 11**　上半的 0 是参与集合通信的零缓冲。下半只有 h0[0] 接入 A 的前驱，dht[−1] 接入 B 的后继。R0 → R1 是在 R2 本地读全组摘要的顺序。 [高清 PNG](../pics/flash-linear-attention/two-directions.png) · [源码依据](../pics/readme.md#fig-11)

<details>
<summary>展开流程图 · 前向和反向的内核顺序</summary>

```mermaid
flowchart TD
    subgraph FWD["前向 KCP 状态链 (FORWARD=True)"]
        F1["rank r 局部 gate/cumsum 与 WY 表示"]
        F2["pre_process_fwd_kernel_merged: 仅摘要 cu_seqlens[-2:] (is_last_rank 跳过并置 0)"]
        F3["all_gather_into_tensor(group): 全员参与, 得 ag_hm [P, HV, K, V+K]"]
        F4["merge_fwd_bwd_kernel: 沿 pre_num_ranks 复合 S <- M_j S + S_ext,j (is_first_rank 跳过)"]
        F5["写 initial_state[0] -> 传入 fwd_h (compress_h0 仅存首条序列供反向)"]
        F1 --> F2 --> F3 --> F4 --> F5
    end
    subgraph BWD["反向 KCP 梯度链 (FORWARD=False)"]
        B1["重算 w/u, expand_h0, 重算 h/v_new 与本地 dAqk/dv"]
        B2["bwd_dhu_pre_process: 仅摘要 cu_seqlens[:2] (is_first_rank 跳过并置 0; dM 使用 W^T K)"]
        B3["all_gather_into_tensor(group): 全员参与, 得 ag_dhm [P, HV, K, V+K]"]
        B4["merge_fwd_bwd_kernel: 沿 post_num_ranks 逆序复合 (is_last_rank 跳过)"]
        B5["写 dht[-1] -> 传入 bwd_dhu"]
        B1 --> B2 --> B3 --> B4 --> B5
    end
    F5 -.->|"autograd ctx 保存 FLACPContext 与压缩后 h0"| B1
```

</details>

在共享 MWE 上走一遍前向与反向的状态摘要快照，重点盯住 `GPU 2` 这张跨文档卡：

| GPU | 前向摘要 `hm[r]` 实际内容 | 前向 `merge` 读取的 `cur_rank` | 前向产出 `initial_state` | 反向摘要 `dhm[r]` 实际内容 | 反向 `merge` 读取的 `cur_rank` | 反向产出 `dht` |
| --- | --- | --- | --- | --- | --- | --- |
| `GPU 0` | `cu[-2:]=[0,4]`：摘要 `A0..A3` | 跳过（`is_first_rank=True`） | `[1]`：全 `0` | 跳过（`is_first_rank=True`，置 `0`） | `rank 2` 然后 `rank 1`（`post=2`） | `dht[-1]=dht[0]`：来自 `A4..A9` |
| `GPU 1` | `cu[-2:]=[0,4]`：摘要 `A4..A7` | `rank 0`（`pre=1`） | `[1]`：`S(A0..A3)` | `cu[:2]=[0,4]`：摘要 `A4..A7` | `rank 2`（`post=1`） | `dht[-1]=dht[0]`：来自 `A8, A9` |
| `GPU 2` | `cu[-2:]=[2,4]`：**仅摘要 `B0, B1`** | `rank 0` 然后 `rank 1`（`pre=2`） | `[2]`：`[0]=S(A0..A7)`，`[1]=0` | `cu[:2]=[0,2]`：**仅摘要 `A8, A9`** | `rank 3`（`post=1`） | `dht[-1]=dht[1]`：来自 `B2..B5`（`[0]=0`） |
| `GPU 3` | 跳过（`is_last_rank=True`，置 `0`） | `rank 2`（`pre=1`） | `[1]`：`S(B0..B1)` | `cu[:2]=[0,4]`：摘要 `B2..B5` | 跳过（`is_last_rank=True`） | `[1]`：全 `0` |

看懂 `GPU 2` 的这一行，KCP 的精妙处就全通了：它前向交出去的是 `Doc B` 的 `[B0, B1]` 摘要，收进来的是 `Doc A` 的 `S(A0..A7)`；反向交出去的是 `Doc A` 的 `[A8, A9]` 梯度摘要，收进来的是 `Doc B` 的 `dS(B2..B5)`。只要任何一个环节把 `cu_seqlens[-2:]` 和 `cu_seqlens[:2]` 写反，`GPU 3` 就会立刻收到 `Doc A` 的状态污染，`GPU 1` 就会把 `Doc B` 的梯度错误加回 `A7`。

`merge_fwd_bwd_kernel` 在 CP 模式下的核心复合循环非常紧凑（精简自真实源码，省略了指针偏移与 `tl.load`）：

```python
# 精简自 merge_fwd_bwd_kernel 的 CP 分支（FORWARD 决定前后向遍历方向）
for idx in range(num_ranks):
    if FORWARD:
        cur_rank = rank - num_ranks + idx
    else:
        cur_rank = rank + num_ranks - idx
    # ... load b_ag_h [BK, BV], b_ag_m [BK, BK] ...
    if STATE_V_FIRST:
        b_h = tl.dot(b_h.to(tl.float32), tl.trans(b_ag_m).to(tl.float32),
                     input_precision=AFFINE_CHAIN_PRECISION) + tl.trans(b_ag_h).to(tl.float32)
    else:
        b_h = tl.dot(b_ag_m.to(tl.float32), b_h.to(tl.float32),
                     input_precision=AFFINE_CHAIN_PRECISION) + b_ag_h.to(tl.float32)
```

这段循环有三个读代码时必须盯住的细节：

1. **遍历顺序**：前向从最早的前驱 rank 向当前 rank 递增推进（例如 `GPU 2` 先取 `rank 0` 得 `S(A0..A3)`，再左乘 `M_1` 加 `S_ext,1` 得 `S(A0..A7)`）；反向从最远的后继 rank 逆序退回。
2. **局部跳过但不省通信**：`is_last_rank` 跳过前向 `pre_process`（直接留零摘要），`is_first_rank` 跳过前向 `merge`；但 `all_gather_into_tensor` 落在分支之外，**全体 rank 必须参与且缓冲区按完整 `P` 分配**。
3. **仿射链精度开关**：`hm`/`ag_hm` 的存储、通信与累加确实都是 FP32，但 `AFFINE_CHAIN_PRECISION` 在默认 `use_tf32x3_affine_chain=False` 时：若设备支持 TF32（`compute capability >= 8.0`）则为 `None`（Triton `tl.dot` 对 FP32 输入默认走 TF32 而非 IEEE FP32），不支持 TF32 时则静默选 `"ieee"`；只有显式把 `use_tf32x3_affine_chain=True` 传入 `FLACPContext`，才会改为 `"tf32x3"`。若在不支持 TF32 的设备上显式开启该开关，源码会发出 `warnings.warn` 并回退到 `"ieee"`。

**公式推导（未做 GPU 实测）**：设 `P = world_size`、`HV` 为 value head 数、`K, V` 为 head 维度。按源码显式分配计，每卡前向局部摘要 `hm` 占 `4 * HV * K * (V + K)` 字节，all-gather 缓冲 `ag_hm` 占 `4 * P * HV * K * (V + K)` 字节，反向 `dhm` / `ag_dhm` 同量级。取一组假设参数 `V = K = 128, HV = 8, P = 8, N_local = 2`：

- `hm`：`8 * 128 * 256 * 4 = 1,048,576 B`（1 MiB）；
- `ag_hm`：`8 MiB`（即使某卡 `pre_num_ranks = 0` 仍按 `P = 8` 分配）；
- `initial_state`：`2 * 8 * 128 * 128 * 4 = 1 MiB`（不含 `h`、反向激活与 NCCL 内部缓冲）。

---

## 四、卷积 Halo、Token Shift 与算子内插入顺序

进入 chunk 之前，线性注意力层通常还要经过 `causal_conv1d`（GDN/KDA）或 `token_shift`（RWKV-7）。它们和 chunk 状态链是两套彼此独立的跨卡依赖，但 FLA 同样没有把它们融合成一个 CP 层，必须由调用方按顺序分别传入同一个 `cp_context`。算子内部的插入顺序如下：

<details>
<summary>展开流程图 · 算子调用顺序</summary>

```mermaid
flowchart LR
    I["局部输入 x [1, T_local, D]"]
    C["causal_conv1d / token_shift (传 cp_context, 交换 halo)"]
    G["gate 激活 / chunk-local cumsum 与 WY/UT 表示"]
    P["chunk_*_fwd_h_pre_process (生成 hm + all_gather + merge)"]
    H["主状态核 fwd_h (GDN/KDA 共用; DPLR 独立)"]
    O["局部输出与反向 (expand_h0 -> bwd_dhu_pre_process -> bwd_dhu)"]
    I --> C --> G --> P --> H --> O
```

</details>

三条跨 rank 依赖的通信张量与边界规则并列对比：

| 依赖 | 交换张量 | 源码通信原语 | 边界规则 |
| --- | --- | --- | --- |
| chunk 状态 | `hm` / `dhm`，`[HV, K, V + K]` FP32 | `all_gather_into_tensor`（同步） | 前向只摘要 `cu_seqlens[-2:]`，反向只摘要 `cu_seqlens[:2]` |
| causal conv | 末尾输入 `[W - 1, D]` | `conv_cp_send_recv_fwd/bwd`（内部仍为 `all_gather_into_tensor`，`async_op=False`） | 仅取 `min(W - 1, pre_num_conv_tokens)` 槽位写入 `initial_state[0]` |
| token shift | 末尾输入 `[1, D]` | 复用上述 send/recv | 仅当 `pre_num_conv_tokens > 0` 时写入 `cache[0]` |

`causal_conv1d` 入口看到 `cp_context` 后，会先断言 `initial_state`/`output_final_state` 未使用，然后强制转交 `causal_conv1d_cp` 并断言 `backend == "triton"`（即便调用方指定 `backend='cuda'` 也不会生效），同时**不会转发 `residual` 参数**。`CausalConv1dFunctionCP` 的前向合法前缀填充逻辑如下：

同样是借 A6、A7，两个调用方把它们放到了不同的轴上。先对照形状，再看下面的写入代码。

![FLA 把历史右对齐写入首段的初态，verl 把历史接到时间轴左侧](../pics/shared/halo-storage.svg)

**图 32**　FLA 的初态第一维是局部段数。B 段虽与 A 同卡，三格仍全为零。verl 扩长的是卷积输入，位置从扩长后重新计数，注意两条路径 D 轴的位置。 [高清 PNG](../pics/shared/halo-storage.png) · [源码依据](../pics/readme.md#fig-32)

```python
# 精简自 CausalConv1dFunctionCP._get_initial_state_for_cp（省略空值与首 rank 丢弃分支）
tails = x_2d[-(W-1):].contiguous()                # [W-1, D]
heads = conv_cp_send_recv_fwd(tails, group)       # [W-1, D]
N = len(cu_seqlens) - 1
initial_state = torch.zeros(N, D, W, device=x.device, dtype=x.dtype)
valid_len = min(W - 1, context.pre_num_conv_tokens)
if valid_len > 0:
    initial_state[0, :, -valid_len:] = heads[-valid_len:].T
```

这里有两个极易忽略的工程细节：

1. **反向同样按 `valid_len` 补零回传**：`causal_conv1d_bwd` 产出 `dx` 与 `dh0` 后，代码只把 `dh0[0]` 的最后 `valid_len` 个有效槽位转置进 `[W - 1, D]` 的 `d_initial_state`，其余槽位显式留零，再通过 `conv_cp_send_recv_bwd` 发回上一 rank 并把来自下一 rank 的梯度加到本 rank 最后 `W - 1` 个 token 的 `dx` 上。否则会把无关文档的梯度泄漏回去。
2. **`W == 1` 的边角缺陷（静态发现，未做 GPU 实测）**：切片 `x_2d[-(W-1):]` 在 `W == 1` 时等价于 `x_2d[0:]`，会把整段 `[T, D]` 当成 halo 发送出去；反向 `_correct_dx_for_cp` 还会因 `d_initial_state` 形状 `[0, D]` 与 `dx[0, 0:]` 维度不匹配而报错。当前 CP 卷积实际上只支持 `W > 1`（仓库测试全部使用 `W = 4`）。

![A6 的本地与跨卡梯度是 2 和 1，A7 则是 1 和 2](../pics/shared/halo-gradient.svg)

**图 31**　每个蓝框给对应输入贡献 1。R2 把 [1,2] 送回 R1，和 R1 已有的 [2,1] 相加。只看卷积，未加激活函数。FLA 用全组收集，pith-train 用邻居通信。 [高清 PNG](../pics/shared/halo-gradient.png) · [源码依据](../pics/readme.md#fig-31)

此外，KDA 的 pre-process 与主核必须收到**完全一致的张量**（`kg, gk`）；GDN 传原始 `k, g`；DPLR/RWKV-7 传 `kg, gi, bg, v`。前向与反向均需遵循这一配对契约。

---

## 五、`@dispatch` 后端选择、静默回退与伪 CP 边界

`chunk_kda` 与 `chunk_gated_delta_rule` 都包裹在 `@dispatch(...)` 装饰器下。分派器按优先级检查 `is_available()`、`is_enabled()` 和 `verify()`；**一旦 verifier 返回 `False` 或抛出异常，它只写一条 `logger.info`，随后静默回退到被装饰的默认 Triton 实现**。调用方从返回值无法分辨实际执行的是外部 fused backend 还是 Triton。

<details>
<summary>展开流程图 · 按算子区分后端受理条件</summary>

```mermaid
flowchart TD
    IN["调用 chunk_kda / chunk_gated_delta_rule / chunk_dplr_delta_rule / precond_*"]
    PRE{"是否 precond_* 且 cp_context!=None?"}
    ERR["硬抛 NotImplementedError (缺状态压缩/展开 plumbing)"]
    DIS{"FLA_DISABLE_BACKEND_DISPATCH=1?"}
    V1["FlashQLA / FlashKDA verifier"]
    CPQ{"检测到 cp_context!=None?"}
    LOG["记录 1 条 logger.info 拒绝原因"]
    TL{"DPLR TileLang backend 满足约束?"}
    TLR["TileLang CP 执行 (JIT/launch 异常直接 raise, 不做局部回退)"]
    TRI["默认 Triton KCP 实现"]
    IC["common registry: intracard_cp (仅 inference_mode + varlen + FLA_INTRACARD_CP, 非分布式)"]

    IN --> PRE
    PRE -- 是 --> ERR
    PRE -- 否 --> DIS
    DIS -- 是 --> TRI
    DIS -- 否 --> OP{"是否为 DPLR?"}
    OP -- 是 --> TL
    OP -- 否 --> V1
    V1 --> CPQ
    CPQ -- 是 --> LOG --> TRI
    CPQ -- 否 --> OTHER["按各后端其余条件校验，不满足则走默认路径"]
    TL -- 是 --> TLR
    TL -- 否 --> TRI
    IC -.->|"独立单卡分段路径, 与 KCP 正交"| TRI
```

</details>

各后端的受理边界与 CP 行为汇总如下（**源码事实**）：

| 路径 | 静态 verifier 关键条件 | 传入 `cp_context` 时 |
| --- | --- | --- |
| `FlashQLABackend` | SM90/SM100/SM103/SM120；fp16/bf16 同 dtype；`K=V=128`；禁 `use_gate_in_kernel`、`use_beta_sigmoid_in_kernel`、`allow_neg_eigval`、废弃 `transpose_state_layout`；SM120 仅无梯度前向且 fp16 不可编译 | 返回 `False, "FlashQLA does not support inter-card context parallel"`，静默回退 Triton |
| `FlashKDABackend` | 无梯度；bf16；`K=V=128`；`HV==H`；`use_gate_in_kernel` / `use_qk_l2norm_in_kernel` / `use_beta_sigmoid_in_kernel` 全 `True`；`state_v_first=True`；`safe_gate=True`；无 `return_intermediate_states` | 返回 `False, "FlashKDA does not support context parallel"`，静默回退 Triton |
| `precond_kda` / `precond_gated_delta_rule` | 无独立 verifier；内部子函数虽保留形参但未接 KCP 摘要 | 顶层直接抛 `NotImplementedError`，**切勿绕过顶层直调内部函数** |
| DPLR TileLang | CUDA、fp16/bf16、`K==V`、`K in {64, 128}`、满足 `safe_gate`/schedule；CP 时无状态 I/O 且 `cu_seqlens` 非空 | 可走 CP；JIT/launch 失败时直接 `raise`，防止 rank 间路径分叉死锁 |

还有一层很容易忽略的**层默认参数错位**：`FlashQLABackend` 拒绝 `use_gate_in_kernel` 与 `use_beta_sigmoid_in_kernel`，而 `GatedDeltaNet` layer 默认同时打开这两个 flag；`FlashKDABackend` 要求 `safe_gate=True`，而 `KDA` layer 默认 `safe_gate=False`。也就是说，即便单卡无 CP、环境也装了外部包，直接运行默认 layer 仍会静默落回 Triton。同时，`FlashQLABackend` 的 docstring 写了「intra-card CP」并在调用外部包时传 `auto_cp=True`，它与 `FLACPContext` 并非同一套机制。

同样名字带 CP 却**不是分布式 CP** 的还有 `intracard_cp`：

| 对比维度 | 分布式 KCP (`fla/ops/cp`) | 单卡伪 CP (`intracard_cp`) |
| --- | --- | --- |
| 通信范围 | 跨 GPU `all_gather_into_tensor` | 纯单卡 SM 并行，零进程组通信 |
| 启用条件 | 传 `FLACPContext(group=...)` | 环境变量 `FLA_INTRACARD_CP`（默认关闭）+ `torch.inference_mode()` + varlen |
| 反向支持 | 完整支持前向与反向训练 | **仅前向推理**，无反向 |
| 切分规则 | 全局连续等长 `total_tokens // world_size` | `compute_subseq_len` 按 SM/head 估算；`seq_chunks < 8` 不切；`MIN_SUBSEQ_CHUNKS=128`；达 `3 * subseq_len` 才切；`FLA_INTRACARD_MAX_SPLITS` 上限 `32` |
| 状态 I/O | 硬拒绝 `initial_state` 与 `output_final_state` | 支持两者（终态取最后子序列） |
| 核复用方式 | 单序列 `pre_process_fwd_kernel_merged` + `merge_fwd_bwd_kernel` | 复用同一对 kernel，开启 `MULTI_SEQS=True` 与 `INTRACARD_MODE=True` |
| TF32 开关 | `FLACPContext.use_tf32x3_affine_chain` | 环境变量 `FLA_INTRACARD_TF32X3`（两套入口互不联动） |

---

## 六、易踩坑、反事实追问与可迁移原则

### 6.1 源码、注释与测试之间的四处不一致

静态审计核对出以下四处差异，接入与复现时需以源码行为为准：

1. **文档类型不符**：内部 CP README 写 `FLACPContext.cu_seqlens` 在 GPU 上为 `int64`，源码实际显式转成 `torch.int32`。
2. **测试注释与实际 dtype 不符**：`test_cp_kda.py` 的注释将数值误差归因于「bf16 state communication precision loss」，但当前 commit 的 `hm`/`dhm`、`initial_state` 以及 `all_gather_into_tensor` 全部是 FP32。**合理推断**是块内输入仍为 bf16、误差被 L2 norm 等步骤放大，但未做 GPU 对照验证。
3. **测试容差较宽**：KDA CP 测试容差为 `ratio=8e-3`，且 `db` 梯度误差仅警告不失败；若业务要求更紧的数值预算，需评估开启 `use_tf32x3_affine_chain=True`。
4. **预留接口未接入**：`copy_for_backward()` 注释标注「useful when PP_SIZE > 1」，但当前 CP 算子链无任何调用点。

外加两条高频死锁/踩坑点：所有集合通信均为同步调用（`async_op=False`），任何 rank 提前 return 或走不同分支都会死锁；`precond_*` 内部函数虽然带有 `cp_context` 形参，绕过顶层 guard 只会跑出没有跨卡状态链的错误结果。

### 6.2 三个反事实追问

**追问一：为什么 `conv_cp_send_recv_fwd` 和状态摘要交换都用 `all_gather_into_tensor`，而不是点对点 `isend/irecv`（哪怕这迫使 `is_first_rank=True` 与 `is_last_rank=True` 的卡也参加通信、按完整 `P` 分配缓冲）？**

从**源码事实**看，两者都落在集体通信上，同步且拓扑无关：`pre_process` 的 `all_gather` 让每个 rank 一次性拿到任意跨度前驱或后继 rank 的摘要（当一条长文档横跨 3 到 8 个 rank 时，一个 rank 在前向 `merge` 里需要读入连续 `pre_num_ranks` 个前驱摘要，而非只读相邻 1 个邻居；如果改成 P2P 就要构造变长拓扑的环或树形 prefix scan，且不同文档边界会让每一步的收发配对动态变化）。对于 `conv_cp_send_recv_fwd/bwd`，每次只交换 `[W - 1, D]` 的小张量，用 `all_gather_into_tensor` 避开了首尾 rank 边界分支、NCCL 点对点配对死锁与流依赖管理，代价值是多分配 `P` 倍小缓冲并让全体 rank 无条件同步。**合理推断**：在 `P` 适中时实现复杂度远低于动态拓扑 P2P，但当 `P` 很大时，`ag_hm` 的 $O(P \cdot HV \cdot K(V+K))$ 显存与带宽会成为瓶颈（这也正是 Megatron-LM 等框架关注环/前缀扫描优化的动机）。

**追问二：为什么 FLA 把 CP 留在算子层（把 `FLACPContext` 显式传给 conv 和 chunk），而不是把 `cp_context` 埋进 `GatedDeltaNet` / `KDA` / `RWKV-7` 的 layer 类？**

从**源码事实**看，FLA 是一个面向多种训练框架（torchtitan、Automodel、VeOmni、Megatron-LM 等）提供底层算子的库，而不同上层框架的 CP 组织方式完全不同：有的切分在框架 dataloader，有的在并行 wrapper，有的和 Ulysses、TP、FSDP、PP 混合编排。如果把 `cp_context` 写死进 `fla/layers`，算子库就不得不耦合进程组生命周期、激活重算克隆与张量切分协议。保持算子级显式传参，代价是调用方多写几行 `build_cp_context` 与张量切片，换来的是任何外部框架都能无侵入接入同一套 Triton KCP 内核，并自由决定如何与自己的 `conv1d`/layer 组合。

**追问三：如果调用方在 PP microbatch 或激活重算之间复用了同一个 `cu_seqlens` Tensor 对象，哪怕原地改写了里面的值，`@tensor_cache` 会发生什么？**

从**源码事实**看，`@tensor_cache` 只比对参数对象的 Python 身份 `is`，不检查张量内容或版本计数器（`_version`）。一旦同一对象复用，`get_cp_cu_seqlens` 会直接命中旧缓存，返回上一批文档的局部 `cu_seqlens`、`pre_num_conv_tokens`、`pre_num_ranks` 和 `is_first_rank/is_last_rank`：不仅算错文档边界，甚至可能因 `pre_num_ranks` 越界或通信错位导致静默数值污染。因此要么每次传入新 Tensor（如 `.clone()`），要么设置 `FLA_DISABLE_TENSOR_CACHE=1` 旁路缓存。

### 6.3 可迁移的分布式系统设计原则（作者个人判断）

1. **用「可结合代数摘要」替代全量序列搬运**：当算子具有仿射或半群结构时，跨卡同步的最小充分统计量是仿射参数 $(M, S_{\text{ext}})$，而非原始激活或串行状态。
2. **集体通信的「一致参与契约」优先于局部微优化**：分布式内核宁可让边缘 rank 空跑或丢弃结果，也绝不能让部分 rank 在集合通信或后端回退处静默分叉（TileLang CP 失败直接 `raise` 而非 rank-local fallback 就是这一原则的体现）。
3. **显式暴露数值精度与缓存契约，警惕默认值的隐蔽语义**：张量 dtype 叫 FP32 不代表乘法走 IEEE FP32（Triton 默认 TF32）；函数缓存叫 `@tensor_cache` 不代表按内容哈希（实际按 `is` 身份命中）。这两类隐式默认是分布式对齐最耗时的暗坑。
4. **同名机制必须划清「跨卡」与「单卡」边界**：`intracard_cp`、`auto_cp=True` 与 `FLACPContext` 都含「CP」二字，却分属单卡并行与跨卡分布式两个维度，接口与配置开关完全正交，系统文档必须强制区分。

---

## 附录：参考源码与核验口径

### 版本基线与核验边界

- **源码基线**：`fla-org/flash-linear-attention` 上游 commit `6ec09887145d2f51bf203304777770b041374b65`；本地 PraMamba fork HEAD 与其一致，`git diff --name-status` 为空。
- **审计方法**：纯静态源码审计，未执行 GPU 训练、推理或分布式测试；所有字节数估算均标注为带假设的公式推导。
- **未覆盖的外部依赖**：本地环境未安装 `flash_qla`、`flash_kda` 与 TileLang，因此这些外部包在 verifier 通过后的内部编译、调度与 `auto_cp` 行为不在核验范围内。
- **待运行时确认项**：`intracard_cp` 在 `FLA_INTRACARD_CP=1` 下的数值与性能；`copy_for_backward()` 在真实 `PP_SIZE > 1` 下的行为；`W == 1` 前向退化行为（反向形状不匹配已静态确认）；`test_cp_kda.py` 注释「bf16 state communication」的精确成因。

### 参考源码链接（锁定 commit `6ec09887145d2f51bf203304777770b041374b65`）

#### 1. CP 上下文、通信与仿射摘要核心
- `fla/ops/cp/README.md`: [L1-L405](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/README.md#L1-L405) | [L3-L3](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/README.md#L3-L3) | [L72-L72](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/README.md#L72-L72) | [L174-L208](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/README.md#L174-L208) | [L337-L348](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/README.md#L337-L348) | [L373-L373](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/README.md#L373-L373)
- `fla/ops/cp/context.py`: [L22-L189](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L22-L189) | [L22-L34](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L22-L34) | [L36-L49](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L36-L49) | [L51-L59](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L51-L59) | [L62-L62](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L62-L62) | [L83-L96](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L83-L96) | [L85-L93](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L85-L93) | [L98-L125](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L98-L125) | [L117-L125](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L117-L125) | [L135-L136](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L135-L136) | [L138-L143](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L138-L143) | [L145-L151](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L145-L151) | [L167-L189](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L167-L189)
- `fla/utils/_decorators.py`: [L33-L79](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/utils/_decorators.py#L33-L79)
- `fla/ops/cp/comm.py`: [L19-L168](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/comm.py#L19-L168) | [L64-L99](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/comm.py#L64-L99) | [L86-L86](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/comm.py#L86-L86) | [L124-L124](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/comm.py#L124-L124)
- `fla/ops/cp/chunk_delta_h.py`: [L42-L971](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L42-L971) | [L153-L161](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L153-L161) | [L303-L312](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L303-L312) | [L312-L312](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L312-L312) | [L352-L369](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L352-L369) | [L418-L421](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L418-L421) | [L445-L459](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L445-L459) | [L738-L747](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L738-L747) | [L772-L776](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L772-L776) | [L790-L790](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L790-L790) | [L791-L794](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L791-L794) | [L795-L848](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L795-L848) | [L801-L802](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L801-L802) | [L809-L809](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L809-L809) | [L819-L822](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L819-L822) | [L824-L824](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L824-L824) | [L852-L924](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L852-L924) | [L891-L891](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L891-L891) | [L909-L909](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L909-L909) | [L926-L926](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L926-L926) | [L926-L951](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L926-L951) | [L958-L962](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L958-L962)

#### 2. 算子入口（GDN / KDA / DPLR / RWKV-7 / precond）
- `fla/ops/gated_delta_rule/chunk.py`: [L33-L596](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/chunk.py#L33-L596) | [L51-L109](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/chunk.py#L51-L109) | [L82-L93](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/chunk.py#L82-L93) | [L147-L216](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/chunk.py#L147-L216) | [L332-L332](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/chunk.py#L332-L332) | [L374-L374](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/chunk.py#L374-L374) | [L542-L548](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/chunk.py#L542-L548) | [L550-L558](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/chunk.py#L550-L558)
- `fla/ops/kda/chunk.py`: [L24-L443](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/kda/chunk.py#L24-L443) | [L117-L118](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/kda/chunk.py#L117-L118) | [L158-L158](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/kda/chunk.py#L158-L158) | [L364-L371](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/kda/chunk.py#L364-L371) | [L373-L378](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/kda/chunk.py#L373-L378)
- `fla/ops/kda/chunk_fwd.py`: [L22-L134](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/kda/chunk_fwd.py#L22-L134) | [L43-L112](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/kda/chunk_fwd.py#L43-L112) | [L81-L92](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/kda/chunk_fwd.py#L81-L92)
- `fla/ops/kda/chunk_bwd.py`: [L435-L616](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/kda/chunk_bwd.py#L435-L616) | [L464-L556](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/kda/chunk_bwd.py#L464-L556)
- `fla/ops/generalized_delta_rule/dplr/chunk.py`: [L60-L585](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/generalized_delta_rule/dplr/chunk.py#L60-L585) | [L101-L112](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/generalized_delta_rule/dplr/chunk.py#L101-L112) | [L248-L248](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/generalized_delta_rule/dplr/chunk.py#L248-L248) | [L287-L287](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/generalized_delta_rule/dplr/chunk.py#L287-L287) | [L548-L554](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/generalized_delta_rule/dplr/chunk.py#L548-L554)
- `fla/ops/rwkv7/chunk.py`: [L18-L99](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/rwkv7/chunk.py#L18-L99) | [L88-L98](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/rwkv7/chunk.py#L88-L98)
- `fla/ops/precond_kda/chunk.py`: [L566-L760](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/precond_kda/chunk.py#L566-L760) | [L728-L733](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/precond_kda/chunk.py#L728-L733)
- `fla/ops/precond_gated_delta_rule/chunk.py`: [L409-L570](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/precond_gated_delta_rule/chunk.py#L409-L570) | [L534-L539](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/precond_gated_delta_rule/chunk.py#L534-L539)

#### 3. 卷积、Token Shift 与 Layer 边界
- `fla/modules/conv/causal_conv1d.py`: [L73-L84](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/conv/causal_conv1d.py#L73-L84)
- `fla/modules/conv/cp/ops.py`: [L15-L258](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/conv/cp/ops.py#L15-L258) | [L54-L73](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/conv/cp/ops.py#L54-L73) | [L58-L58](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/conv/cp/ops.py#L58-L58) | [L63-L66](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/conv/cp/ops.py#L63-L66) | [L102-L118](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/conv/cp/ops.py#L102-L118) | [L107-L110](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/conv/cp/ops.py#L107-L110) | [L108-L118](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/conv/cp/ops.py#L108-L118) | [L245-L250](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/conv/cp/ops.py#L245-L250)
- `fla/modules/token_shift_cp.py`: [L26-L229](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/token_shift_cp.py#L26-L229) | [L65-L88](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/token_shift_cp.py#L65-L88) | [L113-L123](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/token_shift_cp.py#L113-L123) | [L204-L229](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/token_shift_cp.py#L204-L229)
- `fla/layers/gated_deltanet.py`: [L272-L279](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/layers/gated_deltanet.py#L272-L279) | [L313-L329](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/layers/gated_deltanet.py#L313-L329) | [L323-L325](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/layers/gated_deltanet.py#L323-L325)
- `fla/layers/kda.py`: [L93-L93](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/layers/kda.py#L93-L93)
- `fla/layers/rwkv7.py`: [L256-L256](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/layers/rwkv7.py#L256-L256) | [L308-L319](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/layers/rwkv7.py#L308-L319)

#### 4. 后端分派、外部 Backend 与单卡 `intracard_cp`
- `fla/ops/backends/__init__.py`: [L28-L30](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/backends/__init__.py#L28-L30) | [L166-L168](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/backends/__init__.py#L166-L168) | [L180-L214](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/backends/__init__.py#L180-L214)
- `fla/ops/gated_delta_rule/backends/flash_qla.py`: [L32-L132](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/backends/flash_qla.py#L32-L132) | [L33-L42](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/backends/flash_qla.py#L33-L42) | [L51-L96](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/backends/flash_qla.py#L51-L96) | [L86-L91](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/backends/flash_qla.py#L86-L91) | [L119-L131](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/backends/flash_qla.py#L119-L131)
- `fla/ops/kda/backends/flash_kda.py`: [L24-L151](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/kda/backends/flash_kda.py#L24-L151) | [L41-L88](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/kda/backends/flash_kda.py#L41-L88)
- `fla/ops/generalized_delta_rule/dplr/backends/tilelang/__init__.py`: [L67-L73](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/generalized_delta_rule/dplr/backends/tilelang/__init__.py#L67-L73) | [L226-L234](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/generalized_delta_rule/dplr/backends/tilelang/__init__.py#L226-L234)
- `fla/ops/common/intracard_cp.py`: [L1-L637](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/common/intracard_cp.py#L1-L637) | [L140-L180](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/common/intracard_cp.py#L140-L180) | [L203-L223](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/common/intracard_cp.py#L203-L223) | [L253-L296](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/common/intracard_cp.py#L253-L296) | [L299-L369](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/common/intracard_cp.py#L299-L369) | [L609-L635](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/common/intracard_cp.py#L609-L635)
- `fla/ops/common/backends/intracard.py`: [L24-L37](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/common/backends/intracard.py#L24-L37) | [L40-L46](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/common/backends/intracard.py#L40-L46) | [L40-L110](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/common/backends/intracard.py#L40-L110) | [L52-L77](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/common/backends/intracard.py#L52-L77)

#### 5. CP 单元测试
- `tests/context_parallel/test_cp_context.py`: [L43-L52](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/tests/context_parallel/test_cp_context.py#L43-L52)
- `tests/context_parallel/test_cp_kda.py`: [L103-L450](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/tests/context_parallel/test_cp_kda.py#L103-L450) | [L314-L324](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/tests/context_parallel/test_cp_kda.py#L314-L324) | [L381-L398](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/tests/context_parallel/test_cp_kda.py#L381-L398)
- `tests/context_parallel/test_cp_conv.py`: [L88-L253](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/tests/context_parallel/test_cp_conv.py#L88-L253) | [L389-L475](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/tests/context_parallel/test_cp_conv.py#L389-L475)
- `tests/context_parallel/test_cp_token_shift.py`: [L69-L193](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/tests/context_parallel/test_cp_token_shift.py#L69-L193)

# TorchTitan 线性注意力的上下文并行：双轨替换、状态摘要与工作区折中

[图解索引与读图约定](../pics/readme.md)

在混合架构训练框架里，给线性注意力加 Context Parallelism（CP）往往会碰到一个比单算子切分更棘手的问题：同一套模型（如 Kimi K3、Qwen3.5）里同时躺着 Softmax Full Attention 和 KDA/GDN 线性注意力，而底层的高性能线性 CP 内核又来自尚未在本仓展开的外部包 `attn-gym[linear]==0.0.21`。如果强行包一层「全局线性 CP 模块」，不仅会破坏视觉塔与文本层的隔离，还会把 Softmax 和线性注意力的负载均衡、头整除和元数据契约绞成一团。

torchtitan 的做法是把抽象层压得很低：不在模型外层套壳，而是在 `InnerAttention.Config` 这一级做**类型替换**，再配合一套按 attention 类型派发的元数据机制与懒加载外部内核 facade。关于跨框架共享的最小工作样本（MWE）、朴素切分的报错现场以及 Ulysses 与状态传递的基础公式，可先对照 [线性注意力 CP 总览](../readme.md)；Delta Rule 的单卡 chunk 推导见 [KDA 源码走读](../../../transformers/kda_linear_attention/deep-dive.md)，另一条重度耦合的工程路线见 [Megatron-LM 分篇](./megatron-lm.md)。

这篇博客沿着一个核心工程追问展开：**当序列被 CP 切开、短卷积和递推状态同时断开时，torchtitan 如何靠一套类型替换机制同时容纳 Ulysses 头分片与 Attention Gym 状态摘要，并把头整除、固定图容量和峰值工作区三笔账算清楚？**

> **核验口径提示**：本文为静态源码走读，未在 GPU 上执行 CP 训练或 benchmark。涉及源码行为的陈述标注为「源码事实」；涉及字节数与工作区缩放的算账标注为「公式推导（未做 GPU 实测）」；涉及基于接口契约的机制推演或取舍判断分别标注为「合理推断」与「作者个人判断」。全部固定 commit 链接、fork 与上游差异及外部包核验边界集中收拢在文末附录。

---

## 一、不包外壳，只换 `InnerAttention.Config`：双轨格局与依赖边界

**源码事实**：torchtitan 的 KDA 主路径在 `kimi_k3`，GDN 主路径在 `qwen3_5`，`qwen3_8_flash_next` 另有 `SplitInProjGDN` 子类复用同一套 GDN 与 CP 类。所有 CP 实现都集中在 `common/attention` 目录下，不存在独立的 `models/kimi_linear`、`models/gdn` 或 `experimental/` 平行实现。

这里最容易混淆的是**类归属与外部依赖边界**：`ContextParallelInnerKDA` 和 `ContextParallelInnerGDN` 都是 torchtitan 自己的类，不是 Attention Gym 的导出。Attention Gym 未在本地源码基线中展开，仓库根目录的 `requirements.txt`（指向 CI requirements 的符号链接）将版本锁定为 `attn-gym[linear]==0.0.21`。torchtitan 内部通过一个 `attn_gym` 懒加载 facade 来隔离导入期耦合：`_EXPORTS` 登记导出映射，`__getattr__` 懒加载 `context_parallel_kda`、`context_parallel_gdn`、`ContextParallelRouting` 与 `context_parallel_conv_history`；当 `attn_gym` 或对应后端缺失时，facade 返回 `_MissingKernel` 占位对象，直到真正构造 CP inner attention 时才由 `require_attn_gym` 抛出明确错误。

| 维度 | Ulysses（`UlyssesInnerKDA` / `UlyssesInnerGDN`） | Attention Gym 状态传递（`ContextParallelInnerKDA` / `ContextParallelInnerGDN`） |
| --- | --- | --- |
| 本地类与组合基类 | `Ulysses` + `InnerKDA` / `InnerGDN` | `CPInnerAttention` + `InnerKDA` / `InnerGDN` |
| 序列与头的归属 | 进入前切 token，all-to-all 后改为切头；每卡算全序列的头分片 | 始终切 token，头不按 CP 切；每卡只算本地 span 与完整本地头 |
| 元数据对象 | 全局 `LinearAttentionMetadata`；启用 head-tail 时升级为 `UlyssesLinearAttentionMetadata` | rank-local 的 `ContextParallelLinearAttentionMetadata`，内含 `ContextParallelRouting` |
| 头数硬约束 | `n_heads` 与 GDN 的 `n_key_heads` 必须被 `TP × CP` 整除；**无** KV 头复制例外 | 头数不受 CP 整除限制；`num_head_chunks` 必须整除 TP-local key heads |
| 跨 rank 通信 | token 到 head 的 all-to-all，输出后再 all-to-all 回 token 分片 | FP32 状态摘要 all-gather（前反向各一次）+ 卷积 tail halo all-gather |
| 负载均衡 | 支持 head-tail（计算前逆置换复原顺序）；PTRR 被拒绝 | 支持 head-tail（由 routing 的 fragments 表达）；PTRR 被拒绝 |
| 核心 kernel | 本地全序列 `chunk_kda` / `chunk_gdn` | 外部 `context_parallel_kda` / `context_parallel_gdn`、`ContextParallelRouting`、`context_parallel_conv_history` |
| 典型代价 | 头数整除壁垒，且每卡激活展开到全序列 `S` | 摘要 all-gather 随头数与 CP 膨胀，routing 需固定容量上限 |

**源码事实**：同一个混合模型可以在不同层同时混用两条 CP 路径。检查仓库里的真实 recipe 与测试调用点，可以看到生产 recipe 当前统一把线性注意力放在状态传递一列，而 Ulysses 线性路径主要作为可配置、被单测/数值测试覆盖的备用路径：

| 调用点 | 实际映射组合 | Balancer |
| --- | --- | --- |
| Kimi K3 recipe | `InnerKDA -> ContextParallelInnerKDA`；`MLAAttention -> UlyssesMLAAttention` | 按 recipe 配置 |
| Kimi K3 H100 集成测试（AllGatherKV） | `InnerKDA -> ContextParallelInnerKDA`；`MLAAttention -> AllGatherKVMLAFlexAttention` | HeadTail |
| Kimi K3 H100 集成测试（Ulysses） | `InnerKDA -> ContextParallelInnerKDA`；`MLAAttention -> UlyssesMLAAttention` | 无 balancer |
| Qwen3.5 H100 集成测试 | `InnerGDN -> ContextParallelInnerGDN`；full attention 用 AllGatherKV 或 Ulysses | 视用例而定 |
| Graph trainer 数值测试 | `InnerKDA -> UlyssesInnerKDA`；`MLAAttention -> UlyssesMLAAttention` | 用于数值对齐 |

在这个快照里，`UlyssesInnerGDN` 没有 recipe 或集成测试调用点，只出现在 CPU 单元测试与元数据测试中（不排除仓库外调用）。

---

## 二、入口门禁与静态路由：如何把非法并行组合挡在建图之前

如果把 `cp_size`、`tp_size`、头数、`num_head_chunks` 和 `load_balancer` 留到 forward 里才检查，多卡作业往往要等到 NCCL 初始化甚至跑完第一步才炸。torchtitan 把静态替换与校验拆成两阶段：`ContextParallelTransform` 只负责改配置类型，`Trainer.Config` 构造期调用的 `validate_model_training_config -> validate_context_parallel` 负责做全套合法性门禁。

**源码事实**：`ContextParallelTransform` 要求 `inner_attention_map` 非空、源类型继承 `InnerAttention`、目标类型继承 `CPInnerAttention`。最关键的作用域限制是它**只遍历 `model.layers` 和 `model.mtp_layers`**，遇到未在 map 里登记的类型就抛 `ValueError`。这样设计顺手保住了多模态模型的视觉塔 attention，不会误把不需要 token 分片的模块替换成 CP backend。

下面这张流程图完整还原了从配置替换到 `validate_context_parallel` 校验的静态路由与放行边界：

<details>
<summary>展开流程图 · 静态校验的所有分支</summary>

```mermaid
flowchart TD
    T["ContextParallelTransform (仅遍历 model.layers 与 model.mtp_layers)"] --> M{"inner_attention_map 校验"}
    M -->|"源非 InnerAttention 或目标非 CPInnerAttention 或未登记"| E0["抛出 ValueError"]
    M -->|"替换完成"| V["Trainer.Config -> validate_context_parallel"]

    V --> C{"cp_size 判定"}
    C -->|"cp == 1 且已是 CPInnerAttention"| E1["报错: 改用非 CP kernel"]
    C -->|"cp > 1 且非 CPInnerAttention"| E2["报错: 需应用 ContextParallelTransform"]
    C -->|"cp > 1 且为 CPInnerAttention"| K{"按 CP 子类分流"}

    K -->|"Ulysses 家族"| H1{"n_heads % (TP * CP) == 0 ?"}
    H1 -->|"否"| E3["报错: n_heads 整除失败"]
    H1 -->|"是"| H2{"n_kv_heads (GDN 取 n_key_heads) % (TP * CP) == 0 ?"}
    H2 -->|"否"| REP{"是否为 Softmax UlyssesInnerAttention 且满足 n_kv_heads % TP == 0 且 (TP * CP) % n_kv_heads == 0 ?"}
    REP -->|"是 (Softmax 例外)"| OK_REP["放行: 允许运行时 repeat_interleave 复制 KV 头"]
    REP -->|"否 (含 UlyssesInnerKDA/GDN)"| E4["报错: 线性 Ulysses 无 KV 复制例外, 拒绝 CP > H_k"]
    H2 -->|"是"| LB1{"是否为 LinearAttention.Config ?"}

    K -->|"状态 CP (ContextParallelInnerKDA/GDN)"| CH{"num_head_chunks 整除 (n_key_heads // TP) ?"}
    CH -->|"否"| E5["报错: num_head_chunks 整除失败"]
    CH -->|"是"| LB1

    LB1 -->|"是 (线性分支校验后直接 continue)"| PTRR{"是否选了 PTRRFlexAttentionCPLoadBalancer ?"}
    PTRR -->|"是"| E6["报错: 线性注意力拒绝 PTRR"]
    PTRR -->|"否 (None 或 HeadTail)"| HT_NOTE["放行 (HeadTail 上限 2 fragments; 注意纯线性模型无 first_full_attention 会 warning 并退化 contiguous)"]

    LB1 -->|"否 (Full Attention 分支)"| U_LB{"非线性的 Ulysses 且 load_balancer != None ?"}
    U_LB -->|"是"| E7["报错: context_parallel_load_balancer must be None"]
    U_LB -->|"否"| AG_FLEX["若为 AllGatherKVFlex: 元数据期另查 global_q_len % (cp_size * q_block_size) == 0"]

    OK_REP --> LB1
```

</details>

读完这张图，有三处容易忽略的分支优先级立刻浮出水面：

1. **为什么「Ulysses 不能开 load balancer」只拦了 Full Attention？** 因为 `validate_context_parallel` 在 `isinstance(attention, LinearAttention.Config)` 分支里只挡掉 `PTRRFlexAttentionCPLoadBalancer`，紧接着就直接 `continue` 了，根本不会走到后面的非线性的 Ulysses `balancer must be None` 检查。线性 Ulysses 子类自己重写了元数据准备，专门支持 head-tail 并恢复顺序。
2. **为什么 Softmax Ulysses 可以跑 `CP > n_kv_heads`，而 `UlyssesInnerKDA/GDN` 不行？** 例外条件写死了 `issubclass(cp_inner_attention, UlyssesInnerAttention)`，且要求 `n_kv_heads % tp == 0` 与 `(tp * cp) % n_kv_heads == 0`。运行时只有 `UlyssesInnerAttention` 会在本地 KV 头数小于 CP 组大小时执行 `repeat_interleave(cp_size // num_kv_heads, dim=1)` 再跑 all-to-all。而 `UlyssesInnerKDA` 和 `UlyssesInnerGDN` 是 `Ulysses + InnerKDA/InnerGDN` 的组合，**不是** `UlyssesInnerAttention` 的子类。例如 Qwen3.5 debug 配置的 `n_key_heads = 2` 在 `TP = 2, CP = 2` 时，状态传递 CP 可以正常通过校验，换成 `UlyssesInnerGDN` 则直接因 `2 % 4 != 0` 被拒。
3. **混合模型里还有一个更严的隐形门禁**：Full Attention 的 `AllGatherKVFlex` 在元数据准备期要求 `global_q_len % (cp_size * q_block_size) == 0`。线性状态传递本身只要求总 token 数能被 `cp_size` 整除，但在混合架构里启动时会被同模型的 Full Attention 拉高整除门槛。

### 一个 batch 如何进入 CP 组

**源码事实**：`ParallelismConfig` 默认 `context_parallel_degree = 1`、`tensor_parallel_degree = 1`、`context_parallel_load_balancer = None`。CP 通信组取自 DeviceMesh 名为 `cp` 的轴，kernel 内通过 `spmd_mesh_group(MeshAxisName.CP)` 获取。注意这里的 **GLOBAL** 指的是「单个 DP replica 内这个 CP 组处理的完整 token 流」，`ContextParallelRouting` 里的 `world` 与 `cp_rank` 都相对 CP 组而非全局 DP 网格。

每个 batch 进入 decoder 的 `preprocess_inputs` 后，`_get_attention_metadata` 按 inner attention 类型分别调用 `build_attention_metadata`，再把结果写入 `attention_metadata` 字典。CP 开启时，`_cp_shard` 执行三步动作：决定是否生成 token permutation、把每个 `CPInnerAttention` 的全局元数据替换成 rank-local 元数据、按 permutation 打乱并沿 CP 切分所有声明的序列张量。但有一个必须记住的约束：`_cp_shard` **只看 `self.config.first_full_attention` 来取 balancer**，如果模型是纯 KDA 或纯 GDN（没有 full attention），它会打印一次 warning 并静默退化为 contiguous CP。

---

## 三、同一份 MWE 走双轨：Head-Tail 下的 4-GPU 全景推演

沿着 [总览篇](../readme.md) 定义的统一 MWE，我们把两条路线的真实执行差异摊到 4 张卡上：

- Packed 序列 `S = 16`，两段文档 `Doc A = [A0..A9]`（长 10）与 `Doc B = [B0..B5]`（长 6），全局 `cu_seqlens = [0, 10, 16]`；
- `CP = 4`（`GPU 0..3`，每卡 4 个 token）；短卷积核宽 `W = 3`（左侧 halo `W - 1 = 2`）；
- 头配置：GDN `H_k = 4, H_v = 8`（GVA 2:1），KDA `H = 4`；
- **Head-Tail（zigzag）切分**：切成 8 个长 2 的半块首尾配对。`GPU 0` 拿 `[A0, A1] + [B4, B5]`，`GPU 1` 拿 `[A2, A3] + [B2, B3]`，`GPU 2` 拿 `[A4, A5] + [B0, B1]`，`GPU 3` 拿 `[A6, A7] + [A8, A9]`（在 `get_token_fragments` 里，相邻索引会被合并为单个连续片段 `[A6, A7, A8, A9]`，但整个 batch 的 `slots` 上限仍固定为 `2`）。

> 连续分片（contiguous）下四卡分别是 `GPU 0: [A0..A3]`、`GPU 1: [A4..A7]`、`GPU 2: [A8, A9, B0, B1]`、`GPU 3: [B2..B5]`。下面双轨图直接演示更刁钻的 Head-Tail 情形，同时在快照表中对照 contiguous 与跨文档边界。

![整行镜像切分后 B0 到 B5 的因果顺序是 R2、R1、R0](../pics/shared/head-tail.svg)

**图 06**　上面每行是存储顺序，下面三组是文档 B 的时间顺序。R3 的两块刚好相邻，R0 的两块隔了 12 个位置。底部箭头只表示依赖。 [高清 PNG](../pics/shared/head-tail.png) · [源码依据](../pics/readme.md#fig-06)

<details>
<summary>展开流程图 · 双轨调用顺序</summary>

```mermaid
flowchart TD
    subgraph IN["输入侧: Decoder._cp_shard 产出 Head-Tail token 分片 (4 tokens/GPU, slots=2)"]
        X0["GPU 0: [A0,A1] + [B4,B5]"]
        X1["GPU 1: [A2,A3] + [B2,B3]"]
        X2["GPU 2: [A4,A5] + [B0,B1]"]
        X3["GPU 3: [A6,A7,A8,A9] (相邻合并为 1 段, slot1 空)"]
    end

    subgraph TA["轨道 A: UlyssesLinearAttentionMetadata (恢复时间顺序)"]
        UA["spmd.redistribute(src=S(0), dst=S(1)): token->head all-to-all (全 16 token, 头分片)"]
        UI["按 inverse_permutation 复原顺序 [A0..A9 | B0..B5]"]
        UC["本地全序列 conv1d + chunk_kda/gdn (全局 cu_seqlens=[0,10,16])"]
        UP["按 permutation 还原 head-tail 顺序 -> redistribute(src=S(1), dst=S(0))"]
        UA --> UI --> UC --> UP
    end

    subgraph TB["轨道 B: ContextParallelRouting (不复原顺序, 原地路由)"]
        RC["context_parallel_conv_history: 按 tail_sources 抽尾 -> conv_sources 填 [max_subseq, W-1=2, C]"]
        RS["本地各片段末子序列算 FP32 仿射摘要 [slots=2, HV, V+K, K] -> all-gather"]
        RF["compose_entry_states 按 predecessors/entry_sources 从 0 折叠入口态 [max_subseq, HV, V, K]"]
        RK["context_parallel_kda/gdn 本地算完输出 (丢弃 exit_state, 仅保留 [S/CP, H, V])"]
        RC --> RS --> RF --> RK
    end

    X0 & X1 & X2 & X3 --> UA
    X0 & X1 & X2 & X3 --> RC
```

</details>

### 双轨 4-GPU 逐步快照表（Head-Tail，回答五个具体问题）

**来源标注**：轨道 A 的 `redistribute` 与置换逻辑见 torchtitan 源码。轨道 B 的槽位和 `tail_sources`、`conv_sources`、`entry_sources` 按上游 Attention Gym v0.0.21 的 `ContextParallelRouting` 构造逻辑推演。图中槽号由本例算出，未运行多卡内核。

只追踪文档 B。B4 落在 R0，按 rank 减一找不到前驱，那它该读哪些槽？

![B4 落在 R0 的槽 1，前驱槽 5 和 3 分属 R2 与 R1](../pics/torchtitan/slots.svg)

**图 15**　扁平地址等于 2×rank+槽号。R3 的相邻块合并到地址 6，地址 7 空置。下方是逻辑顺序，B4 的 W=3 历史只需 B2、B3。末片无后继时无需发布有效前向摘要。 [高清 PNG](../pics/torchtitan/slots.png) · [源码依据](../pics/readme.md#fig-15)

| 轨道与阶段 | (1) 4 张 GPU 上当前内容与 Shape | (2) 执行什么算子 | (3) 中间状态变化 | (4) 输出结果 | (5) 省略本步会算错哪个具体 token |
| --- | --- | --- | --- | --- | --- |
| **A1. 轨道 A 进核前打包** | `G0:[A0,A1,B4,B5]`, `G1:[A2,A3,B2,B3]`, `G2:[A4,A5,B0,B1]`, `G3:[A6..A9]`；KDA 拼 `[4, H=4, F]`；GDN 拆 `packed_qk_THF`（`key_head_dim`）与 `packed_vab_THF`（`value_head_dim`） | `cat` + `spmd.redistribute(src=S(0), dst=S(1))`（GDN 做两组 all-to-all） | 布局由 `S(0)` 切 token 改为 `S(1)` 切头；此时 16 个 token 仍在 head-tail 乱序 | 每卡拿到全 16 token 的乱序缓冲：KDA `H/CP=1`；GDN `H_k/CP=1, H_v/CP=2` | 省略后 `G1/G2/G3` 缺前驱历史与状态，**`A2..A9, B2..B5`** 全错 |
| **A2. 轨道 A 逆置换复原** | 4 张卡都持有乱序 16 token 的各自头分片 | `inverse_permutation` 索引重排 + `split` 回 `q,k,v,gate,beta` | 序列恢复严格时间序 `[A0..A9, B0..B5]`，对齐全局 `cu_seqlens=[0,10,16]`；`A_log`、`dt_bias` 与卷积权重以 CP-local 头视图读取 | 有序的 `q/k/v`、raw `gate`、raw `beta` | 若漏掉逆置换（误用 Full-Attention `Ulysses` 假设），除 `A0, A1` 外几乎全部 token 都会受错误邻接或错误递推前序影响（例如 `B4/B5` 误接 `A0/A1`，`A2/A3` 误接 `B4/B5`，`A8/A9` 递推混入 `B0/B1`） |
| **A3. 轨道 A 计算与还原** | 全序列有序头分片，shape `[16, H_loc, D]` | 本地 `conv1d` + `chunk_kda`/`chunk_gdn`（GDN 将 `q,k,v` 拼回 `mixed_qkv_TC`） | 无跨 rank 状态交换；全局 `varlen` 保证 `B0` 处卷积与递推自然清零 | 输出按 `permutation` 排回 head-tail，再 `redistribute(src=S(1), dst=S(0))` 回 `[4, H, V]` | 若漏掉回置换 `permutation`，输出 token 与外层 `output_gate` `z` 错位，**全 16 个 token** 与残差流错配 |
| **B1. 轨道 B 卷积 Halo** | `G0` 段0`[A0,A1]`/段1`[B4,B5]`；`G1` 段0`[A2,A3]`/段1`[B2,B3]`；`G2` 段0`[A4,A5]`/段1`[B0,B1]`；`G3` 段0`[A6..A9]`/段1 空 | `context_parallel_conv_history(x, routing, cp_group)`（KDA 拼 `qkv` 1 次，GDN 对 `q/k/v` 各 1 次共 3 次） | 沿 `tail_sources` 从每段**最后子序列**取尾 `W-1=2` token 并 all-gather，再按 `conv_sources` 填入 `[max_subseq=3, 2, C]`（短尾补零） | `G1.f0` 得 `[A0,A1]`；`G2.f0` 得 `[A2,A3]`；`G3.f0` 得 `[A4,A5]`；`G1.f1` 得 `[B0,B1]`；`G0.f1` 得 `[B2,B3]`；`G0.f0` 与 `G2.f1` 为 `[0,0]` | 省略 halo 会使 **`A2, A3, A4, A5, A6, A7, B2, B3, B4, B5`** 卷积失真；若忽略 `Doc B` 边界，**`B0, B1`** 会被错染 |
| **B2. 轨道 B 仿射摘要 All-Gather** | 保持原 head-tail token 布局不变，头完整（`H_k=4, H_v=8`） | `context_parallel_chunk` 准备步 + 摘要 all-gather | 每段**最后子序列**贡献 FP32 仿射映射 `H_out = H_in A + B`（`[B; A]` 打包为 `[slots=2, HV, V+K, K]`）；all-gather 后每卡得到 `[world=4, slots=2, HV, V+K, K]` | 全组共享的仿射摘要表；`predecessors`/`successors` shape 为 `[slots=2, world*slots-1=7]` | 省略后每段都以为 `H_in = 0`，**`A2..A9`** 丢 `Doc A` 前序，**`B2..B5`** 丢 `Doc B` 前序 |
| **B3. 轨道 B 折叠与本地算核** | 本地 span `cu_seqlens`（shape `[max_subseq+1=4]`）+ `entry_sources` | `compose_entry_states`（IEEE FP32 matmul）+ 本地 `context_parallel_kda/gdn` | 从零折叠入口态 `[max_subseq=3, HV, V, K]`：`G0.f0=0`, `G1.f0=S(A0..A1)`, `G2.f0=S(A0..A3)`, `G3.f0=S(A0..A5)`, **`G2.f1=0`**（`B0` 重置）, `G1.f1=S(B0..B1)`, `G0.f1=S(B0..B3)` | 输出 `[4, HV, V]`；退出态 `[max_subseq, HV, V, K]` 被 `chunk_heads` **直接丢弃**（`routing.terminal` 未消费） | 若跨文档未按 `entry_sources` 归零，**`B0..B5`** 全被 `Doc A` 污染；反向同理用每段**首子序列** reverse summary + `compose_exit_cotangents` |

如果切换回 **contiguous 连续分片**（`slots = 1`, `max_subsequences = 2 + 1 - 1 = 2`），最刁钻的卡变成 `GPU 2: [A8, A9, B0, B1]`：它的 `conv_sources` 给 `A8, A9` 填入来自 `GPU 1` 的 `[A6, A7]`，在 `B0` 处归零重启；它传给 `GPU 3: [B2..B5]` 的尾摘要和卷积 tail **只来自最后一个子序列 `[B0, B1]`**，所以 `GPU 3` 拿到的是干净的 `[B0, B1]` 与 `S(B0..B1)`，绝不会混入 `Doc A`。

### 门控载荷、层边界与 CUDA Graph 容量

**源码事实**：两条路线共享一条极聪明的省账：**输出门 `z`**（KDA 的 `output_gate`、GDN 的 `gate_THV`）根本不进入 `InnerAttention`。外层 `KDA.forward` 直接把 `output_gate` 送进 `output_norm`，GDN 也把 `gate_THV` 留在 `in_proj` 之外，只在 CP 内部传递 `q, k, v, a, b`。相比之下，raw forget gate 与 `beta` 在两条路线里命运不同：Ulysses 必须把它们随 `q/k/v` 一起 all-to-all 到头分片卡上，状态传递则让它们安静留在本地，只把它们影响后的仿射摘要发往全组。

层边界方面，Ulysses 只包住 inner attention 这一小段做 `S(0) <-> S(1)` 往返，主参数在 CP 外保持复制，进入 CP 区域时按头取本地视图（源码注释写明反向对其他 rank 的头贡献零）。状态传递连形状变换都没有，**状态绝不跨层保存**，每一层都从零状态和同一份 batch 级 permutation 重新构造入口态。

为了让不同文档切分能复用同一张 CUDA graph，torchtitan 在构造 `ContextParallelRouting` 时固定了两个静态上界：

- `slots` 固定为 `max_num_fragments`（contiguous 为 `1`，head-tail 为 `2`）；
- `max_subsequences = num_docs + max_num_fragments - 1`（上述 MWE 中 contiguous 为 `2`，head-tail 为 `3`）。

顺带记下状态 CP 元数据的一个不对称前提：`prepare_cp_linear_attention_metadata` 在 `varlen is None` **且** `permutation is None` 时会直接抛错，因为没有 permutation 时它不能凭空构造元数据；只有 `permutation is not None` 且 `varlen is None` 时，它才会把整条 packed 序列当成单一文档、用 `[0, permutation.shape[1]]` 生成全局 offsets。Ulysses 线性路径没有这条 `varlen` 前置条件。

### Conv1d 初始化、内核派发、精度与 KDA/GDN 差异

**源码事实**：`InnerKDA` 和 `InnerGDN` 的 `build_attention_metadata` 都把 `num_conv_history_tokens` 设为 `conv_kernel_size - 1`。注意基类的 `short_convolution` 里直接写了 `del routing`，它只认 `cu_seqlens`。因此状态 CP 子类的做法是「先调 `context_parallel_conv_history` 算出可微的 `initial_state`，检查 `routing.tail_sources.shape[1] == conv_kernel_size - 1`，显式 `assert initial_state is None` 禁止外部自定义初态，再带着本地 `cu_seqlens` 调基类并把 routing 丢掉」。KDA 的 depthwise 权重是 `[C, 1, W]`（调用时取 `[:, 0]` 得 `[C, W]`），核宽为 `1` 时 Attention Gym 不构造历史。

内核派发与精度层面有四条硬细节值得钉死：

- **`chunk_kernel_options` 派发条件**：只有当 `q` 在 CUDA、未启用 deterministic、未启用 batch-invariant、`q.shape[0] == 1` 且 dtype 为 FP16/BF16 时，backend 才选 `"auto"`，否则一律强制 `"fused"`（因为 `"auto"` 会忽略前几项约束）。
- **KDA 与 GDN 的精度不对称**：两者 Config 都把 `A_log` 和 `dt_bias` 放进 `preserve_dtype_params`；`KDAKernel.prepare_inputs` 进一步把 `A_log`、`dt_bias` 和 `beta` 全部显式 `.float()`，而 GDN 的 `_compute_gdn_gates` 只把 `g` 提到 FP32，`beta` 保留 `b_TH` 原 dtype。Attention Gym 侧的仿射摘要固定 FP32，`merge_state` 和 `compose_summaries` 运行在 **IEEE FP32 matmul** 作用域里，既避开 TF32 的摘要组合漂移，也避开昂贵的 FP64。
- **KDA 固定 `exact_recompute=True`**：`context_parallel_kda` 的前向选项硬编码了 `exact_recompute=True`，而 `context_parallel_gdn` 没有这个固定项。
- **batch-invariant 的缺口**：非 CP 的 `GDNKernel.forward` 在 batch-invariant 模式下会切到显式 recurrent GDN 分支，但 CP 的 `gdn_core` 直接调用 `context_parallel_gdn`，不经过该分支。

| 配置与行为差异 | KDA | GDN |
| --- | --- | --- |
| `head_dim=128` 校验 | `InnerKDA.Config` 与 `KDA.Config` 均在 Config 层强制 `head_dim=128` | 无 Config 层校验；Qwen3.5 flavor 注释提示 SM80+ fused chunk GDN 需 `K=V=128` |
| 门下界配置 | `KDAKernel.Config.lower_bound` 默认 `-5.0`，必须落在 `[-5, 0)` | 无对应 bound 配置 |
| Q/K 与 V 头数 | 共用同一个 `n_heads` | Q/K 用 `n_key_heads`；V、`g`、`beta` 与摘要 `HV` 用 `n_heads`，要求 `n_heads % n_key_heads == 0` |
| 卷积 halo all-gather 次数 | `run_stages` 拼接 `q,k,v` 后调 **1 次**深度卷积 | `run_stages` 对 `q, k, v` 各做 **1 次**，前向共 **3 次** halo all-gather |
| 注意力 `scale` | CP 调用未显式传 `scale` | CP 调用显式传 `key_head_dim ** -0.5` |
| batch-invariant 分支 | 无额外 recurrent 前向分支 | 非 CP 走显式 recurrent 分支，CP 直接绕过 |

### 状态摘要与卷积 Halo 的量级估算

**公式推导（未做 GPU 实测）**：设 `C` 为 CP 组大小、`slots` 为每 rank 片段槽位数、`H_loc` 为单次 kernel 调用处理的本地 value heads、`K`/`V` 为头维度。FP32 仿射摘要（4 字节/元素）在前向一次 all-gather 后的**每 rank 结果张量大小**（非网络实测发送量）为：

$$
B_{\mathrm{gather}} = 4 \cdot C \cdot \mathrm{slots} \cdot H_{\mathrm{loc}} \cdot (V + K) \cdot K \quad \text{(Bytes)}
$$

反向还有一次同形状的 reverse-summary all-gather。代入 Kimi K3 KDA 参数（`n_heads = 96, K = V = 128`）：

- 假设 `TP = 4, CP = 8`、contiguous（`slots = 1, H_loc = 24`）：`4 × 8 × 1 × 24 × 256 × 128 = 25,165,824` 字节，约 **24 MiB**；
- Kimi K3 的 1M recipe 设 `CP = 32` 且未覆写 TP（默认 `TP = 1, H_loc = 96`）：contiguous 下 `4 × 32 × 1 × 96 × 256 × 128 = 402,653,184` 字节，约 **384 MiB**；若再开 head-tail，`slots` 从 `1` 翻到 `2`，缓冲直接翻倍至约 **768 MiB**。

卷积 tail 的 halo all-gather 另算，每 rank 结果张量约为 `dtype_bytes · C · slots · (W - 1) · C_conv` 字节。以同一个 `TP = 4, CP = 8`、contiguous、BF16（2 字节）、`W = 4`（即 `W - 1 = 3`，区别于前面 MWE 的 `W = 3`）的 KDA 为例，`C_conv = 3 × 24 × 128 = 9,216`，结果为 `2 × 8 × 1 × 3 × 9,216 = 442,368` 字节，约 **432 KiB**，远小于状态摘要。

---

## 四、`num_head_chunks`：用通信次数换峰值工作区

在 1M 上下文、`CP = 32, TP = 1` 的推演账里，状态传递路径把 `H_loc = 96` 个头一次性全塞进 `context_parallel_kda`：单份 all-gather 缓冲就高达 384 MiB（head-tail 时 768 MiB），再加上 kernel 内部的 per-head workspace，显存峰值非常紧张。

torchtitan 给出的解法是 `num_head_chunks: int = 1`。两个状态传递 Config 在 `__post_init__` 里先调 `check_num_head_chunks` 检查正整数，配置校验期再检查它整除 TP-local key heads。执行切分的 `chunk_heads` 是整个专题里最干净利落的显存换通信旋钮：

```python
# 精简自 torchtitan cp_linear_attention.py 的 chunk_heads（保留真实控制流）
def chunk_heads(
    kernel: Callable,
    *inputs_1TH: torch.Tensor,
    num_head_chunks: int = 1,
    **kwargs,
) -> torch.Tensor:
    # validate_context_parallel checks this at config time.
    assert inputs_1TH[0].shape[2] % num_head_chunks == 0
    if num_head_chunks == 1:
        return kernel(*inputs_1TH, **kwargs)[0]
    chunks = zip(*(t.chunk(num_head_chunks, dim=2) for t in inputs_1TH))
    # TODO(acisseJZhong, meta-pytorch/attention-gym#986): move head chunking
    # into Attention Gym so head chunks share a single state exchange.
    outputs_1THV = [kernel(*chunk, **kwargs)[0] for chunk in chunks]
    return torch.cat(outputs_1THV, dim=2)
```

逐行看这段逻辑：所有输入张量的形状都是 `[1, T, H, ...]`，第 2 维就是头维。`num_head_chunks == 1` 时直接快路径返回 `kernel(...)[0]`（丢弃第 1 项退出状态）；大于 1 时，把每个输入沿 `dim=2` 均分成 `num_head_chunks` 段，用 `zip` 对齐后依次调用 `context_parallel_kda` 或 `context_parallel_gdn`，最后沿头维 `cat` 回完整输出。**代价藏在循环里**：因为切分发生在 torchtitan 外层而不是 Attention Gym 内部，每次调用都会各自触发完整的摘要计算和状态 all-gather，源码自己也在这一行留了 TODO，指出将来应该下沉到 Attention Gym 共享一次状态交换。

下图与对照表用 MWE 的头配置（`H_k = 4, H_v = 8`）演示 `num_head_chunks = 2`（并对照 `1` 与 `4`）如何劈开单次峰值、却把调用与集合通信次数成倍放大：

![k0、k1 带 v0 到 v3 先算，余下四头第二轮算，沿头轴拼回](../pics/torchtitan/chunks.svg)

**图 16**　紫格按 T×值头排列，每格代表 V 个通道。固定 slots 与 dtype，分两次调用会增加启动次数。图中未假设总峰值显存减半。 [高清 PNG](../pics/torchtitan/chunks.png) · [源码依据](../pics/readme.md#fig-16)

<details>
<summary>展开流程图 · 分头调用与拼接</summary>

```mermaid
flowchart LR
    IN["输入张量 [1, T, H_k=4 / H_v=8, D]"] --> CH{"num_head_chunks = 2 (沿 dim=2 切头)"}
    CH -->|"Chunk 0 (H_k=2, H_v=4)"| K0["context_parallel_kda/gdn 第 1 次调用 (1/2 workspace + 第 1 次 1/2 大小摘要 all-gather)"]
    CH -->|"Chunk 1 (H_k=2, H_v=4)"| K1["context_parallel_kda/gdn 第 2 次调用 (1/2 workspace + 第 2 次 1/2 大小摘要 all-gather)"]
    K0 -->|"输出 [1, T, 4, V], 丢弃 exit_state"| CAT["torch.cat(..., dim=2) -> [1, T, H_v=8, V]"]
    K1 -->|"输出 [1, T, 4, V], 丢弃 exit_state"| CAT
    NOTE["TODO: 目前未共享状态交换, all-gather 与 kernel 启动各执行 2 次"] -.-> K0
    NOTE -.-> K1
```

</details>

| `num_head_chunks`（假设 `H_k=4, H_v=8, TP=1`） | 单次调用头数 (`H_k / H_v`) | 单次 kernel workspace（公式推导） | 单次摘要 all-gather 缓冲（公式推导） | `context_parallel_*` 与摘要 all-gather 执行次数 | 总摘要通信字节数 |
| --- | --- | --- | --- | --- | --- |
| `1`（默认） | `4 / 8` | `1×` 基准 | `1×` 基准 | `1` 次前向（+ `1` 次反向） | `1×` 总量 |
| `2` | `2 / 4` | `1/2` | `1/2` | `2` 次前向（+ `2` 次反向） | **`1×` 总量（未缩小）** |
| `4` | `1 / 2` | `1/4` | `1/4` | `4` 次前向（+ `4` 次反向） | **`1×` 总量（未缩小）** |

**源码事实**：当前所有生产 recipe 均未设置 `num_head_chunks`（保持默认 `1`），显式设置只出现在配置校验单元测试中。此外，`chunk_heads` 按 chunk 累加 all-gather 触发次数的行为尚未在真实 CUDA graph 捕获下实测验证。

---

## 五、13 个容易踩坑的硬约束与注释漂移（Gotchas）

把前面散落的边界收拢成一张排查清单，每一条都来自静态源码核验：

### A. 头数、Chunk 与序列长度整除

1. **Ulysses 线性路径没有 KV 头复制例外**：`n_heads` 必须被 `TP × CP` 整除；GDN 的 `n_key_heads` 同理。例外判定只认 `UlyssesInnerAttention` 子类，而 `UlyssesInnerKDA/GDN` 不是它的子类。
2. **`num_head_chunks` 用 floor 整除检查本地 key heads**：校验层使用 `num_key_heads // TP` 做整除判断，但自身不额外校验 `n_key_heads % TP == 0`。若别处缺少 TP sharding 兜底，只能靠 `chunk_heads` 运行时的 `assert inputs_1TH[0].shape[2] % num_head_chunks == 0` 再挡一次。
3. **总 token 数整除与切点自由度**：`get_token_fragments` 和 `shard_tensors` 要求 packed 后总 token 数能被 `CP` 整除；`HeadTailCPLoadBalancer` 构造期额外要求 `seq_len % (2 * cp_size) == 0`。fragment 切点不必对齐 document 边界或 64-token chunk，Attention Gym 会按文档把 fragment 切分成 subsequence。
4. **状态 CP 把每 rank 的 fragment 上界硬编码成 1 或 2**：`max_num_fragments = 1 if permutation is None else 2`。校验层只显式拒绝 PTRR，不检查其他自定义 balancer 是否产生超过 2 段；若自定义 permutation 越界，要等到 Attention Gym 的 routing slots 检查才报错。

### B. Load Balancer 与元数据契约

5. **纯线性模型配 Head-Tail 会静默退化为 contiguous**：`Decoder._cp_shard` 只从 `first_full_attention` 读取 balancer，为 `None` 时打印 warning 并退回 contiguous；而校验层在 PTRR 检查后直接 `continue`，不会拒绝「纯线性 + head-tail」配置。
6. **Ulysses 基类拒绝 permutation，但线性子类专门放行**：基类 `Ulysses.prepare_cp_metadata` 在 `permutation is not None` 时报错；`UlyssesInnerKDA/GDN` 重写为 `prepare_ulysses_linear_attention_metadata`，通过 `UlyssesLinearAttentionMetadata` 在 all-to-all 前后置换恢复顺序。
7. **状态传递 contiguous CP 强依赖全局 `VarlenAttentionMetadata`**：当 `varlen is None` 且 `permutation is None` 时 `prepare_cp_linear_attention_metadata` 直接抛错（不能凭空造 metadata）；仅在 `permutation is not None` 时才会把整条 packed 序列视作单文档、用 `[0, permutation.shape[1]]` 生成 offsets。Ulysses 线性路径无此要求。
8. **`AllGatherKVFlex` 引入更严的 Q block 整除要求**：其元数据准备要求 `global_q_len % (cp_size * q_block_size) == 0`。混合模型同时含两类注意力时，启动会受这一更严约束支配。

### C. 入口类型与平台约束

9. **状态 CP `forward` 类型严格且会丢弃传入的 `cu_seqlens`**：误传 Ulysses 元数据会在进核前抛 `ValueError`。KDA/GDN 的 core 随后执行 `del cu_seqlens`，仅使用 `routing.cu_seqlens`（KDA 源码注释称丢弃「全局 packed-sequence offsets」，但 `forward` 实际传进去的本就是 `routing.cu_seqlens`）。同时 `short_convolution` 显式 `assert initial_state is None`，禁止外部注入卷积初态。
10. **KDA 的 SM90+ 平台要求未前移到 Config 校验**：Kimi K3 README 明确标注 KDA 使用的 Attention Gym kernel 需要 CUDA capability 9.0 或更高，但 `KDAKernel.prepare_inputs` 只检查 `q.is_cuda`，Config 层也没有 capability 校验；低版本 GPU 直到调 kernel 时才会报错。

### D. 注释与实现不一致（读代码防误导）

11. **`ParallelismConfig` 文档声称 Ulysses 不用 load balancer 也不切元数据**：该说明只对 full-attention Ulysses 成立，对 `UlyssesInnerKDA/GDN` 不成立（单测专门验证了线性 Ulysses 配合 head-tail 可以通过校验）。
12. **校验层注释称线性注意力可共享 permutation，但生成只挂在 full attention 上**：这正是 Gotcha 5 的根因，纯线性模型虽能通过校验，运行时却拿不到共享 permutation。
13. **`ParallelismContext.seq_len_divisor` 注释称 load balancing 默认开启**：该属性固定返回 `tp * (cp * 2)`，但 `ParallelismConfig` 默认 `context_parallel_load_balancer = None`。这个保守的 `2 * CP` 因子在部分 graph trainer 路径中仍被要求，不能把它当作「已开启 head-tail」的证据。

---

## 六、两个反事实追问

### 追问 1：为什么 torchtitan 是目前唯一实现 `num_head_chunks` 的仓库？把它从 `1` 调到 `2` 再到 `4`，工作区与通信会怎样变化？

- **源码事实**：只有 torchtitan 在 `ContextParallelInnerKDA/GDN` 中暴露了 `num_head_chunks` 并实现了 `chunk_heads`；当前默认均为 `1`，且源码明文留了「尚未共享状态交换」的 TODO。
- **公式推导（未做 GPU 实测）**：设 `num_head_chunks = c`（整除 TP-local key heads）。每调用一次，单次 kernel workspace 与单次 all-gather 接收缓冲均缩为 `1/c`；但 `context_parallel_kda/gdn` 启动次数、摘要计算调用次数与前后向摘要 all-gather 集合通信次数全部乘以 `c`。在无重叠的串行循环里，**总通信字节数不变（仍为 `c × (B_gather / c) = B_gather`），总延迟成本却因为多出了 `c - 1` 轮 kernel 启动与集合通信握手（latency + launch overhead）而上升**。以 Kimi K3 `TP = 1, CP = 32, H_loc = 96`（head-tail `slots = 2`，单次总缓冲约 768 MiB）为例：`c = 1` 时单次缓冲 768 MiB / 1 次 all-gather；`c = 2` 时单次缓冲 384 MiB / 2 次 all-gather；`c = 4` 时单次缓冲 192 MiB / 4 次 all-gather。
- **合理推断 / 作者个人判断**：为什么其他仓库大多没急着加这个旋钮？一方面，torchtitan 的 Kimi K3 1M recipe 走了极端的 `CP = 32, TP = 1`（`H_loc = 96` 全压在单卡），而且同时开了 head-tail 把 `slots` 翻倍，状态缓冲和 workspace 很容易比常规 `TP > 1` 的配置更先撞上显存墙；另一方面，`chunk_heads` 只是把 Attention Gym 当黑盒做的外层快速止血方案，真正兼顾低显存与单次通信的做法，仍然是把头分块下沉进 Attention Gym 内核内部并共享状态交换。

### 追问 2：如果线性 Ulysses 照搬 Softmax `UlyssesInnerAttention` 的 `repeat_interleave` 来复制 KV 头，会在哪一步坏掉？

- **源码事实**：`validate_context_parallel` 用 `issubclass(cp_inner_attention, UlyssesInnerAttention)` 精准挡住了线性 Ulysses 的 KV 复制路径；同时 `UlyssesInnerGDN` 在打包时必须把 `q, k` 放进 `packed_qk_THF`（按 `key_head_dim`），把 `v, a, b` 放进 `packed_vab_THF`（按 `value_head_dim`），且 KDA/GDN 还会把卷积权重、`A_log`、`dt_bias` 作为 CP-local 头视图切开。
- **机制推演（合理推断）**：Softmax GQA 里，K/V 没有任何跨时间步的内部状态，也没有绑定在每个头通道上的 depthwise `conv1d`，所以复制一份 K/V 给相邻 rank 的 Q 头去算 `QK^T V`，语义完全等价且反向自然累加梯度。但在 GDN/KDA 里，强行做 `repeat_interleave` 会接连撞上三堵墙：
  1. **状态与值头绑定**：GDN 的递推状态维度是 `[H_v, V, K]`，衰减门 `a` 和更新率 `b` 也挂在 `H_v` 维上。仅复制 `k` 而不同步重组 `q/k/v/a/b` 的头组对齐关系，会导致 `packed_qk_THF` 和 `packed_vab_THF` 的切分结果不再对应同一组 GVA 头。
  2. **卷积通道与参数视图错位**：短卷积权重和 `A_log`/`dt_bias` 按 CP-local 头视图切片；若在 all-to-all 前复制 key 头，同一份卷积权重和参数会映射到重复的输入通道上，不仅多做无意义的卷积与递推计算，还要额外处理反向梯度归约回原始唯一参数头的映射语义（而源码当前注释依赖的是「反向对其他 rank 的头贡献零」）。
  3. **载荷翻倍却未解根因**：即便把重复计算和参数映射全部打补丁修通，复制 `k`（或同时复制 `q/k`）会直接让 `S(0) -> S(1)` 的 all-to-all 载荷按 `cp_size // n_key_heads` 放大，却在超长上下文里白白把完整序列 `S` 展开在多张卡上，不如直接切到 Attention Gym 的状态传递 CP 来得干净。

---

## 七、可迁移的分布式系统设计原则

1. **把 CP 策略收拢到最窄的算子接口上，用类型替换隔离异构模块。**
   torchtitan 没有维护两份 Transformer decoder，而是只替换 `InnerAttention.Config` 并让 `ContextParallelTransform` 限定在 `layers` / `mtp_layers`。这让同一模型可以给 MLA 用 Ulysses、给 KDA/GDN 用状态传递，同时自动放过视觉塔。
2. **配置期校验必须与运行时真实分支同源。**
   本文盘点出的多条 Gotchas（Gotcha 5/12 的纯线性 head-tail 退化、Gotcha 11 的注释漂移、Gotcha 10 的 SM90+ 缺口）本质都是同一类问题：校验逻辑、文档注释与运行时 `_cp_shard` / kernel 分别写了三份判断。分布式并行配置越复杂，越应让「能否生成 permutation」「硬件 capability 是否满足」成为单一事实源。
3. **跨文档并行要优先保证「固定形状元数据」，把变长语义编码进路由表。**
   Attention Gym 用 `slots` 与 `max_subsequences = num_docs + max_num_fragments - 1` 固定了 `ContextParallelRouting` 的张量形状，使 CUDA graph 能够跨不同文档分布复用。同时，把仿射摘要锁定在 IEEE FP32 matmul 作用域里归并，是在数值稳定性（避开 TF32）与成本（避开 FP64）之间很克制的折中。
4. **对外部内核库用懒加载 Facade 解耦导入期，但要在构造期显式 Fail-Fast。**
   `attn_gym` facade 用 `_EXPORTS` + `_MissingKernel` 允许无 GPU、无 `attn-gym` 依赖的环境正常导入模块和跑 CPU 校验单测，同时靠 `require_attn_gym` 防止缺失后端溜进训练循环。

---

## 附录：参考源码与核验口径

### A. 版本基线与 Fork 差异

- **上游 TorchTitan 基线**：`pytorch/torchtitan` commit `e57a7673ce03815fcf08097672f6d70590c522dc`。
- **本地 PraMamba Fork 核对**：HEAD `a95d3db86aebc51560918411bb2a2a93b0bc1d57`。执行 `git diff --name-status e57a7673ce03815fcf08097672f6d70590c522dc HEAD` 共 62 个条目，全部为新增（`A`）且均位于 `.claude/` 与 `.codex/` 开发工具目录下；正文引用的全部源码路径与行号在两个 commit 上完全一致。
- **外部依赖 Attention Gym 边界**：仓库根目录 `requirements.txt` 为指向 `.ci/docker/requirements.txt` 的符号链接，第 19 行锁定 `attn-gym[linear]==0.0.21`。Attention Gym **未在本地源码基线中展开**；相关内部符号与行号来自 `v0.0.21` wheel 与同 tag 上游 commit `8491af2a7f3a6bc619f37f5dc4050fd76695e6ea` 的逐行核对，仅作上游 tag 参考，不构成 torchtitan 本地基线事实。

### B. 审计范围与未验证项

本文是一次只读静态源码走读，未在 GPU 上运行 CP 训练或吞吐 benchmark。以下四项为静态审计无法消除的不确定性：

1. `UlyssesInnerGDN` 没有 recipe 或集成测试调用点这一结论来自全仓 grep，不排除仓库外调用；
2. `num_head_chunks` 的分析收益限于单次 kernel workspace 与单次 all-gather 缓冲区，非端到端吞吐结论，且当前 recipe 未启用；
3. `spmd.shard(parameter, cp_group, src=R, dst=S(0))` 在反向的归约实现细节属于 `spmd_types`，未继续下钻，正文仅复述源码注释；
4. 摘要 all-gather 在开启 `num_head_chunks` 后按 chunk 累加的触发行为，尚未在真实 CUDA graph 捕获下验证。

最短本地验证入口：`tests/unit_tests/cpu/models/common/test_cp_attention.py`（配置与元数据校验）与 `tests/integration_tests/h100.py`（对应 CP 集成测试，需安装匹配版本的 Attention Gym 与 CUDA 后端）。

### C. 完整固定 Commit 源码链接（按模块分组，共 135 条唯一链接）

#### 1. 依赖声明与 Attention Gym 懒加载 Facade

- `.ci/docker/requirements.txt`: [`#L19-L19`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/.ci/docker/requirements.txt#L19-L19)
- `torchtitan/models/common/attn_gym.py`: [`#L105-L144`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attn_gym.py#L105-L144)、[`#L105-L291`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attn_gym.py#L105-L291)、[`#L174-L279`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attn_gym.py#L174-L279)、[`#L267-L279`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attn_gym.py#L267-L279)、[`#L282-L291`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attn_gym.py#L282-L291)

#### 2. 配置替换、并行参数与静态校验

- `torchtitan/trainer.py`: [`#L105-L113`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/trainer.py#L105-L113)
- `torchtitan/config/parallelism.py`: [`#L55-L55`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/parallelism.py#L55-L55)、[`#L147-L152`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/parallelism.py#L147-L152)、[`#L150-L152`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/parallelism.py#L150-L152)、[`#L150-L153`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/parallelism.py#L150-L153)
- `torchtitan/config/transform/context_parallel.py`: [`#L29-L106`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/transform/context_parallel.py#L29-L106)、[`#L36-L48`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/transform/context_parallel.py#L36-L48)、[`#L93-L105`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/transform/context_parallel.py#L93-L105)
- `torchtitan/config/validation.py`: [`#L302-L306`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L302-L306)、[`#L309-L431`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L309-L431)、[`#L333-L339`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L333-L339)、[`#L340-L344`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L340-L344)、[`#L352-L364`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L352-L364)、[`#L352-L379`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L352-L379)、[`#L365-L379`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L365-L379)、[`#L381-L396`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L381-L396)、[`#L398-L400`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L398-L400)、[`#L399-L411`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L399-L411)、[`#L401-L411`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L401-L411)、[`#L422-L426`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L422-L426)

#### 3. 分布式 CP 原语、Decoder 入口与 Graph Trainer

- `torchtitan/distributed/context_parallel.py`: [`#L83-L394`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/context_parallel.py#L83-L394)、[`#L107-L111`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/context_parallel.py#L107-L111)、[`#L255-L259`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/context_parallel.py#L255-L259)、[`#L261-L288`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/context_parallel.py#L261-L288)、[`#L374-L381`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/context_parallel.py#L374-L381)
- `torchtitan/distributed/parallelism_context.py`: [`#L279-L300`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/parallelism_context.py#L279-L300)、[`#L781-L789`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/distributed/parallelism_context.py#L781-L789)
- `torchtitan/models/common/decoder.py`: [`#L461-L487`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/decoder.py#L461-L487)、[`#L512-L570`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/decoder.py#L512-L570)、[`#L526-L534`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/decoder.py#L526-L534)、[`#L526-L552`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/decoder.py#L526-L552)、[`#L572-L591`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/decoder.py#L572-L591)
- `torchtitan/experiments/graph_trainer/model.py`: [`#L44-L54`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/experiments/graph_trainer/model.py#L44-L54)

#### 4. 线性注意力 CP 核心实现（公共层、KDA、GDN 与 Ulysses 基类）

- `torchtitan/models/common/attention/cp_attention.py`: [`#L123-L137`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_attention.py#L123-L137)、[`#L474-L543`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_attention.py#L474-L543)、[`#L481-L491`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_attention.py#L481-L491)、[`#L494-L543`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_attention.py#L494-L543)
- `torchtitan/models/common/attention/linear_attention.py`: [`#L45-L83`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/linear_attention.py#L45-L83)、[`#L62-L83`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/linear_attention.py#L62-L83)
- `torchtitan/models/common/attention/cp_linear_attention.py`: [`#L34-L192`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L34-L192)、[`#L57-L76`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L57-L76)、[`#L120-L130`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L120-L130)、[`#L138-L156`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L138-L156)、[`#L144-L156`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L144-L156)、[`#L170-L192`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L170-L192)、[`#L183-L184`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L183-L184)、[`#L186-L187`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L186-L187)、[`#L186-L192`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L186-L192)
- `torchtitan/models/common/attention/cp_kda.py`: [`#L40-L40`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L40-L40)、[`#L40-L274`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L40-L274)、[`#L47-L56`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L47-L56)、[`#L78-L90`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L78-L90)、[`#L91-L122`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L91-L122)、[`#L99-L110`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L99-L110)、[`#L99-L122`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L99-L122)、[`#L125-L164`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L125-L164)、[`#L134-L145`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L134-L145)、[`#L181-L184`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L181-L184)、[`#L181-L235`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L181-L235)、[`#L191-L203`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L191-L203)、[`#L215-L218`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L215-L218)、[`#L250-L253`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L250-L253)、[`#L267-L274`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_kda.py#L267-L274)
- `torchtitan/models/common/attention/cp_gdn.py`: [`#L41-L41`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_gdn.py#L41-L41)、[`#L41-L305`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_gdn.py#L41-L305)、[`#L87-L139`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_gdn.py#L87-L139)、[`#L144-L186`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_gdn.py#L144-L186)、[`#L153-L164`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_gdn.py#L153-L164)、[`#L211-L215`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_gdn.py#L211-L215)、[`#L211-L267`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_gdn.py#L211-L267)、[`#L269-L305`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_gdn.py#L269-L305)、[`#L280-L281`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_gdn.py#L280-L281)、[`#L288-L303`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_gdn.py#L288-L303)

#### 5. KDA 与 GDN 基础算子实现

- `torchtitan/models/common/attention/kda.py`: [`#L62-L71`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/kda.py#L62-L71)、[`#L110-L137`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/kda.py#L110-L137)、[`#L110-L424`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/kda.py#L110-L424)、[`#L120-L121`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/kda.py#L120-L121)、[`#L149-L153`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/kda.py#L149-L153)、[`#L155-L172`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/kda.py#L155-L172)、[`#L232-L245`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/kda.py#L232-L245)、[`#L265-L283`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/kda.py#L265-L283)、[`#L311-L344`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/kda.py#L311-L344)、[`#L337-L340`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/kda.py#L337-L340)、[`#L394-L424`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/kda.py#L394-L424)
- `torchtitan/models/common/attention/gdn.py`: [`#L319-L358`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/gdn.py#L319-L358)、[`#L374-L391`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/gdn.py#L374-L391)、[`#L447-L498`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/gdn.py#L447-L498)、[`#L447-L711`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/gdn.py#L447-L711)、[`#L471-L488`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/gdn.py#L471-L488)、[`#L500-L517`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/gdn.py#L500-L517)、[`#L519-L557`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/gdn.py#L519-L557)、[`#L592-L598`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/gdn.py#L592-L598)、[`#L592-L600`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/gdn.py#L592-L600)、[`#L627-L638`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/gdn.py#L627-L638)、[`#L682-L710`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/gdn.py#L682-L710)

#### 6. 模型 Flavors、README、Recipes 与测试入口

- `torchtitan/models/kimi_k3/README.md`: [`#L14-L16`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/kimi_k3/README.md#L14-L16)、[`#L48-L53`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/kimi_k3/README.md#L48-L53)
- `torchtitan/models/kimi_k3/flavors.py`: [`#L800-L818`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/kimi_k3/flavors.py#L800-L818)
- `torchtitan/models/qwen3_5/README.md`: [`#L71-L77`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/qwen3_5/README.md#L71-L77)
- `torchtitan/models/qwen3_5/flavors.py`: [`#L711-L720`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/qwen3_5/flavors.py#L711-L720)、[`#L718-L720`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/qwen3_5/flavors.py#L718-L720)
- `torchtitan_recipes/models/kimi_k3.py`: [`#L416-L424`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan_recipes/models/kimi_k3.py#L416-L424)、[`#L666-L668`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan_recipes/models/kimi_k3.py#L666-L668)
- `torchtitan_recipes/tests/graph_trainer/numerics.py`: [`#L325-L357`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan_recipes/tests/graph_trainer/numerics.py#L325-L357)
- `tests/integration_tests/h100.py`: [`#L90-L115`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/tests/integration_tests/h100.py#L90-L115)、[`#L90-L205`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/tests/integration_tests/h100.py#L90-L205)、[`#L118-L142`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/tests/integration_tests/h100.py#L118-L142)、[`#L145-L205`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/tests/integration_tests/h100.py#L145-L205)
- `tests/unit_tests/cpu/config/test_context_parallel_validation.py`: [`#L294-L363`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/tests/unit_tests/cpu/config/test_context_parallel_validation.py#L294-L363)
- `tests/unit_tests/cpu/models/common/test_cp_attention.py`: [`#L952-L1031`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/tests/unit_tests/cpu/models/common/test_cp_attention.py#L952-L1031)、[`#L1005-L1020`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/tests/unit_tests/cpu/models/common/test_cp_attention.py#L1005-L1020)、[`#L1027-L1031`](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/tests/unit_tests/cpu/models/common/test_cp_attention.py#L1027-L1031)

#### 7. 上游 Attention Gym（tag `v0.0.21`，commit `8491af2a7f3a6bc619f37f5dc4050fd76695e6ea`，未在本地展开）

- `attn_gym/linear/context_parallel.py`: [`#L7-L19`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L7-L19)、[`#L7-L926`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L7-L926)、[`#L21-L26`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L21-L26)、[`#L28-L45`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L28-L45)、[`#L46-L55`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L46-L55)、[`#L100-L103`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L100-L103)、[`#L152-L157`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L152-L157)、[`#L176-L214`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L176-L214)、[`#L285-L343`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L285-L343)、[`#L686-L699`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L686-L699)、[`#L702-L724`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L702-L724)、[`#L812-L852`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L812-L852)、[`#L854-L868`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L854-L868)、[`#L871-L904`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L871-L904)、[`#L892-L897`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L892-L897)
- `attn_gym/linear/kda/context_parallel.py`: [`#L25-L52`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/kda/context_parallel.py#L25-L52)
- `attn_gym/linear/gdn/context_parallel.py`: [`#L25-L47`](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/gdn/context_parallel.py#L25-L47)

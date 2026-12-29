# 线性注意力 CP 图解索引

[返回主文](../readme.md) · [读图约定](#legend)

第一次读可顺着图 01、02、03、04、05 追完一个 token 的两条路线。随后用图 06、07 检查布局假设，用图 08 估算通信量。图号在整个专题内唯一，分篇依照机制复用。

| 文章 | 插图 |
|---|---|
| [主文](../readme.md) | [01](#fig-01) · [02](#fig-02) · [03](#fig-03) · [04](#fig-04) · [05](#fig-05) · [10](#fig-10) · [08](#fig-08) · [06](#fig-06) · [07](#fig-07) · [23](#fig-23) |
| [AReaL](../frameworks/areal.md) | [19](#fig-19) · [20](#fig-20) · [30](#fig-30) |
| [Automodel](../frameworks/automodel.md) | [25](#fig-25) · [26](#fig-26) · [27](#fig-27) · [29](#fig-29) |
| [生态对照](../frameworks/ecosystem-reference.md) | [23](#fig-23) · [21](#fig-21) · [31](#fig-31) |
| [Flash Linear Attention](../frameworks/flash-linear-attention.md) | [09](#fig-09) · [10](#fig-10) · [11](#fig-11) · [32](#fig-32) · [31](#fig-31) |
| [Megatron-LM](../frameworks/megatron-lm.md) | [17](#fig-17) · [18](#fig-18) · [14](#fig-14) |
| [slime 与 ms-swift](../frameworks/slime-and-ms-swift.md) | [22](#fig-22) · [28](#fig-28) · [03](#fig-03) · [04](#fig-04) · [23](#fig-23) |
| [TorchTitan](../frameworks/torchtitan.md) | [06](#fig-06) · [15](#fig-15) · [16](#fig-16) |
| [VeOmni](../frameworks/veomni.md) | [24](#fig-24) · [04](#fig-04) · [23](#fig-23) |
| [verl](../frameworks/verl.md) | [12](#fig-12) · [32](#fig-32) · [13](#fig-13) · [31](#fig-31) |

<a id="legend"></a>

## 读图约定

每卡对应一个 CP rank，R0 到 R3 均为组内编号。默认 batch 为 1，TP 为 1，S 为 16，A 有 10 个 token，B 有 6 个，边界为 [0,10,16]。卷积宽度 W 取 3，GDN 的四个 key head 各带两个 value head。图里 k1 与 v2、v3 配对。KDA 对称例改用四头。换例在图上或紧邻的图注给出新输入。短序列用于手算，实际 kernel 对 tile、硬件和编译环境的约束见各分篇。

| 对象 | 画法和读法 |
|---|---|
| 文档与 token | 薄荷绿 A，琥珀色 B，格内为文档内下标。窄矩阵用轴名或边标保留身份。全局位置从 0 开始，区间右开。 |
| GPU / rank | 深底白字 R，行或列表示持有者。必须结合当前轴读，R2 不固定对应某段 token。 |
| 文档边界 | 双竖线分开相邻文档。新文档从零起算。空槽用短横，数值零写 0，填充用 P 或灰色带。 |
| Tensor / matrix | 标轴、维度与固定切片。相同宽度的编号格表示索引，带数量标尺的长条才按比例。 |
| Head | k / v 加头号。相邻两个 v 归同一个 k。蓝边标出选中的列、分组或数据副本。 |
| State | 紫色带标量或矩阵，H 是写入，M 是转移。文档重置切断跨段依赖。 |
| KV cache | 若讨论推理缓存，按位置保留 K、V 两排槽。这里的训练路径只画当前 K/V 激活、卷积历史和递推状态，没有虚构逐 token KV 缓存读写。 |
| Halo | 保留 token 身份，蓝框或上括线标出借来的历史。灰底 0 表示实际补零。 |
| 通信 | 实箭头按计算或数据方向，跨卡标出两端与原语。蓝虚箭头仅指数据副本。矩阵交点代替交叉连线。全组参与和本地选取分开画。 |
| 错误 | 红色、叉号或截断线只标非法读、漏项和错误对照。颜色消失时仍可读 ID 和数值。 |

每幅图下方可展开固定版本的源码和测试。小矩阵、损失、通信字节与配对数均为教学计算。

<a id="fig-01"></a>

### 01　连续分片中 R2 的第三格是新文档 B0

![连续分片中 R2 的第三格是新文档 B0](./shared/cuts.svg)

横读一行，再换到下一张卡。A4、A8、B2 都要向左找历史。B0 与 A9 同卡，却不能继承它。

[SVG](./shared/cuts.svg) · [高清 PNG](./shared/cuts.png) · [主文](../readme.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [flash-linear-attention · context.py · 6ec098871 L85–124](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L85-L124)
- [flash-linear-attention · test_cp_context.py · 6ec098871 L43–54](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/tests/context_parallel/test_cp_context.py#L43-L54)

</details>

<a id="fig-02"></a>

### 02　A8 借 A6、A7 得 24，B0 只读自身得 11

![A8 借 A6、A7 得 24，B0 只读自身得 11](./shared/windows.svg)

读左边两格，蓝框表示跨卡借入。若漏掉文档边界，B0 会把 A8、A9 也加进来，得到 30。这里只演算卷积的线性部分。

[SVG](./shared/windows.svg) · [高清 PNG](./shared/windows.png) · [主文](../readme.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [flash-linear-attention · ops.py · 6ec098871 L51–73](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/conv/cp/ops.py#L51-L73)
- [flash-linear-attention · test_cp_conv.py · 6ec098871 L304–328](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/tests/context_parallel/test_cp_conv.py#L304-L328)

</details>

<a id="fig-03"></a>

### 03　R2 发出 B0 的 v2、v3，R1 持有整列及 k1

![R2 发出 B0 的 v2、v3，R1 持有整列及 k1](./shared/head-exchange.svg)

列头是接收卡。每格含发送方的全部 4 行，只列出 V 头号，同行 Q/K 按列上方的 k 分组。B0 的 v2 从 R2 到 R1，换 v6 就去 R3。

[SVG](./shared/head-exchange.svg) · [高清 PNG](./shared/head-exchange.png) · [主文](../readme.md) · [slime 与 ms-swift](../frameworks/slime-and-ms-swift.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [torchtitan · cp_gdn.py · e57a7673c L74–117](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_gdn.py#L74-L117)
- [torchtitan · validation.py · e57a7673c L354–378](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L354-L378)
- [ms-swift · qwen.py · bd4f3b621 L1396–1410](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1396-L1410)

</details>

<a id="fig-04"></a>

### 04　四卡各交回 B0 两个输出头，R2 的本地 z 与八头逐一对应

![四卡各交回 B0 两个输出头，R2 的本地 z 与八头逐一对应](./shared/gate-return.svg)

输出格的数字是头号。对照两处蓝框，O 与 z 都已回到 [1,4,8,Dᵥ]。仅适用于输出门在逆交换后使用的实现，如 ms-swift 的 GDN。

[SVG](./shared/gate-return.svg) · [高清 PNG](./shared/gate-return.png) · [主文](../readme.md) · [slime 与 ms-swift](../frameworks/slime-and-ms-swift.md) · [VeOmni](../frameworks/veomni.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [ms-swift · qwen.py · bd4f3b621 L1470–1478](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1470-L1478)
- [VeOmni · modeling_qwen3_5.py · 6534aae35 L851–869](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L851-L869)
- [ms-swift · test_sp_loss_grad_parity.py · bd4f3b621 L167–174](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/tests/sequence_parallel/test_sp_loss_grad_parity.py#L167-L174)

</details>

<a id="fig-05"></a>

### 05　A 的两段仿射复合得到 13，B 从零开始得到 5

![A 的两段仿射复合得到 13，B 从零开始得到 5](./shared/affine.svg)

紫格是段的入口和出口。两段按时间合成得到 13，若先跑 R1 再跑 R0 则得到 5。下半部单独计算 R2 的尾段，另一文档的 13 不进入它。系数是教学假设。

[SVG](./shared/affine.svg) · [高清 PNG](./shared/affine.png) · [主文](../readme.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [flash-linear-attention · chunk_delta_h.py · 6ec098871 L439–469](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L439-L469)
- [attention-gym · context_parallel.py · 8491af2a7 L206–229](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L206-L229)

</details>

<a id="fig-06"></a>

### 06　整行镜像切分后 B0 到 B5 的因果顺序是 R2、R1、R0

![整行镜像切分后 B0 到 B5 的因果顺序是 R2、R1、R0](./shared/head-tail.svg)

上面每行是存储顺序，下面三组是文档 B 的时间顺序。R3 的两块刚好相邻，R0 的两块隔了 12 个位置。底部箭头只表示依赖。

[SVG](./shared/head-tail.svg) · [高清 PNG](./shared/head-tail.png) · [主文](../readme.md) · [TorchTitan](../frameworks/torchtitan.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [pith-train · cp_sequence.py · 3110943ec L41–65](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/cp_sequence.py#L41-L65)
- [torchtitan · test_cp_attention.py · e57a7673c L632–640](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/tests/unit_tests/cpu/models/common/test_cp_attention.py#L632-L640)

</details>

<a id="fig-07"></a>

### 07　镜像分片下单文档每卡 34 对，双文档分别为 14、14、14、34 对

![镜像分片下单文档每卡 34 对，双文档分别为 14、14、14、34 对](./shared/causal-pairs.svg)

给每个 Q 数同文档且不晚于它的 K，按整行镜像分片加总。R0 的 1+2+5+6=14，R3 的 7+8+9+10=34。计数含对角，不能据此推算 kernel 用时。

[SVG](./shared/causal-pairs.svg) · [高清 PNG](./shared/causal-pairs.png) · [主文](../readme.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [pith-train · cp_sequence.py · 3110943ec L41–65](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/cp_sequence.py#L41-L65)
- [torchtitan · test_cp_attention.py · e57a7673c L632–640](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/tests/unit_tests/cpu/models/common/test_cp_attention.py#L632-L640)

</details>

<a id="fig-08"></a>

### 08　P 为 8 时摘要固定 28 MiB，激活在约 8160 token 处追平

![P 为 8 时摘要固定 28 MiB，激活在约 8160 token 处追平](./shared/bytes.svg)

BF16，32 头，K=V=128，输入加输出 C=16448，摘要用 FP32。条长从同一零点起算。若计入 W=4、12288 通道的全组 halo，紫条还要加约 0.49 MiB。

[SVG](./shared/bytes.svg) · [高清 PNG](./shared/bytes.png) · [主文](../readme.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [flash-linear-attention · chunk_delta_h.py · 6ec098871 L790–829](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L790-L829)
- [flash-linear-attention · comm.py · 6ec098871 L82–99](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/comm.py#L82-L99)
- [VeOmni · gdn_exchange.py · 6534aae35 L61–88](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L61-L88)

</details>

<a id="fig-09"></a>

### 09　全局 10 在 R2 变成局部 2，得到边界 0、2、4

![全局 10 在 R2 变成局部 2，得到边界 0、2、4](./flash-linear-attention/local-cu.svg)

位置标在格缝上。四张卡的片首分别已有 0、4、8、2 个同文档前驱 token。取 min(已有数量, W−1) 才是卷积要读的长度。

[SVG](./flash-linear-attention/local-cu.svg) · [高清 PNG](./flash-linear-attention/local-cu.png) · [Flash Linear Attention](../frameworks/flash-linear-attention.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [flash-linear-attention · context.py · 6ec098871 L85–164](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/context.py#L85-L164)
- [flash-linear-attention · test_cp_context.py · 6ec098871 L43–54](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/tests/context_parallel/test_cp_context.py#L43-L54)

</details>

<a id="fig-10"></a>

### 10　FLA 横拼 H 和 M，Attention Gym 按转置约定竖拼

![FLA 横拼 H 和 M，Attention Gym 按转置约定竖拼](./shared/summary-axes.svg)

从上图 H 的右上角 3 追到下图第三行第一列。这里只把同一组系数换一个数学约定，并未在框架之间复制缓冲区。FLA 的 state_v_first 不改变 hm 的轴序。

[SVG](./shared/summary-axes.svg) · [高清 PNG](./shared/summary-axes.png) · [主文](../readme.md) · [Flash Linear Attention](../frameworks/flash-linear-attention.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [flash-linear-attention · chunk_delta_h.py · 6ec098871 L439–469](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L439-L469)
- [attention-gym · context_parallel.py · 8491af2a7 L206–215](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L206-L215)

</details>

<a id="fig-11"></a>

### 11　R2 前向发 B0、B1 摘要而反向发 A8、A9 梯度摘要

![R2 前向发 B0、B1 摘要而反向发 A8、A9 梯度摘要](./flash-linear-attention/two-directions.svg)

上半的 0 是参与集合通信的零缓冲。下半只有 h0[0] 接入 A 的前驱，dht[−1] 接入 B 的后继。R0 → R1 是在 R2 本地读全组摘要的顺序。

[SVG](./flash-linear-attention/two-directions.svg) · [高清 PNG](./flash-linear-attention/two-directions.png) · [Flash Linear Attention](../frameworks/flash-linear-attention.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [flash-linear-attention · chunk_delta_h.py · 6ec098871 L790–840](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L790-L840)
- [flash-linear-attention · chunk_delta_h.py · 6ec098871 L891–945](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/chunk_delta_h.py#L891-L945)
- [flash-linear-attention · chunk.py · 6ec098871 L82–109](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/chunk.py#L82-L109)
- [flash-linear-attention · chunk.py · 6ec098871 L158–197](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/gated_delta_rule/chunk.py#L158-L197)

</details>

<a id="fig-12"></a>

### 12　R2 拼接 A6 A7 后把 seq_idx 扩到六格，再裁回四格

![R2 拼接 A6 A7 后把 seq_idx 扩到六格，再裁回四格](./verl/prefix.svg)

蓝框是前卡的副本，扩展段沿用首个局部段号。B0 的窗口只保留编号 1。反向时，前缀两格的梯度经反向集合通信归还 R1，对原尾部累加。

[SVG](./verl/prefix.svg) · [高清 PNG](./verl/prefix.png) · [verl](../frameworks/verl.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [verl · qwen3_5.py · 8fcf000b3 L109–175](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L109-L175)
- [verl · qwen3_5.py · 8fcf000b3 L301–318](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L301-L318)
- [flash-linear-attention · comm.py · 9c8e42e76 L82–131](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/comm.py#L82-L131)
- [verl · test_qwen35_linear_attention_ulysses_sp.py · 8fcf000b3 L173–195](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/tests/special_distributed/test_qwen35_linear_attention_ulysses_sp.py#L173-L195)

</details>

<a id="fig-13"></a>

### 13　单跳只送来零、t2、t3，t4 的正确前驱还需要 R0 的 t1

![单跳只送来零、t2、t3，t4 的正确前驱还需要 R0 的 t1](./verl/short-shard.svg)

全组收集后只选择相邻的一片。若 tᵢ 取 i+1 且四个权重都为 1，t4 的和应为 14，实际按这段前缀只能算到 12。

[SVG](./verl/short-shard.svg) · [高清 PNG](./verl/short-shard.png) · [verl](../frameworks/verl.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [verl · qwen3_5.py · 8fcf000b3 L142–157](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L142-L157)
- [flash-linear-attention · comm.py · 9c8e42e76 L82–99](https://github.com/fla-org/flash-linear-attention/blob/9c8e42e762fce087c27b673af4922795d9edb85e/fla/ops/cp/comm.py#L82-L99)
- [Megatron-LM · causal_conv1d.py · bc01d64b3 L133–140](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/causal_conv1d.py#L133-L140)

</details>

<a id="fig-14"></a>

### 14　FLA 收齐四份再取前卡，GDP 稀疏环只收一份并清零回绕

![FLA 收齐四份再取前卡，GDP 稀疏环只收一份并清零回绕](./megatron-lm/halo-ring.svg)

按列读接收者。左图含本地副本，右图用稀疏 split 的 all_to_all。若上一片的尾部跨文档，GDP 还要按 global_seq_idx 逐行过滤。图中只计卷积。

[SVG](./megatron-lm/halo-ring.svg) · [高清 PNG](./megatron-lm/halo-ring.png) · [Megatron-LM](../frameworks/megatron-lm.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [Megatron-LM · causal_conv1d.py · bc01d64b3 L67–100](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/causal_conv1d.py#L67-L100)
- [Megatron-LM · causal_conv1d.py · bc01d64b3 L143–167](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/causal_conv1d.py#L143-L167)
- [flash-linear-attention · comm.py · 6ec098871 L82–99](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/comm.py#L82-L99)
- [Megatron-LM · test_causal_conv1d.py · bc01d64b3 L34–65](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/tests/unit_tests/ssm/test_causal_conv1d.py#L34-L65)

</details>

<a id="fig-15"></a>

### 15　B4 落在 R0 的槽 1，前驱槽 5 和 3 分属 R2 与 R1

![B4 落在 R0 的槽 1，前驱槽 5 和 3 分属 R2 与 R1](./torchtitan/slots.svg)

扁平地址等于 2×rank+槽号。R3 的相邻块合并到地址 6，地址 7 空置。下方是逻辑顺序，B4 的 W=3 历史只需 B2、B3。末片无后继时无需发布有效前向摘要。

[SVG](./torchtitan/slots.svg) · [高清 PNG](./torchtitan/slots.png) · [TorchTitan](../frameworks/torchtitan.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [torchtitan · cp_linear_attention.py · e57a7673c L110–159](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L110-L159)
- [attention-gym · context_parallel.py · 8491af2a7 L524–564](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L524-L564)
- [attention-gym · context_parallel.py · 8491af2a7 L659–699](https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/linear/context_parallel.py#L659-L699)
- [torchtitan · test_cp_attention.py · e57a7673c L632–640](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/tests/unit_tests/cpu/models/common/test_cp_attention.py#L632-L640)

</details>

<a id="fig-16"></a>

### 16　k0、k1 带 v0 到 v3 先算，余下四头第二轮算，沿头轴拼回

![k0、k1 带 v0 到 v3 先算，余下四头第二轮算，沿头轴拼回](./torchtitan/chunks.svg)

紫格按 T×值头排列，每格代表 V 个通道。固定 slots 与 dtype，分两次调用会增加启动次数。图中未假设总峰值显存减半。

[SVG](./torchtitan/chunks.svg) · [高清 PNG](./torchtitan/chunks.png) · [TorchTitan](../frameworks/torchtitan.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [torchtitan · cp_linear_attention.py · e57a7673c L170–192](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_linear_attention.py#L170-L192)
- [torchtitan · cp_gdn.py · e57a7673c L258–300](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/models/common/attention/cp_gdn.py#L258-L300)
- [torchtitan · validation.py · e57a7673c L383–396](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/torchtitan/config/validation.py#L383-L396)
- [torchtitan · test_context_parallel_validation.py · e57a7673c L337–354](https://github.com/pytorch/torchtitan/blob/e57a7673ce03815fcf08097672f6d70590c522dc/tests/unit_tests/cpu/config/test_context_parallel_validation.py#L337-L354)

</details>

<a id="fig-17"></a>

### 17　六段各切四份，选中列拼成发往 R1 的 6d+4 个通道

![六段各切四份，选中列拼成发往 R1 的 6d+4 个通道](./megatron-lm/sections.svg)

格内数字是头号，向量头宽 d，β、α 每头只有一个标量。先在每段内部切，再拼同一目标卡。若直接平分原始通道，第一桶甚至拿不全 k。

[SVG](./megatron-lm/sections.svg) · [高清 PNG](./megatron-lm/sections.png) · [Megatron-LM](../frameworks/megatron-lm.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [Megatron-LM · gdn.py · bc01d64b3 L113–127](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/gdn.py#L113-L127)
- [Megatron-LM · common.py · bc01d64b3 L837–851](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L837-L851)
- [Megatron-LM · common.py · bc01d64b3 L1058–1080](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/ssm/gated_delta_net/common.py#L1058-L1080)
- [Megatron-LM · test_gated_delta_net_parallel.py · bc01d64b3 L183–208](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/tests/unit_tests/ssm/test_gated_delta_net_parallel.py#L183-L208)

</details>

<a id="fig-18"></a>

### 18　连续转镜像时 R1 接收 R0 的块 1 和 R3 的块 6

![连续转镜像时 R1 接收 R0 的块 1 和 R3 的块 6](./megatron-lm/relayout.svg)

块号 b 覆盖全局位置 [2b,2b+2)。跟着 R1 读，输入仍是 4 行，来源已全部换掉。图示全局切法，THD 要按实际 plan 逐段查表。

[SVG](./megatron-lm/relayout.svg) · [高清 PNG](./megatron-lm/relayout.png) · [Megatron-LM](../frameworks/megatron-lm.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [Megatron-LM · transformer_config.py · bc01d64b3 L2169–2184](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/transformer/transformer_config.py#L2169-L2184)
- [Megatron-LM · module.py · bc01d64b3 L133–216](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/module.py#L133-L216)
- [Megatron-LM · layout.py · bc01d64b3 L490–543](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/megatron/core/context_parallel/layout.py#L490-L543)
- [Megatron-LM · test_model_layout.py · bc01d64b3 L318–350](https://github.com/NVIDIA/Megatron-LM/blob/bc01d64b3d3ad453785da8afc1675cae72950b88/tests/unit_tests/context_parallel/test_model_layout.py#L318-L350)

</details>

<a id="fig-19"></a>

### 19　先分别向上补到 16 与 8，另取两篇各八个 token 演示逐文档镜像

![先分别向上补到 16 与 8，另取两篇各八个 token 演示逐文档镜像](./areal/per-document.svg)

原始 10+6 会被此入口拒绝。上半是调用前可做的长度对齐，灰色表示需补的位置。下半独立换例，每行从每篇文档各取两个 token，KDA 用四个对称头。

[SVG](./areal/per-document.svg) · [高清 PNG](./areal/per-document.png) · [AReaL](../frameworks/areal.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [AReaL · packed_context_parallel.py · 10cecc02d L164–198](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/engine/megatron_utils/packed_context_parallel.py#L164-L198)
- [AReaL · kda_attention.py · 10cecc02d L275–300](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L275-L300)
- [AReaL · test_zigzag_indices.py · 10cecc02d L115–121](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/tests/test_zigzag_indices.py#L115-L121)

</details>

<a id="fig-20"></a>

### 20　B6 在按 rank 拼接的第 7 行，恢复到第 14 行后再回第 7 行

![B6 在按 rank 拼接的第 7 行，恢复到第 14 行后再回第 7 行](./areal/undo-redo.svg)

索引从 0 开始。表中一行对应一张源卡，右侧是拼接行号。R1 第四格的输出门一直留在本地。把 B6 换成 B5，正确往返是 11 → 13 → 11。

[SVG](./areal/undo-redo.svg) · [高清 PNG](./areal/undo-redo.png) · [AReaL](../frameworks/areal.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [AReaL · kda_attention.py · 10cecc02d L286–307](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L286-L307)
- [AReaL · kda_attention.py · 10cecc02d L735–756](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L735-L756)
- [AReaL · kda_attention.py · 10cecc02d L931–973](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L931-L973)
- [AReaL · test_zigzag_indices.py · 10cecc02d L84–115](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/tests/test_zigzag_indices.py#L84-L115)

</details>

<a id="fig-21"></a>

### 21　R3 直接接收两块或先收齐八块再选 6、7

![R3 直接接收两块或先收齐八块再选 6、7](./ecosystem-reference/relayout.svg)

单文档满足两家对齐约束。上图只画 R3 的接收，下面的全组缓冲按发送卡排列。换成两篇各 8 行时，miles 的镜像下标须在每篇内重新计算。

[SVG](./ecosystem-reference/relayout.svg) · [高清 PNG](./ecosystem-reference/relayout.png) · [生态对照](../frameworks/ecosystem-reference.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [pith-train · cp_sequence.py · 3110943ec L136–191](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/cp_sequence.py#L136-L191)
- [pith-train · qwen35_moe.py · 3110943ec L520–535](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/models/qwen35_moe.py#L520-L535)
- [miles · cp_utils.py · 693d7cb74 L57–131](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/miles_plugins/models/cp_utils.py#L57-L131)
- [miles · test_hf_attention_cp_relayout.py · 693d7cb74 L73–89](https://github.com/radixark/miles/blob/693d7cb74c022d1805981407df33bc5cef7fc663/tests/e2e/precision/test_hf_attention_cp_relayout.py#L73-L89)

</details>

<a id="fig-22"></a>

### 22　同为每卡保留四行，复制路线每卡另算十二行

![同为每卡保留四行，复制路线每卡另算十二行](./slime-and-ms-swift/replication.svg)

从左至右是位置 0…15，按整层的输出 token 计数。下图四卡各自计算全头全序列。这里只比较覆盖范围，计算图不同，不能把格数之比当作速度比。

[SVG](./slime-and-ms-swift/replication.svg) · [高清 PNG](./slime-and-ms-swift/replication.png) · [slime 与 ms-swift](../frameworks/slime-and-ms-swift.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [slime · hf_attention.py · 7acc88139 L94–140](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/hf_attention.py#L94-L140)
- [slime · attention.py · 7acc88139 L61–99](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime_plugins/models/glm5_next/attention.py#L61-L99)
- [slime · test_glm5_next_cp.py · 7acc88139 L19–40](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/tests/test_glm5_next_cp.py#L19-L40)

</details>

<a id="fig-23"></a>

### 23　VeOmni 单包和 ms-swift 五包均留 z，LlamaFactory 六路连 z 一起发

![VeOmni 单包和 ms-swift 五包均留 z，LlamaFactory 六路连 z 一起发](./shared/packets.svg)

只计图示 GDN 投影和输出的换轴，忽略位置元数据。图只画逻辑字段，单格字节数不同。VeOmni 取 Qwen 的同 dtype 分支，混合 dtype 走分路。

[SVG](./shared/packets.svg) · [高清 PNG](./shared/packets.png) · [主文](../readme.md) · [生态对照](../frameworks/ecosystem-reference.md) · [slime 与 ms-swift](../frameworks/slime-and-ms-swift.md) · [VeOmni](../frameworks/veomni.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [VeOmni · modeling_qwen3_5.py · 6534aae35 L695–709](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/models/transformers/qwen3_5/modeling_qwen3_5.py#L695-L709)
- [ms-swift · qwen.py · bd4f3b621 L1396–1410](https://github.com/modelscope/ms-swift/blob/bd4f3b6211a823ce4ef1f9556aba42d95e6a8b63/swift/model/models/qwen.py#L1396-L1410)
- [LlamaFactory · gdn_attention.py · 6f0ec85c4 L132–147](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L132-L147)
- [LlamaFactory · gdn_attention.py · 6f0ec85c4 L245–250](https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/parallelization/gdn_attention.py#L245-L250)

</details>

<a id="fig-24"></a>

### 24　每个 peer 发九个 512 B 块，第九块仅保留 32 B

![每个 peer 发九个 512 B 块，第九块仅保留 32 B](./veomni/peer-padding.svg)

每行按一个 k 配两个 v 打包。下方每格 512 B，深蓝有效，末块金色为通信填充。接收端先裁后还原 shape，cu_seqlens 没有新增条目。

[SVG](./veomni/peer-padding.svg) · [高清 PNG](./veomni/peer-padding.png) · [VeOmni](../frameworks/veomni.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [VeOmni · gdn_exchange.py · 6534aae35 L21–45](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L21-L45)
- [VeOmni · gdn_exchange.py · 6534aae35 L91–107](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/veomni/distributed/sequence_parallel/gdn_exchange.py#L91-L107)
- [VeOmni · test_qwen4_exp_gdn_exchange.py · 6534aae35 L54–66](https://github.com/ByteDance-Seed/VeOmni/blob/6534aae35e474e5379877a2ec7b637bbabcd3892/tests/models/test_qwen4_exp_gdn_exchange.py#L54-L66)

</details>

<a id="fig-25"></a>

### 25　回退能还原全局行序，但单段 cu 会使 A8、A9 混进 B0

![回退能还原全局行序，但单段 cu 会使 A8、A9 混进 B0](./automodel/boundary.svg)

上半只走 DualChunkSwap 回退。下半左侧是连续主路径的参照。假定原本要隔离两篇，且位置恰好是 0…15 的置换。合法单文档没有这个泄漏问题。

[SVG](./automodel/boundary.svg) · [高清 PNG](./automodel/boundary.png) · [Automodel](../frameworks/automodel.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [Automodel · cp_linear_attn.py · f902f101a L544–583](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L544-L583)
- [Automodel · cp_linear_attn.py · f902f101a L637–690](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/qwen3_5_moe/cp_linear_attn.py#L637-L690)
- [Automodel · run_qwen3_5_moe_linear_attn_cp.py · f902f101a L83–119](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/tests/functional_tests/context_parallel/run_qwen3_5_moe_linear_attn_cp.py#L83-L119)

</details>

<a id="fig-26"></a>

### 26　R0 不接入也不穿过，R2 接入 A 但不让它穿过 B

![R0 不接入也不穿过，R2 接入 A 但不让它穿过 B](./automodel/through.svg)

continues 看首位，through 看末位是否至少为本片长度。R2 的转移和 covered 标记被屏蔽，B 的 added 仍然传下去。若前一状态为 NaN，乘零不能代替选择。

[SVG](./automodel/through.svg) · [高清 PNG](./automodel/through.png) · [Automodel](../frameworks/automodel.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [Automodel · gdp.py · f902f101a L87–100](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L87-L100)
- [Automodel · gdp.py · f902f101a L759–780](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L759-L780)
- [Automodel · gdp.py · f902f101a L811–829](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L811-L829)

</details>

<a id="fig-27"></a>

### 27　B/C 的第 0 组给 R0、R1，第 1 组给 R2、R3，八个头各出现一次

![B/C 的第 0 组给 R0、R1，第 1 组给 R2、R3，八个头各出现一次](./automodel/group-repeat.svg)

蓝色是按组展开的输入，卷积参数用 rank // 2 找原组。这里把 Mamba 的 num_heads 与 n_groups 单独设为 8 和 2，不套 GDN 的键值头定义。

[SVG](./automodel/group-repeat.svg) · [高清 PNG](./automodel/group-repeat.png) · [Automodel](../frameworks/automodel.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [Automodel · mamba.py · f902f101a L408–422](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/mamba.py#L408-L422)
- [Automodel · mamba.py · f902f101a L448–455](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/mamba.py#L448-L455)
- [Automodel · mamba.py · f902f101a L544–586](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/distributed/context_parallel/mamba.py#L544-L586)
- [Automodel · run_mamba_cp.py · f902f101a L78–92](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/tests/functional_tests/context_parallel/run_mamba_cp.py#L78-L92)

</details>

<a id="fig-28"></a>

### 28　先按样本补后切和全局先拼后切得到不同的 cu

![先按样本补后切和全局先拼后切得到不同的 cu](./slime-and-ms-swift/padding.svg)

为看清格子，取 TP=1、pad_multiplier=8。上方两篇先补成 16、8，再每卡追加两个 P。下方全局追加 16 个 P，当作独立段。两边每卡都是 8 行。

[SVG](./slime-and-ms-swift/padding.svg) · [高清 PNG](./slime-and-ms-swift/padding.png) · [slime 与 ms-swift](../frameworks/slime-and-ms-swift.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [slime · cp_utils.py · 7acc88139 L211–224](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/cp_utils.py#L211-L224)
- [slime · data.py · 7acc88139 L69–105](https://github.com/THUDM/slime/blob/7acc88139631af1678dddb2abf7430c29135d26e/slime/backends/megatron_utils/data.py#L69-L105)

</details>

<a id="fig-29"></a>

### 29　稳定排序让 A4 重新接在 A3 后，P 移到 B 的后面

![稳定排序让 A4 重新接在 A3 后，P 移到 B 的后面](./automodel/valid-first.svg)

每行八格，换行不截断。同步移动监督标签和位置等字段，不能只移动 input_ids。此处假定 P 无监督且满足 Kimi K3 的位置约束。

[SVG](./automodel/valid-first.svg) · [高清 PNG](./automodel/valid-first.png) · [Automodel](../frameworks/automodel.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [Automodel · cp.py · f902f101a L544–566](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L544-L566)
- [Automodel · cp.py · f902f101a L610–650](https://github.com/NVIDIA-NeMo/Automodel/blob/f902f101a7f156592e93a2598b1509bcf11f3469/nemo_automodel/components/models/kimi_k3/cp.py#L610-L650)

</details>

<a id="fig-30"></a>

### 30　同一个对象从 8+16 变为 16+8，redo 的第二格应从 7 改为 1

![同一个对象从 8+16 变为 16+8，redo 的第二格应从 7 改为 1](./areal/cache.svg)

假定设备、总长、CP 与 cu 对象身份全不变。旧对象缓存只查前三项，命中后跳过重建。新建 cu 对象可让新分段重新生成索引。

[SVG](./areal/cache.svg) · [高清 PNG](./areal/cache.png) · [AReaL](../frameworks/areal.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [AReaL · kda_attention.py · 10cecc02d L310–338](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/areal/models/mcore/kda_attention.py#L310-L338)
- [AReaL · test_zigzag_indices.py · 10cecc02d L122–136](https://github.com/inclusionAI/AReaL/blob/10cecc02d1ed6341ee9f236a6c8d5d1c77f5bfe7/tests/test_zigzag_indices.py#L122-L136)

</details>

<a id="fig-31"></a>

### 31　A6 的本地与跨卡梯度是 2 和 1，A7 则是 1 和 2

![A6 的本地与跨卡梯度是 2 和 1，A7 则是 1 和 2](./shared/halo-gradient.svg)

每个蓝框给对应输入贡献 1。R2 把 [1,2] 送回 R1，和 R1 已有的 [2,1] 相加。只看卷积，未加激活函数。FLA 用全组收集，pith-train 用邻居通信。

[SVG](./shared/halo-gradient.svg) · [高清 PNG](./shared/halo-gradient.png) · [生态对照](../frameworks/ecosystem-reference.md) · [Flash Linear Attention](../frameworks/flash-linear-attention.md) · [verl](../frameworks/verl.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [flash-linear-attention · ops.py · 6ec098871 L102–118](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/conv/cp/ops.py#L102-L118)
- [flash-linear-attention · comm.py · 6ec098871 L120–137](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/ops/cp/comm.py#L120-L137)
- [pith-train · cp_sequence.py · 3110943ec L245–282](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/operators/cp_sequence.py#L245-L282)

</details>

<a id="fig-32"></a>

### 32　FLA 把历史右对齐写入首段的初态，verl 把历史接到时间轴左侧

![FLA 把历史右对齐写入首段的初态，verl 把历史接到时间轴左侧](./shared/halo-storage.svg)

FLA 的初态第一维是局部段数。B 段虽与 A 同卡，三格仍全为零。verl 扩长的是卷积输入，位置从扩长后重新计数，注意两条路径 D 轴的位置。

[SVG](./shared/halo-storage.svg) · [高清 PNG](./shared/halo-storage.png) · [Flash Linear Attention](../frameworks/flash-linear-attention.md) · [verl](../frameworks/verl.md)

<details>
<summary>展开固定版本源码与测试</summary>

- [flash-linear-attention · ops.py · 6ec098871 L51–73](https://github.com/fla-org/flash-linear-attention/blob/6ec09887145d2f51bf203304777770b041374b65/fla/modules/conv/cp/ops.py#L51-L73)
- [verl · qwen3_5.py · 8fcf000b3 L142–175](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L142-L175)
- [verl · qwen3_5.py · 8fcf000b3 L301–318](https://github.com/volcengine/verl/blob/8fcf000b375835c3e759da8135e1cad11de7f29e/verl/workers/engine/fsdp/models/qwen3_5.py#L301-L318)

</details>

# 把MoE的通信藏进另一方向的计算：pith-train的算子层与DualPipeV执行

前阵子写那篇[五框架横比](../../rlhf/training-backend-landscape/readme.md)时，pith-train是我读得最快、也最不踏实的一家：它只有一万来行Python，却同时声称做到了4D并行、FP8训练、细粒度计算通信重叠和一套从DeepSeek DualPipe改写来的调度器。横比文章只回答"它把哪些决定放在了哪一端"，没有回答我真正好奇的那一层：**这些算子到底怎么被训练调用链消费，调度器又凭什么敢把通信和另一方向的计算配对**。如果不把这层补上，我对pith-train的印象就停在"一个把DualPipe塞进MoE的小框架"，这显然低估了它。

所以我回过头逐段读了它的算子层、模型协议与`pipeline/`两个文件，把"一个算子要满足什么契约，才能被五阶段流水线拆开并重叠"当作主线。文中所有性能数字均标注来源：源码注释、配置推导或代码结构。

与已有文章的分工先讲清楚：DualPipe的调度数学、Zero Bubble的推导和官方440行骨架，已在[《DualPipe深度解析》](../dualpipe/deep-dive.md)里展开；DeepEP的token计数、dispatch/combine矩阵、拓扑与SM预算，属于[《DeepEP深度学习笔记》](../deepep/deep-dive.md)；五框架横比聚焦于设计决策落在哪一层。本文聚焦pith-train的算子层与DualPipeV执行；另一篇[ForgeTrain走读](../../kernels/forgetrain/readme.md)从相反方向切入，讨论自研kernel如何沿训练pipeline的ABI接入。

我的路线图：

1. 先看一条token在MoE层里被拆成的五段路，以及这五段路为什么必须对应两条流和两个事件。
2. 再把pith-train放回它自己的场景：四个模型族、两张并行网格、一套"配置+上下文"的装配方式，以及FP8、attention、MoE分发、loss四个算子面如何各自守住边界。
3. 然后进入DualPipeV：八步调度、交错执行、双粒度`WeightGradStore`，看通信到底和哪一段计算配对。
4. 最后把模型、运行时与checkpoint的边界收拢，并逐条区分"源码能坐实的机制"与"源码注释里的性能估计"。

## 一、五阶段：通信边界切出来的执行单位

MoE训练里最贵的通信是每层都要做的token搬运：一个token被路由到`k`个专家，这`k`个专家可能落在不同的EP rank上，于是每一层都要先按目的地分组、发出去、算完、再收回来。如果算子与模型结构都按"一层=一个整体"来写，那这段all-to-all就只能夹在一次层前向中间；调度器看到的是一个不可拆的块，最多只能把它和整个另一个micro-batch的层前向配对。

pith-train的做法是把一层按通信边界切开，形成五个阶段：注意力与路由、dispatch、专家计算、combine、聚合。这个切法是写在模型协议里的硬约束：每层只实现`forward_stage1`、`forward_stage3`、`forward_stage5`三个计算入口，第2和第4阶段由执行引擎驱动。`LayerProtocol`的docstring把三段的职责写得很直白（[`pithtrain/models/interface.py#L26-L82`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/models/interface.py#L26-L82)）：

| 阶段 | 谁实现 | 做什么 | 落在哪条流 |
| --- | --- | --- | --- |
| 1 | 模型层`forward_stage1` | LayerNorm、attention、残差、路由（共享专家也在这里） | `comp_stream` |
| 2 | 执行引擎`stage2_f/b` | dispatch all-to-all | `comm_stream` |
| 3 | 模型层`forward_stage3` | 专家/MLP计算 | `comp_stream` |
| 4 | 执行引擎`stage4_f/b` | combine all-to-all | `comm_stream` |
| 5 | 模型层`forward_stage5` | 按路由权重聚合、接回残差 | `comp_stream` |

这张表已经隐含了本文要回答的驱动问题：**一个算子只有把自己的输入、输出、梯度写回方式和同步点都约束在固定契约里，调度器才敢把它拆成上面五段，再把某一方向的第2/4段与另一方向的计算交错。**后面我会用`RoutingInfo`、`AllToAllSplits`、`ExecutionCtx`与`WeightGradStore`四个对象来展开这个判断。

先给一张全貌图，它也是后面每一节的索引：

<div align="center">
  <img src="./pics/pith-train-architecture.svg" alt="pith-train三层架构、DualPipeV双通道执行与双粒度WeightGradStore全景图" width="100%">
</div>

这张图里有两个容易忽略的分支。一个是**顺序通道与交错通道并存**：八步调度里，Steps 1–3与Steps 6–8、Step 4中`last_pp_rank`的`i == 0`首轮，以及Step 5前半的`_backward_chunk(1)`都走`model_forward`/`model_backward`顺序通道；而Step 4主步与Step 5后半的`_forward_backward_chunk(1, 0)`则会进入`overlapped_forward_backward`交错通道（[`pithtrain/pipeline/dualpipev.py#L590-L656`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L590-L656)）。另一个是**梯度延迟并不只发生在调度器外层**：交错循环内部每层都无条件开启一次`WeightGradStore`，紧接着又在同一轮里`flush()`+`pop()`；外层的`enable_zb`管的是整chunk粒度。这两套粒度共用同一个进程全局队列，是后文要专门拆开的一处。

## 二、pith-train把自己放在什么位置

五阶段切法只回答了"一层怎么拆"，接下来要回答的是"pith-train用这套拆法跑什么模型、又怎样把自己装配成可运行系统"。pith-train的自我定位是"紧凑、agent-native的MoE训练系统"，README给出的数字是约11K行Python，并明确要求Hopper（SM90）或Blackwell（SM100）GPU、CUDA 13.0、Python 3.12（[`README.md#L16-L22`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/README.md#L16-L22)）。它不追求覆盖所有架构，仓库里的模型只有四个：DeepSeek-V2、Qwen3-MoE、GPT-OSS、Qwen3.5-MoE；换模型的主要成本落在每个模型文件自己的五阶段实现与路由差异上。

四家的差异正好覆盖了算子层的四种典型形状：

| 模型族 | 注意力 | MoE路由与专家 | 算子层最特别的地方 |
| --- | --- | --- | --- |
| DeepSeek-V2 | MLA（低秩latent） | group-limited greedy + 共享专家 | `kv_b_proj`解压可走FP8；CP下环上只传latent |
| Qwen3-MoE | GQA + q/k RMSNorm | softmax top-k，可选权重归一 | 最标准的`prepare_dispatch` / `scatter_for_grouped_gemm`路径 |
| GPT-OSS | 滑动窗口 + attention sink | 带bias的top-k；clamped SwiGLU | 专家权重是裸`nn.Parameter`融合`gate_up`，FP8缓存自管 |
| Qwen3.5-MoE | Gated DeltaNet线性注意力 | 共享专家带sigmoid门控 | `gated_delta_rule`是custom op；packed序列暂不支持 |

模型之上是三层结构：`tasks`是任务入口，`pipeline/models/modules/contexts`是引擎，`operators`是算子层；再往下就是PyTorch、NCCL、FSDP2、DCP、`torch.compile`与DeepGEMM/FlashAttention/Triton这些外部依赖（[`docs/architecture.md#L13-L19`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/docs/architecture.md#L13-L19)）。

真正把"配置"变成"可运行系统"的是`setup_model`：它先把`TrainingCfg.fp8`翻译成两个类绑定，再按`model_type`实例化两个V形块，做权重初始化、FSDP分片、共享RoPE、注入负载均衡损失，最后包进`DualPipeV`（[`pithtrain/modules/training.py#L395-L474`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/modules/training.py#L395-L474)）。"模型文件零改动切换FP8/BF16"就是靠下面三行完成的：

```python
    training.fp8 = cfg.fp8
    training.Linear = FP8Linear if cfg.fp8 else nn.Linear
    training.GroupedLinear = FP8GroupedLinear if cfg.fp8 else GroupedLinear
```

（[`pithtrain/modules/training.py#L399-L401`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/modules/training.py#L399-L401)）

这三行本身没有魔法，关键在于模型文件在`__init__`里用的是`training.Linear(...)`而不是写死`nn.Linear`。于是`FP8Linear`只要保持`nn.Linear`的构造签名与`forward(input) -> output`契约，模型的stage1计算就能整段被`torch.compile(fullgraph=True)`追踪；`GroupedLinear`则把契约扩成`(input, grouped_mm_offs, ks, ks_tensor, group_indices)`，因为专家GEMM需要的分组元数据无法从普通`nn.Linear`的签名里推出来。

## 三、FP8：量化是每步的工作，线性的契约是每micro-batch的

四类算子中，FP8线性层最先被模型层消费，也是"配置绑定实现"最直接的例子。FP8这一面，我最开始只把它当成"DeepGEMM的封装"。读完`linear.py`与`deepgemm_quantize.py`后发现，它其实在回答一个更具体的问题：**同一份权重在一个训练step里要被几十个micro-batch重复使用，量化这件事应该放在哪个时间尺度上？**

源码的选择写在`fp8_weight_cache.py`的docstring里："Quantizing a weight is per-step work, not per-micro-batch work."（[`pithtrain/operators/fp8_weight_cache.py#L1-L19`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/fp8_weight_cache.py#L1-L19)）具体落实为三层：

1. `DualPipeV.step()`开始时`FP8WeightCacheControl.step()`递增版本号，使所有模块的缓存失效（[`pithtrain/pipeline/dualpipev.py#L576-L578`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L576-L578)）。
2. `FP8Linear._get_quantized_weight()`比较`_wq_version`与全局`version`，命中就返回上一次的`(weight_fp8, scale, weight_t_fp8, scale_t)`；`torch.compiler.is_compiling()`时绕过缓存直接量化，避免把缓存状态编进图里（[`pithtrain/operators/linear.py#L183-L194`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/linear.py#L183-L194)）。
3. step结束、优化器步进之前`FP8WeightCacheControl.clear(*self.module)`把`_wq_cache`置空，把显存还给`optimizer.step()`（[`pithtrain/pipeline/dualpipev.py#L664-L665`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L664-L665)）。

```python
    def _get_quantized_weight(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if torch.compiler.is_compiling():
            return fp8cast_blockwise_transpose(self.weight)
        ver = FP8WeightCacheControl.version
        if self._wq_version == ver:
            return self._wq_cache
        result = fp8cast_blockwise_transpose(self.weight)
        self._wq_cache = result
        self._wq_version = ver
        return result
```

这段逻辑的实际后果是：**量化权重的生命周期是"一个step"，不是"一次前向"**；反过来，激活的量化生命周期是"一次调用"，因为它每次的前向输入都不同。两者被硬编码在同一个`forward`里，调用方完全看不到这个差别。这样的设计对DualPipeV很重要：一个step里交错执行的是不同micro-batch的层，但它们的权重是同一份，缓存命中率才成立；如果把缓存放在层对象外面按前向次数计数，交错执行反而会把它打乱。

量化本身是另一层契约。pith-train的E8M0缩放不是"取一个float的scale"，而是强制让缩放因子落在2的幂上；`_compute_fp8_scale`在Blackwell上用一条PTX指令`cvt.rp.satfinite.ue8m0x2.f32`取ceil，在Hopper上用IEEE-754位操作模拟同样的语义，最后用指数翻转求精确倒数（[`pithtrain/operators/deepgemm_quantize.py#L36-L83`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/deepgemm_quantize.py#L36-L83)）。下面只截取核心分支：

```python
    FP8_MAX_RCP: tl.constexpr = 1.0 / 448.0

    amax_clamped = tl.maximum(amax.to(tl.float32), 1e-4)
    scale_input = amax_clamped * FP8_MAX_RCP

    if NATIVE_E8M0:
        # SM100: native PTX cvt.rp (round-positive = ceil) to E8M0
        scale_e8m0_biased = tl.inline_asm_elementwise(
            asm="cvt.rp.satfinite.ue8m0x2.f32 $0, 0.0, $1;",
            constraints="=h,r",
            args=[scale_input],
            dtype=tl.uint16,
            is_pure=True,
            pack=1,
        ).to(tl.uint8)

        scale_fp = (scale_e8m0_biased.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    else:
        # SM90: emulate the same E8M0 power-of-2 ceil via IEEE-754 bit
        # manipulation -- clear mantissa bits (floor to pow2), then increment
        # the exponent if the value wasn't already an exact power of 2.
        bits = scale_input.to(tl.int32, bitcast=True)
        mantissa = bits & 0x007FFFFF
        scale_fp = ((bits & 0x7F800000) + tl.where(mantissa != 0, 0x00800000, 0)).to(
            tl.float32, bitcast=True
        )
```

（[`pithtrain/operators/deepgemm_quantize.py#L48-L73`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/deepgemm_quantize.py#L48-L73)，后半段的clamp与倒数翻转见`#L75-L83`）

为什么值得为"2的幂"写两条路径？因为只要scale是2的幂，量化与反量化的乘除就是精确的指数移位，不会在"乘以scale再除以scale"这个往返里再引入一轮尾数舍入，从而在语义上把"降精度带来的误差"与"scale选得准不准"拆成两件事。这里的精确性限于2的幂缩放乘除本身，FP8表示仍存在舍入误差。

真正把线性层与DualPipeV绑在一起的是反向传播的分工。`fp8_act_weight_gemm`在一次前向里同时返回`(output, input_t_fp8, scale_input_t)`，把转置后的激活留给后面的wgrad复用；`fp8_dgrad_wgrad`则把dgrad与wgrad拆成两个NT GEMM，二者共享同一套`fp8cast_rowwise_transpose`量化（[`pithtrain/operators/linear.py#L44-L83`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/linear.py#L44-L83)）。对专家GEMM，`FP8GroupedLinearFunc.backward`只立即算`grad_input`，把`grad_weight`包成闭包并检查`WeightGradStore.enabled`，决定是`put()`还是立即执行（[`pithtrain/operators/grouped_linear.py#L170-L237`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/grouped_linear.py#L170-L237)）；BF16的`GroupedLinearFunc`用的是同一个模式（[`#L19-L56`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/grouped_linear.py#L19-L56)）。

这里还有一个架构分叉值得记下来：Blackwell走`m_grouped_fp8_fp4_gemm_nt_contiguous(..., use_psum_layout=True)`，Hopper走`m_grouped_fp8_gemm_nt_contiguous(..., group_indices)`，Hopper的wgrad走`k_grouped_fp8_gemm_nt_contiguous`、Blackwell走`k_grouped_fp8_gemm_tn_contiguous`（[`pithtrain/operators/grouped_linear.py#L89-L102`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/grouped_linear.py#L89-L102)、[`#L203-L209`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/grouped_linear.py#L203-L209)）。`precompute_group_indices`只在Hopper + FP8时才返回per-row组索引，正是因为Blackwell的psum layout不需要它（[`pithtrain/operators/token_scatter.py#L370-L384`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/token_scatter.py#L370-L384)）。也就是说，**同一套模型代码在两代GPU上调用的是不同形状的ABI**，而差异被压在`grouped_linear.py`的两个分支里，模型层只负责把`group_indices`原样透传。

一个容易忽略的边界是GPT-OSS。它的专家权重是`[E, 2*inter, hidden]`的融合`gate_up_proj`与`[E, hidden, inter]`的`down_proj`，直接以裸`nn.Parameter`存在，绕开了`GroupedLinear`，于是FP8量化缓存也只能自己按名字维护一份dict（[`pithtrain/models/gpt_oss.py#L95-L157`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/models/gpt_oss.py#L95-L157)）。这说明用`training.Linear`绑定实现统一是一条主路径；当权重布局与`GroupedLinear`的`(E, out, in)`约定不同时，模型需要自行维护兼容层。

## 四、Attention：把"布局"和"通信"都关进custom op

线性层之外，模型层调用的第二类重算子就是注意力，而它同时牵着CP通信与packed序列两件事。注意力这一面，pith-train面对的是三件互相牵制的事：BSHD的残差流、CP下的环上通信、以及packed序列的varlen。它的处理方式可以概括成一句：**布局分叉只发生在注意力入口，通信要么进环、要么被custom op包成不透明节点**。

模型层看到的入口非常朴素。以Qwen3-MoE为例：

```python
        if distributed.cp_size > 1:
            attn_output = ring_attention_func(query_states, key_states, value_states, sm_scale=self.scaling, cp_group=distributed.cp_group)  # fmt: skip
        elif cu_seqlens is not None:
            attn_output = flash_attn_varlen_func(query_states.squeeze(0), key_states.squeeze(0), value_states.squeeze(0), cu_seqlens, S, softmax_scale=self.scaling, causal=True).unsqueeze(0)  # fmt: skip
        else:
            attn_output = flash_attn_func(query_states, key_states, value_states, softmax_scale=self.scaling, causal=True)  # fmt: skip
```

（[`pithtrain/models/qwen3_moe.py#L169-L174`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/models/qwen3_moe.py#L169-L174)）

三条路径共享同一个BSHD输入输出契约，只有packed序列会在入口处`squeeze(0)`成THD交给varlen，出来再`unsqueeze(0)`。这个约定被`AGENTS.md`写得很清楚：THD只存在于注意力kernel内部，残差流、norm、MoE、P2P与loss全程按BSHD处理，所以`cu_seqlens`只是`forward_stage1`的一个显式参数，不需要变成模块的隐藏状态。这一点对DualPipeV很关键：P2P的张量形状由`(batch, sequence, hidden)`决定，如果中间某层的布局变成了THD，P2P形状推导就得跟着引入额外的元数据。

CP路径的细节都在`ring_attention.py`里。它把全局序列切成`2 * cp_size`块，rank `r`持有块`r`与块`2 * cp_size - r - 1`，用镜像配对抵消因果掩码下的负载不均（[`pithtrain/operators/ring_attention.py#L1-L49`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ring_attention.py#L1-L49)）。每步先发下一步的`K/V`环跳，再调用FA4做本步计算，最后等环跳完成；三种K/V来源对应三种flash调用形状：

```python
    for step in range(cp_size):
        if step + 1 < cp_size:
            next_k, next_v, kv_work = post_ring_kv(k, v, cp_group, dst, src)
        if step == 0:
            partial_out, partial_lse, *_ = _flash_attn_fwd(
                q, k, v, softmax_scale=sm_scale, causal=True, return_lse=True
            )
            out, lse = combine_partial(out, lse, partial_out, partial_lse)
        elif step <= cp_rank:
            partial_out, partial_lse, *_ = _flash_attn_fwd(
                q,
                k[:, :block],
                v[:, :block],
                softmax_scale=sm_scale,
                causal=False,
                return_lse=True,
            )
            out, lse = combine_partial(out, lse, partial_out, partial_lse)
        else:
            partial_out, partial_lse, *_ = _flash_attn_fwd(
                q_back, k, v, softmax_scale=sm_scale, causal=False, return_lse=True
            )
            out, lse = combine_partial(out, lse, partial_out, partial_lse, start=block)
        if step + 1 < cp_size:
            wait_ring(kv_work)
            k, v = next_k, next_v
```

（[`pithtrain/operators/ring_attention.py#L162-L187`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ring_attention.py#L162-L187)）

这段循环里有两个我觉得很值得学的取舍。一个是"先投递、后计算"：`post_ring_kv`用`batch_isend_irecv`一次提交四个P2P op，返回`Work`列表后立刻进入flash计算，直到下一次迭代需要新K/V时才`wait_ring`。另一个是反向的显存策略：实现没有保存`cp_size`份partial output，而是用同一个环重新推导（[`#L19-L24`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ring_attention.py#L19-L24)）；这也解释了为什么`lse`必须作为输出保存下来：重算需要它做online softmax合并。

MLA路径（DeepSeek-V2）解决的是另一个量级的问题：标准环形注意力要传的是展开后的每head K/V，而MLA把K/V压成了低秩latent。pith-train选择在环上只传`normed_kv`（`kv_lora_rank`维）与共享的`k_pe`（`qk_rope_head_dim`维），收到之后每个rank在本地用`kv_b_proj`解压（[`pithtrain/operators/ring_attention.py#L403-L457`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ring_attention.py#L403-L457)）。用仓库自带的`deepseek-v2-lite/config.json`算一笔账：`num_attention_heads=16`、`qk_nope_head_dim=128`、`qk_rope_head_dim=64`、`v_head_dim=128`、`kv_lora_rank=512`（[`examples/pretrain_lm/deepseek-v2-lite/config.json#L13-L35`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/examples/pretrain_lm/deepseek-v2-lite/config.json#L13-L35)），于是

- 展开后每token的K/V元素数 = `16 × (128 + 64) + 16 × 128 = 3072 + 2048 = 5120`；
- 压缩后每token的环上负载 = `512 + 64 = 576`（`k_pe`共享、用`expand`广播，不随head数放大）；
- 比值`5120 / 576 ≈ 8.89`，与源码注释的"~8.9x"一致（[`#L406-L413`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ring_attention.py#L406-L413)）。

这一比值由配置维度复算得到，衡量的是环上元素数（BF16下对应`10240 B -> 1152 B`）。反向传播继承同样的压缩比：`d_nkv`形状仍为`kv_lora_rank`，`d_kpe`在发送前按head求和压回`qk_rope_head_dim`；每个rank每跳重新解压的代价是真实的算力开销，注释将其明确定位为"recompute for memory"权衡（[`#L633-L661`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ring_attention.py#L633-L661)）。FP8解压叠加在计算轴而非带宽轴上：`_mla_decompress`在`use_fp8`时把latent现量化再用`fp8_act_weight_gemm`做升维（[`#L428-L457`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ring_attention.py#L428-L457)），环上发送的`normed_kv`/`k_pe`本身仍是BF16。

<div align="center">
  <img src="./pics/mla-ring-kv-compression-layout.svg" alt="DeepSeek-V2-Lite的MLA Pass-the-Latent环形通信压缩账本与Zigzag分块配对示意图" width="100%">
</div>

还有一个实现细节决定了这些环能不能被`torch.compile(fullgraph=True)`接受：`ProcessGroup`不是合法的custom op参数，所以公共函数传入`cp_group.group_name`，op体内再用`_resolve_process_group`解析回group；整个环因此被包成一个不透明节点，Dynamo只需要知道它的输出形状，周围的LN/RoPE/残差仍可融合（[`pithtrain/operators/ring_attention.py#L283-L362`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ring_attention.py#L283-L362)、[`#L711-L745`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ring_attention.py#L711-L745)）。这一点和`flash_attn_v4.py`用`custom_op`+`register_fake`+`register_autograd`包装FA4是同一思路（[`pithtrain/operators/flash_attn_v4.py#L17-L99`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/flash_attn_v4.py#L17-L99)）。

Qwen3.5的Gated DeltaNet走的是另一条路：FLA的`chunk_gated_delta_rule`本身被`@torch.compiler.disable`，pith-train直接把它的fwd/bwd也包成custom op，让线性注意力区域保持fullgraph可编译；`register_fake`里把`A`的最后一维写死为64（FLA的chunk size），并在导入时把`TRITON_ABOVE_3_4_0`置为`False`，关闭FLA的`issue#640`保护开关（其`BK=64`反向误编译不适用于`head_k_dim=128`）（[`pithtrain/operators/gated_delta_rule.py#L1-L58`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/gated_delta_rule.py#L1-L58)）。模型文件则直接调用`gated_delta_rule(...)`，并在`forward_stage1`开头断言`cu_seqlens is None`（[`pithtrain/models/qwen35_moe.py#L67-L113`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/models/qwen35_moe.py#L67-L113)、[`#L297-L308`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/models/qwen35_moe.py#L297-L308)）。这两个硬编码（`A`的64维、packed未实现）划定了当前支持的模型边界。

## 五、MoE分发与token重排：让动态形状不打断流水线

到MoE这一面，pith-train面对的核心矛盾是：**token数是数据相关的动态值，而流水线、CUDA分配器与`torch.compile`都更喜欢稳定的形状。** 它的解法不是消除动态性，而是把动态性压缩到少数几个受控的缓冲区里，让其余部分看到的形状尽量整齐。

先看模型层怎么消费。Qwen3-MoE的`forward_stage1`在路由之后调用`prepare_dispatch`，`forward_stage3`则先按`expand_idx`还原展开布局、再`scatter_for_grouped_gemm`、跑专家GEMM、最后按`reverse_shuffle_idxs`还原token顺序：

```python
    def forward_stage1(
        self,
        hidden_states: torch.Tensor,
        rotary_posemb: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, RoutingInfo | None]:
        hidden_states, residual, topk_idx, topk_weight, lb_loss = self.forward_stage1_compute(hidden_states, rotary_posemb, cu_seqlens)  # fmt: skip
        if lb_loss is not None:
            MoELoadBalanceLossTracker.add(lb_loss)
        dispatch_tokens, routing = prepare_dispatch(hidden_states, topk_idx, topk_weight, self.mlp.num_experts, distributed.ep_size, self.mlp.experts_per_rank, distributed.ep_group)  # fmt: skip
        return dispatch_tokens, residual, routing

    def forward_stage3(
        self,
        gathered_tokens: torch.Tensor,
        expert_idxs: torch.Tensor | None = None,
        expand_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if distributed.ep_size > 1:
            gathered_tokens = padded_index_gather(gathered_tokens, expand_idx)
        output_tokens, reverse_shuffle_idxs, grouped_mm_offs, ks, ks_tensor = scatter_for_grouped_gemm(gathered_tokens, expert_idxs, self.mlp.experts_per_rank)  # fmt: skip
        del gathered_tokens
        outs = self.mlp.experts(output_tokens, grouped_mm_offs, ks=ks, ks_tensor=ks_tensor)
        return padded_index_gather(outs, reverse_shuffle_idxs)
```

（[`pithtrain/models/qwen3_moe.py#L204-L227`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/models/qwen3_moe.py#L204-L227)）

`RoutingInfo`和`AllToAllSplits`就是这一段与执行引擎之间的ABI：`topk_weight`、`expert_idxs`、`moe_local_idxs`、`expand_idx`、`dispatch_splits`、`combine_splits`六个字段（[`pithtrain/models/interface.py#L6-L17`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/models/interface.py#L6-L17)）。模型只负责"路由出这几个张量"，执行引擎负责"拿`dispatch_splits`去发stage2、拿`combine_splits`去发stage4"。中间那个`stage5`的加权聚合不在这个ABI里，它直接消费`topk_weight`与`moe_local_idxs`：

```python
        permuted_probs = topk_weight.view(-1)[moe_local_idxs]
        token_indices = moe_local_idxs // topk_weight.shape[1]
        weighted = (moe_outs.float() * permuted_probs.unsqueeze(-1)).to(moe_outs.dtype)
        aggregated = moe_outs.new_zeros(topk_weight.shape[0], moe_outs.shape[-1])
        aggregated.scatter_add_(0, token_indices[:, None].expand_as(weighted), weighted)
        return residual + aggregated.view(*residual.shape)
```

（[`pithtrain/models/qwen3_moe.py#L240-L245`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/models/qwen3_moe.py#L240-L245)，`ep_size == 1`的捷径在`#L237-L239`）

现在看`prepare_dispatch`怎么把"去哪"变成可发送的split。EP大于1时，它先跑三个Triton kernel算出token到EP rank的去重计数、每个rank的专家直方图、去重索引与`expand_idx`，然后把每专家的token数与去重计数打包进`send_meta`，用**一次**小all-to-all交换：

```python
    (
        tokens_per_ep_rank,
        dedup_tokens_per_gpu,
        dispatch_token_idxs,
        idxs,
        expand_idx,
        send_meta,  # (ep_size, experts_per_rank + 1) interleaved: [tpe_0..., dedup_0, ...]
    ) = fused_dedup_prepare_dispatch(topk_ids, num_experts, ep_size, experts_per_rank)

    # -- Metadata all-to-all (piggyback dedup counts alongside per-expert token counts) --
    recv_meta = send_meta.new_empty(send_meta.shape[0])
    torch.compiler.disable(dist.all_to_all_single)(recv_meta, send_meta, group=ep_group)
    recv_meta_2d = recv_meta.view(ep_size, experts_per_rank + 1)
    tokens_per_expert_group = recv_meta_2d[:, :experts_per_rank].reshape(-1)
    dedup_tokens_from_each_gpu = recv_meta_2d[:, experts_per_rank]  # (ep_size,)

    m = topk_ids.shape[0]
    expert_idxs, output_splits_tensor = build_expert_idxs(
        tokens_per_expert_group, ep_size, experts_per_rank, max_total=m * k * ep_size
    )
```

（[`pithtrain/operators/ep_dispatch.py#L608-L627`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ep_dispatch.py#L608-L627)）

后面的四件事决定了这段ABI能不能用：

1. **两次all-to-all的顺序**：先交换元数据，才能知道每个接收方要收多少token、每个发送方要发多少；随后用`input_splits`/`output_splits`做`expand_idx`的第二次all-to-all，并按发送方偏移用`adjust_expand_idx`修正（[`#L629-L666`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ep_dispatch.py#L629-L666)）。
2. **splits的host同步是设计内代价**：四个splits批量异步D→H到pinned buffer后一次`synchronize()`，再`tolist()`成Python list；注释与代码都承认每层分发会有一次host同步（[`#L629-L646`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ep_dispatch.py#L629-L646)）。`prepare_dispatch`整体还标了`torch.compiler.disable`，所以它是`forward_stage1`里主要的不参与fullgraph编译的部分（[`#L580-L588`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ep_dispatch.py#L580-L588)）。
3. **去重只在"同一token的多个专家落在同一rank"时才省通信**：`fused_dedup_prepare_dispatch`对每个token用int32位图记录它命中的EP rank，同一rank只发一次，再用`expand_idx`在接收端还原（[`#L580-L596`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ep_dispatch.py#L580-L596)）。因此去重收益取决于同一token的多个专家命中同一EP rank的比例；若`k`个专家分布在`k`个不同rank，通信量不变。
4. **`ep_size <= 32`是硬上限**：去重位图是int32，超过32个EP rank直接断言失败（[`pithtrain/operators/ep_dispatch.py#L308-L310`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ep_dispatch.py#L308-L310)）。同理，`ep_size == 1`时有一条显式捷径，直接expand出`k`份并返回只含`topk_weight`/`expert_idxs`的`RoutingInfo`（[`#L602-L606`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ep_dispatch.py#L602-L606)）。

专家GEMM前的重排由`token_scatter.py`负责。`ScatterForGroupedGemm`先用prep kernel做bincount、按128对齐padding与前缀和，然后用scatter kernel把token按专家写到预分配缓冲，最后把输出收窄到`sum(ks)`；反向只需要`reverse_shuffle_idxs`做一次gather（[`pithtrain/operators/token_scatter.py#L156-L284`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/token_scatter.py#L156-L284)）。几处细节是专门为动态形状准备的：

- `max_m_padded = m + num_groups * (padding_alignment - 1)`再按1024行对齐，先超额分配、再在kernel内清零padding行、最后`output_tokens[:actual_M]`收窄，不需要用`.item()`取长度；`ks`仍经pinned buffer回读并在copy stream上同步，但长度在kernel执行后才确定（[`#L189-L201`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/token_scatter.py#L189-L201)、[`#L253-L266`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/token_scatter.py#L253-L266)）。
- `padded_index_gather`反向只需要index与输入形状，不需要保存输入张量；输出按1024行对齐分配，让caching allocator跨micro-batch看到稳定的块大小（[`#L287-L336`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/token_scatter.py#L287-L336)）。
- `_pinned_buffers`与copy stream/event是进程全局的，源码注释明确约定MoE前向/反向单线程执行；一旦引入两个模型同进程step或普通多线程`.backward()`，共享缓冲会竞争（[`#L10-L23`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/token_scatter.py#L10-L23)）。这条约束在DualPipeV下恰好成立：前向从单线程发起，反向经`run_backward`禁用了autograd多线程。

除了这两个大件，MoE的激活与bias也有小算子：DeepSeek/Qwen3的`silu_mul`只保存`gate`/`up`两个张量并在反向重算sigmoid；GPT-OSS的`clamped_swiglu`在饱和区把梯度置零；`indexed_bias_add`用Triton分段归约替代`bias[group_ids]`的bf16原子加（[`pithtrain/operators/silu_mul.py#L1-L19`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/silu_mul.py#L1-L19)、[`clamped_swiglu.py#L1-L9`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/clamped_swiglu.py#L1-L9)、[`indexed_bias_add.py#L1-L13`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/indexed_bias_add.py#L1-L13)）。`indexed_bias_add.py`的注释称"GPT-OSS专家bias的原子加曾占约48% GPU时间，而专家GEMM不到2%"（此为源码注释声称，对应第十节核验表条目）。

## 六、loss与集合通信：把"求和"和"归一化"拆到两端

pith-train的loss链路只有一个算子`cross_entropy`，但它的两个设计决定都与流水线和并行度直接相关。

第一个决定是**前向就写梯度**。`cross_entropy_fwd`每个program处理一行token，两遍扫词汇表：第一遍求在线softmax的`m`与`d`，第二遍把`softmax(x)/N`直接写回logits，再把目标位减`1/N`，同时把每行loss写到另一个buffer（[`pithtrain/operators/cross_entropy.py#L15-L79`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/cross_entropy.py#L15-L79)）。于是反向只剩下一次`mul_`：

```python
        loss = loss_1d.sum() / n_non_ignore.float().squeeze()
        ctx.save_for_backward(inp.detach())
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        (inp,) = ctx.saved_tensors
        inp.mul_(grad_output.to(inp.dtype))
        return inp, None, None
```

（[`pithtrain/operators/cross_entropy.py#L117-L125`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/cross_entropy.py#L117-L125)）

这段代码的隐含契约是：**调用方不能在前向之后再读`logits`的原值**，因为logits张量已经被写成梯度；`inp.mul_`也只在反向一次时语义正确。它省掉了整块logits梯度的激活内存，并把"loss计算"和"梯度计算"压进同一次内核；代价是把张量的生命周期约束从"autograd管理"挪到了"调用方自觉"。在`tasks/pretrain_lm.py`里，`objective`拿到`logits`后立刻调用`cross_entropy`、把返回值乘上非忽略token数、然后只把`(loss, loss.detach())`交回调度器（[`pithtrain/tasks/pretrain_lm.py#L126-L144`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/tasks/pretrain_lm.py#L126-L144)）。`loss`是供反传的求和值，`objective_output`是`loss.detach()`供日志使用；这也是为什么`DualPipeV.step()`的objective契约要求返回`(loss, objective_output)`二元组，并在反向之后把`loss`原地detach（[`pithtrain/pipeline/dualpipev.py#L539-L551`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L539-L551)）。

第二个决定是**归一化的位置**。objective返回的是micro-batch内的token求和，训练步在`model.step()`返回之后才统一做

```python
    scale = 1.0 / (num_tokens * distributed.dp_size * distributed.cp_size)
    for p in model.parameters():
        if p.grad is not None:
            p.grad.mul_(scale)
```

（[`pithtrain/tasks/pretrain_lm.py#L415-L423`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/tasks/pretrain_lm.py#L415-L423)，`num_tokens`的计数见`#L398-L413`）

这道`scale`和FSDP的`set_gradient_divide_factor(1.0)`是一对：FSDP的默认行为是对梯度取平均，而pith-train让attn与expt两类参数都做**纯求和**，把唯一的平均留到训练步里按全局token数除一次（[`pithtrain/modules/training.py#L384-L391`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/modules/training.py#L384-L391)）。源码注释解释了为什么两类参数可以共享同一个`scale`：expert参数的副本组虽然只覆盖expert视图的dp，但每个成员已经通过all-to-all收到了整个EP组的token，所以两类求和都已覆盖全部数据。这里还有一个只在packed数据上有意义的边界：当前实现按"每个rank的token数相同"来乘`dp * cp`，注释明确说packed带`-100` mask时这个前提不成立（[`#L415-L420`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/tasks/pretrain_lm.py#L415-L420)）。换句话说，**token加权在pretraining数据上是对的，但在packed SFT数据上还需要额外修**；这是一条源码自己写出来的限制。

集合通信这边的原语只有一个：`direct_all_to_all`。它不包`autograd.Function`，只是把`torch.distributed.all_to_all_single(async_op=True)`的`Work`句柄挂到输出张量的`.comm_work`属性上，同时把输出按1024行对齐分配：

```python
    valid_size = sum(output_split_sizes)
    padded_size = (
        (valid_size + _ALLTOALL_PAD_ALIGNMENT - 1)
        // _ALLTOALL_PAD_ALIGNMENT
        * _ALLTOALL_PAD_ALIGNMENT
    )
    buf = input.new_empty(padded_size, *input.shape[1:])
    output = buf[:valid_size]
    comm_work = _all_to_all_single(
        output, input, output_split_sizes, input_split_sizes, group, async_op=True
    )
    output.comm_work = comm_work
    return output
```

（[`pithtrain/operators/all_to_all.py#L35-L47`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/all_to_all.py#L35-L47)）

pith-train的文档`AGENTS.md`把`AllToAll`描述成"Differentiable collective wrapper"，但当前源码的`direct_all_to_all`加了`@torch.no_grad()`，并不参与autograd，反向由执行引擎手工发起（`stage2_b`/`stage4_b`交换splits）。这个原语的实际价值在于它把异步句柄暴露给执行引擎：`stage2_f`可以在`comm_stream`上发起通信后立刻返回，把`Work`交给`ExecutionCtx.fwd_comm_work`，由`stage3_f`在消费数据前才`wait()`。

## 七、DualPipeV调度：八步里哪些步骤在等，哪些步骤在填

至此，算子侧的契约已经齐全：线性层交出`WeightGradStore`闭包，attention把环包成不透明节点，dispatch把动态形状收进`RoutingInfo`，loss把梯度写回logits。现在看调度器怎样把这些零件按八步摆开。调度器本身在`pipeline/dualpipev.py`。它的血缘关系在文件开头就写明了：类与八步调度派生自DeepSeek的DualPipe（MIT许可），P2P的`_append_irecv`/`_append_isend`并入自`comm.py`，而`overlapped_forward_backward()`、FSDP集成、FP8权重缓存与五阶段分解是pith-train自己的增补（[`pithtrain/pipeline/dualpipev.py#L1-L24`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L1-L24)）。这与[《DualPipe深度解析》](../dualpipe/deep-dive.md)里"官方骨架不含细粒度重叠"的结论对得上；我在这一节只关心pith-train自己补的那部分，以及它保留的骨架部分与算子层的关系。

V形布局先把层分给`2 * pp_size`个chunk：rank `r`持有chunk `r`与`2 * pp_size - 1 - r`，所以一个rank上天然有"一个方向的前向"与"另一个方向的反向"可同时跑。`layer_partition`把余数优先分给内层阶段，因为边缘阶段还背着embed与norm+lm_head（[`pithtrain/pipeline/dualpipev.py#L66-L84`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L66-L84)）。`Microbatch`的契约也值得单独记：**每个pipeline rank都拿到同一份结构相同的micro-batch列表**，于是每个rank都能在本地从`model_inputs[0].shape`推出P2P激活形状，不需要跨rank广播（[`#L87-L109`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L87-L109)、[`#L199-L228`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L199-L228)）。这比官方那种一次性全局注册shape的做法多付出了元数据一致性要求，换来的是支持逐micro-batch变长（ragged）形状。

八步调度的循环次数直接抄官方，但读的时候要盯住每一步在填什么空泡。下表按`pp_rank = r`、`pp_size = p`记：

| 步骤 | 次数 | 调用 | 它在填什么 |
| --- | --- | --- | --- |
| 1 nF0 | `(p-r-1)*2` | `_forward_chunk(0)` | 预热阶段的单向流水 |
| 2 nF0F1 | `r+1` | `_forward_chunk(0)`+`_forward_chunk(1)` | 两个V块的前向交错 |
| 3 nB1W1F1 | `p-r-1` | `_backward_chunk(1, enable_zb=True)`+`_weight_chunk()`+`_forward_chunk(1)` | 把chunk级wgrad（W）塞进反向与另一块前向之间 |
| 4 nF0B1F1B0 | `num_chunks - 2p + r + 1` | 两次`_forward_backward_chunk` | 主步：双向（F0与B1、F1与B0）互相配对 |
| 5 nB1F1B0 | `p-r-1` | `_backward_chunk(1)`+`_forward_backward_chunk(1,0)` | 收尾阶段继续配对 |
| 6 nB1B0 | `r+1` | 两次`_backward_chunk`，后半开启零气泡 | 反向收尾，按rank奇偶决定何时开ZB |
| 7 nWB0 | `p-r-1` | `_weight_chunk()`+`_backward_chunk(0, enable_zb=True)` | W与反向配对 |
| 8 nW | `r+1` | `_weight_chunk()` | 纯权重梯度阶段，结束时断言队列为空 |

第3步的chunk级零气泡与第4步的双向交错是两种不同粒度，先看这两步在主循环里的衔接（第4步同时把`i == 0`的先导块与后续稳态块分开处理）：

```python
        # Step 3: nB1W1F1 (Use zero bubble)
        step_3 = pp_size - pp_rank - 1
        for i in range(step_3):
            self._backward_chunk(1, enable_zb=True)
            self._recv_forward(1)
            self._weight_chunk()
            self._forward_chunk(1, recv=False)

        # Step 4 (Main step): nF0B1F1B0
        step_4 = num_chunks - pp_size * 2 + pp_rank + 1
        for i in range(step_4):
            if i == 0:
                if self.is_last_pp_rank:
                    # NOTE: We don't overlap these two chunks to further reduce bubble size.
                    self._forward_chunk(0, recv=False, send=False)
                    self._send_forward(1)
                    self._backward_chunk(1, send=False)
                    self._send_forward(0)
                    self._send_backward(1)
                else:
                    self._forward_backward_chunk(0, 1, recv0=False)
            else:
                self._forward_backward_chunk(0, 1)
            self._forward_backward_chunk(1, 0)
```

（[`pithtrain/pipeline/dualpipev.py#L604-L627`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L604-L627)，完整的八步见`#L590-L656`）

第3步的`enable_zb=True`与第4步的`_forward_backward_chunk`是两种不同粒度：前者把整个chunk的wgrad推给`_weight_chunk()`（`WeightGradStore.pop()`），后者在`overlapped_forward_backward`内部逐层处理。这个区别我在下一节展开。

P2P收发本身是同步的：所有`P2POp`先追加到`self.comm_ops`，由`_commit_and_wait_comm`一次性`batch_isend_irecv`再逐个`wait()`（[`#L439-L525`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L439-L525)）。这和[五框架横比](../../rlhf/training-backend-landscape/readme.md)里"pith-train的P2P不重叠"的判断一致：**重叠的主角是层内stage2/4的all-to-all与另一方向计算，而非流水线边界上的激活收发**。把这两类通信分开看，才不会把"支持通信重叠"当成一个笼统的标签。

调度器还负责两处与算子层强耦合的收尾工作。第一处是FSDP：因为反向通过`run_backward`手工调用autograd引擎，FSDP的autograd钩子不会触发，所以`step()`开头先把`is_last_backward`、`reshard_after_backward`、`requires_gradient_sync`关掉，并把`post_backward_final_callback_queued`直接置位；循环结束后再手动调用`post_backward()`与`_root_post_backward_final_callback()`（[`#L555-L567`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L555-L567)、[`#L667-L690`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L667-L690)）。源码注释估计每个`run_backward()`排队的root post-backward callback约有150–250 us CPU开销；机制上，手动补调`post_backward()`是梯度规约正常执行的必要步骤。

第二处是FP8缓存：`step()`开头递增版本、结尾`clear()`，把权重量化缓存的生命周期钉在"一个step"上，这一点在第三节已经从算子侧看过。

## 八、DualPipeV执行：五阶段如何被配对成流水

八步调度只规定了"什么时候调哪个chunk"，真正把stage函数与双流事件配起来的是执行引擎。`execution.py`是"零件库"，`dualpipev.py`后半段的`overlapped_forward_backward`是"装配线"。这个物理拆分对读代码的人不太友好（要两个文件对照读），但它把职责切得很干净：`execution.py`保持无调度状态，只提供stage函数、记录结构与`ExecutionCtx`；交错循环放在调度器文件里，因为它要直接访问`chunk_records`与`comm_stream`（[`pithtrain/pipeline/execution.py#L1-L16`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/execution.py#L1-L16)）。

配对能成立的最小机制是`ExecutionCtx`里的两条流、两个事件与两个句柄：`comm_stream`专跑all-to-all，`comp_stream`跑计算，`fwd_event`/`bwd_event`标记计算侧的最新进度，`fwd_comm_work`/`bwd_comm_work`保存异步all-to-all的`Work`（[`pithtrain/pipeline/execution.py#L81-L106`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/execution.py#L81-L106)）。看`stage2_f`与`stage3_f`就能明白它怎么用：

```python
def stage2_f(ctx: ExecutionCtx, layer: LayerProtocol, dispatch_tokens: torch.Tensor, dispatch_splits: Optional[AllToAllSplits]):
    """
    Stage2 forward: all-to-all dispatch for expert parallelism.
    """
    nvtx.range_push("layer%02d.stage2_f" % layer.idx)
    record = Stage2Record()

    ctx.comm_stream.wait_event(ctx.fwd_event)

    dispatch_tokens = dispatch_tokens.detach()
    record.splits = dispatch_splits
    if dispatch_splits is not None:
        with torch.cuda.stream(ctx.comm_stream):
            gathered_tokens = direct_all_to_all(dispatch_tokens, dispatch_splits.output_splits, dispatch_splits.input_splits, distributed.ep_group)
    else:
        gathered_tokens = dispatch_tokens

    ctx.fwd_comm_work = getattr(gathered_tokens, "comm_work", None)
    setattr(gathered_tokens, "comm_work", None)

    nvtx.range_pop()
    return record, gathered_tokens
```

（[`pithtrain/pipeline/execution.py#L180-L201`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/execution.py#L180-L201)）

`stage2_f`只做三件事：让通信流等待计算流产生`dispatch_tokens`的事件、在通信流上发起all-to-all、把句柄摘下来交给`ExecutionCtx`。它**不等待通信完成**，因此调用方可以马上安排另一段计算。等到`stage3_f`真正要消费`gathered_tokens`时才补上等待：

```python
    if ctx.fwd_comm_work is not None:
        ctx.fwd_comm_work.wait()
    _drain_deferred_free(ctx)

    moe_outs = layer.forward_stage3(gathered_tokens, expert_idxs, expand_idx)
    record.outs = Stage3Outs(moe_outs)
    # Free the args storage - only safe for MoE layers with EP where
    # padded_index_gather is the first consumer and doesn't save the input.
    # When ep_size==1, gathered_tokens shares storage with dispatch_tokens.
    if expert_idxs is not None and ctx.fwd_comm_work is not None:
        gathered_tokens.untyped_storage().resize_(0)

    ctx.comp_stream.record_event(ctx.fwd_event)
```

（[`pithtrain/pipeline/execution.py#L263-L275`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/execution.py#L263-L275)）

这里的`_drain_deferred_free`与`resize_(0)`是"计算-通信配对"不得不一起处理的显存契约：前一轮的`stage2`可能在`fwd_comm_deferred_free`里挂了待释放的张量，等`stage3_f`的`wait()`之后统一释放；专家计算结束后，`gathered_tokens`的数值也不再需要，但只有在`ep_size > 1`（即真的发生过all-to-all，tensor不与`dispatch_tokens`共享存储）时才敢`resize_(0)`（[`#L244-L250`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/execution.py#L244-L250)）。这条守卫很容易在重构时被忽略：如果`ep_size == 1`也执行`resize_(0)`，`dispatch_tokens`与`gathered_tokens`共享的存储会被提前释放。源码在`stage5_f`与顺序通道里对同一类共享存储也做了相同守卫（[`#L388-L410`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/execution.py#L388-L410)、[`#L674-L691`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/execution.py#L674-L691)）。

真正把"通信"与"另一方向的计算"配成对的是`overlapped_forward_backward`的主循环。下面截取一轮稳态迭代的后半段：

```python
        # Module 1 layer L-l-1 stage 3 backward
        record = chunk_record1.layers[-l - 1].stage3
        gathered_tokens_grad = stage3_b(ctx, module1_layers[-l - 1], record, (moe_outs_grad,))

        # Module 0 layer l stage 2 forward
        record, gathered_tokens = stage2_f(
            ctx,
            module0_layers[l],
            dispatch_tokens,
            routing.dispatch_splits if routing is not None else None,
        )
        chunk_record0.layers[layer_idx0].stage2.splits = record.splits
        if routing is not None and ctx.fwd_comm_work is not None:
            ctx.fwd_comm_deferred_free.append(dispatch_tokens)  # freed after Stage 3 waits

        # Module 1 layer L-l-1 stage 2 backward
        record = chunk_record1.layers[-l - 1].stage2
        dispatch_tokens_grad = stage2_b(
            ctx, module1_layers[-l - 1], record, (gathered_tokens_grad,)
        )

        # Module 1 layer L-l-1 stage 3 weight backward
        stage3_w(module1_layers[-l - 1])

        # Module 0 layer l stage 3 forward
        record, moe_outs = stage3_f(
            ctx,
            module0_layers[l],
            gathered_tokens,
            routing.expert_idxs if routing is not None else None,
            routing.expand_idx if routing is not None else None,
        )
        chunk_record0.layers[layer_idx0].stage3.args = record.args
        chunk_record0.layers[layer_idx0].stage3.outs = record.outs
```

（[`pithtrain/pipeline/dualpipev.py#L849-L882`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L849-L882)）

按`dualpipev.py#L765-L882`的完整稳态循环（`l >= 1`）按调用序读这一轮，一共9个步骤：先由`stage1_stage5_b`（或`stage1_b`+`stage5_b`，`L777`/`L785-L788`）等待上一轮`stage2_b`的`bwd_comm_work`并在`comp_stream`上跑反向；接着`stage4_f`（`L794`）和`stage4_b`（`L808`）先后向同一条`ctx.comm_stream`提交module0层`l-1`的前向combine与module1层`L-l-1`的反向reverse-combine（dispatch方向）；随后`stage5_stage1_f`（或`stage5_f`+`stage1_f`，`L817`/`L832-L843`）等待`stage4_f`完成后在`comp_stream`上执行前向，此时`stage4_b`正在`comm_stream`上并发执行；之后进入上面截出的后半段：`stage3_b`（`L851`）等待`stage4_b`完成后计算module1当前层`L-l-1`的dgrad；`stage2_f`（`L854`）与`stage2_b`（`L866`）再先后向同一条`ctx.comm_stream`提交module0层`l`的前向dispatch与module1当前层`L-l-1`的反向reverse-dispatch（combine方向，交换splits）；紧接着`stage3_w`（`L871`）在`comp_stream`上执行module1**当前层`L-l-1`**的wgrad，与正在`comm_stream`上排队的`stage2_f`/`stage2_b`重叠；最后`stage3_f`（`L874`）等待`stage2_f`完成后在`comp_stream`上跑module0层`l`的专家计算，与仍在执行的`stage2_b`继续重叠，直到下一轮的`stage1_stage5_b`（或循环尾声`L901`的`stage1_b`）才等待`stage2_b`。

这里有一个必须分清的流语义细节：**`stage4_f`与`stage4_b`、`stage2_f`与`stage2_b`各自提交在同一条`ctx.comm_stream`上，在通信流内部是串行排队的，提交动作本身不是计算填充**；真正发生并发重叠的是`comp_stream`与`comm_stream`之间的窗口（即`stage5_stage1_f`重叠`stage4_b`、`stage3_w`重叠`stage2_f`/`stage2_b`、`stage3_f`重叠`stage2_b`）。至于稳态循环里的`stage4_f`，它与`stage5_stage1_f`开头的`wait()`之间只有`stage4_b`的异步入队而没有`comp_stream`计算块；只有在最后一层`L-1`的循环尾声（[`#L885-L906`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L885-L906)），`stage4_f`才与module1层0的`stage1_b`形成计算重叠。

<div align="center">
  <img src="./pics/dualpipev-stage-overlap-timeline.svg" alt="DualPipeV八步调度矩阵与overlapped_forward_backward稳态9步双流并发时间线" width="100%">
</div>

把六类动作的句柄、等待点与真实重叠窗口收拢到一张表里：

| 通信/延迟动作 | 发起处的异步句柄 | 谁等它 | `comp_stream`上的并发重叠窗口 |
| --- | --- | --- | --- |
| `stage2_f`前向dispatch | `ctx.fwd_comm_work`（`L854`） | `stage3_f`开头（`execution.py#L263-L264`） | module1当前层`L-l-1`的`stage3_w`（`L871`）；同流紧排`stage2_b` |
| `stage4_f`前向combine | `ctx.fwd_comm_work`（`L794`） | `stage5_stage1_f`/`stage5_f`开头（`execution.py#L401-L402, L448-L449`） | 稳态无中间计算块（仅同流紧排`stage4_b`）；仅最后一层`L-1`尾声与`stage1_b`（`L901`）重叠 |
| `stage2_b`反向reverse-dispatch（combine方向） | `ctx.bwd_comm_work`（`L866`） | 下轮`stage1_stage5_b`/`stage1_b`开头（`execution.py#L158-L159, L473-L474`） | 本轮`stage3_w`（`L871`）与module0层`l`的`stage3_f`（`L874`） |
| `stage4_b`反向reverse-combine（dispatch方向） | `ctx.bwd_comm_work`（`L808`） | `stage3_b`开头（`execution.py#L287-L288`） | module0的`stage5_stage1_f`（`L817`，或`stage5_f`+`stage1_f`） |
| 流水线P2P | `comm_ops`列表（`_append_irecv`/`_append_isend`） | `_commit_and_wait_comm` | 无，同步等待 |
| 层内wgrad | `WeightGradStore`队列 | `stage3_w`（交错路径）或`_weight_chunk`（顺序路径） | 交错路径填在`stage2_f`/`stage2_b`期间；顺序路径按调度步安排 |

一句话概括：**DualPipeV的重叠是把一个方向的`stage2`/`stage4`通信，与另一个方向的`stage1`/`stage3`/`stage5`（及`stage3_w`）计算排进`comm_stream`与`comp_stream`的并发窗口；P2P与FSDP梯度同步则在重叠循环之外单独处理。**这也是它和官方DualPipe骨架的最大差异：官方留白的`overlapped_forward_backward`在这里被写成约250行的五阶段交错循环。

### 双粒度WeightGradStore：同一份队列，两种时间尺度

读`execution.py`时，有一个很容易被忽略的事实：`WeightGradStore`在pith-train里被用在两个完全不同的时间窗口里。`stage3_b`在运行反向时**无条件**把`WeightGradStore.enabled`置为`True`，紧接着在同一个`stage3_b`之后，`stage3_w`立即`flush()`再`pop()`：

```python
    WeightGradStore.enabled = True
    run_backward(record.outs, grad_tensors)
    WeightGradStore.enabled = False

    ctx.comp_stream.record_event(ctx.bwd_event)

    gathered_tokens_grad = record.args.gathered_tokens.grad

    nvtx.range_pop()
    return gathered_tokens_grad


def stage3_w(layer: LayerProtocol):
    """
    Stage3 backward for weight.
    """
    nvtx.range_push("layer%02d.stage3_w" % layer.idx)

    WeightGradStore.flush()
    WeightGradStore.pop()

    nvtx.range_pop()
```

（[`pithtrain/pipeline/execution.py#L290-L311`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/execution.py#L290-L311)）

这是逐层粒度的Zero Bubble：`stage3_b`只负责把dgrad算出来交给`stage2_b`，wgrad闭包被压进队列；同一轮稍后的`stage3_w`立刻把它执行掉。它**不依赖**外层调度器的`enable_zb`，也不看`WeightGradStore.enabled`在chunk级处于什么状态。

外层则是整chunk粒度：`_backward_compute_chunk`用`WeightGradStore.enabled = enable_zb`包住整个顺序路径的`model_backward()`，如果开启就把整个chunk的wgrad推迟到后续`_weight_chunk()`才执行（[`pithtrain/pipeline/dualpipev.py#L261-L308`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L261-L308)、[`#L420-L429`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L420-L429)）。它对应的是官方调度里"把W推到尾部填气泡"的宏观粒度。

两条路径共用同一个进程全局队列（[`pithtrain/pipeline/execution.py#L39-L63`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/execution.py#L39-L63)），因此`step()`末尾那句`assert WeightGradStore.funcs_queue.empty()`必须同时覆盖两条路径；好在同一时刻只走一条（交错主步只走逐层路径，顺序步骤只走chunk路径）。这也解释了为什么`WeightGradStore`是类属性而不是实例属性：它要跨`execution.py`的`stage3_b`、`grouped_linear.py`的autograd Function与`dualpipev.py`的`_weight_chunk()`三处协同，传实例会把调用链污染得很长。

手动反向是这套机制能工作的前提。`run_backward`过滤掉`None`的梯度对，用`torch.autograd.set_multithreading_enabled(False)`包住`Variable._execution_engine.run_backward(...)`的私有API调用（[`pithtrain/pipeline/execution.py#L66-L78`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/execution.py#L66-L78)）。相比`.backward()`，它换来了按阶段粒度控制反向执行、用`allow_unreachable=True`容忍阶段间图断裂的能力；代价是依赖PyTorch私有接口、必须禁用autograd多线程，并且要自己补FSDP的后处理。把这三点连起来看，pith-train的"重叠"是一笔完整的交易：调度器自由度换来的是对autograd引擎、FSDP钩子与显存生命周期的接管。

## 九、模型、运行时与checkpoint的边界

把算子与执行收拢之后，还剩三条边界需要说明，否则读者会以为"算子层就是全部"。

**第一条是模型协议。**`LayerProtocol`只要求`idx`、`mlp`与三个stage方法、`reference_forward`；`ModelProtocol`只要求`stage_index`/`stage_count`/`hidden_size`/`layers`、`forward_posemb`/`forward_prolog`/`forward_epilog`与`reference_forward`（[`pithtrain/models/interface.py#L26-L116`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/models/interface.py#L26-L116)）。`reference_forward`直接服务于正确性校验：`tests/test_dualpipev.py`正是用单阶段参考实现`phase=-1`跑同一批micro-batch，再与DualPipeV的loss对比`rtol=1e-3, atol=1e-3`（[`tests/test_dualpipev.py#L393-L407`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/tests/test_dualpipev.py#L393-L407)），梯度则用cosine diff在`eps=1e-2`下逐参数比较，并对bf16噪声底与Gated DeltaNet的`A_log`/`dt_bias`给了更宽的阈值（[`#L415-L479`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/tests/test_dualpipev.py#L415-L479)）。协议把"五阶段可交错"与"单阶段可参考"这两件事绑在同一个模型定义里，这是pith-train相对官方单钩子设计最值钱的一处抽象：它让四个模型复用同一个交错引擎，而不是每个模型重写一遍`overlapped_forward_backward`。

**第二条是运行时。**当前源码用两张3D网格而不是一张4D网格：`attn_mesh = (pp, dp, cp)`、`expt_mesh = (pp, dp, ep)`，两者共享最外层的pp，于是`dp * cp == expt_dp * ep == world_size // pp`；CP与EP各自只需整除stage size，不必互相整除（[`pithtrain/modules/distributed.py#L129-L177`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/modules/distributed.py#L129-L177)、[`docs/architecture.md#L86-L113`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/docs/architecture.md#L86-L113)）。FSDP按参数类别选网格：路由专家权重挂在`expt_mesh["dp"]`上，其余参数挂在展平后的`attn_mesh["dp","cp"]`上，每个layer做两次`fully_shard`，并且`reshard_after_forward=False`（[`pithtrain/modules/training.py#L341-L392`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/modules/training.py#L341-L392)）；`hsdp_replica > 1`时再把两个组各自拆成`(replica, shard)`。这里"不丢参数"与"纯求和"是两个相互独立的决定：前者意味着一份参数只all-gather一次、用完不释放，后者意味着梯度归一化只在训练步发生；**这两个决定由`apply_fsdp`与`pretrain_lm.train_step`共同承担，改其中一端必须同时改另一端**。

<div align="center">
  <img src="./pics/dual-3d-mesh-topology.svg" alt="pith-train双3D并行网格attn_mesh与expt_mesh拓扑及FSDP梯度归一化映射图" width="100%">
</div>

**第三条是checkpoint。**磁盘上的canonical格式没有`module.{N}.`前缀、专家逐个索引；运行时的localized格式带DualPipeV前缀、专家按EP rank堆叠。`to_canonical_model`/`to_canonical_optim`做解堆叠与前缀剥离，`to_localized_model`/`to_localized_optim`做反向重映射、重堆叠并按当前活跃优化器重建param_groups（[`pithtrain/modules/checkpoint.py#L1-L11`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/modules/checkpoint.py#L1-L11)、[`#L217-L221`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/modules/checkpoint.py#L217-L221)、[`#L304-L341`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/modules/checkpoint.py#L304-L341)）。专家DTensor的解包直接取`_local_tensor`，不触发GPU all-gather（[`#L59-L110`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/modules/checkpoint.py#L59-L110)），所以保存时每个rank只写自己拥有的专家键。对算子层而言，checkpoint的意义在于**把运行时的张量布局与磁盘上的参数语义解耦**：无论FP8还是BF16、EP设为几，canonical里都是同一套全局专家编号；而`train_step`只对运行时本地参数做逐元素梯度缩放和裁剪，因此无需关心磁盘键映射。

## 十、哪些优化是源码能坐实的，哪些只是源码注释

读完这些性能设计后，可以按一条边界做归类：**源码能证明机制存在，实际加速收益需要GPU profiler验证**。本文结论均来自固定commit源码阅读与配置维度复算，未在GPU上执行训练、单测或profiling；下表逐条区分机制证据与注释声称：

| 说法 | 源码证据 | 核验状态 |
| --- | --- | --- |
| EP分发用3个Triton kernel替换约22个PyTorch kernel | `ep_dispatch.py`开头docstring列出三kernel与"~22 small PyTorch kernel launches"（[`#L1-L26`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ep_dispatch.py#L1-L26)） | 机制确认（三kernel、O(n)计数排序、`tl.histogram`）；"22"来自源码注释 |
| MLA环上负载从5120降到576、约8.9倍 | 源码注释（[`#L406-L413`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/ring_attention.py#L406-L413)）与`deepseek-v2-lite/config.json`维度（[`#L13-L35`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/examples/pretrain_lm/deepseek-v2-lite/config.json#L13-L35)） | 配置维度复算确认8.89倍元素数比（BF16对应10240 B降至1152 B） |
| FSDP root post-backward回调每反向阶段约150–250 us | 调度器注释（[`#L561-L565`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L561-L565)） | 抑制回调的机制可在`step()`中确认；150–250 us为源码注释估计 |
| GPT-OSS专家bias原子加约占48% GPU时间 | `indexed_bias_add.py`注释（[`#L1-L13`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/operators/indexed_bias_add.py#L1-L13)） | Triton分段归约实现与测试存在；48%为源码注释声称 |
| 双粒度`WeightGradStore`实现零气泡 | `stage3_b`/`stage3_w`、`_backward_compute_chunk`、`_weight_chunk`（[`execution.py#L281-L311`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/execution.py#L281-L311)、[`dualpipev.py#L261-L308`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L261-L308)） | 机制确认；零气泡指调度结构，仓库未附带GPU profiler结果 |
| Muon的Newton-Schulz计算被分摊到各卡 | `orthogonalized_updates`的owner过滤与`_broadcast_owned`（[`optimizer.py#L82-L147`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/modules/optimizer.py#L82-L147)） | 计算分摊至约1/G；同时每张卡仍通过`full_tensor()`收集全部窗口权重并新增G次broadcast，通信量并未减少 |
| 5阶段交错把通信藏进计算 | `ExecutionCtx`、`stage2_f`/`stage3_f`、`overlapped_forward_backward`（[`execution.py#L81-L106`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/execution.py#L81-L106)、[`dualpipev.py#L765-L882`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/pipeline/dualpipev.py#L765-L882)） | 并发窗口与流同步关系可由控制流确认；实际隐藏比例取决于硬件上的计算/通信时长比 |
| 正确性由`tests/test_dualpipev.py`与算子单测覆盖 | 集成测试`rtol/atol=1e-3`的loss对比与cosine diff梯度对比（[`#L393-L479`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/tests/test_dualpipev.py#L393-L479)）、算子测试目录`tests/operators/` | 测试契约存在于源码中，需在Hopper/Blackwell GPU环境运行 |

对于约一万行规模的框架，先用源码与测试保证机制正确、将profiling留给使用者是合理的工程取舍；阅读源码时将"机制证据"与"效果证据"分开记录即可。

## 十一、把pith-train放回它该在的位置

读完算子层与DualPipeV执行，我对pith-train的判断比横比时更具体了一些。它没有发明新的调度数学：八步调度的循环公式与P2P编排直接来自官方DualPipe，`WeightGradStore`/`run_backward`也来自官方`utils.py`。它真正补上的，是把官方留白的自定义前反向重叠策略写成了一个**以五阶段协议为边界、以`RoutingInfo`/`AllToAllSplits`为ABI、以`ExecutionCtx`双流双事件为同步机制**的执行引擎，并用模型协议把四个架构接到同一个引擎上。FP8、ring attention、EP去重、融合交叉熵这些算子，单看每一个都是常见的性能技巧；它们真正的价值在于**都把契约守在了执行引擎能消费的边界上**：线性层把wgrad延迟到`WeightGradStore`，attention把CP通信包进custom op，dispatch把动态形状收进`RoutingInfo`，loss把梯度写回logits并把归一化推给训练步。

如果要把这套经验迁移到别的框架，我会记住三件事。第一，**五阶段拆分的前提是通信能被单独发起、单独等待**；如果目标框架的all-to-all仍藏在模型层的`forward()`里，调度器就没有可以插队的位置。第二，**自定义autograd是双刃剑**：`run_backward`与手工FP8反向给了精确控制，也意味着必须自己接管FSDP钩子、autograd多线程和显存生命周期；这三件事在pith-train里都有对应的补丁代码，迁移时不能只搬stage函数。第三，**模型协议的厚度决定复用面**：官方单钩子设计要求每个模型自己写交错逻辑，pith-train把模型特定部分压成三个stage方法后，才让四个模型共用一个约250行的交错循环。

进一步延伸可以顺着[DualPipe深度解析](../dualpipe/deep-dive.md)读调度推导，顺着[DeepEP笔记](../deepep/deep-dive.md)读通信原语，或者看[ForgeTrain走读](../../kernels/forgetrain/readme.md)，对比另一套框架如何用"配置+op registry+wrapper"把自研kernel接进训练。

## 源码基线

- 仓库与提交：`https://github.com/mlc-ai/pith-train`，commit `f62378ea3d9fab4533b90a2a3dfbe65e77495e08`（正文全部GitHub代码链接均锁定在此提交的完整40位hash与行号）。
- 核验范围：文中源码行为、接口签名与测试阈值按该commit逐条对照，`AGENTS.md`中将`AllToAll`记为"Differentiable collective wrapper"的表述与`pithtrain/operators/all_to_all.py`的`@torch.no_grad()`实际实现存在差异，正文以源码为准；MLA 8.89倍元素数比由`examples/pretrain_lm/deepseek-v2-lite/config.json`复算得到。

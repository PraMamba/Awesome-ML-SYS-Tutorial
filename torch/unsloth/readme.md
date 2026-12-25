# Unsloth的加速账本：单卡微调中的kernel、显存、精度与并行边界

如果只用一句话概括Unsloth为什么快，多数人会说"它手写了一批Triton kernel"，但顺着仓库源码把计算kernel、显存安排、精度选择与并行路径逐段读下来之后，我心里一直有个没想通的问题：真正为训练而存在的反向kernel只有那几支，而让7B模型塞进一张16GB卡的关键，却是4-bit基座、梯度检查点和分块cross entropy这些显存侧的安排，单看kernel清单和显存清单，很容易觉得这是两套互不相关的优化。

把这两张清单放进同一张纸算一笔账之后，脉络立刻清晰了：单卡没有第二块GPU可以分担权重，也没有另一条链路可以藏起通信，模型能否跑起来只取决于HBM里同时放得下多少字节，而kernel快不快，在逐元素和归一化这类算子里几乎只取决于搬了多少字节。显存账决定了哪些张量必须被压缩、卸载或重算，kernel账决定了压缩和重算之后的字节要以什么方式流过SM，把这两笔账分开看，就会得出"Unsloth是一个kernel库"或者"Unsloth是一堆显存trick"两种各执一半的结论。

所以这篇笔记想回答的是：**Unsloth常被当作"单卡微调加速库"，但它的加速并不只来自手写Triton kernel；在省显存、跑快kernel、压精度、把并行委托出去这四件事上，它实际做了什么，边界又在哪里？** 下面沿着仓库里的调用关系逐层展开，把仓库源码能坐实的机制、作者注释里的经验判断与外部依赖边界分开写清楚。

文章按下面四步推进：

1. 先算单卡上的字节账，说明为什么kernel优化与显存优化在这个场景里是同一笔账；
2. 再看Unsloth的拼装方式：哪些段是它自己写的，哪些段委托给bitsandbytes、fbgemm、FlashAttention、Accelerate和DeepSpeed；
3. 沿训练流程读四类代码：训练专用的反向kernel、显存技巧的触发与代价、FP8的provider选择、DDP/ZeRO-3的委托边界，最后补上profiling的现状；
4. 把结论按证据强度收束，区分源码坐实、注释报告与外部依赖和实测边界。

与已有文章的分工先交代清楚：通用GPU数据布局写在[data_layout.md](../../kernels/data_layout.md)，FSDP2的线程模型与分片机制看[FSDP2系统学习教程](../fsdp2/readme.md)，[异步RL训练基础设施的横评](../../rlhf/async-rl-training-landscape/readme.md)只在"单卡基线"的位置提到Unsloth，[五框架十维横比](../../rlhf/training-backend-landscape/readme.md)也侧重多卡训练框架，本文则聚焦Unsloth自身的单卡机制与上游委托边界。

---

## 单卡账本：kernel与显存为什么是同一笔账

先算显存，这里拿Llama-2-7B量级的模型做QLoRA，按常见配置（NF4、rank 16、7个target、32层）估算，序列长度取2048，batch取1，所有假设都写进了一个纯CPU的复算脚本[codes/qlora_ledger.py](./codes/qlora_ledger.py)，数字单位统一按1e9字节计：

| 项目 | 估算方式（假设） | 大小 |
| --- | --- | --- |
| NF4基座权重 | 6.478B × 0.5 B/param（扣除embedding与lm_head） | 3.24 GB |
| double-quant absmax | blocksize 64、8-bit统计量、二级blocksize 256 | 0.10 GB |
| embedding + lm_head | 32K词表、bf16、假设不量化 | 0.52 GB |
| LoRA A/B参数 | 32层 × 7 target × 4096 × 16 × 2 | 0.06 GB |
| LoRA梯度 | 29.4M × 2 B（bf16） | 0.06 GB |
| AdamW fp32状态 | 29.4M × 8 B（一阶 + 二阶） | 0.23 GB |
| 单层反量化缓冲 | 最大线性层4096 × 11008、bf16 | 0.09 GB |
| 激活（32层，无checkpoint） | 每层约253 MB（见下文） | 8.09 GB |
| logits（2048 × 32K） | bf16 | 0.13 GB |
| 对照：全量bf16基座 | 6.74B × 2 B | 13.48 GB |

为了避免重复计数，这里把6.74B总参数拆成两块处理：6.74B本身包含input embedding与lm_head，本文按两者保持bf16估算（跳过量化的模块名单位于外部依赖`unsloth_zoo`的`SKIP_QUANTIZATION_MODULES`），因此NF4仅对剩余的6.478B计算，embedding与lm_head则单列为0.52GB。

这张表最反直觉的地方是：**4-bit之后，NF4基座只有3.34GB，加上保持bf16的embedding/lm_head也才3.86GB，真正把16GB显存占满的，是8GB量级的激活，加上logits和反量化缓冲。** 这也解释了为什么Unsloth的技术叙事里kernel和显存技巧总是缠在一起：把基座压到4-bit只解决了"权重放得下"，接下来的问题是每个线性层都要把当前层反量化成bf16再乘，怎么不把整份bf16权重物化出来、怎么不把激活全留下来、怎么不把`[T, V]`的logits和softmax同时摊在显存里，这些问题每一个都要落到具体的kernel和缓冲区上。

顺便对照全参数bf16微调的同一张表，就能理解为什么单卡上LoRA/QLoRA几乎是默认答案：6.74B参数的bf16权重占13.48GB、bf16梯度占13.48GB、AdamW的fp32一阶与二阶状态占53.92GB，三项静态开销合计就达80.88GB，再加上8GB量级的激活，80GB卡也放不下；而QLoRA把权重侧压到3.86GB（含0.52GB的bf16 embedding/lm_head）、梯度压到0.06GB、优化器状态压到0.23GB，开启checkpoint后激活只剩约0.25GB，代价则转移到反量化与重算上，这也解释了为什么Unsloth的优化重点不是把GEMM算得更极致，而是先把"放得下"这笔账算平。

激活那一栏的253MB/层也是按常见保存项估算的：残差流16.8MB、QKV投影50.3MB、MLP gate/up 90.2MB、SwiGLU输出45.1MB、attention输出16.8MB、两次norm输出33.6MB，假设FlashAttention/SDPA不物化`T × T`的注意力矩阵，也不计临时workspace。这一组纸面数字给出的是数量级，足以说明梯度检查点为何能把总账从12.5GB压到4.7GB左右，也说明"省显存"的每一步都必须和重算、卸载、分块的kernel行为联动考虑。

再看带宽：H100量级的bf16算力约989 TFLOP/s、HBM带宽约3.35 TB/s，算力/带宽脊点在295 FLOP/byte附近，而SwiGLU前向每个元素大约5个FLOP、读写6个字节，算术强度只有0.83 FLOP/byte，比脊点低两个多数量级，也就是说这类kernel的耗时几乎只由字节数决定。按脚本的假设，一个2048 × 11008的SwiGLU层，融合后访存135.3MB、在3.35 TB/s下约40.4µs，拆成两个kernel则要270.5MB、约80.8µs；拿它和同一层gate/up GEMM的186.7µs峰值算力时间相比，省下的40µs并不算惊人，所以我倾向于把融合的价值更多归到两件事上：一是不物化中间的`f = silu(e)`张量，二是反向kernel能直接把三个输出写回原缓冲区，把峰值显存和分配次数一起压下去。

反过来，4-bit省的是容量，付的是带宽：NF4权重本身只读0.5 B/param，但反量化要写出一份bf16、再把这份bf16读进GEMM，合计`0.5 + 2 + 2 = 4.5 B/param`，比直接读bf16权重的2 B/param还多。按同一组假设，4096 × 11008的gate/up矩阵在2048 token下，读bf16权重约26.9µs，NF4读入加反量化写回再读入约60.6µs，而GEMM峰值算力时间是186.7µs，反量化多出来的约33.7µs相当于GEMM算力时间的18%，batch越小、序列越短，这部分额外开销在总时长里的占比越高。Unsloth走的是"先反量化到缓冲，再调`torch.matmul`"的路径，并没有把反量化融进GEMM主循环，这个取舍换来了实现简单与provider解耦，也留下了带宽开销。

<div align="center">
  <img src="./pics/qlora-vram-ledger.svg" alt="Llama-2-7B QLoRA 单卡显存账本与 H100 带宽开销纸面对比（无 GC 12.526 GB、开 GC 4.692 GB、全参 bf16 约 89.0 GB）" width="100%">
</div>

**所以在这块单卡上，kernel与显存是同一笔账的两面：显存决定哪些字节必须被省掉，kernel决定省掉之后剩下的字节以什么方式移动，而精度选择会同时改变这两面，并行方式则决定这笔账记在几张卡上。** 下面几节沿着这四件事逐项读代码，把每一笔的归属和边界对清楚。

> 具体到实现，我想弄清楚的是：Unsloth把哪些账挪进了kernel，哪些挪进了显存管理，哪些挪进了精度与provider，哪些干脆委托给了上游，每一笔的边界又在哪里。

## 拼装边界：自己写什么，委托什么

Unsloth不是一个从零写训练循环的框架，它更像一层叠在HuggingFace `transformers`、`peft`和`trl`之上的补丁层：`FastLanguageModel.from_pretrained`用模型patcher替换注意力、MLP、RMSNorm等模块的前向，训练仍然交给HF Trainer，`Trainer._inner_training_loop`与梯度累积等入口则通过monkey patch接管（见[`llama.py:2796-2802`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L2796-L2802)）。理解这一点，后面很多"为什么它没有FSDP/TP"的疑问就自然解开了：**它的优化单位是一个被替换掉的前向模块，而不是一套跨层的全局调度器。**

<div align="center">
  <img src="./pics/unsloth-assembly-boundary.svg" alt="Unsloth 单卡补丁层拼装边界：自研 Triton kernel、unsloth_zoo 外部依赖与上游 provider/Trainer 委托关系" width="100%">
</div>

按调用链拆成"谁写了哪一段"，更容易看清边界：

| 层 | 由谁提供 | 仓库里的证据 |
| --- | --- | --- |
| 归一化、RoPE、激活、CE、MoE grouped GEMM、FP8权重反量化 | Unsloth自研Triton kernel与autograd封装 | `unsloth/kernels/`下10个文件、23个`@triton.jit`符号 |
| NF4反量化、4-bit GEMV、8-bit优化器状态 | bitsandbytes（C/CUDA通过ctypes调用） | `unsloth/kernels/utils.py`里的`cdequantize_blockwise_*`、`cgemm_4bit_inference_*` |
| FP8 block GEMM的高性能路径 | fbgemm_gpu或torchao，失败才落到自研Triton | `unsloth/kernels/fp8.py`的provider链 |
| Attention | FlashAttention / xFormers / SDPA | `unsloth/utils/attention_dispatch.py` |
| 梯度检查点的CPU卸载、fused linear CE、模型训练前准备 | `unsloth_zoo`（外部依赖，不在本仓库） | `pyproject.toml`声明`unsloth_zoo>=2026.6.6`；仓库内只保留调用点与开关 |
| 训练循环、梯度累积、DDP | HF Trainer + Accelerate | `patch_gradient_accumulation_fix`对Trainer的四处patch |
| ZeRO-3参数聚合 | DeepSpeed（可选） | `rl.py`中RL生成前的`GatheredParameters` |

这张表里最容易被忽略的是最后三行：`unsloth_zoo`承担了梯度检查点卸载、fused linear CE、`SKIP_QUANTIZATION_MODULES`、`patch_tiled_mlp`与训练前准备这些关键实现，由于代码位于独立仓库，本仓库内只保留开关、阈值与调用点。HF Trainer的patch则是另一种脆弱：`patch_gradient_accumulation_fix`通过`inspect.getsource`读出`Trainer.get_batch_samples`的源码、检查结尾字符串、再用`exec`替换`compute_loss`/`training_step`，签名一旦对不上就直接`raise NotImplementedError`（[`_utils.py:2332-2345`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/_utils.py#L2332-L2345)）。我自己很怕这种写法，它把上游任何一个小版本改动都变成运行时风险，但换个角度看，它也是Unsloth能在不fork `transformers`的前提下把loss归一化和梯度累积修对的原因。

补丁层的另一个代价是导入顺序：`_gpu_init.py`在导入时检查`trl`、`transformers`、`peft`是否已经被加载，若是就警告"Unsloth should be imported before ..."，因为很多patch必须在这些库导入前生效（[`_gpu_init.py:22-24`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/_gpu_init.py#L22-L24)、[`_gpu_init.py:90-100`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/_gpu_init.py#L90-L100)）。FP8的provider探测、`fbgemm_gpu_genai`的版本检查也都在import期完成，这意味着**Unsloth的不少行为不是运行时参数，而是导入时状态**，谁先import、环境里装了什么版本的provider，都会改变后面走哪条代码路径。

于是"哪些优化属于Unsloth"这个问题有了一个清晰的回答：**所有发生在单个模块前向内部、或者单卡内存里的改动归它；凡是需要跨层、跨卡协调状态的事情，要么委托给上游，要么没有做。** 这个判断也决定了后面几节的读法：先看它自己写的训练kernel，再看这些kernel如何支撑显存与精度策略，最后看它委托出去的并行边界。

## 场景：一个7B QLoRA step里，这些机制各自在哪一刻生效

把上面的拼装图落到一个具体step上，更容易看清各机制的触发顺序，这里仍然沿用batch=1、seq_len=2048、hidden=4096、32层、词表32K的7B模型，基座NF4、LoRA rank 16：

1. **embedding与输入**：查表得到`[1, 2048, 4096]`的bf16 hidden states，约16.8MB；embedding表本身在32K词表下是0.26GB，是否保持bf16、是否被offload到磁盘，取决于跳过量化的模块列表与`train_embed_tokens`开关，而这两者都有部分逻辑位于`unsloth_zoo`。
2. **每层的注意力段**：Triton RMSNorm的前向除输入`X`与权重`W`外，只额外留下每行一个fp32的`r`，2048行合计约8KB；`LoRA_QKV`把当前层的4-bit权重反量化到每设备单例的共享缓冲（单个Q/K/V线性层为`4096 × 4096` bf16，约33.6MB；同一单例缓冲由整网按需`resize_`，上限约90MB来自MLP的`4096 × 11008`投影），算出QKV后立刻释放复用，接着RoPE原地旋转、attention交给FlashAttention/xFormers/SDPA、最后`LoRA_W`算O投影并加回残差。
3. **每层的MLP段**：第二次RMSNorm之后，`LoRA_MLP`依次反量化gate/up权重、算gate/up、用一个SwiGLU kernel得到`h`、反量化down权重算输出，三组LoRA A/B的梯度与`dX`都在同一个autograd节点里完成，`dX`可以直接原地写进输入`X`。
4. **loss段**：如果走`unsloth_fused_ce_loss`（实现位于`unsloth_zoo`，按调用签名是分块乘`lm_head`），就不会物化`[2048, 32000]`的logits；如果走仓库内普通CE，logits占131MB（bf16），CE前向只额外存每行4B的logsumexp，反向再把梯度原地写回这131MB。
5. **反向与重算**：开了`"unsloth"`梯度检查点后，前向不留8GB的逐层激活，反向按层重算，序列不到512 token时则退回标准重算；冻结的基座不产生梯度，只有29.4M的LoRA参数需要59MB梯度和235MB的fp32 AdamW状态。
6. **优化器与保存**：AdamW（或`adamw_8bit` / Q-GaLore）更新LoRA参数，合并保存时按`memory_allocated() + W.nbytes < max_vram`逐层决定权重留在GPU还是溢出到磁盘。

这个时间线里，省显存和跑快kernel的耦合点正好有四处：**4-bit权重的反量化、激活的保存与重算、logits/softmax的物化、LoRA梯度的写回**，后面三节就按这四处逐项去读实现。

## 训练多出来的反向：kernel的不对称性

沿着场景里那条前向，把单层Decoder与Loss在正向保存了什么、反向如何重算或原地覆写对照画出来，能直接看到自研路径与委托路径的边界：

<div align="center">
  <img src="./pics/triton-fwd-bwd-recompute.svg" alt="Unsloth 单层 Decoder 与 Loss 的前向保存与反向重算/原地覆写数据流（RMSNorm、RoPE、LoRA_MLP+SwiGLU、CE）" width="100%">
</div>

真正的差别不在前向那条线里，而在每段代码的backward，把仓库里的Triton kernel按"前向专用、反向专用、共享"分类，会看到几种不同的不对称：

| kernel家族 | 前向 | 反向 | 训练与推理的差别 |
| --- | --- | --- | --- |
| Cross Entropy | `_cross_entropy_forward`、`_chunked_cross_entropy_forward` | `_cross_entropy_backward` | 前向保存logsumexp；反向把梯度原地写回logits |
| RMSNorm / LayerNorm | `_rms_layernorm_forward`、`layernorm_forward`等 | `_rms_layernorm_backward`、`layernorm_backward` | 前向只保存每行的`r`（以及`mu`）；反向由`X`与`r`重算normed |
| RoPE | `_rope_embedding`、`_rope_embedding_QK` | 同一个kernel，`BACKWARD_PASS=True` | 反向把`sin`取负，直接原地旋转`dQ/dK` |
| SwiGLU / GEGLU | `_fg_kernel`、`_exact_forward_kernel`等 | `_DWf_DW_dfg_kernel`、`_exact_backward_kernel`等 | 反向把`h/df/de`三个输出写回三个输入缓冲区 |
| LoRA MLP / QKV / W | `LoRA_MLP`、`LoRA_QKV`、`LoRA_W`的forward | 同名类的backward | 单个autograd节点里合并基座与adapter的梯度，`dX`可原地写回`X` |
| MoE grouped GEMM | `_grouped_gemm_forward_kernel` | `_grouped_gemm_dX_kernel`、`_grouped_gemm_dW_kernel` | `FUSE_MUL_POST`只允许推理；反向明确`assert not fuse_mul_post` |

<details>
<summary>完整kernel清单：23个@triton.jit符号的分布</summary>

| 文件 | 符号数 | 内容 |
| --- | --- | --- |
| `unsloth/kernels/cross_entropy_loss.py` | 3 | 前向、chunked前向、反向 |
| `unsloth/kernels/rms_layernorm.py` | 3 | 标准前向、反向、Gemma前向 |
| `unsloth/kernels/layernorm.py` | 2 | 前向、反向 |
| `unsloth/kernels/rope_embedding.py` | 2 | 单路与QK融合两版 |
| `unsloth/kernels/swiglu.py` | 2 | 前向、反向 |
| `unsloth/kernels/geglu.py` | 4 | exact / approx各一套前向与反向 |
| `unsloth/kernels/fp8.py` | 3 | 权重反量化、激活量化、block FP8 GEMM |
| `unsloth/kernels/moe/grouped_gemm/kernels/forward.py` | 1 | grouped GEMM前向 |
| `unsloth/kernels/moe/grouped_gemm/kernels/backward.py` | 2 | dX与dW反向 |
| `unsloth/kernels/utils.py` | 1 | 旧Triton的`triton_cast`兼容shim |
| 合计 | 23 | 22个计算kernel加1个shim；全仓库0个`.cu`/`.cuh`文件 |

</details>

先看Cross Entropy：前向kernel只算每行的logsumexp和loss，不把softmax概率物化出来，`MAX_FUSED_SIZE = 65536`，词表超过它时走chunked版本，按块算logsumexp再规约（[`cross_entropy_loss.py:288-373`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/cross_entropy_loss.py#L288-L373)）。反向的关键在于不再从logits重算一遍softmax，而是直接读前向存下的logsumexp，用`exp(x - logsumexp)`得到softmax，再把label位置减一，下面的核心实现来自[`cross_entropy_loss.py:259-276`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/cross_entropy_loss.py#L259-L276)：

```python
    logsumexp = tl.load(logsumexp_ptr + row_idx)
    y = tl.exp(x - logsumexp)
    y = tl.where(
        col_offsets == label_idx,
        y - 1.0,  # exp(x - logsumexp) - 1
        y,  # exp(x - logsumexp)
    )

    if DO_LOGIT_SCALING:
        # d/dx [s * x] = s
        y = y * LOGIT_SCALE

    if DO_SOFTCAPPING:
        # d/dx [t * tanh(1/t * x)] = 1 - tanh^2(1/t * x)
        y = y * (1.0 - partial * partial)

    # If y == 0: dC/dx = 0 ==> we already masked it to be = 0, so dloss = 0.
    tl.store(logits_ptr + col_offsets, dloss * y, mask = mask)
```

这段反向逻辑按执行顺序做了四件事：先从`logsumexp_ptr`读出每行归一化常量，再用一次`exp(x - logsumexp)`还原softmax，接着在`label_idx`位置减1（等价于`softmax - one_hot(label)`），如果模型启用了Cohere的logit scaling或Gemma 2的softcapping，就把链式法则的导数乘回去。最后一行`tl.store`直接覆盖`logits`本身，`backward`返回值里的第一个元素就是`logits`（[`cross_entropy_loss.py:416-421`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/cross_entropy_loss.py#L416-L421)），因此不需要额外分配一份`[T, V]`的梯度张量；对一个256K词表、2048 token的batch，这一份张量按bf16算是1.05GB、按fp32算是2.10GB，省掉它的意义比省一次kernel launch大得多。

这里要补清一条边界：chunked CE的输入`logits`仍然由调用方先算出来，它省掉的是softmax概率和反向梯度这两份中间量，真正"连logits都不物化"的是`unsloth_fused_ce_loss`，其实现位于`unsloth_zoo`。仓库内的调用点条件是`UNSLOTH_RETURN_LOGITS`不为1、`labels`存在且`num_logits_to_keep == 0`（[`llama.py:1452-1487`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L1452-L1487)）；代码里还有一处容易误读的门控细节：虽然写了`if bsz * q_len <= 1024 and not RETURN_LOGITS`，但`RETURN_LOGITS`默认已经是`False`，该分支只是把`False`再赋一次`False`，**所以即使`bsz * q_len > 1024`，当前快照依然会走fused CE，代码里的1024分支并不构成实际门控。** 源码旁还留着一段注释，说明另一条`fused_linear_cross_entropy`路径因T4共享内存不够而暂时禁用，这条注释本身就是fused CE对硬件与形状敏感的直接证据。

归一化kernel走的是同一种"少存标量、多算一次"的思路：RMSNorm前向每行只存一个fp32的`r = rsqrt(var + eps)`（[`rms_layernorm.py:48-59`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/rms_layernorm.py#L48-L59)），反向不再保存normalized tensor，而是用`X * r`重算；非Gemma路径里`dX`直接指向`dY`（[`rms_layernorm.py:208-240`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/rms_layernorm.py#L208-L240)），kernel把结果写回`dY`的存储区后原样返回，LayerNorm同样在反向把`dY`覆盖成`dX`（[`layernorm.py:141-165`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/layernorm.py#L141-L165)）。**这里有一处必须交代清楚：仓库内这两个autograd Function的反向只计算`dX`，`dW`和`db`都返回`None`，RMSNorm里甚至把`dW`参数注释掉了。** 对冻结norm权重的LoRA/QLoRA来说这没有问题；如果norm权重需要训练，调用路径取决于外部依赖`unsloth_zoo`的`prepare_model_for_training`，本仓库内未见对应实现。

RoPE则展示了另一种复用：同一个`_rope_embedding_QK` kernel，前向传`BACKWARD_PASS=False`，反向传`BACKWARD_PASS=True`，在kernel里把`sin1`取负（[`rope_embedding.py:70-71`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/rope_embedding.py#L70-L71)），反向直接对`dQ`/`dK`原地做一次旋转（[`rope_embedding.py:354-399`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/rope_embedding.py#L354-L399)），既不额外物化旋转后的张量，也不需要第二张cos/sin表。SwiGLU的反向更直接：`_DWf_DW_dfg_kernel`把`h = f*g`写回`DW`、`df = DW*f`（数学上对应`∂L/∂g`）写回`e`、`de`写回`g`（[`swiglu.py:90-109`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/swiglu.py#L90-L109)），三个输入缓冲区被当作三个输出缓冲区使用，反向不再申请新张量，GEGLU的exact/approx两套kernel也沿用了完全相同的原地写回布局。

训练路径里最值得看的是LoRA的融合autograd：`LoRA_MLP`把一个decoder MLP的gate、up、SwiGLU、down以及三组LoRA adapter的梯度都收进一个`torch.autograd.Function`，反向先算`dW`，再调用激活反向拿到`h`、`df`、`de`，接着用六次`addmm_`算出A/B的梯度，最后把`dX`写进输入`X`，下面这段来自[`fast_lora.py:191-204`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fast_lora.py#L191-L204)：

```python
        # dX  = matmul_lora(df, upW.t(), upW_quant, upB, upA, upS)
        # dX += matmul_lora(de, gateW.t(), gateW_quant, gateB, gateA, gateS)
        upW = fast_dequantize(upW.t(), upW_quant)
        dX = torch.matmul(df, upW.t(), out = X if ctx.inplace else None)
        del upW
        # dX += df @ upB.to(dtype).t() @ (upS * upA.to(dtype).t())
        dX.addmm_(df @ upB.t(), upA.t(), alpha = upS)

        gateW = fast_dequantize(gateW.t(), gateW_quant)
        # dX += de @ gateW.t()
        dX.addmm_(de, gateW.t())
        del gateW
        # dX += de @ gateB.to(dtype).t() @ (gateS * gateA.to(dtype).t())
        dX.addmm_(de @ gateB.t(), gateA.t(), alpha = gateS)
```

这段代码的几个细节值得逐行看：`out = X if ctx.inplace else None`表示`dX`直接复用前向保存的输入缓冲区，默认`inplace=True`（[`fast_lora.py:89`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fast_lora.py#L89)），这个复用之所以安全，是因为`X`在更早的`d_upA`、`d_gateA`计算里已经用完，而且所有后续操作都是`dX`的累加；反向里两次直接调用`fast_dequantize`（upW与gateW）没有传`use_global_buffer`，默认走独立张量、用完即`del`，而更早的`dW = matmul_lora(...)`仍会用全局缓冲（[`fast_lora.py:156-158`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fast_lora.py#L156-L158)）；`addmm_`的`alpha`就是LoRA scaling，省掉了先乘scaling再相加的临时张量。**代价是缓冲区生命周期与执行顺序被焊死**：一旦把`dX`写回`X`放在其他读取`X`的计算之前，或者试图在两条CUDA stream上交错同一层的反向，共享缓冲区就会被提前覆写，这类kernel的收益和约束是同一份设计给出的，无法独立拆分。

MoE grouped GEMM把训练与推理的不对称写得更明白：前向kernel在epilogue里可以顺手乘上`topk_weights`（`FUSE_MUL_POST`，[`forward.py:218-223`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/moe/grouped_gemm/kernels/forward.py#L218-L223)），但接口层遇到这个开关会警告"只应用于推理"，`GroupedGemm.backward`里直接`assert not fuse_mul_post`（[`interface.py:232-240`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/moe/grouped_gemm/interface.py#L232-L240)、[`interface.py:725-735`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/moe/grouped_gemm/interface.py#L725-L735)）。原因很直观：一旦把路由权重乘进前向epilogue，反向就必须把这个乘法的导数补回来；作者选择不支持这条组合，于是生产路径里的GLM4 MoE在第二次grouped GEMM之后自己做`topk_weights`乘加（[`glm4_moe.py:147-184`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/glm4_moe.py#L147-L184)），因此"把topk加权融进grouped GEMM"只在推理或前向成立，训练路径上并未走这条融合。

### 推理不是"共享forward"那么简单

前向图里那些自研路径主要服务训练，切到生成时Unsloth会走一套不同的快路。`LlamaDecoderLayer_fast_forward`里有一个按`use_cache and _flag_for_generation`分叉的判断：生成模式下两个RMSNorm调用的是`fast_rms_layernorm_inference`（纯PyTorch的in-place运算，可选复用`XX`/`XX2`/`variance`缓冲，[`llama.py:601-624`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L601-L624)），MLP调用`fast_swiglu_inference`（同样是纯PyTorch的in-place实现，[`llama.py:564-594`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L564-L594)），只有非生成路径才调用Triton的`fast_rms_layernorm`和带autograd的`self.mlp`（[`llama.py:788-831`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L788-L831)）。换句话说，**Triton的RMSNorm/SwiGLU/GEMM主要服务训练，生成路径为了避开autograd开销与kernel启动开销，反而换回了预分配缓冲加in-place的PyTorch写法。**

注意力与线性层的生成路径差异更大：`LlamaAttention_fast_forward_inference`在prefill时一次性分配paged K/V与`temp_QA`、`temp_KV`、`RH_Q`、`temp_O`等scratch buffer（[`llama.py:401-422`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L401-L422)），RoPE用纯PyTorch的`RH_Q`旋转与`addcmul_`原地完成（[`llama.py:467-483`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L467-L483)），QKV/O投影走`fast_linear_forward`（[`llama.py:439-441`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L439-L441)）。`fast_linear_forward`在`q_len != 1`时退到`matmul_lora`，在单token解码时则按权重类型分派到直接`torch.matmul`、`fast_gemv`、FP8线性层或带全局缓冲的反量化（[`utils.py:1022-1041`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/utils.py#L1022-L1041)），其中`fast_gemv`直接调用bitsandbytes的4-bit GEMV C接口，省掉把整层权重反量化成bf16的那一步（[`utils.py:814-1017`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/utils.py#L814-L1017)）。所以更准确的说法是：**训练路径共享的是那些autograd kernel的forward实现，而推理的decode路径是另一套以scratch buffer、in-place和bnb GEMV为主的实现**，常见资料把某些kernel标成"推理共享"是按数学功能归类的，按代码路径看并不共享。

把训练与生成的路径并排放在一张表里，差别一目了然：

| 环节 | 训练路径 | 推理/生成路径 | 代码依据 |
| --- | --- | --- | --- |
| RMSNorm | Triton `fast_rms_layernorm` + autograd | `fast_rms_layernorm_inference`，纯PyTorch in-place，可复用scratch | [`llama.py:601-624`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L601-L624)、[`788-831`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L788-L831) |
| SwiGLU | 自定义autograd里的Triton kernel | `fast_swiglu_inference`，纯PyTorch in-place | [`llama.py:564-594`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L564-L594) |
| Linear + LoRA | `matmul_lora`：逐层反量化、`torch.matmul`、LoRA相加 | 单token按类型走直接matmul / `fast_gemv` / FP8 / 全局缓冲反量化；LoRA用`_fast_lora`缓存 | [`utils.py:1022-1065`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/utils.py#L1022-L1065) |
| RoPE | Triton `BACKWARD_PASS`复用的fwd/bwd | 纯PyTorch `RH_Q`与`addcmul_`原地旋转 | [`llama.py:467-483`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L467-L483) |
| Attention | FlashAttention/xFormers/SDPA的dispatch | paged KV + SDPA，prefill预分配KV与scratch | [`llama.py:401-422`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L401-L422)、[`attention_dispatch.py:102-154`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/utils/attention_dispatch.py#L102-L154) |
| Loss | Triton CE / chunked CE及反向 | 不计算loss | [`cross_entropy_loss.py:202-276`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/cross_entropy_loss.py#L202-L276) |

把这张表和前面的kernel表对起来看，就能回答"哪些kernel在训练与推理间共享"这个问题：**共享的主要是数学公式和权重布局，不是同一条代码路径**，因此两者连RMSNorm的实现都不是同一份，单个kernel在推理侧的A/B收益不能直接外推到训练阶段。

## 显存账：省下来的每一块都在别处付代价

上一节的kernel行为已经勾勒出显存策略的轮廓：**能重算的就不存，能覆写的就不申请，能分块的就不同时摊开。** 把这些策略连同它们的触发条件放在一张表里，能看到**每一块省下来的显存都在别处付出了对应代价**：

| 手段 | 省下什么 | 付出什么 | 触发/耦合条件 | 证据 |
| --- | --- | --- | --- | --- |
| NF4基座 + 逐层反量化 | 基座13.48 GB → 3.34 GB（NF4部分；含bf16 embedding/lm_head为3.86 GB） | 每次matmul的反量化带宽与缓冲 | 默认QLoRA配置 | [`llama.py:2477-2488`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L2477-L2488)、[`utils.py:1068-1109`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/utils.py#L1068-L1109) |
| 共享反量化缓冲 | 不物化全量bf16权重、少反复分配 | 每设备单例、顺序复用，无法并发持有两层权重 | `matmul_lora`在训练前向也传`use_global_buffer=True` | [`utils.py:509-580`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/utils.py#L509-L580)、[`1098`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/utils.py#L1098) |
| `"unsloth"`梯度检查点 | 激活8.09 GB → 约0.25 GB | CPU卸载/回传或重算；实现在`unsloth_zoo` | 仅当`max_seq_length >= 512` | [`_utils.py:197-218`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/_utils.py#L197-L218) |
| embedding / lm_head磁盘offload | 0.52 GB（32K词表）到2 GB级（大词表） | mmap缺页与首次访问延迟 | 仅当GC模式为`"unsloth"`且训练embedding/lm_head | [`llama.py:3246-3258`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L3246-L3258)、[`_utils.py:1989-2010`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/_utils.py#L1989-L2010) |
| 分块CE（仓库内） | softmax概率与反向梯度两份`[T, V]` | chunk循环与logsumexp规约；输入logits仍在 | 词表 > 65536 | [`cross_entropy_loss.py:288-373`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/cross_entropy_loss.py#L288-L373) |
| fused linear CE（`unsloth_zoo`） | 连logits都不物化 | 实现在外部仓库；对形状与共享内存敏感 | `UNSLOTH_RETURN_LOGITS`不为1、`labels`存在；代码里的`1024`条件实际冗余 | [`llama.py:1452-1487`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L1452-L1487) |
| sequence packing / padding-free | padding token对应的激活与计算 | 数据侧元数据、attention backend约束 | 需`cu_seqlens`与CE边界mask配合 | [`utils/packing.py:221-241`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/utils/packing.py#L221-L241) |
| 保存时逐层VRAM分档 | 合并LoRA保存时的峰值 | 溢出部分的磁盘读写 | `memory_allocated() + W.nbytes < max_vram` | [`save.py:880-918`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/save.py#L880-L918) |
| 梯度累积修正 | 不省显存，修loss归一化 | 依赖HF内部源码的monkey patch | `gradient_accumulation_steps > 1` | [`_utils.py:2332-2482`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/_utils.py#L2332-L2482) |

最典型的是梯度检查点的选择逻辑：仓库里保留的不是卸载实现本身，而是决定是否启用卸载的那段启发式开关，代码位于[`_utils.py:197-218`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/_utils.py#L197-L218)：

```python
def apply_unsloth_gradient_checkpointing(use_gradient_checkpointing, max_seq_length, dtype):
    """
    Apply gradient checkpointing with smart heuristics.

    For seq < 512, gc="unsloth" offloading overhead isn't worth it; standard gc is faster.

    Args:
        use_gradient_checkpointing: "unsloth", True, False, or None
        max_seq_length: The maximum sequence length
        dtype: The model dtype for patching

    Returns:
        The effective use_gradient_checkpointing value (may change from "unsloth" to True)
    """
    if use_gradient_checkpointing == "unsloth":
        # Offloading not worth it below ~512; standard gc is faster (crossover ~384-512).
        if max_seq_length < 512:
            unpatch_unsloth_smart_gradient_checkpointing()
            return True
        else:
            patch_unsloth_smart_gradient_checkpointing(dtype = dtype)
            return "unsloth"
```

这段逻辑只做一件事：当用户选了`"unsloth"`模式且`max_seq_length < 512`时，退回标准重算，否则才打上`unsloth_zoo`的smart checkpointing patch。真正把激活搬到CPU以及决定搬哪些张量的代码都在`unsloth_zoo.gradient_checkpointing`里，本仓库只能看到阈值和外层开关。**顺带提一个从账本里冒出来的疑问：若卸载的是整层250MB量级的激活，按PCIe 4.0 x16二十多GB/s的有效带宽，一次往返就是十毫秒量级，而一层前向的GEMM计算只有百微秒量级；卸载之所以在长序列上可能划算，只能是因为长序列的重算代价（尤其是attention）增长得比搬运更快，同时搬运与计算有重叠。** 这是基于字节账的推断，代码注释里给出的`crossover ~384-512`同样属于作者经验值，尚待在GPU上实测。

同一张表里还有两处容易看漏的耦合：一是embedding/lm_head的磁盘offload并不是独立开关，它被`use_gradient_checkpointing == "unsloth"`包在`llama.py`的LoRA分支里（[`llama.py:3246-3258`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L3246-L3258)），也就是说只有选了`"unsloth"`模式、并且把embedding或lm_head放进`modules_to_save`时，才会先把它们`torch.save`到临时目录再`torch.load(..., mmap=True)`换成按需分页的权重（[`_utils.py:1989-2010`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/_utils.py#L1989-L2010)）；二是LoRA的`modules_to_save`里冻结的原模块，仓库代码只是把它搬到CPU，旁边还留着`[TODO] Move old module to CPU - should be disk!`（[`llama.py:175-181`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L175-L181)），可见**磁盘offload在这个快照里只覆盖embedding/lm_head，没有覆盖所有冻结模块**。

共享反量化缓冲是另一处值得展开的耦合：`fast_dequantize`在`use_global_buffer=True`时用每设备单例的`WEIGHT_BUFFERS`/`ABSMAX_BUFFERS`，按需`resize_`，使整个前向过程中最多只保留一层反量化后的bf16权重（7B模型里最大约90MB），而不是13.48GB的全量副本（[`utils.py:509-580`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/utils.py#L509-L580)）。常见印象里这块缓冲只用于推理，但当前代码里`matmul_lora`在训练前向也传了`use_global_buffer=True`（[`utils.py:1068-1109`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/utils.py#L1068-L1109)），所以它实际是训练与推理共用的。代价也很清楚：单例缓冲意味着同一设备上不能同时持有两层的反量化权重，只要某段实现把返回的buffer view留到下一次反量化之后，它指向的数据就会被覆写；训练反向里的`LoRA_MLP`对`dX`的两步直接反量化以及`LoRA_QKV.backward`对`QW`/`KW`/`VW`的三步反量化（[`fast_lora.py:497-515`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fast_lora.py#L497-L515)）都没有传全局缓冲（默认`use_global_buffer=False`，用完即`del`），也侧面说明作者清楚这个边界。

这些provider也不是透明的函数调用：`fast_dequantize`在CUDA分支上带`@torch.inference_mode`（[`utils.py:509`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/utils.py#L509)），返回的是inference tensor，只有在自定义autograd的forward/backward里被消费时才不会触发autograd的限制；它还会在`W.shape[0] == 1`时返回转置后的view（[`utils.py:616-619`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/utils.py#L616-L619)），把形状约定也藏进了返回值里。对上层来说，`matmul_lora`看起来只是"乘一下"，实际同时约定了张量的inference属性、形状、stream句柄和缓冲生命周期，这也是为什么替换provider的代价往往比替换一个`torch.matmul`大得多。

还有一类省显存不在单个张量上，而在batch的形状上：sequence packing把多条短样本拼进定长序列，padding-free则直接去掉padding但保留样本边界，两者都要保证attention不跨样本看、CE不在样本边界上预测。仓库里的`get_packed_info_from_kwargs`把collator注入的`packed_seq_lengths`变成`(lengths, cu_seqlens, max_seqlen)`并按设备缓存`cu_seqlens`的构造结果（[`packing.py:221-241`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/utils/packing.py#L221-L241)），`mask_packed_sequence_boundaries`把每条样本最后一个token的label改成`-100`（[`packing.py:345-365`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/utils/packing.py#L345-L365)），而CE kernel里对`label_idx == -100`的处理（前向loss记0、反向`dloss`记0）正好接住这个约定。Attention侧，`run_attention`在packed输入且有`seq_info`时优先走FlashAttention的varlen接口，xFormers与SDPA则构造块对角mask（[`attention_dispatch.py:162-230`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/utils/attention_dispatch.py#L162-L230)），所以packing绝不是"数据预处理完就结束了"，它把数据侧的边界约定一路传到了attention backend和CE kernel的label mask上，这也是同一套packing元数据在不同attention backend上性能差异悬殊的原因。

保存阶段的显存分档则是另一笔"省峰值"的账：`save.py`逐层合并LoRA，然后检查`torch.cuda.memory_allocated() + W.nbytes < max_vram`，够就留在GPU，不够就`torch.save`到临时目录再`mmap`回CPU（[`save.py:880-918`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/save.py#L880-L918)）。代码注释里保留了被禁用的CPU档（`"Saving to RAM seems to leak memory???"`），当前实际生效的是GPU到磁盘两级，对保存时主机内存占用的预期应以这两级路径为准。

梯度累积的修正严格说不省显存，但它和显存策略绑在一起：Unsloth只给LoRA参数存梯度，累积多少步都不增加激活峰值，但HF Trainer在`num_items_in_batch`缺失时的loss归一化会算错，于是仓库对`Trainer.get_batch_samples`、`compute_loss`、`training_step`做了整套替换，并在transformers 5.0–5.5上把Accelerate的`gradient_accumulation_steps`夹回1（[`_utils.py:2332-2482`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/_utils.py#L2332-L2482)）。这也说明在Unsloth里，"省显存"和"算得对"经常绑在同一个patch上，不能只盯着显存曲线看。

## 精度账：FP8的胜负在provider选择

显存账里与精度最相关的一笔是4-bit基座，而把它从NF4换成FP8会让权重显存翻倍、matmul路径变成block-scaled FP8，精度与provider的账就要重算，这个仓库的精度策略可以按组件拆成一张表：

| 组件 | 前向 | 反向 | 备注 |
| --- | --- | --- | --- |
| 4-bit基座 | NF4反量化到bf16/fp16后matmul | 同样先反量化再算梯度 | 冻结权重，不更新 |
| FP8基座 | E4M3权重 + 在线量化激活，FP32累加 | 先把权重反量化到bf16再做bf16 matmul | 只有前向的冻结矩阵乘走FP8 |
| LoRA A/B | bf16/fp16 | bf16/fp16，`addmm_`累加 | 无FP32 master权重 |
| RMSNorm / LayerNorm | 方差在FP32里算，输出回模型dtype | 反向重算 | 反向只算dX（见上节） |
| attention softmax（手工路径与MoE路由） | FP32（[`llama.py:527`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L527)、[`qwen3_moe.py:67`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/qwen3_moe.py#L67)） | 同左 | 交给FlashAttention/SDPA的部分由后端内部实现 |
| MoE grouped GEMM | bf16/fp16，FP32累加 | bf16/fp16，dW的`acc_dtype`可配置（[`backward.py:285-307`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/moe/grouped_gemm/kernels/backward.py#L285-L307)） | 没有FP8 MoE路径 |
| 优化器 | — | — | AdamW用模型dtype；`adamw_8bit` / Q-GaLore走bitsandbytes（[`q_galore_adamw.py:48-72`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/optimizers/q_galore_adamw.py#L48-L72)） |

这里有几条可以直接从代码坐实的事实：计算dtype的默认选择先看`torch.cuda.is_bf16_supported()`，支持就用bf16，否则fp16（[`llama.py:2374-2381`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L2374-L2381)）；QLoRA默认`nf4` + double quant + 计算dtype跟随模型（[`llama.py:2477-2488`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L2477-L2488)）；FP8路径只用`torch.float8_e4m3fn`，整个`unsloth/`里搜不到`e5m2`、`DelayedScaling`或MXFP8相关符号；反向没有FP8梯度存储，所有FP8线性层的backward都是`weight_dequant`之后做bf16 matmul（[`fp8.py:362-381`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fp8.py#L362-L381)、[`fp8.py:495-519`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fp8.py#L495-L519)）。所以严格来说，这不是"FP8训练"，而是**冻结权重的FP8前向 + bf16反向 + bf16 adapter**，训练精度主要由反向和优化器决定，FP8只覆盖前向的一部分GEMM。仓库里也没有自研loss scaling（`GradScaler`只出现在一段注释里，说明去掉了TRL的强制bf16 cast以免破坏fp16用户的scaler，[`rl.py:1646-1654`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/rl.py#L1646-L1654)），bf16默认下动态loss scaling通常也不需要，fp16用户走的是HF Trainer的GradScaler。

真正决定FP8表现的是provider的选择链，代码在导入时就完成探测并把结果缓存成全局可调用对象，来自[`fp8.py:576-597`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fp8.py#L576-L597)：

```python
fp8_block_quant_linear = fp8_torch_block_quant_forward
if "UNSLOTH_HAS_FBGEMM" not in os.environ:
    os.environ["UNSLOTH_HAS_FBGEMM"] = "0"
try:
    import fbgemm_gpu

    # >=1.4.0 is fast and accurate (older versions NaN on high X); ~15% faster
    # than torchao. Must probe blockwise FBGEMM since consumer GPUs fail.
    if Version(fbgemm_gpu.__version__) >= Version("1.4.0"):
        # Suppress CUDA printf during probe: on Blackwell (SM100), FBGEMM's
        # SM90 CUTLASS kernel floods stdout with "Arch conditional MMA" before aborting.
        from unsloth.import_fixes import suppress_cuda_printf
        with suppress_cuda_printf():
            _has_fbgemm = test_has_fbgemm()
        if _has_fbgemm:
            os.environ["UNSLOTH_HAS_FBGEMM"] = "1"
            logger.info(f"Using fbgemm_gpu block quantized FP8 matmul")
            fp8_block_quant_linear = fp8_fbgemm_block_linear
        else:
            os.environ["UNSLOTH_HAS_FBGEMM"] = "0"
except:
    pass
```

默认值是`fp8_torch_block_quant_forward`即torchao路径，只有在`fbgemm_gpu >= 1.4.0`且`test_has_fbgemm()`探针通过时，才把block FP8换成fbgemm；torchao不可用时再落到Triton的`_w8a8_block_fp8_matmul`，这个二选一在更早的模块导入处完成（[`fp8.py:322-327`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fp8.py#L322-L327)）；运行时`fp8_linear`按scale形状分派，标量或块状scale走block路径，`(n, 1)`的行scale走`fbgemm_fp8_linear`（[`fp8.py:600-613`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fp8.py#L600-L613)），并在导入时直接替换HF `FP8Linear`/`FbgemmFp8Linear`的`forward`（[`fp8.py:623-627`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fp8.py#L623-L627)）。

这条链有几个值得警惕的边界：第一，探针`test_has_fbgemm()`用全1的小张量做一次`f8f8bf16_blockwise`，捕获CUTLASS/CUDA错误后回退（[`fp8.py:532-573`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fp8.py#L532-L573)），**它验证的是"核能启动、不报错"，不是"数值正确"**；第二，就在`FP8_fbgemm_block_linear.forward`里，作者留了一段注释，说明blockwise fbgemm在高X值上会偏离baseline、产生gibberish或很高的初始loss，写着`"Do not use until resolved; kept for a future headstart"`（[`fp8.py:495-501`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fp8.py#L495-L501)），这段注释和上面"探针通过就启用fbgemm"的选择逻辑同时存在于同一个commit里，到底问题是否已经修复只能靠上机实测判断；第三，`UNSLOTH_HAS_FBGEMM`不只是一个kernel开关，模型加载时如果它是`"1"`，`loader_utils`会优先选行量化的预量化模型名，否则退回块量化模型名（[`loader_utils.py:118-135`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/loader_utils.py#L118-L135)），而`import_fixes`会在`fbgemm_gpu_genai < 1.4.0`时提前把它置0（[`import_fixes.py:625-642`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/import_fixes.py#L625-L642)）。也就是说，**provider的选择同时改变了kernel、量化格式和会去加载哪个checkpoint变体**，而且**选择发生在import期，不是每次matmul的动态fallback**，这让"在同一个进程里对比两条provider路径"本身就变得比想象中麻烦。

[`fp8.py:322-327`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fp8.py#L322-L327)与[`576-597`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fp8.py#L576-L597)的注释称torchao比Triton快约3倍、fbgemm比torchao快15%–30%，仓库内未附对应benchmark脚本或输出，因此只能按作者报告引用；仓库`tests/`下能看到QLoRA端到端和保存/合并相关的测试，也有MoE grouped GEMM的单测与benchmark，但没有针对fbgemm、torchao、Triton三条FP8路径做逐项数值对照的测试。

## 并行与通信：委托到DDP就停在哪里

精度账最后落到provider，并行账最后落到"谁拥有跨层的全局调度"，**Unsloth的答案是没有，它只做数据并行，并且把数据并行也交给了HF Trainer/Accelerate。** 这个判断需要区分两个问题：DDP解决的是吞吐（每张卡一份完整模型，梯度做AllReduce），不解决单卡放不下的问题，而FSDP/ZeRO才把参数、梯度和优化器状态切到多卡上，因此"支持多卡"在Unsloth这里只指前者。

| 维度 | 状态 | 仓库里的证据 | 边界 |
| --- | --- | --- | --- |
| Data Parallel | 委托给HF Trainer/Accelerate | `_infer_distributed_ranks`与`prepare_device_map`（[`loader_utils.py:69-101`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/loader_utils.py#L69-L101)）；训练banner打印`Data Parallel GPUs`（[`llama.py:2714-2719`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L2714-L2719)） | 每卡一份完整模型，不降低单卡显存 |
| FSDP / FSDP2 | 未实现 | `unsloth/`、`unsloth_cli/`、`studio/backend/`下grep不到`FSDP`、`fully_shard` | 需要FSDP的用户应看[FSDP2教程](../fsdp2/readme.md)与其它框架 |
| Tensor Parallel | 未实现 | 没有`all_reduce`/`all_to_all`/`init_device_mesh`；`DTensor`只出现在`trunc_normal_`的dtype修复（[`import_fixes.py:1100-1113`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/import_fixes.py#L1100-L1113)） | 同样不是分布式训练框架 |
| Pipeline Parallel | 仅推理的逐层设备放置 | `_per_layer_device_index` + `move_to_device`（[`llama.py:1297-1298`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L1297-L1298)、[`_utils.py:1960-1977`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/_utils.py#L1960-L1977)） | 无微批、无1F1B调度 |
| Expert Parallel | 无 | MoE grouped GEMM单设备；无all-to-all | MoE只在单卡内融合专家计算 |
| Context / Sequence Parallel | 无 | 无相关实现 | Ulysses/Ring等见其它文章 |
| DeepSpeed ZeRO-3 | 可选，经HF Trainer间接使用 | 仓库内只在RL生成前用`deepspeed.zero.GatheredParameters`聚合参数，及`ds_numel`参数计数（[`rl.py:163-183`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/rl.py#L163-L183)、[`_utils.py:1118-1131`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/_utils.py#L1118-L1131)） | 不是Unsloth自己的ZeRO实现 |
| 通信与计算overlap | 无跨卡overlap | 唯一的CUDA stream overlap在MoE reference layer的shared expert；没有通信被重叠 | 见下文 |

DDP的接入方式本身很能说明问题：rank/world_size的探测与device map的准备都很薄，先看`torch.distributed`是否初始化，否则读环境变量，再把每张卡映射到`cuda:<rank>`（[`loader_utils.py:69-101`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/loader_utils.py#L69-L101)），而训练时它绕开了原生DDP，做法是给模型和所有子模块设一个HF Trainer认识的标记，见[`llama.py:2804-2815`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L2804-L2815)：

```python
        # Save tokenizer for inference purposes
        tokenizer.padding_side = "left"  # Force inference
        internal_model = model
        while hasattr(internal_model, "model"):
            internal_model._saved_temp_tokenizer = tokenizer
            # Also set is_loaded_in_8bit to disable incorrect DDP
            internal_model.is_loaded_in_8bit = True

            internal_model = internal_model.model
        internal_model._saved_temp_tokenizer = tokenizer
        # Also set is_loaded_in_8bit to disable incorrect DDP
        internal_model.is_loaded_in_8bit = True
```

源码注释把目的写得很直白：设`is_loaded_in_8bit = True`是为了"disable incorrect DDP"。这个flag本身是transformers的量化模型标记，按transformers的既有语义，HF Trainer会据此跳过原生DDP包装，具体版本下的生效语义则由上游transformers决定；可以确认的是Unsloth的意图，它不自己实现DDP hooks，也不和原生DDP的某些行为硬碰，而是让梯度同步走Accelerate的更简单路径。

仓库里还有一处看似矛盾的注释：`_gpu_init.py`里留着`Multi-GPU is not yet supported (beta available on request).`（[`_gpu_init.py:110`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/_gpu_init.py#L110)），而代码里同时存在rank探测、每卡device map和`Data Parallel GPUs`横幅。这句注释大概率是早期版本留下的历史陈述，但它和当前代码并存恰好说明：多卡在Unsloth里一直是"能用、但不作为主路径"的状态，项目重心始终在单卡优化上。

分布式模式还会反过来约束显存策略，这一点在VLM路径上露得很清楚：当`is_distributed()`为真时，`vision.py`会主动unpatch掉offloaded/re-entrant的梯度检查点，并强制`torch_checkpoint.checkpoint`以`use_reentrant=False`运行，注释说明原因是re-entrant checkpointing在DDP下会触发"marked ready twice"错误（[`vision.py:1602-1617`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/vision.py#L1602-L1617)）。也就是说，**多卡并不只是多几块显存，它会要求你放弃某些单卡上的显存优化**，这也是本文把并行看作显存策略的一部分、而不是独立维度的原因。

DeepSpeed的边界同样窄：RL训练前解包模型做生成时，如果Accelerate的`deepspeed_plugin.zero_stage == 3`，仓库会用`deepspeed.zero.GatheredParameters(model.parameters())`临时把分片参数聚起来（[`rl.py:163-183`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/rl.py#L163-L183)），参数计数则读取`p.ds_numel`（[`_utils.py:1118-1131`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/_utils.py#L1118-L1131)），除此之外，训练与ZeRO-3的集成完全交给HF Trainer的DeepSpeed插件，仓库里没有分片、卸载或all-gather的实现。

还有一处容易被grep的"没有"漏掉：`rl_replacements.py`里的`self.accelerator.gather(...)`是仓库里少数显式集合调用，但它只用于把RL的logprob差值、importance sampling ratio、clip ratio等指标聚合到日志里，不参与梯度同步（[`rl_replacements.py:1796-1867`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/rl_replacements.py#L1796-L1867)），所以更准确的说法不是"没有任何集合通信"，而是"没有自研的梯度或参数集合通信，指标聚合委托给了Accelerate"。

仓库里能找到的CUDA stream重叠只有一种形态，而且并非通信与计算重叠：`llama4_moe.py`的shared expert可以在一条单独的CUDA stream上跑，主stream同时跑routed experts，成对的事件做同步（[`llama4_moe.py:96-99`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/moe/grouped_gemm/reference/layers/llama4_moe.py#L96-L99)、[`llama4_moe.py:157-180`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/moe/grouped_gemm/reference/layers/llama4_moe.py#L157-L180)）。**这是单设备上的计算与计算重叠，不是通信与计算重叠**，而且这个文件位于`grouped_gemm/reference/layers/`下，主要被benchmark和测试引用，`overlap_router_shared`默认还是False，生产里的GLM4 MoE走的是`models/glm4_moe.py`的grouped GEMM路径，并没有开启这条stream重叠。另一个常被误读的点是`kernels/utils.py`里的`CUDA_STREAMS`：它缓存的是每个设备**当前**raw stream的句柄（`torch._C._cuda_getCurrentRawStream`，[`utils.py:214-228`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/utils.py#L214-L228)），传给bitsandbytes的C反量化函数，因此`CUDA_STREAMS`并非每设备独立的异步反量化流。最后，`torch_compile_options`还把`triton.cudagraphs`设成了False（[`_utils.py:1599-1605`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/_utils.py#L1599-L1605)），说明它也没有走CUDA Graph捕获那条重叠路径。

## 可观测性：加速由谁来证明

前面几节都在看Unsloth怎么动刀，一个绕不开的问题是这些改动带来的加速由谁来证明，把仓库翻下来能得到一个很有反差的结论：**Unsloth的核心库几乎没有任何面向kernel的profiling设施。** 在`unsloth/`下搜不到NVTX标注、`torch.profiler`、nsys/ncu集成，也没有自定义的计时装饰器；训练指标基本原样交给HF Trainer，RL默认配置甚至显式关掉了tokens/s和累计token数（`include_tokens_per_second: False`、`include_num_input_tokens_seen: False`），并把`report_to`设为`"none"`、`logging_steps`设为1、`torch_empty_cache_steps`设为250（[`rl.py:1281-1315`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/rl.py#L1281-L1315)）。其中`torch_empty_cache_steps=250`是缓解显存碎片的定期清理而非内存剖析，仓库里也搜不到`torch.cuda.memory_summary()`或内存快照。

仓库里确实存在三类可观测性工具，但各有边界：第一类是MoE的独立benchmark脚本，它用`triton.testing.do_bench`对比reference MoE与fused grouped GEMM的前向/反向时间（[`benchmark_fused_moe.py:59-79`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/moe/benchmark/benchmark_fused_moe.py#L59-L79)），这是单算子微基准，测的是reference layer而不是生产模型的端到端训练；第二类是Triton的autotune，`grouped_gemm`在`autotune=True`时选用`triton.autotune`包装的kernel（[`interface.py:304`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/moe/grouped_gemm/interface.py#L304)），调优结果只在进程内生效、不落盘；第三类是给调试用的编译trace与日志开关，`UNSLOTH_COMPILE_DEBUG=1`会把`trace.enabled`打开，`UNSLOTH_ENABLE_LOGGING=1`把日志级别从WARNING提到INFO（[`_utils.py:1568-1605`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/_utils.py#L1568-L1605)、[`import_fixes.py:31-42`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/import_fixes.py#L31-L42)）。

另一个容易误判的模块是MoE的磁盘autotune cache：代码虽把配置路径写在`~/.cache/unsloth/moe_autotune/`并预留了`UNSLOTH_MOE_DISABLE_AUTOTUNE`开关（[`autotune_cache.py:59-63`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/moe/autotune_cache.py#L59-L63)、[`autotune_cache.py:160-165`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/moe/autotune_cache.py#L160-L165)），但在整个仓库里搜不到任何对它的导入或调用，模型和benchmark实际走的是`triton.autotune`和benchmark自己的`TritonTuningContext`。**按本commit的接线情况，这个磁盘缓存处于"代码已写、尚未接进主路径"的状态**，不能算作现成的可观测性能力。

Studio是仓库里另一个独立部分，它提供了训练进程与设备级监控：训练进度用SSE流式推送、带`Last-Event-ID`重连回放（[`studio/backend/routes/training.py:594-606`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/studio/backend/routes/training.py#L594-L606)），设备侧能读显存、利用率等指标（[`hardware.py:246-263`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/studio/backend/utils/hardware/hardware.py#L246-L263)）；不过它面向的是任务进度与设备状态，不提供kernel级时间线或MFU/TFLOPS这类算子效率指标，无法直接回答单个kernel省了多少时间。

顺带提一个我在读启动路径时注意到的小细节："2x faster"这个说法在本仓库里出现在5个文件、18处，包括导入时的提示语（[`kernels/__init__.py:66-70`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/__init__.py#L66-L70)）、训练横幅（[`llama.py:2714-2719`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/models/llama.py#L2714-L2719)）、保存时写进HuggingFace Hub commit description的模板（[`save.py:513-535`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/save.py#L513-L535)）以及打包提示（[`trainer.py:589`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/trainer.py#L589)）。这些都是产品文案字符串，**仓库里没有任何benchmark或测试产出这个数字**，因此代码审计只能确认执行路径，目标卡上的实际加速倍率仍需外部profiler与实测。

如果要在自己的机器上核实这些路径，可以分三步走：第一步，用`nsys`/`ncu`或`torch.profiler`在目标卡上抓一次端到端训练，先看清自研kernel在总时间里占多少再谈优化；第二步，用独立的`triton.testing.do_bench`脚本对单个kernel做融合前后对比，像仓库里的MoE benchmark那样固定形状、dtype和warmup；第三步，如果要比较FP8 provider，必须在**不同的进程**里分别导入，因为provider选择在import期完成并写入`UNSLOTH_HAS_FBGEMM`，同一个进程里切换很容易测到缓存的旧选择。仓库里的benchmark、`tests/qlora`与`tests/saving`都可以作为入口，在目标硬件、目标形状、目标版本下重跑，而不是直接沿用注释里的倍率。

## 收束：源码坐实、注释报告与实测边界

把全文的判断按证据强度分成三层，边界会非常清晰：

| 层级 | 结论 | 依据 |
| --- | --- | --- |
| 源码坐实 | kernel家族、训练/推理不对称、原地写回、LoRA融合autograd、MoE单设备、无FSDP/TP/EP、DDP委托、provider选择链、GC阈值、embedding offload的门控、无NVTX/profiler、autotune缓存未接线 | 固定commit的代码与grep |
| 源码注释与横幅报告 | "2x faster"横幅、FP8各provider的加速比例、GC crossover约384–512、FBGEMM blockwise在高X下发散、TMA对Hopper+的要求、torchao版本下限 | 源码注释、横幅字符串或错误信息 |
| 外部依赖与实测边界 | 端到端吞吐/显存/精度数字、`unsloth_zoo`内部实现（GC卸载、fused CE、`prepare_model_for_training`、`SKIP_QUANTIZATION_MODULES`、tiled MLP）、bitsandbytes/fbgemm/torchao kernel行为、HF Trainer按`is_loaded_in_8bit`跳过DDP的版本行为、Studio运行时与仓库测试结果 | 位于外部仓库、依赖GPU运行或需目标硬件实测 |

从代码结构上，坐实层可以落到一组精确的计数：`unsloth/kernels/`有10个文件、23个`@triton.jit`符号（其中1个是旧Triton的`triton_cast` shim，22个是实际计算kernel）、0个`.cu`/`.cuh`文件；`unsloth/`下有13个`torch.autograd.Function`子类；`unsloth/`、`unsloth_cli/`与`studio/backend/`下grep不到FSDP或`fully_shard`，也grep不到`torch.profiler`调用、NVTX标注或nsys/ncu集成；`autotune_cache.py`在整个仓库里只有定义、没有调用方，这些都是直接从源码读出的结构事实。

外部依赖与实测边界中最影响结论的是`unsloth_zoo`与provider数值：梯度检查点到底搬哪些张量、fused linear CE的chunk策略、可训练norm走哪条路径、`SKIP_QUANTIZATION_MODULES`是否把embedding留在bf16，都由`unsloth_zoo`实现；而FP8的fbgemm快路、bnb反量化、torchao与Triton的数值差异，以及仓库自带的`tests/qlora`、`tests/saving`与`kernels/moe/tests`，都需要上GPU实跑对照。

我个人觉得，Unsloth最值得学习的地方不是某一只Triton kernel写得多漂亮，而是它把"单卡预算"这件事拆成了一条可执行的流水线：4-bit基座控制容量，逐层反量化与共享缓冲控制峰值，融合kernel控制字节流量与中间张量，梯度检查点与磁盘offload在容量不够时把激活移走或重算，FP8则把部分前向交给当前机器上最快的provider。这条流水线的每一环都在别处有代价，而它只委托DDP、不实现FSDP/TP/EP，从而省掉了跨卡分片与状态同步的复杂度。**换句话说，它不是一个缩水版的分布式训练框架，而是一个把单卡内存层次和provider选择做到极致的补丁层；评价它时应该用单卡的账本，而不是多机的账本。** 如果任务需要跨卡切分参数或专家，[FSDP2教程](../fsdp2/readme.md)或[五框架横比](../../rlhf/training-backend-landscape/readme.md)会是更合适的入口。

## 来源与核验边界

全文所有源码分析与行号均锁定在`unslothai/unsloth`的commit `e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e`，所有GitHub代码链接均指向该完整commit的`blob/<commit>/<path>#Lx-Ly`，不引用会漂移的`main`分支。

许可证方面，Unsloth仓库的授权信息是混合的：根目录同时包含AGPL-3.0的`COPYING`与Apache-2.0的`LICENSE`，`pyproject.toml`声明`license = "Apache-2.0"`；多数`unsloth/kernels/*.py`文件头为Apache-2.0，`unsloth/kernels/rope_embedding.py`文件头为GNU Lesser General Public License v3（LGPL-3.0，见[`rope_embedding.py:3-6`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/rope_embedding.py#L3-L6)），而`unsloth/kernels/moe/`下的grouped GEMM代码带`SPDX-License-Identifier: GNU Affero General Public License v3.0`且`kernels/moe/README.md`标明AGPLv3。本文仅摘录每段不超过30行的必要片段并附完整commit链接，涉及许可证合规的判断以仓库文件与各源码文件头为准。

验证环境方面，本次在无GPU环境下完成了源码核对与纯CPU的字节/带宽账复算（`python3 codes/qlora_ledger.py`，仅依赖Python 3标准库，用于复算第一节的显存与带宽数字），未运行Unsloth、`unsloth_zoo`、bitsandbytes、fbgemm、torchao或仓库测试套件；文中涉及的性能倍率、数值精度与真实显存峰值均需在目标硬件上另行测量。

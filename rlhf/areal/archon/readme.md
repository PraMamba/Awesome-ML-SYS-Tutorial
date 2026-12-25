# Archon训练引擎的并行初始化：TP、CP、AC、compile、FSDP，以及不在主序列里的PP与EP

前阵子我在给AReaL的Archon后端找一个并行开关的位置时，被一段看起来很小的注释卡住了：`parallelize_qwen3`的docstring把顺序写得很硬，TP、MoE EP+TP、CP、AC、compile、FSDP，一步接一步；可同一套后端又支持PP。既然PP能把模型切成多段，它为什么不在这个序列里？如果我把AC挪到TP前面，或者把FSDP挪到compile前面，最先崩的会是哪一条不变量？更让我在意的是，这七个步骤里，有的改参数存储，有的改模块树，有的只是在改一个运行时的通信分支，把它们排成一条线的依据到底是什么。

我读AReaL的整体实现时写过[《AReal Code Walk Through》](../code-walk-through_CN.md)，[异步RL训练基础设施的横评](../../async-rl-training-landscape/readme.md)关心的是训练与生成拆开之后的通用设计问题，[五个训练框架的逐方法横评](../../training-backend-landscape/readme.md)把Archon所在的训练后端空间铺开，[权重更新机制](../../sys-design/readme-1.md)则盯着参数如何回到推理侧。这些文章都从不同角度碰到过Archon，但没有一篇把它的初始化顺序单独拆开。**本篇只回答一个窄问题：Archon为什么把并行与优化技术排成`TP → CP → AC → compile → FSDP`，PP与EP分别站在什么位置，每个维度各自改了模型的什么、代价落在哪。**

我会按四条线走：

1. 先用参数存储、模块结构、通信拓扑三层状态解释为什么并行化步骤之间有顺序；
2. 算清Archon的4D/5D mesh、EP的维度借用与PP的切分层，给出具体的配置账本；
3. 沿`initialize()`、`parallelize_qwen3()`、`pipeline_llm()`把主序列与两个例外逐一走一遍；
4. 对照v1.0.0到v1.0.3的演进，标出这条顺序在基线commit上还没有覆盖的组合与边界。

> 先给结论：这条顺序是一条改写模型状态的流水线，越靠后的步骤，越依赖前面步骤定下来的表示，也越难在不破坏既有表示的前提下被后续步骤修改。**PP是这条流水线的外层循环，它先把模型切成stage，再让每个stage各自跑完整条链；EP则是TP这一步里的MoE分支，与TP共享同一套张量切分API和同一组前置约束。** 这句话概括了整体骨架，而工程维护中最容易出错的地方在于区分哪些顺序约束有代码兜底、哪些只是靠调用位置和注释维持的约定。

## 1. 三种被改写的东西

把并行化当成"加一个开关"很容易看漏一件事：**每个并行或优化步骤在启用功能的同时，都会改写模型当前的状态，而后面的步骤会把这些状态当成输入。**

我读下来，Archon里至少有三类状态被反复改写：

1. **参数存储**：`nn.Parameter`里装的是完整张量，还是DTensor的某个分片，还是FSDP包装后的分片参数。TP和EP会用`parallelize_module()`/`distribute_module()`把参数换成DTensor；FSDP用`fully_shard()`把参数切成shard，并在前向时临时unshard。
2. **模块与调用结构**：注意力模块上有没有CP状态，Transformer block外面有没有`CheckpointWrapper`，block里各级子模块有没有被换成`OptimizedModule`，模型有没有被拆成多个`PipelineStage`。AC、compile和PP都会改这层结构。
3. **通信拓扑与设备映射**：哪个rank和哪些rank组成TP组、CP组、EP组、DP组，PP把哪些层放在哪个rank上。这些信息在`ArchonParallelDims`构造DeviceMesh时就已经定下，后面的步骤只是按名字去取对应的mesh和group。

**顺序约束的本质，是后一步直接依赖前一步建立的表示，而前一步的操作会改变后一步的匹配前提。** 举两个具体的例子：TP的并行计划用`attention.wq`、`feed_forward.w1`这样的路径去找子模块；AC会把整个block包进`CheckpointWrapper`，路径解析要多穿一层；compile会把block换成`OptimizedModule`，而FSDP又会在外层装通信hook。把这些操作任意换顺序，路径匹配、参数类型、hook的新旧关系就会对不上。

后文我会反复用这个三层视角来检查每一步：**它动了哪层状态？下一层依赖它的什么？把它挪到后面会破坏什么？** 这套视角也能解释一个反直觉的现象：有些步骤在代码里并没有硬断言保护顺序，它们只是被放在了一个"说得通"的位置上；那种地方才是维护时最容易改坏的地方。

## 2. 场景：一个模型、一张mesh、七种改造

### 2.1 Archon在AReaL里的位置

Archon是AReaL的第三个训练后端，与FSDP、Megatron并列，入口类是`ArchonEngine`（[archon_engine.py:147](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L147)）。与另外两个后端不同，它不依赖HuggingFace原生模型或Megatron私有并行层，而是自己定义模型结构与并行原语，因此才能同时在注意力头、序列、层和专家四个维度上做切分。它的模型覆盖面很窄，只认Qwen2、Qwen3与Qwen3.5三个家族里的7个`model_type`（注册入口见[archon/__init__.py:30-32](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/__init__.py#L30-L32)）；模型类型不匹配时，`_validate_model_type()`会直接建议改用FSDPEngine（[archon_engine.py:883-891](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L883-L891)）。

为了让问题有足够的覆盖面，下文主要以Qwen3 MoE为例展开：它同时有dense层、MoE层、注意力与专家，TP、CP、EP、AC、compile、FSDP和PP都能落在它身上。Qwen2作为纯dense对照组，Qwen3.5作为只支持FSDP+PP的反例。

### 2.2 DeviceMesh：先把GPU排成一张表

`ArchonParallelDims`是整个并行拓扑的账本，字段与默认值在[parallel_dims.py:111-123](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L111-L123)。它有两个写在类docstring里的硬不变量（[parallel_dims.py:44-46](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L44-L46)）：

```text
total_gpu = pp × dp_shard × cp × tp
fsdp_size = dp_shard × cp   （CP rank 也参与权重切分）
```

`__post_init__()`会先按`world_size`推导`dp_shard`，再检查乘式是否等于`world_size`，最后检查`etp`只能取`1`或`tp`，以及EP对`dp_shard × cp`（或`× tp`）的整除关系（[parallel_dims.py:125-168](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L125-L168)）。这一步只做算术，不碰GPU；mesh是懒加载的，真正构网发生在`build_mesh()`被访问时（[parallel_dims.py:297-302](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L297-L302)）。

两条建网路径互斥（[parallel_dims.py:174-179](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L174-L179)）：

- 无EP时建4D mesh `(pp, dp_shard, cp, tp)`，再扁平化出`dp`、`dp_shard_cp`、`dp_cp`、`pp_cp_tp`（[parallel_dims.py:181-215](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L181-L215)）。
- 有EP时建5D mesh `(pp, dp_shard_mod_ep, dp_shard_in_ep, cp, tp)`，把`dp_shard`拆成EP池之外的DP和EP池内部的DP，再按`etp`决定`ep`组是否包含`tp`（[parallel_dims.py:217-295](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L217-L295)）。

下面这张表是我从代码里整理的常用mesh名字与用途；`dp_shard_cp`与`dp_cp`在当前实现里是同一组GPU，只是语义不同：前者供FSDP参数分片，后者供loss/梯度规约（[parallel_dims.py:201-212](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L201-L212)）；`dp_replicate`字段的注释也写明HSDP尚未支持（[parallel_dims.py:111](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L111)）。

| Mesh名 | 无EP时的构成 | 有EP时的构成 | 谁在用 |
| --- | --- | --- | --- |
| `pp` | `pp` | `pp` | `pipeline_llm`、`_apply_pipeline_parallelism` |
| `tp` | `tp` | `tp` | TP plan、CP校验的本地头数 |
| `cp` | `cp` | `cp` | `apply_cp`的Ulysses组 |
| `dp_shard_cp` | `dp_shard × cp` | `dp_shard_mod_ep × dp_shard_in_ep × cp` | FSDP参数分片 |
| `dp_cp` | `dp_shard × cp` | 同左 | loss/梯度规约 |
| `pp_cp_tp` | `pp × cp × tp` | 同左 | 同组广播、模型并行组 |
| `ep` | 无 | `etp=1`时为`dp_shard_in_ep × cp × tp`；`etp=tp`时为`dp_shard_in_ep × cp` | 专家分片与token all-to-all |
| `ep_tp` | 无 | 仅`etp=tp`时的2D `[ep, tp]` | 专家的2D TP切分 |
| `dp_shard_mod_ep` | 无 | `etp=1`时为`dp_shard × cp × tp / ep`；`etp=tp`时为`dp_shard × cp / ep` | `apply_fsdp`里的experts |

### 2.3 算一笔具体的GPU账

先看EP的维度借用。假设`pp=1, dp_shard=2, cp=1, tp=2, ep=2, etp=1`，共4张卡。按上面的公式：

- 无EP时，4张卡排成`(pp=1, dp_shard=2, cp=1, tp=2)`；
- 有EP且`etp=1`时，EP借用`dp_shard × cp × tp`，于是`dp_shard_mod_ep = 2 × 1 × 2 / 2 = 2`，`dp_shard_in_ep = 2 / (1 × 2) = 1`，mesh变成`(pp=1, dp_shard_mod_ep=2, dp_shard_in_ep=1, cp=1, tp=2)`；
- 若改成`etp=tp=2`，EP只借`dp_shard × cp`，于是`dp_shard_mod_ep = 2 × 1 / 2 = 1`，`dp_shard_in_ep = 2 / 1 = 2`，mesh是`(1, 1, 2, 1, 2)`，此外多出一个2D的`ep_tp` mesh `[ep=2, tp=2]`。

这四个数字直接决定通信域和专家权重切分：`etp=1`时TP维被EP借走，专家只按`Shard(0)`切；`etp=tp`时TP维保持独立，专家按`[Shard(0), Shard(1/2)]`做2D切分。两种模式对应的策略选择与专家权重切分，在类docstring里有一张完整的对照表（[parallel_dims.py:48-64](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L48-L64)），而`ep`组到底包含哪些维，决定了tokens在哪些rank之间做all-to-all。图2-1把这三种4卡布局并排放在一起：

<div align="center">
  <img src="./pics/mesh-and-ep-borrowing.svg" alt="Archon 4卡DeviceMesh与EP维度借用对照图" width="100%">
</div>

**图2-1：`pp=1, dp_shard=2, cp=1, tp=2`在无EP、`ep=2, etp=1`与`ep=2, etp=tp=2`三种配置下的rank分组与专家分片对照。**

再算一笔PP的切分层账本。假设`pp_degree=4, num_stages=8`（每张卡分到`stages_per_rank=2`个虚拟stage），Archon按调度风格提供两套分配公式（[pipeline_parallel.py:298-329](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/pipeline_parallel.py#L298-L329)、[archon_engine.py:939-948](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L939-L948)）：Loop型（`1F1B`/`Interleaved1F1B`/`InterleavedZeroBubble`）按`r + s × pp`依次轮转，4个PP rank分别持有`(0, 4)`、`(1, 5)`、`(2, 6)`、`(3, 7)`，末段落在`pp_ranks[-1]`（Rank 3）；V型（`ZBVZeroBubble`/`DualPipeV`）强制`stages_per_rank == 2`，按`(r, num_stages - 1 - r)`折返分配，4个rank分别持有`(0, 7)`、`(1, 6)`、`(2, 5)`、`(3, 4)`，首末两段同时落在`pp_ranks[0]`（Rank 0）。

`dp_shard × cp`参与FSDP这件事还留了一个下游约束：序列长度要满足TP与CP的序列切分兼容性，所以`seq_len_divisor`取`tp * cp * 2`（[parallel_dims.py:372-375](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L372-L375)，docstring标注用于TP与CP兼容，未单独说明系数2的来源）；engine在准备microbatch时把这个divisor与page size取最小公倍数，作为padding对齐（[archon_engine.py:1241-1253](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L1241-L1253)）。

### 2.4 问题在这里成形

有了mesh与三层状态改写，开篇那个顺序之问就落成了一串可以逐段核对的依赖问题：

> **把TP、CP、AC、compile、FSDP和PP、EP都放进同一个训练引擎时，初始化顺序为什么是`TP → CP → AC → compile → FSDP`？PP为什么在整个序列之外、EP为什么又被并进TP那一步？每个维度各自修改了模型的哪一层状态，代价又落在谁头上？**

下面的代码走读就按这条问题链展开：先看`initialize()`怎样把建结构、改配置、并行化、物化权重串起来，再看主序列内部每一步动了什么，最后看PP与EP如何从这个序列里分叉出去。

## 3. 代码主线：`initialize()`到`parallelize_qwen3()`

### 3.1 入口：meta设备上的结构、FP8补丁与配置规整

`ArchonEngine.initialize()`的顺序是整篇文章的骨架。建模型（`_create_device_model()`）、建state dict适配器、取`param_dtype`这三步放在前一段讲；我从FP8补丁开始截取到`_setup_parallelism()`（[archon_engine.py:316-352](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L316-L352)）：

```python
        # FP8 conversion -- must run on meta device, before parallelism is applied.
        # This assertion covers the training path (Phase 1A): blockwise FP8 matmuls
        # require BF16 master weights. Loading an FP8 checkpoint into a BF16 model
        # (Phase 1B, archon_checkpoint.py) is a separate path and may relax this.
        if self.config.archon.fp8_config.enabled:
            if self.config.dtype != "bfloat16":
                raise ValueError(
                    f"FP8 training requires dtype=bfloat16 (master weights), "
                    f"got {self.config.dtype}"
                )
            from areal.experimental.models.archon.fp8 import (
                enable_fp8_experts,
                enable_fp8_linear,
            )

            fp8_cfg = self.config.archon.fp8_config
            enable_fp8_linear(
                self.model,
                exclude_fqns=set(fp8_cfg.exclude_modules),
                use_triton=fp8_cfg.use_triton,
            )
            if fp8_cfg.include_experts:
                enable_fp8_experts(self.model, use_triton=fp8_cfg.use_triton)

        # NOTE: may mutate self.config.pad_to_maximum and set env vars
        # (CUBLAS_WORKSPACE_CONFIG, NCCL_ALGO, TORCH_COMPILE_DETERMINISTIC).
        ac_config, enable_compile = prepare_training_config(
            config=self.config,
            parallel_dims=self.parallel_dims,
            model_config=self.model_config,
            enable_tree_training=self.enable_tree_training,
            logger=self.logger,
        )

        tik = time.perf_counter()

        self._setup_parallelism(ac_config, enable_compile)
```

这段代码里有三处顺序值得停下来看：

1. **`_create_device_model()`在`torch.device("meta")`上只建结构，不分配权重**（[archon_engine.py:1093-1098](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L1093-L1098)）。这样后面无论是TP/EP把参数换成DTensor、FSDP把参数分片，还是PP对模型做deepcopy，操作的都是元数据；实际的`to_empty()`与权重加载放在并行化之后（[archon_engine.py:370](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L370)、[archon_engine.py:1134-1156](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L1134-L1156)）。如果反过来先物化再并行，每张卡都得先拥有一份完整模型，meta初始化的意义就没了。
2. **FP8补丁必须在meta上、并行化之前完成**。代码注释给出的理由是blockwise FP8需要BF16主权重，且量化要整块进行；等到TP/FSDP把参数切碎，128×128的块边界与分片边界不再对齐。FP8默认排除`output`、`router`、`score`这些数值敏感层（[fp8.py:38-39](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/fp8.py#L38-L39)），而并行化之后还会用`validate_fp8_shard_alignment()`复查分片对齐（[archon_engine.py:362-368](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L362-L368)）。
3. **`prepare_training_config()`不只是读配置**。它会就地修改`config.pad_to_maximum`、写进程级环境变量，还会在零气泡调度或FP8开启时把`enable_compile`改掉；函数注释明确说`config.archon.enable_compile`不会被写回，调用方必须使用返回值（[archon_utils.py:309-341](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_utils.py#L309-L341)）。这是一个很容易误读的点：**`ArchonEngineConfig.enable_compile`的默认值是`False`（[cli_args.py:626-630](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L626-L630)），而`parallelize_qwen3()`的函数参数默认是`True`（[qwen3/infra/parallelize.py:95](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L95)）；engine走的永远是`prepare_training_config()`解析后的值，直接把函数当API调用才会用到那个`True`。**

再往后，`initialize()`在并行化之后做了一次`synchronize()`与CPU group上的barrier（[archon_engine.py:354-356](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L354-L356)），注释写明"尤其要等torch.compile"，因为编译后各rank的耗时差异很大；然后才物化权重、建优化器、按`pp_enabled`创建`SequentialRunner`或`PipelinedRunner`（[archon_engine.py:370-384](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L370-L384)）。图3-1按设备与显存状态把这条链画了出来，中间的并行化分支正是后面几节要拆的部分。

<div align="center">
  <img src="./pics/init-pipeline.svg" alt="ArchonEngine.initialize()按设备与显存状态分泳道的初始化流水线" width="100%">
</div>

**图3-1：`ArchonEngine.initialize()`从meta建结构、分支并行化到物化权重与`create_runner()`的完整调用顺序。**

### 3.2 主序列：六个调用点，五层状态

#### 3.2.1 编排入口

`_setup_parallelism()`只做一次分支：`pp_enabled`时走`_apply_pipeline_parallelism()`，否则走`_apply_parallelism()`（[archon_engine.py:893-901](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L893-L901)）。两条路径最后都会调用模型家族注册的`parallelize_fn`；Qwen3的版本在[qwen3/infra/parallelize.py:134-195](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L134-L195)。为了看清顺序，我把这段编排连同docstring里的约定一起看（docstring在[qwen3/infra/parallelize.py:102-108](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L102-L108)）：

```python
    # Apply non-MoE TP first (attention, norms, dense FFN layers)
    tp_mesh = parallel_dims.get_mesh("tp") if parallel_dims.tp_enabled else None
    if tp_mesh is not None:
        apply_non_moe_tp(model, tp_mesh, loss_parallel=loss_parallel)

    # Apply MoE EP+TP (handles both MoE-specific TP and EP)
    # Only apply when tp > 1 or ep > 1
    ep_mesh = parallel_dims.get_mesh("ep") if parallel_dims.ep_enabled else None
    ep_tp_mesh = parallel_dims.get_mesh("ep_tp") if parallel_dims.etp_enabled else None
    if tp_mesh is not None or ep_mesh is not None:
        apply_moe_ep_tp(
            model,
            tp_mesh,
            ep_mesh,
            etp=parallel_dims.etp,
            ep_tp_mesh=ep_tp_mesh,
        )

    # Apply CP (Context Parallelism / Ulysses SP)
    if parallel_dims.cp_enabled:
        cp_group = parallel_dims.get_group("cp")
        apply_cp(model, cp_group, tp_size=parallel_dims.tp)

    # AC must be after TP/CP
    if ac_config is not None and ac_config.mode != "none":
        apply_ac(
            model,
            ac_config,
            model_compile_enabled=enable_compile,
            op_sac_save_list=_get_op_sac_save_list(),
        )

    # torch.compile must be after AC, before FSDP
    if enable_compile:
        ep_enabled = parallel_dims.ep > 1
        _apply_compile(model, ep_enabled=ep_enabled)
```

这段编排代码本身控制流直白，关键的信息藏在每一步"做什么"与注释"必须晚于谁"之间的对应关系里。按调用顺序看这几步，每一步的注释都能在源码里找到对应；Qwen2的对应实现在[qwen2/infra/parallelize.py:115-155](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen2/infra/parallelize.py#L115-L155)，没有MoE那一步，其余结构相同。

#### 3.2.2 TP：把参数换成DTensor，把输入输出布局写进hook

TP做了两件事。第一件在模型根部：给`tok_embeddings`、`norm`、`output`、`score`套上并行计划；第二件在每个Transformer block上：给注意力和FFN里的线性层指定列切/行切，并给注意力的输入、norm和q/k norm指定布局转换（[qwen3/infra/parallelize.py:225-299](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L225-L299)）。根级别的计划是这样写的：

```python
    root_plan = {}

    if model.tok_embeddings is not None:
        root_plan["tok_embeddings"] = RowwiseParallel(
            input_layouts=Replicate(),
            output_layouts=Shard(1),
        )

    if model.norm is not None:
        root_plan["norm"] = SequenceParallel()

    if model.output is not None:
        # use_local_output=True for vocab_parallel loss
        root_plan["output"] = ColwiseParallel(
            input_layouts=Shard(1),
            output_layouts=Shard(-1) if loss_parallel else Replicate(),
            use_local_output=True,
        )

    if model.score is not None:
        root_plan["score"] = PrepareModuleInput(
            input_layouts=(Shard(1),),
            desired_input_layouts=(Replicate(),),
        )

    if root_plan:
        parallelize_module(model, tp_mesh, root_plan)
```

这里有几个和后续步骤强相关的细节。**`tok_embeddings`把输出切在序列维`Shard(1)`上，`norm`用`SequenceParallel()`，`output`保持`Shard(-1)`的词表并行输出**，这一组布局是TP的Sequence Parallel与loss并行约定；`loss_parallel`为真时logits不在每个rank上拼回完整词表，能省掉一次all-gather，代价是loss要按`Shard(-1)`的DTensor语义来算。**`attention.wq`/`wk`用`ColwiseParallel(use_local_output=False)`，`wv`用`use_local_output=True`**，原因不在TP本身：Qwen3有q/k norm，需要先拿到DTensor做`SequenceParallel(sequence_dim=2)`，而`wv`没有norm，可以在出投影后立刻转成local tensor（[qwen3/infra/parallelize.py:266-273](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L266-L273)）。模型前向里专门有一段把DTensor转成local tensor，再进RoPE（[qwen3/model/model.py:211-213](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/model/model.py#L211-L213)）。

值得单独记下的是TP的准入校验：`validate_tp_constraints()`要求`n_heads`与`n_kv_heads`都能被`tp_size`整除（[utils.py:16-43](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/utils.py#L16-L43)）。这个校验在`apply_non_moe_tp()`入口执行（[qwen3/infra/parallelize.py:223](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L223)），而CP的校验会把同一个`tp_size`再除一次，算本地头数。也就是说，**TP必须在最前面，是因为它先把完整参数和完整头数变成了分片DTensor和本地头数；后面的CP、AC、compile、FSDP都基于这套分片后的表示与本地头数继续配置。**

如果把TP放到FSDP之后，问题会非常直接：FSDP会把参数变成分片DTensor并装上前向/反向hook，`parallelize_module()`的计划既无法按完整参数形状再次切分，也会与已被FSDP包装的模块结构冲突。这一点在源码里没有运行时断言，但从FSDP的`fully_shard()`语义与TP计划按路径匹配参数的方式来看，是没有可行路径的。

#### 3.2.3 EP：为什么它就在TP这一步里

现在看序列里的第二步。`parallelize_qwen3()`把`apply_moe_ep_tp()`紧跟在`apply_non_moe_tp()`之后，只要`tp_mesh`或`ep_mesh`有一个存在就调用（[qwen3/infra/parallelize.py:139-150](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L139-L150)）。它的内部先处理MoE层的输入输出布局与router，再按四个条件分支选择专家策略（[qwen3/infra/parallelize.py:687-737](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L687-L737)）：

```python
        experts_mesh, experts_plan = None, None
        if ep_mesh is None:
            experts_mesh = tp_mesh
            experts_plan = TensorParallel()
        elif tp_mesh is None or etp == 1:
            experts_mesh = ep_mesh
            experts_plan = ExpertParallel()
        else:
            experts_mesh = ep_tp_mesh
            experts_plan = ExpertTensorParallel()

        if experts_mesh is not None:
            parallelize_module(
                module=moe.experts,
                device_mesh=experts_mesh,
                parallelize_plan=experts_plan,
            )
```

这张分支表正好对应模块docstring里的五行策略（[qwen3/infra/parallelize.py:648-657](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L648-L657)）：没有EP时走专家TP（`TensorParallel`），有EP且`etp=1`时走纯EP（`ExpertParallel`），有EP且`etp=tp`时走2D的`ExpertTensorParallel`。这三条路都通过同一个`parallelize_module()`或`distribute_module()`入口，把专家权重换成DTensor并挂上通信hook，与dense层的TP属于同一类操作。

EP的运行机制在[expert_parallel.py:70-505](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/expert_parallel.py#L70-L505)里。`ExpertParallel`的`_partition_fn()`把专家权重按`Shard(0)`切到EP组上（[expert_parallel.py:89-104](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/expert_parallel.py#L89-L104)）；`_token_dispatch()`先用一次all-to-all交换各rank的token计数，算出变长的`input_splits`/`output_splits`，再用`all_to_all_single_autograd()`把token送到持有对应专家的rank，最后用`_permute()`做grouped_mm需要的对齐（[expert_parallel.py:124-183](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/expert_parallel.py#L124-L183)）；`_token_combine()`反向做一次unpermute与all-to-all，并交换`input_splits`/`output_splits`（[expert_parallel.py:185-214](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/expert_parallel.py#L185-L214)）。`ExpertTensorParallel`继承`ExpertParallel`，但权重按`[Shard(0), Shard(1)]`或`[Shard(0), Shard(2)]`做2D切分，dispatch/combine时把2D mesh拆回`device_mesh["ep"]`与`device_mesh["tp"]`（[expert_parallel.py:333-435](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/expert_parallel.py#L333-L435)）。

还有一个只在`etp=1`时出现的部件：`ReordererSequenceParallel`。当EP借用了TP维时，同一个TP组里会出现不同TP rank处理同一批token的重复；这个类在`_prepare_input_fn()`里先校验`num_tokens % tp_size == 0`（[expert_parallel.py:461-465](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/expert_parallel.py#L461-L465)）并按TP rank切分token，再在`_prepare_output_fn()`里按`token_indices_sorted + top_scores_sorted.shape[0] * tp_rank`把局部索引还原为全局索引（[expert_parallel.py:486-496](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/expert_parallel.py#L486-L496)，其中`top_scores_sorted.shape[0] == local_num_tokens * top_k`）。它只在`tp_mesh is not None and ep_mesh is not None and etp == 1`时挂到`moe.reorderer`上（[qwen3/infra/parallelize.py:709-713](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L709-L713)）。这也是为什么我倾向于把这套设计理解成EP是TP这一步的MoE分支：两者共用同一个`tp_mesh`、同一套Sequence Parallel布局，连"TP维被借用后token要怎么去重"的补丁都长在同一个调用里。

EP还在FSDP阶段留下一个跨步骤的约束：**EP的rank池与dense参数的FSDP池不是同一个mesh**。在FSDP步骤里，MoE experts会用`dp_mod_ep_mesh`单独`fully_shard`，而block其他参数用`dp_shard_cp`（[qwen3/infra/parallelize.py:367-401](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L367-L401)）。因为两个mesh大小不同，FSDP默认的梯度除因子会不一致，代码显式调用`set_gradient_divide_factor()`，值取`dp_shard * cp`（[qwen3/infra/parallelize.py:398-401](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L398-L401)、[parallel_dims.py:362-370](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L362-L370)）。此外，EP开启时FSDP会在各个block之间建立显式prefetch链，因为token dispatch里的D2H同步会干扰FSDP的隐式预取（[qwen3/infra/parallelize.py:426-429](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L426-L429)、[qwen3/infra/parallelize.py:436-499](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L436-L499)）。**EP在初始化阶段属于TP的MoE分支，但在FSDP阶段会变成需要单独切分mesh与对齐梯度尺度的异形参数组**，这是它没有被做成一个彻底独立步骤的直接代价。

#### 3.2.4 CP：在注意力内部交换head与sequence

CP（Archon实现的是Ulysses序列并行）在编排上只有三行：取`cp` group、调用`apply_cp()`、把`tp_size`传进去（[qwen3/infra/parallelize.py:152-155](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L152-L155)）。`apply_cp()`本身不切参数，只做两件事：用`validate_cp_constraints()`检查头数，然后给每个block的attention设置CP group（[qwen3/infra/parallelize.py:502-530](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L502-L530)）：

```python
    cp_size = dist.get_world_size(cp_group)
    validate_cp_constraints(model.model_args, cp_size, tp_size)

    for transformer_block in model.layers.values():
        transformer_block.attention.set_cp_group(cp_group)
```

校验规则在[utils.py:46-93](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/utils.py#L46-L93)：先把`n_heads`、`n_kv_heads`都除以`tp_size`得到本地头数，然后要求`q_heads`能被`cp_size`整除；`kv_heads`要么能被`cp_size`整除，要么`cp_size`能被`kv_heads`整除且重复倍数能整除`n_rep`。举个具体的账：`n_heads=32, n_kv_heads=8, tp=2`时，`q_heads=16, kv_heads=4`；取`cp=4`满足`q_heads % 4 == 0`且`kv_heads >= cp`、`kv_heads % cp == 0`。如果`n_kv_heads=4, tp=2, cp=4`，则`kv_heads=2 < cp`，此时需要`repeats=2`且`n_rep = (n_heads/n_kv_heads) = 8`能被2整除。**TP排在CP前面，让这些数字在代码里有一个自然的位置；但要注意，`apply_cp()`拿到的`tp_size`是显式参数，即使调用顺序反过来，校验算出的仍然是同一组本地头数。** 这一点后面在讨论哪些约束有硬保护时还会回来。

注意力里的实际通信在模型前向中。`set_cp_group()`把group、size、rank存到注意力模块上（[qwen3/model/model.py:156-179](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/model/model.py#L156-L179)）；前向在Q/K/V投影和RoPE之后，如果`_sp_enabled`，先按需要`repeat_kv`，然后对Q/K/V各做一次`gather_seq_scatter_heads()`，把`[batch, seq/cp, heads, dim]`交换成`[batch, seq, heads/cp, dim]`，在完整序列上跑注意力，最后做一次`gather_heads_scatter_seq()`交换回来（[qwen3/model/model.py:217-274](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/model/model.py#L217-L274)）。**CP改了注意力的运行时通信分支与头分配，不切线性层参数；它必须在AC之前，因为AC的选择性保存列表里明确包含`all_to_all_single`（[qwen3/infra/parallelize.py:70-71](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L70-L71)），而AC的包装必须在这些算子已经进入计算图之后才生效。**

值得对比的是，Qwen2的`_get_op_sac_save_list()`里有`reduce_scatter_tensor`，但**没有**`all_to_all_single`（[qwen2/infra/parallelize.py:45-68](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen2/infra/parallelize.py#L45-L68)），尽管Qwen2同样支持CP。这意味着Qwen2的注意力all-to-all在选择性AC里不会被强制保存，而是按重算策略处理；两个家族共享同一套AC框架，但模型特定的op清单并不完全一致，读源码时不能把Qwen3那张表当成普遍规则。

#### 3.2.5 AC：在模块树里插入CheckpointWrapper

AC（激活重算）在Archon里有四种模式：`none`、`full`、`selective`、`memory_budget`；`selective`又分`op`级与每N层两种（配置与校验在[activation_checkpoint.py:36-84](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/activation_checkpoint.py#L36-L84)，入口在[activation_checkpoint.py:249-307](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/activation_checkpoint.py#L249-L307)）：

```python
    if ac_config.mode == "memory_budget":
        assert model_compile_enabled, "Memory budget mode requires model to be compiled"
        if ac_config.visualize_memory_budget_pareto:
            ...
        torch._functorch.config.activation_memory_budget = ac_config.memory_budget
        _get_logger().info(f"Selected {ac_config.memory_budget} budget option")
        return

    if ac_config.mode == "none":
        _get_logger().debug("Activation checkpointing is disabled")
        return

    if not hasattr(model, "layers"):
        raise ValueError(
            "Model must have a 'layers' attribute (ModuleDict) to apply AC"
        )

    global _layer_sac_count
    _layer_sac_count = 0

    for layer_id, transformer_block in model.layers.named_children():
        transformer_block = _apply_ac_to_transformer_block(
            transformer_block,
            ac_config,
            base_fqn=f"layers.{layer_id}",
            model_compile_enabled=model_compile_enabled,
            op_sac_save_list=op_sac_save_list,
        )
        model.layers.register_module(layer_id, transformer_block)
```

这段代码说明了三件事。**第一，`memory_budget`不包模块，只设置`torch._functorch.config.activation_memory_budget`并直接返回；它硬性要求`enable_compile=True`，这是整条初始化链里少见的运行时断言。** **第二，`full`/`selective`模式会把每个block替换成`CheckpointWrapper`，再`register_module`回`model.layers`**；也就是说AC改的是模块树，不是参数。`_apply_full_ac()`与`_apply_op_sac()`都调用`ptd_checkpoint_wrapper`（[activation_checkpoint.py:115-218](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/activation_checkpoint.py#L115-L218)）。**第三，op级选择性AC的保存策略是一个按算子名匹配的`CheckpointPolicy`**：在`op_sac_save_list`里的算子默认`MUST_SAVE`，但`aten.mm`会按奇偶计数，偶数次mm改为`PREFER_RECOMPUTE`；对FQN匹配`moe.router.gate`的线性层，其权重形状对应的mm会被强制重算（[activation_checkpoint.py:133-183](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/activation_checkpoint.py#L133-L183)）。默认的`per_op_sac_force_recompute_mm_shapes_by_fqns`就是`["moe.router.gate"]`（[activation_checkpoint.py:46-49](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/activation_checkpoint.py#L46-L49)），这是一个写进dataclass默认值的模型结构假设。

为什么AC必须在TP/CP之后、compile之前？源码给出的是三重耦合：

- **模块路径**：TP/EP的并行计划靠`attention.wq`、`feed_forward.w1`这类点分路径定位子模块；`checkpoint_wrapper()`会在外面套一层`CheckpointWrapper`。TP/EP的计划没有拆wrapper的逻辑，所以AC先做会让这些路径解析失败（后面会看到，compile确实专门写了拆wrapper的代码，说明这个问题在工程里是真实存在的）。
- **算子集合**：Qwen3的保存列表包含TP的`reduce_scatter_tensor`与CP的`all_to_all_single`（[qwen3/infra/parallelize.py:63-83](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L63-L83)）；AC的策略要看到这些算子进入计算图，必须在TP/CP之后应用。
- **重算边界**：AC把block包成一个autograd边界；compile必须知道这个边界，才能决定哪些子图进图、哪些算子保留。`_apply_compile()`里显式检查`isinstance(block, CheckpointWrapper)`并取出`_checkpoint_wrapped_module`（[qwen3/infra/parallelize.py:553-560](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L553-L560)），这就是**compile感知AC存在**的直接证据。

至于"AC必须在FSDP之前"，代码里没有类似`memory_budget`那样的运行时断言，约束主要来自结构与模块引用：FSDP会在模块外层装前向/反向hook；若先FSDP再AC，AC的`register_module`会把已经包装好的模块替换掉，FSDP的参数到模块映射和hook引用都可能失效；反过来先AC再FSDP，FSDP的hook会装在checkpoint包装体外面。从执行语义看，FSDP后再套AC也可能导致重算触发额外all-gather；源码未对此设断言，直接依据仍是上述wrapper路径与hook引用。

#### 3.2.6 compile：在包装完的block上做全图捕获

Qwen2直接用公共的`apply_compile()`，逐个把`model.layers[name]`换成`torch.compile(block, backend="inductor", fullgraph=True)`（[compile.py:26-47](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/compile.py#L26-L47)）；Qwen3因为MoE需要更细的切分，自己实现了一份`_apply_compile()`（[qwen3/infra/parallelize.py:533-631](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L533-L631)）。我截取MoE分支的核心判断（[qwen3/infra/parallelize.py:553-579](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L553-L579)）：

```python
    for name, block in model.layers.items():
        if getattr(block, "moe_enabled", False):
            # MoE layer: compile submodules separately to avoid graph breaks
            # from FSDP(GroupedExperts) hooks which use torch._dynamo.disable
            if isinstance(block, CheckpointWrapper):
                inner_block = block._checkpoint_wrapped_module
            else:
                inner_block = block

            for attr_name, submod in inner_block.named_children():
                assert getattr(block, attr_name) == getattr(inner_block, attr_name)

                if isinstance(submod, moe_module.MoE):
                    # avoid graph breaking on the GroupedExperts' FSDP hooks
                    # by wrapping each submod's forward instead of their __call__
                    for moe_attr, moe_submod in submod.named_children():
                        if moe_attr == "experts":
                            # NOTE: We don't compile token dispatch and token combine due to an issue on B200:
                            # https://github.com/pytorch/torchtitan/issues/1940
                            continue
                        setattr(
                            submod,
                            moe_attr,
                            torch.compile(
                                moe_submod, backend="inductor", fullgraph=True
                            ),
                        )
```

紧接着的`elif attr_name in ("attention_norm", "ffn_norm")`跳过两个norm，`else`分支编译其余子模块；非MoE层则在最外层`else`里整块编译`model.layers[name]`（[qwen3/infra/parallelize.py:580-601](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L580-L601)）。

这个函数几乎把顺序依赖的缘由写在了注释里。**`fullgraph=True`要求整个被编译区域捕获成一张图，不能有graph break；FSDP的hook（尤其是`GroupedExperts`上的FSDP包装）会调用`torch._dynamo.disable`或引入动态通信，因此compile必须在FSDP之前完成，让FSDP的hook留在编译图的外层。** 同样，MoE层里`experts`这个子模块被刻意跳过，`attention_norm`/`ffn_norm`也被跳过，前者的注释直接指向B200上的问题，后者指向SequenceParallel的异步redistribute会让forward产出async tensor、backward却期望local tensor。`torch._dynamo.config.capture_scalar_outputs = True`与`_set_lru_cache(False)`也在函数开头设置（[qwen3/infra/parallelize.py:546-551](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L546-L551)），前者服务MoE路由里数据依赖的动态token数，后者是一个带PyTorch issue编号的guard缓存绕过。EP开启时，`_run_experts_grouped_mm`还会被包一层动态形状包装，在内部对token维调用`torch._dynamo.mark_dynamic(x, 0)`（[qwen3/infra/parallelize.py:603-627](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L603-L627)），避免每个batch的token数变化都触发重编译。

compile还与几个工程开关互相牵制。`enable_compile`为真时，`force_pad_to_maximum()`会把`pad_to_maximum`强制置真，让序列形状固定，避免Inductor的shape guard反复失效（[archon_utils.py:268-274](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_utils.py#L268-L274)）；FP8或零气泡调度开启时，`prepare_training_config()`会把`enable_compile`关掉（[archon_utils.py:329-341](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_utils.py#L329-L341)、[archon_utils.py:158-206](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_utils.py#L158-L206)）。**零气泡调度除关闭compile外，还会把op级选择性AC或`memory_budget` AC降级为`full` AC，并为MoE关闭`donated_buffer`（[archon_utils.py:183-204](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_utils.py#L183-L204)），原因是split backward启用了`retain_graph=True`，与这些内部编译算子冲突。**

#### 3.2.7 FSDP：最后一步，把参数切碎并把hook装在外层

FSDP的入口条件看起来像"有dp mesh才应用"，但实际代码是`dp_mesh = parallel_dims.get_mesh("dp_shard_cp"); if dp_mesh is not None: apply_fsdp(...)`（[qwen3/infra/parallelize.py:171-189](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L171-L189)）；而`dp_shard_cp`在两条mesh路径里都会创建（[parallel_dims.py:201-204](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L201-L204)、[parallel_dims.py:256-259](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/parallel_dims.py#L256-L259)）。**所以`apply_fsdp()`实际上总会被调用，`dp_shard=1`、`cp=1`时只是在一个size=1的mesh上包装，源码没有跳过这一步；`fsdp_enabled`属性并不会拦它。** 这一点在阅读并行配置时容易误判。

`apply_fsdp()`先设置混合精度策略与`reshard_after_forward`（[qwen3/infra/parallelize.py:340-358](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L340-L358)），然后按固定顺序包裹：`tok_embeddings`、每个Transformer block（如果该层是MoE且EP开启，先用`dp_mod_ep_mesh`包裹`experts`并设梯度除因子）、最后的`norm`+`output`/`score`、根模型；EP开启时还要建显式prefetch链（[qwen3/infra/parallelize.py:360-433](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L360-L433)）。我截取MoE experts的包裹段（[qwen3/infra/parallelize.py:367-401](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L367-L401)）：

```python
    for transformer_block in model.layers.values():
        # When EP is enabled, MoE experts are sharded with dp_mod_ep_mesh
        # while the rest of the transformer block uses dp_mesh (dp_shard_cp)
        if (
            getattr(transformer_block, "moe_enabled", False)
            and ep_degree > 1
            and dp_mod_ep_mesh is not None
        ):
            fsdp_ep_config = fsdp_config.copy()
            fsdp_ep_config["mesh"] = dp_mod_ep_mesh

            # When dp_mod_ep * ep > num_experts, FSDP default dim-0 sharding
            # causes inefficiency, so we choose to do FSDP sharding on dim-1.
            _experts_shard_placement_fn = None
            if (
                dp_mod_ep_mesh.size() * ep_degree
                > transformer_block.moe.experts.num_experts
            ):
                _experts_shard_placement_fn = lambda param: Shard(1)  # noqa: E731

            # FSDP wrap the MoE experts with dp_mod_ep_mesh
            fully_shard(
                transformer_block.moe.experts,
                **fsdp_ep_config,
                reshard_after_forward=reshard_after_forward,
                shard_placement_fn=_experts_shard_placement_fn,
            )

            # Although the FSDP sharding of experts is done on a mesh of a different
            # size than other parameters, the gradient division factor should be
            # consistent with data parallelism.
            if gradient_divide_factor is not None:
                transformer_block.moe.experts.set_gradient_divide_factor(
                    gradient_divide_factor,
                )
```

循环末尾还会对`transformer_block`本身调用`fully_shard`（[qwen3/infra/parallelize.py:403-407](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L403-L407)）。

这里能看出FSDP一层套一层的顺序：先`fully_shard(experts)`再`fully_shard(block)`，最后`fully_shard(model)`（[qwen3/infra/parallelize.py:424](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L424)）；对MoE experts还额外处理了一个分片轴退化条件：当`dp_mod_ep_mesh.size() * ep_degree > transformer_block.moe.experts.num_experts`时，专家维（dim-0）已被EP与FSDP切分过细、继续按默认dim-0切分效率下降，代码通过`shard_placement_fn = lambda param: Shard(1)`改沿参数第1维切分（[qwen3/infra/parallelize.py:378-385](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L378-L385)）。`final_layers`的`reshard_after_forward`用的是`reshard_after_forward_policy == "always"`（[qwen3/infra/parallelize.py:409-422](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L409-L422)），而PP默认不reshard中间的block，以减少每个microbatch前的all-gather（[qwen3/infra/parallelize.py:351-354](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L351-L354)）。

**FSDP排在最后的意义在于，它在TP/EP已切分的DTensor基础上进一步沿`dp_shard_cp`（专家为`dp_mod_ep`）叠加数据并行分片，并挂载`FSDPModule`外层的all-gather/reduce-scatter通信hook与显式prefetch引用。** 在这之前，TP/EP调用`parallelize_module()`与`distribute_tensor()`时，`module.weight`在meta设备上就已经是按TP/EP维切分的分片DTensor（本地形状已经是`1/tp`或`1/ep`）；经过FSDP后，参数在剩余DP维上继续切分，模块外层也套上了`FSDPModule`包装。此时再做TP/EP的路径匹配切分、AC的`register_module()`或compile的模块替换，都会面对已被包装且参数多维分片的模型。基线上唯一在FSDP之后做的结构调整是权重绑定（[qwen3/infra/parallelize.py:191-193](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L191-L193)），它做的是把`model.output.weight`指向`model.tok_embeddings.weight`，操作的是FSDP感知的DTensor引用，不需要重新走plan匹配。

### 3.3 PP：为什么它在序列之上

PP被放在`_setup_parallelism()`的分支里而没有塞进`parallelize_qwen3()`，这是由模型必须先切成多个part决定的。`_apply_pipeline_parallelism()`调用家族注册的`pipelining_fn`，把`parallel_dims`、`parallelize_fn`、`param_dtype`、`ac_config`、`enable_compile`一起传进去（[archon_engine.py:903-933](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L903-L933)）。三个模型家族的`pipelining_fn`都是同一个`pipeline_llm`（Qwen3.5的注册见[qwen3_5/spec.py:15-29](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3_5/spec.py#L15-L29)），因为按FQN把层分到stage对decoder-only模型是家族无关的。

`pipeline_llm()`的工作流很直：先按schedule类型决定每rank几个stage、总共有几个虚拟stage，再生成每个stage的模块FQN表（[pipeline_parallel.py:85-197](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/pipeline_parallel.py#L85-L197)），然后在meta模型上做deepcopy与裁剪（[pipeline_parallel.py:200-296](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/pipeline_parallel.py#L200-L296)），最后对每个model part调用`parallelize_fn()`（[pipeline_parallel.py:478-483](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/pipeline_parallel.py#L478-L483)）。关键的几行是这样：

```python
    # 3. Apply parallelization to each model part
    for i, m in enumerate(model_parts):
        m = parallelize_fn(m, parallel_dims, **parallelize_kwargs)
        model_parts[i] = m
        # Update stage's reference to the parallelized model
        stages[i].submod = m
```

**这段代码就是"PP在序列之上"的全部含义：PP先把一个模型变成N个part，再对每个part独立跑一遍`TP → EP → CP → AC → compile → FSDP`。** 它是循环的外层，而非循环体内的一步。如果硬把PP塞进序列，会立刻遇到三个不成立的前提：

1. **PP切分要求模型在meta设备上**。`_build_stage_from_modules()`在开头断言`next(whole_model.parameters()).device.type == "meta"`，然后`copy.deepcopy(whole_model)`再删除不属于本stage的层（[pipeline_parallel.py:234-258](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/pipeline_parallel.py#L234-L258)）。如果PP放在物化或FSDP之后，deepcopy复制的就是真实张量或已经分片的DTensor，参数会被复制成多份，FSDP的hook与prefetch引用也会指向旧模块。
2. **每个stage要独立做并行化**。FSDP的`fully_shard`、AC的`register_module`、compile的模块替换，都是在单个stage拥有的层上做的；先并行化再切stage，会把已经装好的包装体一起复制/裁剪，通信hook引用的process group与模块边界容易被拆散。
3. **PP还会反向影响序列内部的参数**。因为PP处理多个microbatch，默认`reshard_after_forward = not pp_enabled`（[qwen3/infra/parallelize.py:351-354](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3/infra/parallelize.py#L351-L354)）；PP开启时`force_pad_to_maximum()`会强制pad（[archon_utils.py:276-282](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_utils.py#L276-L282)）；PP与`tie_word_embeddings`互斥，因为embedding与output会被分到不同GPU上，代码直接抛`ValueError`（[archon_utils.py:353-363](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_utils.py#L353-L363)）。

PP的stage分配本身也有两种风格：loop型（1F1B、Interleaved1F1B、InterleavedZeroBubble）让rank `r`拿`r, r+pp, r+2*pp...`，V型（ZBVZeroBubble、DualPipeV）让rank `r`拿`(r, num_stages-1-r)`并要求每rank恰好2个stage（[pipeline_parallel.py:298-329](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/pipeline_parallel.py#L298-L329)）。运行时，engine按`pp_enabled`选择`PipelinedRunner`（[archon_runner.py:305-332](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_runner.py#L305-L332)），由它把`model_parts`交给`build_pipeline_schedule()`生成PyTorch的`PipelineSchedule`（[pipeline_parallel.py:48-82](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/pipeline_parallel.py#L48-L82)），这个对象才决定microbatch的前向/反向如何交错。**PP改变的是何时执行哪一段的流水调度模型，TP/CP/AC/compile/FSDP改变的是单个stage内部的参数分片、模块包装与运行时通信分支；两者不在同一层抽象上，所以PP不能作为一个Step混进主序列。**

图3-2把PP的stage分配网格与单段内的六步张量及包装变换放在一起：

<div align="center">
  <img src="./pics/pp-and-stage-sequence.svg" alt="PP的Loop与V型Stage分配网格及单段model_part内六步变换链" width="100%">
</div>

**图3-2：PP的Loop型/V型stage分配对比（`pp_degree=4, num_stages=8`）与单段内`TP → EP+MoE TP → CP → AC → compile → FSDP`的张量与模块包装变换链。**

### 3.4 顺序的依赖图：哪些是硬约束，哪些是约定

把上面的代码走读按证据强度收束成图3-3，边型与下表三档判断一一对应：实线深红表示源码中存在运行时断言、互斥报错或显式解包代码的**硬约束**；实线琥珀表示由模块包装、路径匹配、hook引用与计算图机制推出的**结构推断**；虚线蓝灰表示代码可调整顺序但会影响分层清晰度的**分层约定**。

<div align="center">
  <img src="./pics/init-dependency-matrix.svg" alt="Archon并行初始化顺序按证据强度分三档的依赖图" width="100%">
</div>

**图3-3：主序列与外层PP/FP8的依赖关系图（实线深红为硬约束/代码兜底，实线琥珀为结构推断，虚线蓝灰为分层约定）。**

我按重排之后的表现逐条核对了一遍，分成三档：**有代码兜底**（运行时断言、互斥校验或已被实现显式处理）、**结构推断**（从PyTorch原语与包装方式推出来，但没有直接断言）、**分层约定**（代码能跑通，但会破坏设计分层或让后续维护更容易出错）：

| 重排动作 | 源码依据 | 我的判断 |
| --- | --- | --- |
| FSDP提到TP/EP之前 | `fully_shard`把参数变成分片DTensor并安装hook；TP计划按完整参数与子模块路径匹配 | 结构推断：大概率失败；FSDP后没有可用的TP切分路径 |
| AC提到TP/EP之前 | `parallelize_module`的plan key要穿透`CheckpointWrapper`；TP/EP没有拆wrapper的逻辑，而`_apply_compile`专门拆了 | 结构推断：大概率在路径解析处失败 |
| compile提到AC之前 | `_apply_compile`显式拆`CheckpointWrapper`；`memory_budget`直接`assert model_compile_enabled` | 有代码兜底（memory_budget与显式拆wrapper）/结构推断：op级AC与编译边界会错位 |
| compile提到FSDP之后 | `fullgraph=True`；FSDP hook含通信、动态张量与`torch._dynamo.disable` | 结构推断：`fullgraph`下graph break，编译失败或退化为不可控 |
| AC/CP提到FSDP之后 | AC用`register_module`替换block；CP的`_sp_enabled`分支需要在编译图内；FSDP外层hook引用模块实例 | 结构推断：会破坏FSDP的模块映射或让CP分支落在编译图外 |
| PP放进序列（如放在FSDP之后） | `pipeline_module_split`在入口`assert device == "meta"`并deepcopy；每个part独立并行化；FSDP hook与prefetch引用旧实例 | 有代码兜底（meta断言与`tie_word_embeddings`互斥）/结构推断：PP必须先于每段并行化 |
| CP提到TP之前 | `apply_cp()`的`tp_size`是显式参数，校验不依赖`apply_tp()`是否已经执行 | 分层约定：未必立刻报错，但注意力本地头数的语义与"先切参数再配通信"的分层会乱 |
| EP拆成独立一步放在TP之后 | `apply_moe_ep_tp`的`PrepareModuleInputOutput`依赖TP的`SequenceParallel`输出布局；EP与TP共用同一套API与前置约束 | 分层约定：功能上未必不能跑，但会把同一类张量切分拆散，并增加AC/compile/FSDP的假设负担 |

**真正有运行时兜底的顺序约束，其实只有很少几条**：`memory_budget`模式必须`enable_compile`（[activation_checkpoint.py:270-271](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/activation_checkpoint.py#L270-L271)）；FP8要求BF16主权重（[archon_engine.py:320-325](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L320-L325)）；PP切分入口断言`meta`设备（[pipeline_parallel.py:234-237](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/pipeline_parallel.py#L234-L237)）；TP/CP/EP各有整除校验（[utils.py:16-139](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/utils.py#L16-L139)）；PP与权重绑定互斥（[archon_utils.py:353-363](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_utils.py#L353-L363)）。**除此之外，主序列的顺序主要靠调用位置、注释与各函数内部对模块结构的假设来维持。** 未来如果要往`parallelize_qwen3()`里插入新步骤，或者给某个步骤增加会改模块结构的变体，需要对照上表重新核对；源码里没有状态机或阶段断言兜底。

## 4. 演进：v1.0.0到v1.0.3改了哪些约束，基线还缺什么

把顺序钉死之后，再看版本演进会轻松一些：重点在于哪些改动影响了并行初始化链。AReaL的v1.0.0在`99ce53429d9a36e47eab47d104a3159965909b35`，v1.0.3在`376ecbb81aec8e08f91157c29d9378beb51e6903`；两者之间共有114个commit，其中与Archon或架构直接相关的有7个，其余大多是跨引擎并行、训练循环与基础设施改动。实际核对这8个并行原语文件在两个tag之间的diff：

| 文件 | v1.0.0→v1.0.3的改动 |
| --- | --- |
| `parallel_dims.py`、`pipeline_parallel.py`、`expert_parallel.py`、`ulysses.py`、`qwen2/infra/parallelize.py`、`qwen3/infra/parallelize.py`、`activation_checkpoint.py`、`compile.py` | 每个文件都只多了2行license header，共16行；没有功能改动 |

也就是说，**v1.0.0定下的`TP → CP → AC → compile → FSDP`与PP/EP的位置，在整个v1.0.0→v1.0.3区间没有变**。这7个Archon相关commit主要做了三件事：

| 方向 | commit | 对初始化链的影响 |
| --- | --- | --- |
| FP8 blockwise训练 | `f6331e09cddb2583e05fb4e37ac9e1452b99bba7`（#1087）、`0ee85625db43edc47588f661103ec78ddc5771e4`（#1118） | 在`initialize()`里插入了"meta上打FP8补丁"与"并行化后校验分片对齐"两个前后置步骤；FP8开启时自动关闭compile（[archon_utils.py:336-341](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_utils.py#L336-L341)） |
| Qwen3.5混合注意力 | `1927decc369d30df0037854b5d58ec7a9ca2a3b7`（#1012） | 新增一个`parallelize_fn`，但TP/CP/EP尚未实现，只在请求时打warning；AC/compile/FSDP与PP照常（[qwen3_5/infra/parallelize.py:56-143](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3_5/infra/parallelize.py#L56-L143)） |
| MoE router数值与DTensor兼容 | `4f5a2944f0acfebba378e5b88bf2ab940f84b943`（#1009）、`978532eafab705b6b163964fbce135d2cfd41f38`（#1029） | 改变router的FP32 GEMM与`RouterGateLinear`包装；不影响初始化顺序，但影响EP步骤里router的DTensor hook是否触发 |
| 数据代理的RTensor与批量端点 | `9639749e700ea278e0617589391cc3dda6ec3a5c`（#1067）、`cbe35f5a4b866596d996d5690085eda0577708f5`（#1105） | 在推理服务的data proxy路径上，不在训练引擎的并行初始化链里 |

这三类改动对顺序的影响正好说明了两种不同的演进方式。**FP8是在序列前后各加一道检查**：补丁仍在meta上、并行化前完成，校验放在并行化之后、物化之前（[archon_engine.py:316-368](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L316-L368)），没有打乱原链，只是把"并行切分前基于BF16主权重完成blockwise包装"这一前置条件显式落地。**Qwen3.5是复用编排、局部缺能力**：它通过`ModelSpec`注册、共用`pipeline_llm`、复用AC/compile/FSDP，但在`parallelize_qwen3_5()`里对TP/CP/EP只打warning、不报错（[qwen3_5/infra/parallelize.py:94-111](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3_5/infra/parallelize.py#L94-L111)）。这意味着**用户给Qwen3.5配`tp=4`时，初始化不会失败，但TP实际上没有生效，模型静默地按FSDP-only运行**；基线commit仍然保持这个行为。

把这些演进与源码现状放在一起，基线commit（`f289b989bc5d1930d5c6d592d335e2ffaf8c2f01`，`v2.1.0`之后15个commit）上还没有闭环的点有五处：

1. **Qwen3.5的并行能力仍停在"警告后忽略"**。TP/CP/EP三个维度都只log warning（[qwen3_5/infra/parallelize.py:95-111](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/qwen3_5/infra/parallelize.py#L95-L111)），没有像Qwen3那样的显式拒绝或能力标记。如果用户按Qwen3的经验配了TP/CP，训练能启动，但并行策略与预期不同。
2. **FP8与compile仍不能同时生效，且FP8的Shard(1)反量化仍是TODO**。`prepare_training_config()`遇到FP8开启且`enable_compile=True`时会关掉compile（[archon_utils.py:336-341](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_utils.py#L336-L341)），`fp8_checkpoint.py`里列分片反量化只留了TODO与"Phase 2"注释（[fp8_checkpoint.py:170-173](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/models/archon/fp8_checkpoint.py#L170-L173)）。
3. **零气泡调度的兼容性处理比常见认知更激进**：除了关闭compile，还会把op级选择性AC或`memory_budget` AC降级成`full` AC，并给MoE关掉`donated_buffer`（[archon_utils.py:183-204](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_utils.py#L183-L204)）。`ScheduleDualPipeV`被`_ZERO_BUBBLE_SCHEDULES`、V型stage分配和`_apply_pipeline_parallelism`里的last-stage判定处理，但`ArchonEngineConfig.pp_schedule`的choices只列了四项，**通过标准配置选不到DualPipeV**（[cli_args.py:669-681](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L669-L681)、[archon_utils.py:150-155](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_utils.py#L150-L155)、[archon_engine.py:939-948](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L939-L948)）。
4. **PP的内存与配置边界**：PP开启时模型在meta上被逐stage deepcopy，真实的`to_empty()`与权重加载发生在所有stage并行化之后（[archon_engine.py:370](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_engine.py#L370)）；PP与`tie_word_embeddings`互斥并直接报错（[archon_utils.py:353-363](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/experimental/engine/archon_utils.py#L353-L363)）。
5. **顺序约束缺少形式化保护**。除了少数运行时断言，主序列的顺序一旦被改动，通常要等到运行期才暴露报错（例如`parallelize_module`找不到子模块、graph break、FSDP包装异常），启动阶段不会给出清晰的配置错误；大量并行组合（TP×CP×EP×PP×AC×compile）也尚未在断言层完整枚举。

## 5. 核验范围

本文结论基于`inclusionAI/AReaL` commit `f289b989bc5d1930d5c6d592d335e2ffaf8c2f01`（`v2.1.0`之后15个commit，2026-09-08）的静态源码走读，以及`v1.0.0..v1.0.3`区间的git历史统计（共114个commit，8个并行原语文件仅增加license header），未执行GPU分布式训练或性能基准测试。§2.3的4卡EP布局、8段PP分配、头数整除与`seq_len_divisor`均为按源码公式推导的配置算例；GPU上的顺序重排实测、Qwen3.5在TP/CP/EP下的实际行为、FP8与compile/AC的数值交互以及`DualPipeV`绕过CLI后的运行表现超出本次静态核验范围。

> 如果把这篇走读压缩成一句可以带走的判断：**Archon的并行初始化顺序本质上是一条状态改写链；理解它最有效的方式，是问每一步把模型的哪一层表示改掉了，以及后面谁还在用旧表示。** 按这个视角，PP、EP、TP、CP、AC、compile、FSDP各自的位置都很清晰；改动初始化链时，最需要人工核对的正是上表里缺少运行时断言保护的依赖关系。

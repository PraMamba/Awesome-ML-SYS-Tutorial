# TorchTitan的并行执行与数值控制：从并行化顺序到FP8与梯度累积

前段时间调一个TorchTitan训练配置，我把`compile.enable`、`enable_async_tensor_parallel`、FSDP、activation checkpoint和`Float8LinearConverter`一次性全打开，以为它们都是相互独立的开关。真正读代码才发现它们彼此约束：async TP依赖model compile，AC包裹必须在compile之前执行，Float8 converter在模型build之前就改写了config tree，而梯度累积的分母又由dataloader产出的`num_valid_tokens`决定。**这些机制在训练调用链上的先后顺序本身就是语义的一部分**，顺序错了，开关名对也没用。

本文与[训练后端五框架十维横比](../../rlhf/training-backend-landscape/readme.md)、[FSDP2基础教程](../fsdp2/readme.md)、[DualPipe流水线调度剖析](../dualpipe/deep-dive.md)以及[DeepEP通信机制剖析](../deepep/deep-dive.md)各有侧重，这里聚焦TorchTitan自身的运行时编排，沿着主调用链拆解每层机制的触发顺序、作用位置与数值约束。

路线图如下：

1. 一条有顺序的模型变换流水线，以及并行维度在其中的位置；
2. 异步TP、AC与`torch.compile`的边界；
3. PP的切分/调度与DCP的保存、加载和格式转换；
4. 数值控制：Float8/MXFP8、梯度累积、混合精度与optimizer-in-backward的现状。

## 一、并行执行是一条有顺序的变换流水线

TorchTitan的启动入口很短，只负责解析配置、构建`Trainer`并启动主循环：`python -m torchtitan.train --module llama3 --config llama3_debugmodel`经`ConfigManager.parse_args()`得到一棵`Trainer.Config`，`config.build()`构造`Trainer`，`trainer.train()`进入主循环（[`train.py:17-58`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/train.py#L17-L58)）。真正决定执行语义的是从配置构建到`Trainer.__init__`的顺序：先在`model_registry()`中校验converter顺序并执行量化等`ModelConfigConverter`，再经过`Trainer.Config.__post_init__`门禁校验，进入`Trainer.__init__`后完成`ParallelDims`初始化与token预算检查，调用`model_config.update_from_config(config=config)`写入声明式`sharding_config`并执行可选的`apply_overrides`与复验，接着在meta device上`model_config.build()`并校验Module协议（[`llama3/__init__.py:387-410`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/models/llama3/__init__.py#L387-L410)、[`trainer.py:390-423`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L390-L423)），随后按PP开关进入`pipeline_llm`或直接调用`parallelize_fn`，最后才物化参数、初始化权重并构建optimizer、scheduler与checkpointer。

<div align="center">
  <img src="./pics/parallel-runtime-order.svg" alt="TorchTitan从配置期converter、meta build、PP与parallelize_fn四步pass到train_step统一更新边界的完整执行顺序图" width="100%">
</div>

这条链解释了三处最容易混淆的依赖关系。第一，**模型并行化是一串会依次改写模块树的pass**：`parallelize_fn`内部先做TP/SP的声明式布局，再做AC包裹、compile就地编译，最后做FSDP包裹。第二，**converter在`update_from_config`和meta build之前执行**，所以Float8/MXFP8改写的是模块config，而不是已经实例化的权重。第三，PP先切model chunk，再对每个chunk跑同一套`parallelize_fn`，因此AC、compile与FSDP的规则对每个stage都生效。

### 并行维度各自管什么

`ParallelDims`同时管理`dp_replicate`、`dp_shard`、`cp`、`tp`、`pp`、`ep`六个degree，并校验它们与world size的乘积；EP的约束是稠密区与稀疏区覆盖相同rank集合，即`dp_shard * cp * tp == efsdp * ep`（[`parallel_dims.py:66-124`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/parallel_dims.py#L66-L124)）。

| 维度 | 作用对象 | 在当前实现中的落点 | 对数值/调用链的影响 |
| --- | --- | --- | --- |
| DP replicate / shard | 参数与数据副本 | `ParallelDims` + FSDP2 | HSDP的replicate all-reduce仅在`GA == 1`或`disable_cuda_graphs`为真时切换`set_requires_all_reduce(is_last)`，让前几轮GA跳过同步（[`trainer.py:941-949`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L941-L949)）；FSDP自动梯度除法被关闭 |
| TP | 层内权重与激活 | 声明式`sharding_config` | column/row placement的all-gather/reduce-scatter；async TP只改变编译器调度 |
| SP | 激活的序列维 | `dense_sequence_parallel_placement` | 与TP共用同一mesh；影响residual/norm的布局，不单独占物理维度 |
| CP | 输入序列与attention KV | `CPInnerAttention` + `Decoder.preprocess_inputs` | 在前处理中切分输入、`labels`与`positions`；全局loss分母`global_valid_tokens`由collator在CP切分前统计并跨`"batch"`mesh求和，CP切分后的槽位数另由`ntokens_seen`跨`"loss"`mesh累加 |
| PP | 按层切分model chunk | `pipeline_llm` + `PipelineStage` | microbatch数与GA steps是两个不同维度；loss只在最后stage汇总 |
| EP | routed experts与token dispatch | `sparse` mesh + `TokenDispatcher` | expert参数走`efsdp` FSDP；load-balancing在optimizer step pre-hook更新expert bias |

`num_pp_microbatches`与`gradient_accumulation_steps`分别控制两个维度：前者是单次GA iteration内的流水线微批数，后者是单次optimizer step内的GA迭代数。当前配置用token数而不是batch数描述训练规模：`training.num_tokens_per_microbatch_per_dp_rank`是每个DP rank在一个model forward中处理的input-token槽位数，`num_pp_microbatches`是每个DP rank、每个GA iteration的pipeline microbatch数，`training.num_tokens_per_train_step`是一次optimizer step的全局token数（[`configs.py:35-64`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/config/configs.py#L35-L64)、[`configs.py:226-231`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/config/configs.py#L226-L231)）。`Trainer`在初始化时计算：

```python
self.num_pp_microbatches = (
    config.parallelism.num_pp_microbatches if parallel_dims.pp_enabled else 1
)
num_tokens_per_dp_rank = (
    config.training.num_tokens_per_microbatch_per_dp_rank
    * self.num_pp_microbatches
)
num_tokens_per_train_step = config.training.num_tokens_per_train_step
if num_tokens_per_train_step < 0:
    num_tokens_per_train_step = num_tokens_per_dp_rank * dp_degree
if num_tokens_per_train_step % (num_tokens_per_dp_rank * dp_degree) != 0:
    raise ValueError(...)
self.gradient_accumulation_steps = num_tokens_per_train_step // (
    num_tokens_per_dp_rank * dp_degree
)
```

（[`trainer.py:464-483`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L464-L483)）这段代码把"每rank每microbatch的token数""PP microbatch数""DP degree"和"一次step的全局token预算"绑成一个可整除关系，任何不满足的组合在启动时就报错，避免在loss里隐式缩放。以`num_tokens_per_microbatch_per_dp_rank=8192`、`num_pp_microbatches=4`、`dp_degree=4`为例，一个GA iteration的全局token数是`8192 × 4 × 4 = 131072`；若`num_tokens_per_train_step=262144`，则`gradient_accumulation_steps=2`（上述取值仅用于演示整除公式）。

### 为什么数值控制要和调用链一起看

把loss写成`sum / global_valid_tokens`之后，并行度与数值语义就绑定在一起了：collator在CP切分前先排除`IGNORE_INDEX`统计出每个microbatch的`num_valid_tokens`，`train_step`将其跨`"batch"`mesh（大小为`dp_replicate * dp_shard`，不含`cp`，见[`parallel_dims.py:212,250-251,274-275`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/parallel_dims.py#L212-L275)）求和得到全局有效token分母，同一step内PP的每个microbatch与GA的每次backward都共享这个分母。若FSDP再自动做一次梯度除法就会重复缩放，因此`apply_fsdp_to_decoder`结尾显式调用`disable_fsdp_gradient_division`把除数设为`1.0`（[`fsdp.py:79-94`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/fsdp.py#L79-L94)）。并行、精度与内存约束都会汇合到同一个training step的损失归一化与优化器更新边界，因此下文沿调用链合并展开。

## 二、一个真实配置：Llama3 405B的开关组合

源码里的`llama3_405b` recipe把多条机制同时打开，适合当走读样本（[`llama3/config_registry.py:364-413`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/models/llama3/config_registry.py#L364-L413)）：

```python
compile_config = CompileConfig(
    enable=True,
    enable_async_tensor_parallel=True,
)
model_spec = model_registry(
    "405B",
    seq_len=seq_len,
    converters=[
        Float8LinearConverter.Config(
            filter_fqns=["lm_head"],
            model_compile_enabled=(
                compile_config.enable and "model" in compile_config.components
            ),
        ),
    ],
)
return Trainer.Config(
    loss=ChunkedLossWrapper.Config(
        loss_fn=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model_spec)),
    ),
    ...
    parallelism=ParallelismConfig(tensor_parallel_degree=8),
    activation_checkpoint=FullAC.Config(),
    compile=compile_config,
)
```

这段配置把下文要拆解的五处机制串在一起：`Float8LinearConverter`在build前替换`Linear.Config`；TP=8在`parallelize_llama`里通过声明式sharding生效；`FullAC`在compile之前包裹每个Transformer block；`compile_config.enable_async_tensor_parallel`在`apply_compile`里设置Inductor开关；`ChunkedLossWrapper`把序列维切成多块算CE，避免`[T, V]` logits一次性占满显存。

## 三、模型并行化、异步TP、AC与compile

### 3.1 `parallelize_llama`的顺序

沿着上面的`llama3_405b`配置往下走，Llama 3的并行化函数代码最紧凑，适合作为整条执行链的阅读入口（[`llama3/parallelize.py:23-79`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/models/llama3/parallelize.py#L23-L79)）：

```python
model.parallelize(parallel_dims)
model_compile_enabled = (
    compile_config.enable and "model" in compile_config.components
)

if ac_config is not None:
    ac_config.build(dump_folder=dump_folder).apply(model)

# turn on per-TransformerBlock compile after AC wrapping and before FSDP
if model_compile_enabled:
    apply_compile(
        model,
        compile_config=compile_config,
        parallel_dims=parallel_dims,
    )
```

随后的`apply_fsdp_to_decoder`负责FSDP/HSDP、混合精度policy、CPU offload、reshard策略与symmetric memory（[`parallelize.py:63-77`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/models/llama3/parallelize.py#L63-L77)）。**顺序是TP/SP → AC → compile → FSDP**，每一步都在改写下一步看到的模块树：AC包裹后的block是compile的编译单元，compile就地修改block后再由FSDP包裹。把AC放到compile之后，图边界与重算边界都会变；把FSDP放到compile之前，编译器看到的参数布局和`fully_shard`的hook顺序也会不同。源码注释把"AC后、FSDP前"写得很明确，这几步的顺序不能随意交换。

### 3.2 声明式TP/SP：placement写进config

当前TP/SP由`model.parallelize(parallel_dims)`递归读取每个`Module.Config`上的`ShardingConfig`完成（[`protocols/module.py:249-294`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/protocols/module.py#L249-L294)）。共享的dense decoder规则在`decoder_sharding.py`，核心就是两组placement（[`decoder_sharding.py:138-166`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/models/common/decoder_sharding.py#L138-L166)）：

```python
def colwise_config() -> ShardingConfig:
    """ColwiseParallel: weight S(0), output S(-1)."""
    return ShardingConfig(
        state_shardings={
            "weight": dense_param_placement(tp=spmd.S(0)),
            "bias": dense_param_placement(tp=spmd.S(0)),
        },
        out_src_shardings=dense_activation_placement(tp=spmd.S(-1), cp=spmd.S(0)),
    )


def rowwise_config(*, output_sp: bool = False) -> ShardingConfig:
    """RowwiseParallel: weight S(1), bias I (no-op if bias absent)."""
    out_dst = (
        dense_sequence_parallel_placement()
        if output_sp
        else dense_activation_placement(tp=spmd.I, cp=spmd.S(0))
    )
    return ShardingConfig(
        state_shardings={
            "weight": dense_param_placement(tp=spmd.S(1)),
            "bias": dense_param_placement(tp=spmd.I),
        },
        out_src_shardings=dense_activation_placement(tp=spmd.P, cp=spmd.S(0)),
        out_dst_shardings=out_dst,
    )
```

`S(0)`/`S(1)`表示在TP轴上切weight的输出/输入维；rowwise的输出源是`Partial`（`P`），当`output_sp=True`时通过reduce-scatter变成sequence-sharded，否则all-reduce成replicated。`set_gqa_attention_sharding`把这一契约套到attention（QKV column-wise、`wo` row-wise），`set_dense_ffn_sharding`把`w1`/`w3`设为column-wise、`w2`设为row-wise（[`decoder_sharding.py:228-288`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/models/common/decoder_sharding.py#L228-L288)、[`decoder_sharding.py:319-352`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/models/common/decoder_sharding.py#L319-L352)）。根部的`tok_embeddings`、`norm`、`lm_head`由`set_decoder_sharding_config`处理（[`decoder_sharding.py:355-390`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/models/common/decoder_sharding.py#L355-L390)）。`lm_head`沿vocab维切分，logits也沿vocab维分片；这解释了为什么loss需要把"logits分片"当作一个独立边界，而不是假设所有rank都有完整logits。

**CP**挂在模型前处理侧：`Decoder.preprocess_inputs`在构建mask之后，若`cp_enabled`为真则调用当前inner attention owner的`cp_shard`（[`decoder.py:300-361`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/models/common/decoder.py#L300-L361)）：

```python
input_sharding = decoder_input_sharding()
if parallel_dims.cp_enabled:
    batch = self._cp_shard_inputs(
        batch, input_sharding, parallel_dims, parallelism
    )
batch = annotate_input_spmd_types(parallel_dims, batch, input_sharding)
```

`prepare_context_parallel_input`按输入声明的SPMD布局决定哪些张量沿哪个序列维切分，默认回退到`{"input": 0, "labels": 0, "positions": 0}`，attention mask只切Q轴（[`context_parallel/api.py:39-107`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/context_parallel/api.py#L39-L107)）。当前CP支持两条attention路径：`KVAllGatherCPFlexInnerAttention`（Q分片、K/V通过`spmd.redistribute` all-gather）与`UlyssesCPFlexInnerAttention`（把序列分片重分布成head分片，要求`n_heads`/`n_kv_heads`能被`tp * cp`整除、且load balancer必须为`None`）；`validate_context_parallel`会在`Trainer.Config.__post_init__`里检查每个attention是否匹配CP配置（[`config/validation.py:20-81`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/config/validation.py#L20-L81)）。

### 3.3 异步TP：一个必须依附于compile的Inductor开关

声明式TP/SP落定之后，异步TP并不在`ParallelismConfig`里独立生效，而是归属`CompileConfig`（[`configs.py:299-326`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/config/configs.py#L299-L326)）：

```python
@dataclass(kw_only=True, slots=True)
class CompileConfig:
    enable: bool = False
    enable_async_tensor_parallel: bool = False
    components: list[str] = field(default_factory=lambda: ["model", "loss"])
    backend: str = "inductor"

    def __post_init__(self) -> None:
        ...
        if self.enable_async_tensor_parallel and not (
            self.enable and "model" in self.components
        ):
            raise ValueError(
                "Async TP requires 'model' in --compile.components and "
                "--compile.enable"
            )
```

真正设置Inductor的入口在`apply_compile`开头，函数体完成三项检查与注册（[`compile.py:75-96`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/compile.py#L75-L96)）：

```python
def _maybe_enable_async_tp(
    compile_config: CompileConfig,
    tp_mesh: DeviceMesh | None,
) -> None:
    if not compile_config.enable_async_tensor_parallel or tp_mesh is None:
        return
    group_name = tp_mesh.get_group().group_name
    from torch.distributed._symmetric_memory import enable_symm_mem_for_group
    enable_symm_mem_for_group(group_name)
    torch._inductor.config._micro_pipeline_tp = True
    logger.info("Async TP is enabled")
```

（上面省略了原代码中的`TODO`注释与warnings包装，完整片段见链接。）这段代码确立了三层约束：第一，关闭开关或无TP mesh时立即返回；第二，config解析阶段已经对"启用async TP但未开启model compile"fail-closed，运行时再用`tp_mesh is None`兜底；第三，该调用用`tp_mesh`取group name并注册symmetric memory，随后写入私有选项`torch._inductor.config._micro_pipeline_tp = True`，其中显式注册对应PyTorch issue #193027的TODO，待上游自动注册后可移除。

`apply_compile`自己还做三件事：设置Dynamo的`capture_scalar_outputs`（支持token-choice MoE dispatch的数据依赖shape）和`skip_fwd_side_effects_in_bwd_under_checkpoint`（接受AC重算时eager与compile的Python副作用差异）；按`model.layers.named_children()`对每个Transformer block调`transformer_block.compile(backend=backend, fullgraph=True)`；对使用`FlexInnerAttention`的模型处理non-inductor backend：如果backend是`aot_eager`，用`regional_inductor`把flex region单独扫进Inductor，其他非inductor backend直接`ValueError`（[`compile.py:39-72`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/compile.py#L39-L72)、[`compile.py:99-135`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/compile.py#L99-L135)）。loss不走模型编译，而是在`BaseLoss._maybe_compile`里独立判断`"loss" in compile_config.components`（[`components/loss.py:233-240`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/loss.py#L233-L240)）。所以"`compile.enable=True`"不等于"模型和loss都编译"，还要看`components`。

对应单元测试`test_apply_compile_configures_async_tp`用mock断言`enable_symm_mem_for_group("tp_group")`与`_micro_pipeline_tp`的设置（[`test_compile_moe.py:64-91`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/tests/unit_tests/gpu/test_compile_moe.py#L64-L91)）；多卡通信与GEMM是否真实重叠需以GPU compiled trace和稳态profile确认。

### 3.4 激活重算：Full、Selective、Memory Budget与Region

compile之所以排在AC之后，是因为每个Transformer block的编译边界直接取决于AC的包裹方式。AC的公共基类`ActivationCheckpointing`在应用前先关闭Dynamo LRU cache（规避SAC + PP + Flex在第二个microbatch触发动态shape重编译时的symint不匹配），然后对`model.layers.named_children()`的每个block调`_wrap_block`，并注册回`layers`（[`activation_checkpoint.py:100-166`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/activation_checkpoint.py#L100-L166)）。默认策略是`SelectiveAC.Config`（[`trainer.py:113-115`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L113-L115)），`ActivationCheckpointingConfig`用tyro subcommand暴露`selective`、`region`、`full`、`memory-budget`、`none`（[`activation_checkpoint.py:416-425`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/activation_checkpoint.py#L416-L425)）。

| 策略 | 粒度 | 保存/重算规则 | 额外前提 | 源码位置 |
| --- | --- | --- | --- | --- |
| `FullAC` | 整个Transformer block | `ptd_checkpoint_wrapper`包住block，backward重跑整个block；`preserve_rng_state`默认True | 无 | [`activation_checkpoint.py:169-185`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/activation_checkpoint.py#L169-L185) |
| `SelectiveAC` | 每个block内按op | 计算/通信op默认`MUST_SAVE`；每第二个mm/linear返回`PREFER_RECOMPUTE`；指定fqn对应权重形状的mm强制重算；CUDA→CPU `_to_copy`强制保存 | 无（但SPMD typechecking + PP或Flex+SPMD有额外门禁） | [`activation_checkpoint.py:188-294`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/activation_checkpoint.py#L188-L294) |
| `MemoryBudgetAC` | 不逐block包wrapper | 设置`torch._functorch.config.activation_memory_budget`，由编译器的partitioner做重算/显存取舍 | 必须启用model compile | [`activation_checkpoint.py:373-413`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/activation_checkpoint.py#L373-L413) |
| `RegionAC` | block内声明的region | 由`torch_remat`保留声明的region，其余重算 | 需模型声明region；不支持`preserve_rng_state=True`/debug | [`activation_checkpoint.py:297-370`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/activation_checkpoint.py#L297-L370) |

Selective的核心在block内的policy（[`activation_checkpoint.py:250-294`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/activation_checkpoint.py#L250-L294)）：

```python
if func in mm_ops:
    weight_shape = args[1].shape
    if func == torch.ops.aten.linear.default:
        weight_shape = torch.Size((weight_shape[1], weight_shape[0]))
    if weight_shape in mm_recompute_shapes:
        return CheckpointPolicy.PREFER_RECOMPUTE
    meta[mm_count_key] += 1

# Save all compute/comm ops, except every second mm/linear.
if func in save_ops:
    if func in mm_ops and meta[mm_count_key] % 2 == 0:
        return CheckpointPolicy.PREFER_RECOMPUTE
    return CheckpointPolicy.MUST_SAVE
return CheckpointPolicy.PREFER_RECOMPUTE
```

`save_ops`默认集合包含SDPA/Flex、`linear`/`mm`、`max`、`topk`、Inductor compiled code、reduce-scatter/all-to-all以及可选的DeepEP/HybridEP dispatch/combine（[`activation_checkpoint.py:33-97`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/activation_checkpoint.py#L33-L97)）。`topk`被保存是为了MoE expert assignment在forward与重算之间稳定；`max`被保存与低精度量化scale有关；通信op被保存是避免重算时重复通信。`force_recompute_mm_shapes_by_fqns`默认关注`moe.router.gate`，初始化时按fqn提取权重形状，运行期仅按形状匹配（`weight_shape in mm_recompute_shapes`），源码注释也提醒任何同形状的mm都会被强制重算（[`activation_checkpoint.py:199-210`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/activation_checkpoint.py#L199-L210)）。

`MemoryBudgetAC`只做配置设置，不装wrapper（[`activation_checkpoint.py:402-413`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/activation_checkpoint.py#L402-L413)）：`torch._functorch.config.activation_memory_budget = config.memory_budget`，可选把Pareto图写到`{dump_folder}/memory_budget_pareto`。因此它和`FullAC`/`SelectiveAC`处于不同抽象层：前两者决定哪些forward被重算，后者把重算策略交给compiler partitioner。`Trainer.Config.__post_init__`对`MemoryBudgetAC`缺少model compile的组合直接报错，对SPMD typechecking + PP、SPMD typechecking + Flex + Selective也直接报错（[`trainer.py:143-174`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L143-L174)）。

## 四、PP与DCP

### 4.1 PP：先切stage，再逐chunk并行化

当`pp_enabled`为真时，第3节的`parallelize_fn`不再直接作用于整模型，而是由`pipeline_llm`先切分stage再逐chunk调用。`pipeline_llm`的骨架是"元数据 → 模块列表 → 切chunk → 每chunk跑`parallelize_fn` → 建schedule"（[`pipeline_parallel.py:65-141`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/pipeline_parallel.py#L65-L141)）：

```python
for i, m in enumerate(model_parts):
    m = parallelize_fn(
        m,
        parallel_dims=parallel_dims,
        training=training,
        parallelism=parallelism,
        compile_config=compile_config,
        ac_config=ac_config,
        dump_folder=dump_folder,
    )
    model_parts[i] = m
    # NOTE: this is to update the model in the stage
    #       in case the model is modified e.g. by torch.compile
    stages[i].submod = m

pp_schedule = _build_pipeline_schedule(
    parallelism=parallelism,
    num_microbatches=parallelism.num_pp_microbatches,
    stages=stages,
    loss_fn=loss_fn,
)
```

`model_parts[i]`的替换与`stages[i].submod = m`是PP和compile交互的关键证据：compile是就地修改，`PipelineStage`必须拿到改过的module，否则仍持有旧对象。stage的模块名列表若用户没显式给出，由`_generate_llm_fqn_per_model_part`自动生成：单stage返回`tok_embeddings + 所有layers + norm + lm_head`；多stage把`tok_embeddings`按`input_weight`、`norm+lm_head`按`output_weight`计入有效层数，再均匀分配，并校验stage数不超过有效层数（[`pipeline_parallel.py:357-467`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/pipeline_parallel.py#L357-L467)）。

`_get_pp_rank_to_stage_indices_mapping`根据schedule类型决定rank到stage的映射：普通looped schedule用`rank + s * pp_degree`，`ScheduleZBVZeroBubble`/`ScheduleDualPipeV`用V-style配对，且要求每个rank恰好2个stage（[`pipeline_parallel.py:532-569`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/pipeline_parallel.py#L532-L569)）。`_pipeline_module_split`对每个stage调用`_split_module`复制并删除不属于该stage的child，再创建`PipelineStage`（[`pipeline_parallel.py:572-640`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/pipeline_parallel.py#L572-L640)）。这要求模型的`forward`、初始化和helper能在被删掉部分层的模块上工作，也是模型接入PP时最常见的约束。

调度器一侧，`_build_pipeline_schedule`先校验`pipeline_parallel_schedule_csv`或从registry取concrete schedule；若schedule是抽象基类`PipelineScheduleSingle`则报错；若`num_microbatches < num_total_stages`只发warning；随后用`_scalar_loss_fn`把TorchTitan的`(loss, aux)`解包成schedule期望的scalar，并传`scale_grads=False`（[`pipeline_parallel.py:267-354`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/pipeline_parallel.py#L267-L354)）。对应地，`num_pp_microbatches <= 0`在`Trainer.Config.__post_init__`报错，stage数量在`_get_pipeline_metadata`校验（[`pipeline_parallel.py:194-264`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/pipeline_parallel.py#L194-L264)）；调度器不做`/n_microbatches`缩放，统一以`scale_grads=False`交由loss按全局有效token归一化。

训练循环里，PP路径在`_pp_forward_backward_body`中把一次GA group的microbatch列表交给`pp_schedule.step`（[`trainer.py:844-870`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L844-L870)）：

```python
loss_kwargs = {"global_valid_tokens": global_valid_tokens}
with self.train_context():
    losses = [] if self.pp_has_last_stage else None
    self.pp_schedule.step(
        arg_mbs=arg_mbs,
        kwarg_mbs=kwarg_mbs,
        target_mbs=target_mbs,
        losses=losses,
        loss_kwargs=loss_kwargs,
        return_outputs=False,
    )
```

第一stage收到`arg_mbs`，最后stage收到`target_mbs`和`losses`，`global_valid_tokens`通过`loss_kwargs`传给每个microbatch的loss；最后stage把收集到的losses detach后求和返回，非最后stage返回预先分配的sentinel（[`trainer.py:850-870`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L850-L870)）。PP的microbatch把一次forward/backward拆开执行，**不改变**全局token分母。下图把PP的1F1B微批流水线、双GA周期与第3.3节异步TP的计算/通信流重叠放在同一视角下对照：

<div align="center">
  <img src="./pics/pp-async-tp-timeline.svg" alt="1F1B流水线时间线与Token预算公式，以及单Transformer Block内Eager TP与Compiled Async TP计算通信流重叠示意" width="100%">
</div>

### 4.2 DCP：按rank保存可恢复状态，HF另走adapter

PP按stage切分模型后，状态持久化也要处理跨chunk参数命名、AC前缀剥离和异步staging同步点。checkpoint入口是`CheckpointManager`（[`checkpointer/dcp.py:88-232`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/checkpointer/dcp.py#L88-L232)），配置里`async_mode`支持`disabled`、`async`、`async_with_pinned_mem`；后两者会创建一个Gloo子组和背景future，固定内存模式还会在首次保存时延迟创建`DefaultStager`（配置在[`dcp.py:134-148`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/checkpointer/dcp.py#L134-L148)，延迟创建在[`dcp.py:448-458`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/checkpointer/dcp.py#L448-L458)）。保存时先`maybe_wait_for_saving()`等上一次异步保存、清理旧checkpoint，再按模式分派；最后一步走`_save_last_step`，可在`last_save_model_only`下只存模型、按`export_dtype`转换，并用`to_hf`走HF格式，且开启`last_save_in_hf`时源码直接断言`last_save_model_only`必须为`True`（[`dcp.py:404-510`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/checkpointer/dcp.py#L404-L510)、[`dcp.py:597-644`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/checkpointer/dcp.py#L597-L644)）。

`dcp_save`是格式转换与存储模式的分叉点（[`dcp.py:286-346`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/checkpointer/dcp.py#L286-L346)）：

```python
if to_hf:
    assert self.sd_adapter is not None, "sd_adapter is required for to_hf=True"
    state_dict = self.sd_adapter.to_hf(state_dict)
    fqn_to_index_mapping = self.sd_adapter.fqn_to_index_mapping
    save_path = (
        os.path.join(checkpoint_id, "sharded")
        if fqn_to_index_mapping
        else checkpoint_id
    )
    storage_writer = HuggingFaceStorageWriter(
        path=save_path,
        save_distributed=True,
        fqn_to_index_mapping=fqn_to_index_mapping,
        enable_consolidation=not fqn_to_index_mapping,
    )
...
if async_mode == AsyncMode.ASYNC:
    ret = dcp.async_save(...)
elif async_mode == AsyncMode.ASYNC_WITH_PINNED_MEM:
    ret = dcp.async_save(..., async_checkpointer_type=AsyncCheckpointerType.PROCESS, async_stager=self.stager)
else:
    ret = dcp.save(...)
```

HF输出这里有三层：`sd_adapter.to_hf`先把native FQN/shape转成HF名字与布局；`HuggingFaceStorageWriter`负责safetensors写入；如果存在`fqn_to_index_mapping`（来源于HF的`model.safetensors.index.json`），先写到`sharded/`子目录，再用`consolidate_safetensors_files_on_every_rank`合并成目标分片，否则让writer内部consolidation（[`dcp.py:340-346`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/checkpointer/dcp.py#L340-L346)）。`fqn_to_index_mapping`的来源与读取在`StateDictAdapter`（[`state_dict_adapter.py:80-112`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/protocols/state_dict_adapter.py#L80-L112)）；Llama3的adapter还会对Q/K权重做HF的permute，并在weight tying时从`lm_head.weight`的导出中移除对应key（[`llama3/state_dict_adapter.py:69-111`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/models/llama3/state_dict_adapter.py#L69-L111)）。

加载方向则反过来（[`dcp.py:353-402`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/checkpointer/dcp.py#L353-L402)）：

```python
state_dict = self._flattened_model_states_sd(states)

if from_hf:
    assert self.sd_adapter is not None, ...
    hf_state_dict = self.sd_adapter.to_hf(state_dict)
    hf_storage_reader = self.sd_adapter.get_hf_storage_reader(
        checkpoint_id, from_quantized
    )
    dcp.load(hf_state_dict, storage_reader=hf_storage_reader)
    state_dict = self.sd_adapter.from_hf(hf_state_dict)
    states[MODEL].load_state_dict(state_dict)
else:
    dcp.load(state_dict, checkpoint_id=checkpoint_id)
    if MODEL in states:
        states[MODEL].load_state_dict(state_dict)
```

这里`_flattened_model_states_sd`把`ModelWrapper`的state dict展开到顶层，其余optimizer/lr_scheduler/trainer state留在原处；native路径直接`dcp.load`，之后显式`load_state_dict`是因为model state已被展平，需要还原到模块对象（源码注释里有一个`TODO: Since we flatten the model states...`）。HF路径则先`to_hf`得到HF名字的state dict占位，再用`get_hf_storage_reader`读safetensors，最后`from_hf`还原native keys并加载。`from_quantized`会进入adapter的专用reader，与普通HF load路径不同。`initial_load_in_hf`/`initial_load_in_hf_quantized`在`BaseCheckpointManager.load`中检查"只能是model-only"与"quantized必须from_hf"，并在没有checkpoint时回退到`sd_adapter.hf_assets_path`（[`checkpointer/base.py:230-318`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/checkpointer/base.py#L230-L318)）。

`ModelWrapper`有两个和异步保存相关的实现细节（[`checkpointer/base.py:93-151`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/checkpointer/base.py#L93-L151)）：构造函数先缓存一份state dict；每次`state_dict()`重算并比较storage，若hook产生了新张量就原地`copy_`进缓存，保证异步staging看到的storage稳定；`load_state_dict`用`strict=False`，因为传入的是混合了optimizer等非模型键的扁平字典。**这解释了为什么"异步保存"仍可能在训练里产生同步点**：`_save`开头会等上一次异步保存完成，`train_step`在optimizer step前还会调`checkpointer.maybe_wait_for_staging()`（[`trainer.py:1007`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L1007)）。

optimizer state的flattening是另一处和PP紧耦合的设计。不同PP chunk的optimizer都用从0开始的integer param index，直接保存会冲突；当前实现把optimizer state dict的key换成完整FQN（`state.{fqn}.{state_name}`），扁平字典由`torchtitan/components/optimizer/utils.py`生成，`OptimizersContainer.state_dict/load_state_dict`负责调用；`init_optim_state`会先用零梯度、零lr的一步把懒初始化的Adam state物化出来，再恢复lr并清零step（[`optimizer/utils.py:29-120`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/optimizer/utils.py#L29-L120)、[`optimizer/optimizer.py:294-323`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/optimizer/optimizer.py#L294-L323)）。`checkpointer/utils.py`只保留`canonical_fqn`（去掉AC wrapper产生的`_checkpoint_wrapped_module`段），在构建optimizer时用于参数命名（[`checkpointer/utils.py:19-26`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/checkpointer/utils.py#L19-L26)、[`optimizer/optimizer.py:189-200`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/optimizer/optimizer.py#L189-L200)）。下图汇总了第3.4节AC策略、第5.2节`ChunkedLossWrapper`以及本节DCP三层物理存储的内存布局：

<div align="center">
  <img src="./pics/ac-dcp-memory-layout.svg" alt="Activation Checkpointing四种策略的HBM保留与重算对比、ChunkedLossWrapper峰值张量对比以及DCP从GPU HBM经Host Pinned到Disk的物理层级图" width="100%">
</div>

## 五、数值控制

### 5.1 Float8/MXFP8：build前的config converter

前面几节追踪了模型build之后的并行、编译与持久化链路，而量化则更早介入，在`model_registry()`阶段就通过`ModelConfigConverter`改写配置树（[`protocols/model.py:15-29`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/protocols/model.py#L15-L29)、[`llama3/__init__.py:387-420`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/models/llama3/__init__.py#L387-L420)）。`validate_converter_order`要求量化converter出现在LoRA converter之前，否则后面会匹配不到原始`Linear.Config`（[`models/utils.py:27-46`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/models/utils.py#L27-L46)）。`QuantizationConverter.Config.model_compile_enabled`只是构造converter时的提示，不会自动打开compile（[`quantization/__init__.py:21-32`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/quantization/__init__.py#L21-L32)）。

`Float8LinearConverter`的门禁与替换逻辑（[`float8.py:53-178`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/quantization/float8.py#L53-L178)）：

```python
if (
    has_cuda_capability(8, 9)
    or has_rocm_capability(9, 4)
    or (cfg.emulate and not cfg.model_compile_enabled)
):
    pass
else:
    raise ValueError(
        "Failed to swap to Float8Linear because float8 is only supported on "
        "NVIDIA SM89 or later, or AMD gfx942 (MI300) or later. ..."
    )
...
self.torchao_config = TorchAOFloat8LinearConfig.from_recipe_name(cfg.recipe_name)
if cfg.emulate:
    self.torchao_config = TorchAOFloat8LinearConfig(emulate=True)
if cfg.recipe_name == "rowwise":
    torch._inductor.config.emulate_precision_casts = True
```

当前recipe只有`rowwise`（默认）和`rowwise_with_gw_hp`；`filter_fqns`可以排除指定层，`emulate=True`只用于测试且不兼容compile。`convert()`遍历`Linear.Config`，对未被排除的节点创建`Float8Linear.Config`，保留`in_features/out_features/bias/param_init`，把torchao的`Float8LinearConfig`存进`_torchao_config`；遇到`RouterGateLinear.Config`直接报错，要求用`filter_fqns`排除（[`float8.py:151-178`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/quantization/float8.py#L151-L178)）。MoE的`Float8GroupedExpertsConverter`走另一条路：对每个`GroupedExperts.Config`调用`swap_token_dispatcher(parent, PAD_MULTIPLE=16)`对齐expert token group，再动态创建`Float8GroupedExperts`子类，并用torchao的`Float8TrainingOpConfig`做grouped GEMM量化（[`float8.py:224-274`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/quantization/float8.py#L224-L274)）。

MXFP8已拆成`quantization/mxfp8/` package（`converter.py`、`linear.py`、`tensor.py`），并复用同一套converter协议（[`mxfp8/converter.py:58-174`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/quantization/mxfp8/converter.py#L58-L174)）。`MXFP8LinearConverter`的硬件门禁是NVIDIA SM100+，其`fqns`与Float8的`filter_fqns`相反，采用白名单选择待转换的`Linear.Config`（为空时转换全部），且遇到`RouterGateLinear.Config`同样报错；`linears_saving_inputs_for_backward_in_mxfp8`默认为空，未命中时反向输入以`"bf16"`保存，命中子串的层才切换为`"mxfp8"`。`MXFP8GroupedExpertsConverter`默认recipe为`mxfp8_rceil`、`pad_multiple`默认为`32`（docstring特别注明`sm_100`上的CuTeDSL量化kernel要求`128`的倍数，见[`mxfp8/converter.py:236-292`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/quantization/mxfp8/converter.py#L236-L292)），同样替换token dispatcher并动态创建`MXFP8GroupedExperts`，再调用torchao MXFP8 training op。两个GroupedExperts converter都会在未开compile时给出性能告警，`model_compile_enabled`不会替用户打开compile。

| 项目 | Float8 | MXFP8 |
| --- | --- | --- |
| 硬件门禁 | NVIDIA SM89+或AMD gfx942+ | NVIDIA SM100+ |
| Linear替换与选择器 | `Float8LinearConverter`，`filter_fqns`排除 | `MXFP8LinearConverter`，`fqns`白名单选择（空列表全选） |
| Linear配置与recipe | `rowwise`（默认）、`rowwise_with_gw_hp` | 无recipe字段；`linears_saving_inputs_for_backward_in_mxfp8`默认以`"bf16"`存反向输入 |
| MoE GroupedExperts | `Float8GroupedExpertsConverter`，token组16对齐 | `MXFP8GroupedExpertsConverter`，`mxfp8_rceil`，`pad_multiple`默认32（`sm_100` CuTeDSL要求128的倍数） |
| 与compile的关系 | 高性能路径依赖compile；`emulate=True`不可与compile同用 | 高性能路径依赖compile；未开compile告警 |
| 权重/通信含义 | 改变Linear/GroupedGEMM的算子与权重表示 | 同左；TP/FSDP通信仍按高精度collective contract |

量化能力在TorchTitan中按converter类型组织，后续扩展（如仓库中已有的`NVFP4LinearConverter`，见[`quantization/__init__.py:34-56`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/quantization/__init__.py#L34-L56)）沿用同一协议。

### 5.2 梯度累积与loss分母

当前`train_step`的顺序是：`zero_grad` → 预取`GA × num_pp_microbatches`个batch → 统计并跨`"batch"` mesh求全局有效token → 对每个GA group调`forward_backward_step` → 梯度裁剪 → 有限性检查 → `maybe_wait_for_staging` → `optimizer.step`/`scheduler.step`（[`trainer.py:872-1009`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L872-L1009)）。关键片段如下（[`trainer.py:884-912`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L884-L912)）：

```python
for _ in range(self.gradient_accumulation_steps):
    microbatches = []
    for _ in range(self.num_pp_microbatches):
        with sl.log_trace_span("fetching_batch"):
            input_dict = next(data_iterator)
        local_valid_tokens += input_dict.pop("num_valid_tokens")
        microbatches.append(input_dict)
    microbatch_groups.append(microbatches)
...
local_valid_tokens_tensor = torch.tensor(local_valid_tokens, dtype=torch.int64, device=self.device)
if parallel_dims.dp_enabled:
    dp_mesh = parallel_dims.get_mesh("batch")
    global_valid_tokens = dist_utils.dist_sum_tensor(local_valid_tokens_tensor, dp_mesh)
else:
    global_valid_tokens = local_valid_tokens_tensor
AuxLoss.set_step_denominator(global_valid_tokens)
```

token计数在数据管线的collator阶段完成：collator拼batch时写入`int((labels != IGNORE_INDEX).sum())`（[`components/data/collators.py:113-119`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/data/collators.py#L113-L119)）。因为CP切分由`Decoder.preprocess_inputs`在`forward_backward_step`内部执行，所以`num_valid_tokens`是CP切分前的有效token数，并在不含`cp`维的`"batch"` mesh（`dp_replicate * dp_shard`）上求和得到`global_valid_tokens`；而`self.ntokens_seen`则在CP切分后按`labels.numel()`（包含`IGNORE_INDEX`的槽位总数）累加，并在含`cp`维的`"loss"` mesh（`dp_replicate * dp_shard * cp`）上求和用于吞吐日志（[`trainer.py:781-783`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L781-L783)、[`trainer.py:810-812`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L810-L812)、[`trainer.py:1035-1044`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L1035-L1044)），两条计数口径不同，不可混用。

loss侧，`CrossEntropyLoss`用sum reduction，再用同一个`global_valid_tokens`做除法（[`components/loss.py:278-297`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/loss.py#L278-L297)）：

```python
loss = self.fn(pred, labels, global_vocab_size=self.global_vocab_size)
...
if global_valid_tokens is not None:
    loss = loss / global_valid_tokens
return loss, {}
```

因此一次GA内所有backward的梯度相加，等于"本step全部有效token的loss sum / 本step全局有效token数"；这比固定`/GA_steps`更适合不同batch的`IGNORE_INDEX`数量不同的情况。日志侧的global average loss也是按token sum计算的：`accumulated_loss`已经是"local loss sum / global_valid_tokens"，所以`global_avg_loss = sum(accumulated_loss)`就是"全局loss sum / 全局valid tokens"，而`global_max_loss`用`local_avg_loss = accumulated_loss * global_valid_tokens / local_valid_tokens`再取max（[`trainer.py:1020-1047`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L1020-L1047)）。其中`accumulated_loss`只在`should_log`为真时累加；`loss_is_finite`则每个GA group都检查，并在clip后跨loss mesh与PP mesh做MIN all-reduce，最后用`torch._assert_async`在optimizer step前拦住非有限值（[`trainer.py:960-1006`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/trainer.py#L960-L1006)）。

`ChunkedLossWrapper`是另一条数值与显存协同路径（峰值张量账见第4.2节图3）：模型forward时设`_skip_lm_head=True`产出hidden states，wrapper把hidden states与labels沿序列维分块，循环内临时禁用`lm_head`的FSDP reshard避免重复all-gather，逐块执行`lm_head + loss_fn(..., global_valid_tokens)`，再用`GradAccumulator`合并hidden-state梯度并只对decoder做一次backward（[`components/loss.py:414-456`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/loss.py#L414-L456)）。它与GA、PP microbatch、CP处于四个不同层次：GA把一个step的token预算拆成多次前反向迭代；PP把单次GA group拆成多个pipeline microbatch；CP把序列切分到多个CP rank；chunked loss在计算loss时把hidden states与labels沿序列维分块。四者可以同时启用，必须沿调用链分别计数。

### 5.3 optimizer-in-backward：当前没有接入，替代路径是什么

沿`train_step`往后看，在源码中检索`OptimizersInBackward`、`optimizer_in_backward`、`early_step_in_backward`、`register_post_accumulate_grad_hook`，核心训练路径里没有任何实现。训练语义明确是"所有GA backward完成后统一clip、`optimizer.step`、`scheduler.step`"。仓库里仅`docs/bf16_optimizer_states.md`、`.claude/agents/`与`.codex/skills/`下的说明文档还留有`OptimizersInBackwardContainer`字样（例如[`docs/bf16_optimizer_states.md:53`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/docs/bf16_optimizer_states.md#L53)），这些上游文档落后于源码树，并非当前可用API。

当前实际落地的显存优化替代路径有五类：

1. **optimizer实现与bf16 state**：`OptimizersContainer.Config.implementation`支持`for-loop`、`foreach`、`fused`、`fused_opt_states_bf16`；最后一种通过step pre-hook预先创建bf16的`exp_avg`/`exp_avg_sq`，让fused CUDA kernel走混合精度路径，并在load post-hook里恢复bf16（[`optimizer/optimizer.py:100-135`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/optimizer/optimizer.py#L100-L135)、[`optimizer/optimizer.py:330-382`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/optimizer/optimizer.py#L330-L382)）。它改变state的dtype和kernel，不改变step时机。
2. **MoE load-balancing pre-hook**：`register_moe_load_balancing_hook`在optimizer step前收集各MoE层的`tokens_per_expert_E`、跨rank聚合、更新`expert_bias_E`并清零计数；full AC下还有`/2`修正双计数的workaround（[`optimizer/optimizer.py:413-526`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/components/optimizer/optimizer.py#L413-L526)）。这是step前的模型状态更新，不是per-parameter optimizer step。
3. **FlexShard/DistMuon**：`distributed/flex_shard`让optimizer compute使用与持久DTensor存储不同的布局，计划packed storage→compute的重分布并重叠通信；Kimi系列recipe是首个接入点（[`flex_shard/README.md:1-66`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/flex_shard/README.md#L1-L66)）。它优化的是optimizer的布局与通信，而非把step提前到backward中。
4. **AC与chunked loss**：前者用重算换激活显存，后者用分块CE换`[T, V]` logits显存；两者都不改变参数更新边界。
5. **CPU offload / FSDP reshard**：`CPUOffloadPolicy`与`fsdp_reshard_after_forward`调整参数驻留与all-gather频率；`default`在PP下不reshard，避免每个microbatch重复all-gather（[`fsdp.py:106-130`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/fsdp.py#L106-L130)）。

为什么optimizer-in-backward不能直接接入当前循环？因为它会与四项现有契约冲突：gradient accumulation需要同一组参数梯度跨多个backward累加；全局token normalization的分母是整组GA的全局有效token数；gradient clipping要在所有参数和并行维度聚合后执行；PP/FSDP/EP的通信与optimizer state需要一个统一step边界。若按parameter完成即step，就必须重新设计accumulation、clip、FSDP sync与scheduler的等价语义，否则训练目标本身就会改变。

### 5.4 混合精度：dtype拆成三层

当前mixed precision由三个独立字段控制：`training.dtype`决定模型build时的默认dtype；`training.mixed_precision_param`是FSDP2 `MixedPrecisionPolicy.param_dtype`；`training.mixed_precision_reduce`是FSDP reduction的dtype（[`configs.py:89-108`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/config/configs.py#L89-L108)）。`apply_fsdp_to_decoder`构造policy并把`cast_forward_inputs=False`（[`fsdp.py:227-240`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/fsdp.py#L227-L240)）：

```python
mp_policy = MixedPrecisionPolicy(
    param_dtype=param_dtype,
    reduce_dtype=reduce_dtype,
    cast_forward_inputs=False,
)
```

`cast_forward_inputs=False`意味着FSDP不会在每个模块入口无条件把输入cast到param dtype；模块自己的dtype contract（例如某些attention kernel会把q/k/v转bf16）仍可能改变局部计算类型。FSDP degree为1时helper仍然执行，`resolve_fsdp_mesh`保留`dp_shard`轴以便`fully_shard`安装mixed precision policy（[`fsdp.py:32-59`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/fsdp.py#L32-L59)）；所以"FSDP disabled"不等于"没有mixed precision policy"。`enable_fsdp_symm_mem`是独立开关，在`apply_fsdp_to_decoder`末尾对每个FSDP module依次调用`set_force_sum_reduction_for_comms(True)`与`set_symm_mem_for_comm()`（[`fsdp.py:96-103`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/fsdp.py#L96-L103)、[`fsdp.py:374-375`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/fsdp.py#L374-L375)）；它与async TP在compile里为TP组注册symmetric memory属于两条独立路径，只是共用symmetric memory底层能力。

## 六、把顺序串起来

把前文的机制按配置构建到一次训练step的时间线排开，可以得到下面这张总表（完整阶段流向见第一节图1）：

| 阶段 | 发生位置 | 机制 | 对数值/状态的影响 |
| --- | --- | --- | --- |
| 配置与converter | `model_registry()` + `ConfigManager.parse_args` + `Trainer.Config.__post_init__` | `validate_converter_order`、Float8/MXFP8 converter先替换`Linear.Config`/`GroupedExperts.Config`；`__post_init__`校验compile components、async TP依赖、PP/SPMD/AC组合与CP attention匹配 | 确定量化算子；非法组合fail-closed；校验`num_pp_microbatches > 0` |
| 模型配置补全 | `Trainer.__init__` | `model_config.update_from_config(config=config)`写入`sharding_config`；可选`apply_overrides`并重新校验 | 决定后续TP/SP的声明式placement |
| 模型build | meta device | `model_config.build()`，`verify_module_protocol()` | 骨架参数尚未物化；AC/compile/FSDP都在实体化之前配置 |
| 并行化 | PP：`pipeline_llm`逐chunk；非PP：`parallelize_fn` | `model.parallelize`（TP/SP）→ AC → compile（含async TP）→ FSDP/HSDP | 决定参数分片、重算边界、编译图与混合精度policy |
| 权重初始化 | 各model chunk `to_empty` + `init_weights` | PP先切stage再初始化 | 初始化只发生一次；optimizer在并行化之后构建并剥离AC前缀 |
| step前 | `train_step` | `zero_grad`、预取GA×PP microbatch、从collator取出CP切分前`num_valid_tokens`并跨`"batch"` mesh求和 | 确定本step全局有效token分母 |
| forward/backward | `forward_backward_step` / PP schedule | `Decoder.preprocess_inputs`做CP切分；loss sum / `global_valid_tokens` → backward；PP传`loss_kwargs`且`scale_grads=False`；AC重算 | 梯度按全局有效token归一化；PP microbatch与GA共享分母 |
| step边界 | `train_step` | clip（带PP/EP mesh）、跨loss+PP mesh的finite check、`maybe_wait_for_staging`、`optimizer.step`、`scheduler.step` | 所有GA backward后统一更新；异步checkpoint staging可能在step前等待 |
| checkpoint | `CheckpointManager.save/load` | DCP同步/异步；HF adapter转换（强制model-only）；optimizer FQN flattening | 每rank保存自己的分片；HF输出走adapter + safetensors |

回顾第一节图1里的几个关键边界，最容易颠倒的有四处：第一，量化converter在`model_registry()`阶段就改写了配置树，早于`Trainer.__init__`中的`update_from_config`；第二，AC包裹在`apply_compile`之前，async TP的flag在compile入口设置；第三，FSDP在compile之后，包裹的是已经完成AC与compile的模块；第四，PP开关在`parallelize_fn`之前，先切分stage再让每个chunk走同一套四步pass并写回`stages[i].submod`。

本文分析全部基于TorchTitan源码静态走读与配置约束核验，未在多GPU集群上执行端到端训练、FP8/MXFP8实测或吞吐/显存benchmark，文中出现的token预算、GA与chunked logits数值均为公式算术示例。

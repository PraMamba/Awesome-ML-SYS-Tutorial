# 自研kernel的接入契约：ForgeTrain的配置选择、张量ABI与训练流水线

读[《数据的布局与记号》](../data_layout.md)时，我把注意力都放在tile、bank conflict和shape-stride这些片上细节上；读完之后才意识到，一个kernel在benchmark里跑得快，和它在训练里真的被用上且不破坏梯度、通信与图捕获，中间还隔着一整套接入契约。ForgeTrain正好是研究这套契约的好样本：它是一个由agent loop产出的训练框架monorepo，里面并排放着MiniCPM4-0.5B与MiniCPM4-8B两套导出训练引擎，自带CuTeDSL GEMM、Triton融合算子和一套SM90a FlashAttention DSL。README把它们统称为"自研算子"，但我更想知道的是：**这些算子怎么从"一个能跑的kernel"变成训练pipeline里某个callsite的默认实现，又必须守住哪些契约，才能让通信层和优化器继续按原来的方式工作**。

GPU数据布局与片上访问原理见[《数据的布局与记号》](../data_layout.md)，MoE框架的算子分析见[pith-train走读](../../torch/pith-train/readme.md)。本文沿ForgeTrain的接入链展开：配置开关、op registry、wrapper fallback、前向保存的状态、反向梯度写到哪里，以及通信层与优化器怎样消费这些梯度。

路线图：

1. 将"kernel接入"拆成选择、ABI、生命周期三层，说明它们为什么比kernel本体更容易成为瓶颈。
2. 剖析ForgeTrain的两套引擎：0.5B与8B为何独立导出，以及模型几何与并行拓扑如何重塑接入面。
3. 沿0.5B与8B源码逐层拆解GEMM、Triton融合算子与FlashAttention DSL接入forward/backward的契约。
4. 梳理通信、优化器、CUDA Graph与checkpoint的配合边界，并列出源码核验结果与文档分岔对照表。

先交代读这份仓库时最容易踩坑的结构事实：根目录的`pyproject.toml`只保存monorepo元数据，两个`exports/train_engine_*`各自声明同名分发包`training-engine-tensor`（Python导入包名均为`training_engine_tensor`），且锁定的CUTLASS DSL版本不同，0.5B锁定`nvidia-cutlass-dsl==4.4.2`，8B锁定`nvidia-cutlass-dsl==4.5.0`（[`README_zh.md#L114-L132`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/README_zh.md#L114-L132)、[`pyproject.toml#L1-L18`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/pyproject.toml#L1-L18)、[`exports/train_engine_0.5B/pyproject.toml#L5-L15`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/pyproject.toml#L5-L15)、[`exports/train_engine_8b/pyproject.toml#L5-L16`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/pyproject.toml#L5-L16)）。因此ForgeTrain的kernel接入由两套相似但独立实现的引擎构成，下文把两者的共性与分岔并排拆解。

## 一、接入的三层：选择、ABI、生命周期

自研kernel进入训练，第一道门是**选择**：这次运行到底用不用它、用哪个版本。工程上朴素的做法是在模型代码里写`if os.environ.get("USE_MY_GEMM"): ...`，但这样会让配置来源散落、callsite无法回退，也会让`torch.compile`与CUDA Graph看到不确定的分支。ForgeTrain的选择层分成三件：`EngineConfig`（冻结行为开关）、`ops/*/register.toml`与`op_dispatcher`（每个op的版本）、`custom_gemm.py`/`kernels.py`里的wrapper（在每个callsite做最后的分发）。

第二道门是**ABI**。一个GEMM kernel在benchmark里通常只有一个约定：给定`(M, N, K)`的BF16输入，输出一个BF16矩阵。接进训练后，它至少要回答六个问题：

- 输入是否允许非连续、是否要自己reshape到2D；
- forward是否还要返回反向所需的额外状态（比如转置激活、LSE或aux状态）；
- backward是一次返回`(d_input, d_weight)`，还是拆成dgrad与wgrad两个调用；
- wgrad是返回新张量、累加到`out=`，还是直接写进预分配的FP32 buffer；
- 这些张量的dtype是什么，FP32累加发生在kernel内还是Python侧；
- 调用之后，梯度要交给谁：普通dict、`grad_sink`、`grad_buffer`，还是分桶reducer。

第三道门是**生命周期与同步**。这部分最容易被单算子正确性测试漏掉：kernel的launch落在哪条CUDA stream上、谁来等它，wgrad写完如何触发reduce-scatter，CUDA Graph捕获时哪些Python分支和scalar kernel参数会被固化为常量，进程启动时配置和op版本是否已经在import之前冻结，以及预编译缓存能否让训练job免付冷启动JIT开销。ForgeTrain的源码里有大量注释在解释这些边界，读的时候比读kernel本体更有信息量。

所以本文的驱动问题是：**同一个自研kernel要接到两个不同的训练引擎上，哪些东西必须随模型几何与并行拓扑重写，哪些接口可以保持不变？** 读完两套引擎后得到的答案是：kernel的数学接口可以不变，但它的张量布局、梯度落点、stream与通信事件必须随拓扑和训练阶段重新定义；ForgeTrain用"wrapper返回`None`或抛错"把选择隔开，用"`out_buf` / `grad_sink` / `saved state`"把ABI固定下来，再用"bucket ready callback / device grad sink / graph capture约束"把生命周期接回训练循环。

先看两套引擎的整体调用链与ABI对照：

<div align="center">
  <img src="./pics/engine-dispatch-abi.svg" alt="ForgeTrain 0.5B 与 8B 两套引擎的配置选择、Wrapper 门控、GEMM ABI、梯度落点与优化器接入对比" width="100%">
</div>

0.5B的接入面更宽、回退更宽容；8B的接入面更窄、失败更显式。差异源于两个目标负载的验证策略，下文从第三节起逐项展开。

## 二、两套引擎：同一架构族，为什么不能共用一条接入路径

三层概念落到具体引擎之前，先看两套导出引擎的验证边界：它们共享同一架构族与同一套选择层思路，但模型几何、并行拓扑与目标范围不同。ForgeTrain v1的验证范围写在根README里：MiniCPM4-0.5B（DP-only）与MiniCPM4-8B（TP=2）× H100 × BF16（[`README_zh.md#L42-L53`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/README_zh.md#L42-L53)）。两套引擎的模型规格相差很大：

| 维度 | 0.5B | 8B | 源码位置 |
| --- | --- | --- | --- |
| hidden / layers / heads | 1024 / 24 / 16，GQA 16Q-2KV | 4096 / 32 / 32，GQA 32Q-2KV，head_dim 128 | [`0.5B/model_spec.toml#L27-L39`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/model_spec.toml#L27-L39)、[`8B/model_spec.toml#L27-L46`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/model_spec.toml#L27-L46) |
| FFN | 4096 | 16384 | 同上 |
| 训练batch | `micro_batch_size=10`、`global_batch_size=160` | `micro_batch_size=2`、`grad_accum_steps=8`、`global_batch_size=64` | [`0.5B/model_spec.toml#L54-L68`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/model_spec.toml#L54-L68)、[`8B/model_spec.toml#L55-L74`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/model_spec.toml#L55-L74) |
| 并行拓扑 | 主线DP-only | TP=2 / DP=4（单机8×H100） | [`8B/model_spec.toml#L76-L81`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/model_spec.toml#L76-L81) |
| 自研GEMM | 5个callsite都可切 | 只有`gemm_fc1`、`gemm_output`默认`v1` | 各`ops/*/register.toml` |
| attention | `OP_ATTENTION=v1`可切前后向 | 自研DSL只替换forward，backward留在cuDNN | [`8B/engine_config.py#L143-L163`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/engine_config.py#L143-L163) |
| 训练循环风格 | 手写forward/backward + 多粒度CUDA Graph + 分片优化器 | 手写forward/backward + TP/DP + bucket RS + Adam/AG pipeline | [`0.5B/train_loop.py`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/train_loop.py)、[`8B/entry.py#L298-L527`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/entry.py#L298-L527) |

0.5B与8B都是MiniCPM4架构族（GQA + SwiGLU + RoPE），为什么接入路径不能完全复用？把几何与拓扑代进去就清楚了：

- **GEMM shape变了**：0.5B的QKV是`K=1024, N=1280`，FC1是`K=1024, N=8192`，FC2是`K=4096, N=1024`，output是`K=1024, N=73448`；8B的hidden变成4096、FFN变成16384，且TP=2把列并行层切一半。CuTeDSL AOT会把这些维度固化成编译期常量，所以0.5B的`precompile_ops.py`必须按真实生产shape（`M=40960`）预热，不能拿小shape代替（[`exports/train_engine_0.5B/scripts/precompile_ops.py#L56-L79`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/scripts/precompile_ops.py#L56-L79)）。
- **TP改变了通信边界**：8B的forward明确写出TP语义：embedding查本地vocab shard后all-reduce，QKV/FC1列并行不通信，proj/FC2行并行后all-reduce，output列并行输出本地vocab shard logits（[`exports/train_engine_8b/src/training_engine_tensor/forward.py#L13-L20`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/forward.py#L13-L20)）。0.5B的forward没有这些TP边界，它更关心DP下的bucket reducer、ZeRO-1式shard optimizer与多种CUDA Graph粒度。
- **GAS改变了wgrad的写入节奏**：8B的主线是`grad_accum_steps=8`，wgrad在最后一个micro-batch才触发每个bucket的reduce-scatter；0.5B的主线可以单micro-batch，也可以多micro-batch，因此它的reducer要处理`copy_`首MB、`add_`后续MB的两种情况。

因此，**"同一个自研kernel"能复用的大多是kernel本体与wrapper的形状约定；必须重写的是布局转换、TP通信位置、grad落点与bucket边界。** ForgeTrain选择导出两套独立引擎而不是维护一个运行时抽象层，这个取舍可以从上面三点直接推出：如果为一套共享核心库加上足够的shape/TP/GAS分支，抽象本身的复杂度会接近甚至超过两份专门化代码，在"只验证两个固定目标"的前提下，专门化更划算。代价则是同一处bug可能要修两遍，两个engine的README、注释和配置命名也已经出现分岔（见第九节的分岔对照表）。

## 三、选择层：配置冻结在前，op版本在后

### 3.1 配置冻结必须发生在框架模块import之前

两套引擎的入口都强调同一个顺序：**先构造并安装全局`EngineConfig`，再import训练模块**。0.5B在`__main__.py`里先`from_env()`、应用CLI override、`set_global_config(cfg)`，然后才`op_dispatcher.init(env=dict(os.environ))`，最后才分派到`train`/`pretrain`（[`exports/train_engine_0.5B/src/training_engine_tensor/__main__.py#L167-L205`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/__main__.py#L167-L205)）。8B同样先`from_env()` + `_apply_engine_config_overrides(...)` + `set_global_config(cfg)`，再进入`_run_pretrain`（[`exports/train_engine_8b/src/training_engine_tensor/__main__.py#L548-L560`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/__main__.py#L548-L560)）。

`EngineConfig`是frozen dataclass，覆盖融合开关、通信策略、CUDA Graph、优化器超参、muP/MTP等字段；0.5B还保留了一长串历史env的迁移桥（[`exports/train_engine_0.5B/src/training_engine_tensor/engine_config.py#L132-L278`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/engine_config.py#L132-L278)、[`#L297-L404`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/engine_config.py#L297-L404)）。8B的默认更激进：多数`OURS_*`融合项默认打开，`direct_attn`、`dsl_attn_fwd`、`rope_bhsd`、`fused_ce`都是`True`；但`custom_gemm`默认`False`，注释说这是为了"与torch baseline逐位一致"（[`exports/train_engine_8b/src/training_engine_tensor/engine_config.py#L107-L170`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/engine_config.py#L107-L170)）。这里有一个容易被误读的点：**8B的融合默认打开，但自研GEMM默认关闭**；所以"README里说8B用了自研GEMM"与"`EngineConfig.custom_gemm`默认False"并行成立，前者指生产配置显式开启它，后者指裸构造`EngineConfig()`默认停留在安全baseline。

### 3.2 op版本由register.toml与op_dispatcher决定

每个op目录下有一个`register.toml`，声明`env_var`、`default`、`available`。0.5B的`op_dispatcher`在`init(env)`时扫描所有`register.toml`、冻结版本、加载`env_vars.toml`并设置`TORCH_CUDA_ARCH_LIST`，之后训练热路径只读冻结结果（[`exports/train_engine_0.5B/src/training_engine_tensor/op_dispatcher.py#L55-L87`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/op_dispatcher.py#L55-L87)、[`#L126-L154`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/op_dispatcher.py#L126-L154)）。8B的dispatcher更轻：模块import时扫描一次，`get_op_version`按"环境变量override → register默认 → baseline"解析（[`exports/train_engine_8b/src/training_engine_tensor/op_dispatcher.py#L49-L94`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/op_dispatcher.py#L49-L94)）。

两套注册表的默认值差异，正好体现"按热点精选"：

| op | 0.5B `register.toml` | 8B `register.toml` |
| --- | --- | --- |
| `attention` | 默认`baseline`，可选`v1` | 无此op（attention由`EngineConfig`控制） |
| `gemm_fc1` | 默认`v1` | 默认`v1` |
| `gemm_fc2` | 默认`v12`，可选`baseline`、`v1`–`v2`、`v4`–`v12` | 默认`baseline`，仅`baseline` |
| `gemm_qkv_proj` | 默认`v1` | 默认`baseline`，仅`baseline` |
| `gemm_attn_out_proj` | 默认`v1` | 默认`baseline`，仅`baseline` |
| `gemm_output` | 默认`v1` | 默认`v1` |

（0.5B各注册表见[`ops/attention/register.toml`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/attention/register.toml)、[`ops/gemm_fc2/register.toml`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/gemm_fc2/register.toml)；8B见[`ops/gemm_fc1/register.toml`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/ops/gemm_fc1/register.toml)、[`ops/gemm_fc2/register.toml`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/ops/gemm_fc2/register.toml)等）

这张表还有一个运维层面的含义：`CUSTOM_GEMM=1`只是主开关，**不等于所有GEMM都走自研**。8B的`gemm_qkv_proj`、`gemm_attn_out_proj`、`gemm_fc2`注册表固定为`baseline-only`，即使打开`CUSTOM_GEMM`，`custom_gemm_*`也会因版本为`baseline`而返回`None`。8B README的"三个热点"也印证了这一点：`gemm_fc1`、`gemm_output`与attention forward DSL（[`exports/train_engine_8b/README.md#L36-L40`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/README.md#L36-L40)）。

### 3.3 wrapper的`None` ABI：宽容回退与显式失败

0.5B的`custom_gemm.py`把五个GEMM callsite映射到kernel模块，每个wrapper做四件事：读`cfg.custom_gemm`、查op版本、lazy import kernel、失败时warning一次并返回`None`：

```python
def _make_fwd(op_name: str) -> Callable[..., torch.Tensor | None]:
    """Create a forward wrapper for *op_name*."""
    def _fwd(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
        cfg = get_config()
        if not cfg.custom_gemm:
            return None
        if op_dispatcher.get_op_version(op_name) == "baseline":
            return None
        fwd_fn, _ = _load_op(op_name)
        if fwd_fn is None:
            return None
        return fwd_fn(x, weight)
    _fwd.__name__ = f"custom_{op_name}_fwd"
    _fwd.__qualname__ = f"custom_{op_name}_fwd"
    return _fwd
```

（[`exports/train_engine_0.5B/src/training_engine_tensor/custom_gemm.py#L91-L105`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/custom_gemm.py#L91-L105)，`_load_op`的warning逻辑见`#L65-L88`）

这个`None`返回约定就是0.5B接入训练的核心ABI：前向调用方只写`qkv = custom_gemm_qkv_proj_fwd(...)`与`if qkv is None: qkv = linear(...)`，完全不需要知道kernel是否存在。`_load_op`在import/JIT/架构错误时只告警一次并缓存`(None, None)`，所以缺CuTeDSL或非目标GPU的环境仍然能跑baseline。这个选择适合探索期：大量实验可以在同一套代码上切换，失败会退化成慢路径而不是中断作业。

8B的wrapper想法相同，但把"合法回退"与"运行时故障"分开了：

```python
def _resolve(op_name: str, kind: str):
    """Return ``<op_name>_<kind>`` from the operator's ``kernel`` module.

    Returns ``None`` for the two legitimate baseline cases:
      * ``EngineConfig.custom_gemm`` is off.
      * ``register.toml`` (or ``OP_GEMM_<NAME>``) selects ``"baseline"``.

    Anything else — kernel module import error, missing symbol on the
    kernel module, runtime error inside the kernel — propagates.

    ``kind`` is one of ``"fwd"``, ``"dgrad"``, ``"wgrad"``.
    """
    if not _custom_gemm_enabled():
        return None
    if get_op_version(op_name) == "baseline":
        return None
    mod = importlib.import_module(
        f"training_engine_tensor.ops.{op_name}.kernel",
    )
    return getattr(mod, f"{op_name}_{kind}")
```

（[`exports/train_engine_8b/src/training_engine_tensor/custom_gemm.py#L56-L75`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/custom_gemm.py#L56-L75)）

这里没有`try/except`：一旦`custom_gemm`打开且注册表选中非baseline，kernel模块import失败、符号缺失或运行时报错都会直接传播。对生产定位来说这是合理的：如果生产配置声称走了自研kernel，结果因为import失败静默退回baseline，MFU报告里就会出现无法解释的下降，而`try/except`会把根因藏起来。**同样是"回退"，0.5B把它当实验自由度，8B把它当可观测性事故。**

## 四、GEMM ABI：从"返回一个张量"到"梯度写进哪个buffer"

### 4.1 0.5B：五处callsite，前后向都用`None`约定

0.5B的forward是显式展开的24层循环，五处GEMM依次是QKV、attention output projection、FC1、FC2、LM head。每处都是同一模式：

```python
        qkv = custom_gemm_qkv_proj_fwd(normed, params[f"{p}.attention.wqkv.weight"])
        if qkv is None:
            qkv = linear(normed, params[f"{p}.attention.wqkv.weight"])
```

（[`exports/train_engine_0.5B/src/training_engine_tensor/forward.py#L125-L127`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/forward.py#L125-L127)，其余四处见`#L150-L153`、`#L168-L178`、`#L214-L216`）

反向也保持同一结构：`custom_gemm_*_bwd(d_output, x, weight, te_wgrad=True)`返回`(d_input, d_weight)`，返回`None`时调用`linear_backward(...)`（[`exports/train_engine_0.5B/src/training_engine_tensor/backward.py#L186-L198`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/backward.py#L186-L198)、[`#L229-L266`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/backward.py#L229-L266)、[`#L291-L339`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/backward.py#L291-L339)）。有三个实现细节需要注意：

- `backward`侧的`te_wgrad=True`会被[`custom_gemm.py#L108-L127`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/custom_gemm.py#L108-L127)同步透传给自研`bwd_fn`以及回退路径的`linear_backward`；各`ops/gemm_*/kernel.py`的反向函数签名均接收`te_wgrad: bool = False`，如[`ops/gemm_fc1/kernel.py#L539-L540`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/gemm_fc1/kernel.py#L539-L540)注释所写，它在自研kernel内作为no-op保留，用于与`linear_backward(..., te_wgrad=...)`维持签名一致，而在回退路径上则用来走TransformerEngine的wgrad实现以对齐FP32累加语义。
- 自定义GEMM的backward一次返回`(d_input, d_weight)`；这个接口比8B的`fwd`/`dgrad`/`wgrad`三向ABI更紧凑，也把"dgrad与wgrad是否共享一次读取"包进了kernel内部。
- 每个梯度最终都经`_emit(name, g)`上交：`grad_sink`存在就交给它，否则存进`grads` dict；MTP共享权重的额外梯度也在这里合并，保证bucket reducer对同一参数只看到一次写入（[`exports/train_engine_0.5B/src/training_engine_tensor/backward.py#L166-L180`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/backward.py#L166-L180)）。`_emit`是0.5B"kernel接入"与"通信接入"之间的唯一接口；这个设计让GEMM不需要知道bucket的存在，也让reducer不需要知道GEMM是自研还是baseline。

### 4.2 8B：fwd/dgrad/wgrad三向ABI，wgrad写进预分配FP32 buffer

8B的`custom_gemm.py`把每个callsite拆成三个方向，并在文件开头把契约写成了硬约定：`fwd(x[*, I], w[O, I]) → y[*, O]`；`dgrad(d_y[T, O], w[O, I], out=...) → out[T, I]`；`wgrad(d_y[*, O], x[*, I], out_buf=Tensor) → FP32 [O, I]`，且`out_buf`必须是非空FP32 `[O, I]`缓冲、由kernel累加进去（[`exports/train_engine_8b/src/training_engine_tensor/custom_gemm.py#L27-L37`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/custom_gemm.py#L27-L37)）。这个契约比0.5B的`(d_input, d_weight)`更重，因为它把梯度落点的所有权显式交给了调用方。

看8B的FC2反向就能明白为什么值得这么设计：

```python
        if use_buffer:
            d_hidden_fc2 = d_hidden_for_fc2
            d_hidden_fc2.record_stream(wgrad_stream)
            _wgrad_wait_main()
            with torch.cuda.stream(wgrad_stream):
                _wret_fc2 = custom_gemm_fc2_wgrad(
                    d_hidden_fc2, act_out, out_buf=_layer_wbufs[i][0],
                )
                if _wret_fc2 is None:
                    _wgrad_into(d_hidden_fc2, act_out, _layer_wbufs[i][0].view(-1))
```

（[`exports/train_engine_8b/src/training_engine_tensor/backward.py#L555-L564`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/backward.py#L555-L564)）

`_layer_wbufs[i][0]`是`grad_buffer`的一个FP32 view；`d_hidden_fc2.record_stream(wgrad_stream)`保证主stream分配的激活在`wgrad_stream`用完前不会被caching allocator回收；`_wgrad_wait_main()`让`wgrad_stream`等主stream的输入就绪；如果自研wgrad返回`None`，baseline的`_wgrad_into`也必须写进同一个buffer view，而不是返回新张量（[`#L97-L108`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/backward.py#L97-L108)）。这条契约的实际收益是：**wgrad永远落在预分配的连续buffer里，通信层可以按bucket边界直接发reduce-scatter，不需要在Python侧把dict重新打包。**

8B的forward还要处理TP通信边界：QKV与FC1是列并行，不通信；proj与FC2是行并行，GEMM之后`dist.all_reduce(..., group=tp_group)`；output是列并行，保留本地vocab shard logits（[`exports/train_engine_8b/src/training_engine_tensor/forward.py#L174-L175`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/forward.py#L174-L175)、[`#L243-L247`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/forward.py#L243-L247)、[`#L261-L267`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/forward.py#L261-L267)、[`#L327-L330`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/forward.py#L327-L330)）。反向对应地在dgrad之后做all-reduce（例如FC1 dgrad之后`dist.all_reduce(d_norm_mlp, group=tp_group)`，等它完成再继续；见[`backward.py#L575-L601`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/backward.py#L575-L601)）。这说明8B的GEMM ABI不仅要描述"梯度写到哪"，还要描述"这个GEMM属于列并行还是行并行，算完之后要不要all-reduce"；这部分无法由kernel自己决定，必须由callsite与拓扑共同决定。

## 五、Triton融合算子：按节点替换，不改变训练语义

和GEMM不同，Triton融合算子不是按"callsite + 版本"管理，而是按固定节点与`fuse_*`开关在`kernels.py` / `triton_kernels.py`内部二选一。这样做的原因很实际：这些节点的输入输出大多是固定的数学组合（CE、SwiGLU、RoPE、residual+RMSNorm、Adam+sync），不需要公开的版本选择；它们要守住的ABI只有一条：**输出张量与baseline同形状、同dtype、同语义，反向的梯度同样对齐**。

| 节点 | 0.5B实现 | 8B实现 | 开关/回退 |
| --- | --- | --- | --- |
| Cross-Entropy fwd+bwd | `triton_kernels.fused_cross_entropy_fwd_bwd`，写回`d_logits` | `kernels.fused_ce_max_sum_pred` / `fused_ce_correction` / `fused_ce_bwd`，配2次TP all-reduce | 0.5B `fuse_ce`；8B `fused_ce` |
| SwiGLU | `triton_kernels.fused_swiglu_fwd/bwd` | `kernels.swiglu` / `swiglu_backward` | 0.5B `fuse_swiglu`；8B `fused_swiglu` |
| RoPE | `fused_rope_fwd` / `_bwd` / doc-aware变体 | `fused_rope_from_qkv` / `..._bhsd` / `fused_rope_backward_pack` | 0.5B `fuse_rope`；8B `fused_rope_qkv`、`rope_bhsd` |
| residual + RMSNorm fwd | `fused_residual_rmsnorm_fwd` | `fused_residual_add_rmsnorm_fwd` | 0.5B `fuse_rmsnorm_residual`；8B `fused_residual_rmsnorm` |
| RMSNorm bwd + residual add | `fused_rmsnorm_bwd_residual` | `fused_rmsnorm_bwd_add` / `_dw_reduce` | 0.5B `use_fused_norm_bwd`；8B `fused_attn_rmsnorm_bwd`、`fused_mlp_residual_rmsnorm` |
| Adam + param sync | `fused_adam_sync` / `fused_adam_sync_tensor` | `DistributedAdamState` + `distributed_adam_step_bucket` | 0.5B `fuse_adam_sync`；8B `adam_ag_pipeline` |

（0.5B的节点列表见[`triton_kernels.py#L34-L180`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/triton_kernels.py#L34-L180)；8B的kernel清单见[`kernels.py#L21-L34`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/kernels.py#L21-L34)）

看0.5B的CE接入点，能清楚看到"节点替换"的形态：

```python
                if cfg.fuse_ce:
                    from .triton_kernels import fused_cross_entropy_fwd_bwd
                    loss, _, d_logits = fused_cross_entropy_fwd_bwd(
                        logits, labels, loss_mask, loss_scale=loss_scale,
                    )
                else:
                    loss, _, d_logits = cross_entropy_loss_backward(
                        logits, labels, loss_mask, loss_scale=loss_scale,
                    )
```

（[`exports/train_engine_0.5B/src/training_engine_tensor/train_loop.py#L671-L679`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/train_loop.py#L671-L679)）

`fused_cross_entropy_fwd_bwd`的返回契约是`(loss, _, d_logits)`，其中第二个槽位保留是为了兼容旧签名；`d_logits`直接交给`backward_pass`，所以backward的入口张量没有变化（[`exports/train_engine_0.5B/src/training_engine_tensor/triton_kernels.py#L112-L178`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/triton_kernels.py#L112-L178)）。需要注意的是，函数docstring（[`#L130-L136`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/triton_kernels.py#L130-L136)）里仍写着"去掉`per_token_loss`并把loss原子累加进FP32结果"，而实际代码仍分配`per_row_loss = torch.empty(N, dtype=torch.float32, device=logits.device)`，在kernel内用`tl.store(per_row_loss_ptr + row, per_token_loss)`逐行写回（没有`tl.atomic_add`），随后在PyTorch侧通过`loss = (per_row_loss * loss_mask_flat).sum() / valid_tokens`汇总（[`#L65-L66`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/triton_kernels.py#L65-L66)、[`#L93`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/triton_kernels.py#L93)、[`#L163-L176`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/triton_kernels.py#L163-L176)）。整条路径上没有`.item()` host同步，也省掉了前向和反向之间整份logits的重复读写，这正是节点融合在训练里的直接收益。

8B的CE则被TP语义进一步改写：本地vocab shard上先算`local_max`/`local_sum`/`predicted_raw`，再做一次MAX all-reduce与一次打包了`sum_exp`/`predicted`的SUM all-reduce，校正后再用`fused_ce_bwd`算`d_logits`（[`exports/train_engine_8b/src/training_engine_tensor/backward.py#L281-L346`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/backward.py#L281-L346)）。下面这段是其中两次all-reduce的位置：

```python
    # Global max across TP (local_max updated in-place).
    local_max_saved = local_max.clone()
    dist.all_reduce(local_max, op=dist.ReduceOp.MAX, group=tp_group)

    # Fused correction: local_sum basis shift + predicted masking → ar_buf [2,T]
    ar_buf = fused_ce_correction(
        local_max_saved, local_max, local_sum, predicted_raw,
        labels_flat, vocab_start, V_local,
    )

    # Batch sum_exp and predicted into one all_reduce across TP.
    dist.all_reduce(ar_buf, op=dist.ReduceOp.SUM, group=tp_group)
```

（[`exports/train_engine_8b/src/training_engine_tensor/backward.py#L312-L323`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/backward.py#L312-L323)）

这里不能像0.5B那样简单地在本地算完整softmax，因为每个TP rank只持有vocab的一个shard。**融合kernel与通信在这里是绑定关系：如果CE不走TP-aware版本，所有TP rank必须先all-gather完整logits，那会直接抹掉vocab-parallel的收益。** 有些融合不是可选加速项，而是并行策略成立的前提。

RoPE与layout的配合也属于同一类。0.5B的`_apply_rope_fwd`按`fuse_rope`、`fuse_rope_doc_aware`、`doc_aware_rope`与是否需要反向分四路；8B则把RoPE与QKV打包成`fused_rope_from_qkv_bhsd`，直接产出`[B, H, S, D]`连续布局，让`causal_attention_fwd_direct`/`causal_attention_fwd_dsl`不必再做`permute().contiguous()`（[`exports/train_engine_8b/src/training_engine_tensor/forward.py#L182-L209`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/forward.py#L182-L209)、[`kernels.py#L928-L1001`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/kernels.py#L928-L1001)）。这笔拷贝账可以直接按8B TP=2的单卡张量几何算出来（`B=2, S=4096, Hq_local=16, Hkv_local=1, D=128, BF16`）：`Q`占`2 × 16 × 4096 × 128 × 2 B = 32 MiB`，`K`与`V`各占`2 × 1 × 4096 × 128 × 2 B = 2 MiB`，因此前向省掉`Q + K`的`permute().contiguous()`正好是`34 MiB`/层，而反向以`return_bhsd=True`直交`fused_rope_backward_pack_bhsd`时，省掉`dQ + dK + dV`重排拷贝正好是`36 MiB`/层（与[`forward.py#L182-L186`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/forward.py#L182-L186)及[`kernels.py#L1527-L1536`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/kernels.py#L1527-L1536)注释中的34/36 MB吻合）。**两行layout转换能否被省掉，取决于上游kernel是否直接写出下游要的布局**，这和[《数据的布局与记号》](../data_layout.md)讲的shape-stride映射是同一个问题在训练调用链上的投影。

还有一个只在CUDA Graph场景下才会暴露的ABI细节：0.5B的`fused_adam_sync`把`lr`、`clip_coeff`、`bias_correction1/2`作为Python float传入，一旦被CUDA Graph捕获，这些值就会固化为launch node里的常量，replay时LR与bias correction会冻结在捕获步；于是引擎提供了tensor-arg版本，把这四个scalar放进1元素FP32 device buffer，每次replay前由host刷新（[`triton_kernels.py#L488-L521`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/triton_kernels.py#L488-L521)、[`optimizer.py#L388-L418`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/optimizer.py#L388-L418)）。这是"kernel ABI随训练阶段变化"的典型例子：同一个数学运算，在图外可以接scalar，在图内必须接device buffer；如果只按eager模式验证kernel，图捕获上线后会出现静默的LR冻结。

## 六、FlashAttention DSL：只替换一个子图，但保存状态就是契约

注意力路径比GEMM更难接，因为它不是"输入两个矩阵、输出一个矩阵"：forward之后的backward需要Q/K/V、output、LSE、scale，甚至在0.5B里还要根据前向用过的backend选择对应的反向实现。ForgeTrain的做法是给0.5B一个完整的attention op（`OP_ATTENTION`），给8B一个更窄的"只替换forward"方案，两者的saved state契约不同。

### 6.1 0.5B：`OP_ATTENTION`切前后向，`aux_ctx`保存反向所需状态

0.5B的`attention_forward_te`先查`op_dispatcher.get_op_version("attention")`：`baseline`时走TE `DotProductAttention`或direct TE路径，非baseline时导入`ops.attention.kernel.attention_fwd`（[`exports/train_engine_0.5B/src/training_engine_tensor/kernels.py#L393-L438`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/kernels.py#L393-L438)）。`ops/attention/env_vars.toml`显示`v1`的forward/backward backend都默认`flash_dsl`，并可切到`fa4`（backward还有debug用`manual`）（[`ops/attention/env_vars.toml#L8-L17`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/attention/env_vars.toml#L8-L17)）。

接线最密集的是layout转换与GQA处理。`attention_fwd`的输入是框架布局`q [S, B, Hq, D]`，内部要转到DSL的`[B, Hq, S, D]`；读这段代码时有两个极易看混的细节：一是局部变量名与常见缩写相反，`q_bhsd`实际承载的是BSHD（`[B, S, Hq, D]`），而`q_bnhd`才是BHSD（`[B, Hq, S, D]`）；二是尽管[`#L341`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/attention/kernel.py#L341)注释写着三个view共享物理存储，但源码当前的in-tree `flash_attn_dsl` forward不做GQA索引，host侧在[`#L354-L358`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/attention/kernel.py#L354-L358)必须对K/V调用`.contiguous()`并按`repeat_interleave(g, dim=1)`扩到`Hq`（16Q-2KV下将K/V显存扩8倍），输出侧[`#L374`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/attention/kernel.py#L374)也通过`out_bhsd = out_bnhd.transpose(1, 2).contiguous()`分配了新缓冲：

```python
        # Layout convention reminder (see file docstring):
        #   q (input)    : SBHD = [S, B, Hq, D]
        #   q_bhsd (FA4) : BSHD = [B, S, Hq, D]  (FA4 bwd / aux_ctx convention)
        #   q_bnhd (DSL) : BHSD = [B, Hq, S, D]  (flash_attn_dsl input convention)
        # All three views share the same physical storage; only strides differ
        # and stride(-1) stays 1 across all permutations, which is what the
        # CuTe TMA descriptors require.
        q_bhsd = q.permute(1, 0, 2, 3)  # [B, S, Hq, D]
        k_bhsd = k.permute(1, 0, 2, 3)  # [B, S, Hkv, D]
        v_bhsd = v.permute(1, 0, 2, 3)  # [B, S, Hkv, D]

        # flash_attn_dsl forward (FlashAttnFwdSm90 in flash_fwd.py) does NOT
        # handle GQA internally — it indexes K/V at head_idx directly. We must
        # expand K/V to H_q heads here so TMA reads are in-bounds.
        Hkv = k.shape[2]
        g = Hq // Hkv
        q_bnhd = q_bhsd.transpose(1, 2)              # [B, Hq, S, D]
        k_bnhd = k_bhsd.transpose(1, 2).contiguous()  # [B, Hkv, S, D]
        v_bnhd = v_bhsd.transpose(1, 2).contiguous()  # [B, Hkv, S, D]
        if g > 1:
            k_bnhd = k_bnhd.repeat_interleave(g, dim=1)  # [B, Hq, S, D]
            v_bnhd = v_bnhd.repeat_interleave(g, dim=1)  # [B, Hq, S, D]

        # LSE in this revision is a plain bounds-checked store (no atomic
        # add), so torch.empty would technically suffice — keep zero-init
        # for defense in depth.
        out_bnhd = torch.empty(B, Hq, S, D, dtype=q.dtype, device=q.device)
        lse = torch.zeros(B, Hq, S, dtype=torch.float32, device=q.device)

        flash_host.run_flash_fwd(
            q_bnhd, k_bnhd, v_bnhd, out_bnhd, lse,
            softmax_scale=scale,
            is_causal=causal,
        )
```

（[`exports/train_engine_0.5B/src/training_engine_tensor/ops/attention/kernel.py#L337-L370`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/attention/kernel.py#L337-L370)）

`attention_fwd`返回`(out_flat, aux_ctx)`，`aux_ctx`在需要反向时保存`(q_bhsd, k_bhsd, v_bhsd, out_bhsd, lse, scale)`（[`#L411-L415`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/attention/kernel.py#L411-L415)）。`backward_pass`把这个`aux_ctx`连同`d_attn_out`、`q_rotary`/`k_rotary`/`v_heads`、`attn_out`一起传给`attention_backward_te`，再根据backend分派（[`backward.py#L309-L316`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/backward.py#L309-L316)）。这套ABI的关键是**`aux_ctx`必须自描述**：上层不关心它里面是FA4的`(q, k, v, out, lse, scale)`还是别的字段，只要`attention_bwd`能用同一份`aux_ctx`算出`d_q`/`d_k`/`d_v`即可。也正因如此，0.5B可以同时保留`flash_dsl`、`fa4`与`manual`三种反向路径，而forward/backward的调用方完全不用改。

### 6.2 8B：DSL只换forward，backward留在cuDNN，saved state兼容两种backend

8B的`EngineConfig`把注意力分成三条路径：`direct_attn`直接调cuDNN ATen op绕过autograd dispatch；`dsl_attn_fwd`在`direct_attn`的基础上把forward换成自研SM90a DSL kernel，backward仍在cuDNN；两者都关时退回`F.sdpa` + autograd（[`exports/train_engine_8b/src/training_engine_tensor/engine_config.py#L143-L163`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/engine_config.py#L143-L163)、[`forward.py#L211-L241`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/forward.py#L211-L241)）。这个取舍很清晰：**forward的自研收益大、验证面相对可控；backward涉及LSE约定、GQA反传与数值稳定性，先留在cuDNN，等forward的`(out, lse)`与cuDNN backward对齐后再逐步替换。**

`causal_attention_fwd_dsl`的saved state正好说明了这种兼容性怎么构造：

```python
    out_BHqSD = torch.empty_like(q_p)
    lse = torch.empty(
        B, Hq, S, device=q.device, dtype=torch.float32,
    )

    scale = 1.0 / math.sqrt(D)
    _dsl_host.run_flash_fwd(
        q_p, k_p, v_p, out_BHqSD, lse,
        softmax_scale=scale, is_causal=True,
    )

    out = out_BHqSD.permute(2, 0, 1, 3).reshape(S, B, Hq * D)

    # cuDNN bwd ATen op needs philox_seed / philox_offset tensors.  With
    # dropout_p=0 they are unused but the op still accepts only Tensor
    # values for these slots, so build matching zero scalars.
    philox_seed = torch.zeros((), dtype=torch.int64, device=q.device)
    philox_offset = torch.zeros((), dtype=torch.int64, device=q.device)

    saved = (
        q_p, k_p, v_p, out_BHqSD,
        lse, philox_seed, philox_offset,
        S, S,  # max_q, max_k
    )
    return out, saved
```

（[`exports/train_engine_8b/src/training_engine_tensor/kernels.py#L1649-L1673`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/kernels.py#L1649-L1673)）

`saved`的九个字段与`causal_attention_fwd_direct`返回的tuple完全同构，所以在`backward.py`里只需识别slot 12是tuple还是autograd图，就能把两种forward接到同一个`causal_attention_bwd_direct`上（[`backward.py#L661-L692`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/backward.py#L661-L692)）。源码注释解释了数值兼容的前提：cuDNN的`_backward`会从`(q, k, scale, lse)`重算概率并与`(out, dout, v)`融合，只要DSL的`lse`与cuDNN同为自然对数约定，把`(out_dsl, lse_dsl)`传入即可保持BF16梯度对齐（[`#L1572-L1588`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/kernels.py#L1572-L1588)）。这条约束点出了一件事：**替换forward不只是输出形状对上，`lse`的尺度与数值约定也必须和backward一致。**

host侧还有一层编译与缓存。`flash_attn_dsl/host.py`接受原生GQA的`[B, Hq, N, D]`与`[B, Hkv, N, D]`，明确要求host不要`repeat_interleave` K/V，并按`(dtype, head_dim, is_causal, num_stages, n_block, qhead_per_kvhead, has_lse)`缓存CuTe编译产物；`prewarm()`用canonical 8B shape（`B=2, Hq=16, Hkv=1, S=4096, D=128`）预编译，避免第一次训练step付JIT成本（[`exports/train_engine_8b/src/flash_attn_dsl/host.py#L1-L115`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/flash_attn_dsl/host.py#L1-L115)、[`#L118-L143`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/flash_attn_dsl/host.py#L118-L143)）。注意这里和0.5B的差异：0.5B的in-tree `flash_attn_dsl` host不处理GQA，所以0.5B在host侧`repeat_interleave`；8B的host声明原生GQA，kernel内部按`H_q // H_kv`复用K/V。**同一个"FlashAttention DSL"名字，在0.5B与8B上的GQA责任分配完全相反**，接入时必须按具体host wrapper核对，不能只看名字。

<div align="center">
  <img src="./pics/attention-layout-abi.svg" alt="ForgeTrain 0.5B 与 8B 的 Attention 布局转换、GQA 展开责任与 Saved-State 契约对比" width="100%">
</div>

## 七、通信层如何看待梯度：kernel只管写，通信按bucket触发

现在回到开头的问题：kernel接到训练里之后，通信层怎么知道梯度已经就绪？两套引擎的答案不同，但都依赖"kernel把wgrad写到哪里"这一ABI。

### 7.1 0.5B：`_emit` → `grad_sink` → `BucketedGradReducer`

0.5B的backward不跑autograd主干，所有参数梯度都经`_emit`上交。`_emit`的契约很短：如果有MTP贡献就按FP32合并，然后优先交给`grad_sink`，否则放进`grads` dict（[`backward.py#L166-L180`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/backward.py#L166-L180)）。`train_loop`在`wgrad_overlap`打开时把`grad_reducer.write_grad`作为`grad_sink`传进来；reducer的`write_grad`在bucket填满时把累积梯度拷贝进FP32输入缓冲，并在通信stream上发reduce-scatter（[`exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L654-L707`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L654-L707)、[`#L936-L966`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L936-L966)）。当`num_local_microbatches > 1`时，同一套reducer在首MB用`copy_`、后续MB用`add_`，到最后一个MB才发reduce-scatter；这样梯度累积不需要在Python侧维护dict-of-FP32。

这一层的接线并不要求kernel知道bucket，只要求梯度最终流到`_emit`。但有一个组合约束会反过来影响kernel选择：**当启用step CUDA Graph时，`write_grad`这个Python host回调无法被捕获**，于是要么关掉`wgrad_overlap`，要么走`step_cuda_graph_reducer`路径，用`make_device_grad_sink()`返回的device closure替代它；后者只做`narrow(...).add_`，因此可被图捕获，但要求每步前`zero_input_bufs()`、最后`flush_all_buckets()`（[`exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L868-L934`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L868-L934)、[`step_graph.py#L24-L31`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/step_graph.py#L24-L31)）。同一套引擎里并存的三条路径（eager overlap、step graph无overlap、step graph + device sink），本质上是"梯度落点ABI"在不同捕获粒度下的三种形态。

优化器与kernel的配合也是同一逻辑。0.5B的`sharded_fused_clip_adam_sync`在每个rank自己拥有的shard上调用`fused_adam_sync`，然后`allgather_bf16_and_unpack`把BF16参数广播回完整参数；`ShardedOptimizerBuffers`提供per-bucket BF16 shard与共享all-gather buffer（[`exports/train_engine_0.5B/src/training_engine_tensor/optimizer.py#L633-L748`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/optimizer.py#L633-L748)）。也就是说，kernel需要接受"`grad_slice`只是本rank的1/world_size段"，并且把更新后的BF16写进`bf16_shard`的对应视图；`fused_adam_sync`的签名允许传任意切片，所以这个用法不需要kernel内部改逻辑，但调用方必须保证slice与shard偏移严格对齐。

### 7.2 8B：`out_buf`写入`grad_buffer`，bucket ready触发reduce-scatter

8B把这条链做得更硬：所有参数梯度按`BufferLayout`排进一个连续的`grad_buffer`（FP32），`BufferLayout`按反向层边界切成`rs_buckets`个bucket（默认32），每个bucket的大小必须被`dp_size`整除（[`exports/train_engine_8b/src/training_engine_tensor/nccl.py#L111-L183`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/nccl.py#L111-L183)）。`backward.py`在每层结束时检查`_layers_done % layers_per_bucket == 0`，记录`wgrad_stream`的事件并调用`bucket_ready_fn`；`entry.py`的`_on_bucket_ready`让`rs_stream`等该事件，然后`reduce_scatter_tensor`（[`exports/train_engine_8b/src/training_engine_tensor/backward.py#L773-L782`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/backward.py#L773-L782)、[`entry.py#L486-L503`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/entry.py#L486-L503)）。`entry.py`里那段回调如下：

```python
    def _on_bucket_ready(bucket_idx, wgrad_event):
        """Launch async reduce-scatter for one bucket on rs_stream.

        The DP-average division is deferred to a single grad_shard.div_()
        after all RS completes, removing 16 per-bucket FP32 div kernels
        from the RS stream critical path.
        """
        _rs_main_events[bucket_idx].record()
        rs_stream.wait_event(_rs_main_events[bucket_idx])
        if wgrad_event is not None:
            rs_stream.wait_event(wgrad_event)
        with torch.cuda.stream(rs_stream):
            torch.distributed.reduce_scatter_tensor(
                _rs_shard_views[bucket_idx],
                _rs_grad_views[bucket_idx],
                op=torch.distributed.ReduceOp.SUM,
                group=dp_group,
            )
```

（[`exports/train_engine_8b/src/training_engine_tensor/entry.py#L486-L503`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/entry.py#L486-L503)）

这段代码里没有任何kernel细节，它只看"这个bucket的wgrad事件是否已记录"。"kernel接入"在这里被压缩成了一个事件：`custom_gemm_*_wgrad`写进`out_buf`就完成了自己的职责，剩下的是stream事件与bucket边界。反向里还有一处`defer_embedding_bwd`：当GAS>1且`defer_wgrad_sync`打开时，embedding的wgrad被挪到`wgrad_stream`，让下一个micro-batch的forward立刻开始，而`wgrad_stream`继续把剩余wgrad与embedding grad做完（[`backward.py#L784-L797`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/backward.py#L784-L797)）。这条优化只有在"wgrad的目标是buffer、且通信按bucket触发"的前提下才成立；如果kernel返回新张量，就没法把embedding grad的写入延后而不影响别的阶段。

8B的优化器尾部也按bucket流水：`adam_ag_pipeline`打开时，每个bucket做`distributed_adam_step_bucket`，把FP32 master shard转成BF16写进`_ag_shard_views`，然后在`ag_stream`上`all_gather_into_tensor`，记录`_ag_events_pool[_bi]`供下一步forward等待（[`entry.py#L681-L701`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/entry.py#L681-L701)）；下一步forward在进入每个layer之前或embedding处等待对应bucket的`ag_events`（[`forward.py#L110-L158`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/forward.py#L110-L158)）。这是一条"Adam/AG pipeline → 下一步forward"的跨步重叠，和前向/反向内部的自研kernel无关，但它决定了自研GEMM拿到的权重是否已经就绪；**如果把kernel接入只看成矩阵乘替换，就会漏掉这条跨步同步。**

<div align="center">
  <img src="./pics/8b-buffer-multistream-timeline.svg" alt="ForgeTrain 8B 连续 FP32 梯度缓冲布局与四条 CUDA Stream 的跨步重叠时间线" width="100%">
</div>

## 八、kernel之外的配合：哪些属于ABI，哪些属于pipeline

通信与优化器的梯度路径接上之后，剩下的配合项分布在训练循环的各个角落。按职责划分，ForgeTrain的优化技术可以分成两栏：一栏是"kernel接入ABI"，离开它自研kernel就接不进去；另一栏是"pipeline配合"，它不改变kernel的数学接口，但决定了kernel在什么时机、什么布局、什么stream上被调用。这个划分对迁移很有用：前者需要跟着模型与算子走，后者可以按目标框架重新实现。

| 技术 | 归属 | 它依赖的ABI / 约束 |
| --- | --- | --- |
| `custom_gemm_*` wrapper与`None`/fail-fast | kernel接入 | 返回`Tensor`或`None`；失败策略由引擎决定 |
| 5个GEMM callsite的fallback | kernel接入 | 前向输出形状与`linear`一致；反向`(d_input, d_weight)`或`out_buf` |
| `OP_GEMM_*` / `OP_ATTENTION`与`register.toml` | kernel接入 | op版本在热路径前冻结；`baseline`是合法回退 |
| `aux_ctx` / saved state tuple | kernel接入 | forward保存的字段必须足以让backward复算 |
| CE返回`d_logits`、SwiGLU/RMSNorm/RoPE的fwd/bwd | kernel接入 | 输出形状/dtype/数值语义与baseline一致 |
| `wgrad_stream`、`ag_stream`、`rs_stream`与事件 | pipeline配合 | 依赖"wgrad写入预分配buffer"这条ABI |
| BucketedGradReducer、多MB `copy_`/`add_` | pipeline配合 | 依赖`_emit`的单次写入契约（MTP共享权重也只emit一次） |
| 0.5B step CUDA Graph与`device_grad_sink` | pipeline配合 | 依赖reducer能切成capture-safe的in-place add |
| 0.5B多粒度CUDA Graph（forward/step/full/optimizer/NCCL-tail） | pipeline配合 | 依赖静态`params`身份、tensor-arg Adam、persistent NCCL buffer |
| 8B AG-forward overlap、Adam/AG pipeline | pipeline配合 | 依赖bucket边界与forward消费顺序 |
| BF16参数 + FP32 wgrad/optimizer state | kernel接入 + pipeline配合 | wgrad kernel输出FP32；optimizer状态FP32；参数同步回BF16 |
| `DataPrefetcher`、H2D异步拷贝 | pipeline配合 | 与kernel ABI无关，只影响前向输入就绪时机 |
| MTP/muP | pipeline配合（但会改ABI使用） | MTP共享权重梯度要合进`_emit`；muP缩放进forward/backward/LR |
| checkpoint / resume / 并行保存 | pipeline配合 | 依赖参数命名与布局与运行时一致 |

（0.5B的`DataPrefetcher`见[`data.py#L1-L23`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/data.py#L1-L23)；0.5B的图捕获实现见[`forward_graph.py#L1-L52`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/forward_graph.py#L1-L52)、[`step_graph.py#L1-L31`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/step_graph.py#L1-L31)、[`step_graph_full.py#L31-L66`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/step_graph_full.py#L31-L66)；8B的分布式主循环见[`entry.py#L298-L527`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/entry.py#L298-L527)）

有四处配合决定了自研kernel能否真正上线：

**第一，CUDA Graph的边界由配置、kernel ABI与通信共同决定。** 0.5B的`forward_graph.py`要求`position_ids is not None`（doc-aware RoPE分支）且`need_backward=True`；`step_graph.py`要求`WGRAD_OVERLAP=0`，因为`write_grad`是Python回调；`step_graph_full.py`进一步要求`SHARDED_OPTIMIZER=0`、`num_local_microbatches=1`、`FUSE_ADAM_SYNC=1`，并且用tensor-arg Adam与persistent NCCL buffer（[`forward_graph.py#L10-L35`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/forward_graph.py#L10-L35)、[`step_graph.py#L24-L54`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/step_graph.py#L24-L54)、[`step_graph_full.py#L31-L59`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/step_graph_full.py#L31-L59)）。这些约束既有kernel ABI层面的（scalar-arg Adam不可捕获），也有通信层面的（NCCL捕获需要persistent buffer、wgrad callback不可捕获）。如果只改kernel不同步检查这些边界，图捕获会在运行时抛错，或者静默地把LR冻结在捕获步。

**第二，H2D预取与kernel启动不是同一个问题，但共享"别让host等"的目标。** 0.5B的`DataPrefetcher`用独立copy stream、每个in-flight batch带event，消费端只等当前batch；depth=1保持旧行为，depth>=2用多槽FIFO（[`data.py#L1-L23`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/data.py#L1-L23)）。这和[pith-train走读](../../torch/pith-train/readme.md)里提到的pinned buffer与异步D→H是同一类思路，把host侧等待从关键路径上挪走；不同之处在于，ForgeTrain的prefetcher管的是输入batch，pith-train的pinned buffer管的是MoE splits回读。

**第三，MTP/muP会改"kernel接入"的使用方式，但不改kernel本体。** 0.5B的`mtp_backward_pass`把共享`output.weight`与`tok_embeddings.weight`的梯度折回`extra_param_grads`，`backward_pass`在`_emit`内合并它，保证bucket reducer对共享参数只看到一次写入（[`backward.py#L149-L160`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/backward.py#L149-L160)）。muP则把embedding/residual/output的缩放系数放进forward与backward，并影响LR（[`forward.py#L103-L106`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/forward.py#L103-L106)、[`#L154-L181`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/forward.py#L154-L181)）。对自研GEMM来说，muP只是前置或后置的标量乘法，不应进kernel；但它必须存在于正确的位置，否则与baseline的数值对齐会失效。这类"不属于kernel、但改变kernel调用上下文"的逻辑，是最容易被漏掉的迁移项。

**第四，checkpoint与保存语义按引擎分叉。** 0.5B有较完整的periodic save/resume与`training_state.pt`；8B的CLI保存rank shard `rank_<R>.pt`，未实现与0.5B等价的resume闭环（见[`8B/__main__.py#L397-L450`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/__main__.py#L397-L450)）。对kernel接入的含义是：自研GEMM的权重布局必须与checkpoint的`params`键和形状保持一致；如果自研kernel引入了额外的打包权重（例如把QKV融合成一块），就必须在加载/保存处做映射，否则checkpoint会错位。当前两套引擎的自研GEMM都是替换同形状的线性层，没有改动参数存储布局，所以这条约束暂时不构成负担；一旦引入融合权重的kernel，它就会变成主要工作量。

## 九、源码核验与文档分岔对照

### 9.1 关键结论与数字的证据分级

把机制走完之后，把文中涉及的数字与机制结论按"源码确认""形状可验算""作者报告"分层列出：

| 说法 | 源码依据 | 核验结论 |
| --- | --- | --- |
| 0.5B有5个GEMM可切，8B只默认启用`gemm_fc1`/`gemm_output` | 0.5B五个`register.toml`默认非baseline；8B三个注册表`baseline-only`（[`8B/ops/gemm_fc2/register.toml`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/ops/gemm_fc2/register.toml)等） | 源码确认 |
| 8B的`custom_gemm`默认关闭，且选择自研后fail-fast | `engine_config.py`默认`custom_gemm=False`；`custom_gemm.py`只在两种合法baseline下返回`None`（[`8B/engine_config.py#L165-L170`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/engine_config.py#L165-L170)、[`custom_gemm.py#L56-L75`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/custom_gemm.py#L56-L75)） | 源码确认 |
| 8B自研attention只换forward，backward留在cuDNN | `causal_attention_fwd_dsl`的saved state交给`causal_attention_bwd_direct`；`engine_config.py`注释与forward三分支（[`kernels.py#L1617-L1673`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/kernels.py#L1617-L1673)、[`forward.py#L211-L241`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/forward.py#L211-L241)） | 源码确认 |
| 0.5B的in-tree attention DSL forward不做GQA，host需`repeat_interleave` | `attention_fwd`的代码在`if g > 1`分支展开K/V（[`ops/attention/kernel.py#L348-L358`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/attention/kernel.py#L348-L358)） | 源码确认；与8B host的"原生GQA、不要重复"声明相反（[`8B/flash_attn_dsl/host.py#L10-L13`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/flash_attn_dsl/host.py#L10-L13)） |
| 0.5B的step CUDA Graph与`WGRAD_OVERLAP`不兼容，靠`device_grad_sink`解耦 | `step_graph.py`的capture约束与`BucketedGradReducer.make_device_grad_sink`（[`step_graph.py#L24-L31`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/step_graph.py#L24-L31)、[`nccl.py#L868-L934`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L868-L934)） | 源码确认（机制） |
| 8B RoPE BHSD省34 MiB（fwd）与36 MiB（bwd）的permute拷贝 | `forward.py`与`kernels.py`注释（[`forward.py#L182-L186`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/forward.py#L182-L186)、[`kernels.py#L1527-L1536`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/kernels.py#L1527-L1536)） | 形状可验算（TP=2下Q=32 MiB、K=V=2 MiB） |
| 0.5B预编译把冷启动约40分钟降到约5秒 | `precompile_ops.py`开头注释（[`scripts/precompile_ops.py#L1-L22`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/scripts/precompile_ops.py#L1-L22)） | 作者报告（AOT预热机制源码可见） |
| 0.5B README：MFU 44.13%、较Megatron-LM +10%；8B README：MFU 50.9%、+8% | 根README与两个engine README（[`README_zh.md#L9-L27`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/README_zh.md#L9-L27)、[`0.5B/README.md#L41-L45`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/README.md#L41-L45)） | 作者报告 |
| 算子"最高MFU 90%"、FlashAttention超越TE/FA3 | 根README与engine README（[`README_zh.md#L27`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/README_zh.md#L27)） | 作者报告 |

测试契约也体现了两套引擎的定位差异：0.5B的`tests/test_gemm_ops.py`在`CUSTOM_GEMM=1`与五个`OP_GEMM_*`都设为`v1`的条件下测前向/反向与benchmark harness，`test_fused_adam_sync_tensor_gate.py`覆盖scalar-arg与tensor-arg Adam数值对齐，`test_bucketed_grad_reducer.py`覆盖bucket layout、多MB累积与device sink（[`exports/train_engine_0.5B/tests/test_gemm_ops.py#L1-L63`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/tests/test_gemm_ops.py#L1-L63)）。8B的测试更偏stress-only：`test_stress_attention_fwd.py`用`B=2, H_q=16, H_kv=1, N=4096, D=128`做forward压力测试并与SDPA对齐，`test_stress_gemm_fc1.py`/`test_stress_gemm_output.py`在生产shape上压两个默认GEMM热点；这些测试依赖H100，无卡环境会跳过（[`exports/train_engine_8b/tests/test_stress_attention_fwd.py#L1-L49`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/tests/test_stress_attention_fwd.py#L1-L49)）。

### 9.2 文档/注释与源码实现分岔对照表

两套引擎独立演进的过程中，README与代码注释里留下四处容易误导读者的分岔，本文均以当前实现代码为准：

| 文档或注释表述 | 源码实际实现 | 源码依据 |
| --- | --- | --- |
| 根`pyproject.toml`注释描述`harness/pyproject.toml`、`train_engine/pyproject.toml`与`train_engine/ruff.toml` | 仓库目录只有`exports/train_engine_0.5B`与`exports/train_engine_8b`，不存在`harness/`或`train_engine/`目录 | [`pyproject.toml#L7-L13`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/pyproject.toml#L7-L13) |
| 8B README将`OP_ATTENTION=v1`写作开启SM90a FlashAttention DSL前向的开关 | 8B `ops/`下只有5个GEMM目录、无`attention`目录；实际由`EngineConfig.dsl_attn_fwd`（默认`True`，环境变量`OURS_DSL_ATTN_FWD`）控制 | [`8B/README.md#L63`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/README.md#L63)、[`#L166`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/README.md#L166)、[`#L242`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/README.md#L242)、[`8B/engine_config.py#L101-L104`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/engine_config.py#L101-L104)、[`#L143-L153`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_8b/src/training_engine_tensor/engine_config.py#L143-L153) |
| 0.5B `ops/attention/kernel.py`注释称`flash_dsl`前向原生支持GQA且三组view共享存储 | 同文件host侧对K/V执行`.contiguous()`和`repeat_interleave(g, dim=1)`扩至`Hq`，且输出`out_bhsd`也通过`.contiguous()`拷贝 | [`0.5B/ops/attention/kernel.py#L315-L319`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/attention/kernel.py#L315-L319)、[`#L341`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/attention/kernel.py#L341)、[`#L354-L358`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/attention/kernel.py#L354-L358)、[`#L374`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/ops/attention/kernel.py#L374) |
| 0.5B `fused_cross_entropy_fwd_bwd` docstring声称去掉`per_token_loss`缓冲并原子累加loss | kernel内通过`tl.store`写入预分配的`per_row_loss`（无`tl.atomic_add`），host封装在PyTorch侧求`(per_row_loss * loss_mask_flat).sum() / valid_tokens` | [`0.5B/triton_kernels.py#L65-L66`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/triton_kernels.py#L65-L66)、[`#L93`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/triton_kernels.py#L93)、[`#L130-L136`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/triton_kernels.py#L130-L136)、[`#L163-L176`](https://github.com/OpenBMB/ForgeTrain/blob/236f4f9d5651c47598f2a459ac0ddc4aa4a4e594/exports/train_engine_0.5B/src/training_engine_tensor/triton_kernels.py#L163-L176) |

## 十、三层接入契约汇总

回到开头的问题：**自研kernel怎样才能真正进入端到端训练？** ForgeTrain给出的工程答案不是抽象出一套大而全的通用插件框架，而是把接入拆成三层可以逐项核对的契约：

- **选择层**：`EngineConfig`冻结行为开关，`register.toml`与`op_dispatcher`冻结op版本，wrapper在每个callsite用`None`或异常表达能否走自研。代价是配置来源多、命名会随引擎分岔；收益是每个热点都能单独开关、单独回退、单独定位。
- **ABI层**：0.5B用`fwd`返回张量、`bwd`返回`(d_input, d_weight)`，梯度经`_emit`上交；8B用`fwd`/`dgrad`/`wgrad`三向约定，wgrad直接累加进预分配FP32 `out_buf`（`grad_buffer`的view）。这一层决定了通信层能否按bucket直接发reduce-scatter，也决定了CUDA Graph能否捕获backward。
- **生命周期层**：wgrad落在哪条stream、bucket何时ready、`aux_ctx`保存哪些字段、`lse`采用何种对数约定、scalar参数在图捕获时是否会冻结在捕获步、预编译是否覆盖真实生产shape。这些属于调度与同步边界，但任何一项漏掉，线上都会表现为掉速、报错或隐蔽的数值偏差。

三层契约也解释了两套引擎为何独立导出：0.5B是探索面更宽的实验场（5个GEMM、完整attention前后向、多粒度图捕获、分片优化器），8B是收窄到TP=2/DP=4生产主线的实现（两个GEMM热点、attention forward DSL、bucket RS + Adam/AG pipeline）。两者共享设计思路与部分接口形态，但模型几何、并行拓扑与验证目标不同，强行抽象成一个共享核心库未必划算。迁移这套接入方案时，先按目标框架核对选择、ABI、生命周期三层契约，再动手写或接入自定义kernel；顺序反了，单算子再快也难以稳定接入训练流水线。

## 源码基线与核验范围

- **源码基线**：`OpenBMB/ForgeTrain` @ `236f4f9d5651c47598f2a459ac0ddc4aa4a4e594`，文中全部GitHub代码链接、函数签名、配置默认值、注册表版本与代码块均对照该提交逐项核验。
- **分析范围**：本文为静态源码走读与张量几何核算，未在H100 GPU上编译运行CuTeDSL/Triton kernel、stress test或CUDA Graph捕获；README与源码注释中的MFU、算子峰值MFU及冷启动预编译耗时均标注为作者报告，前反向34/36 MiB的布局拷贝量按TP=2单卡张量形状核算。

# ms-swift的MCore Bridge与多维并行：从HF权重到Megatron执行

我最初读ms-swift的并行配置时，被三个名字绕了很久：`--sequence_parallel`、`--sequence_parallel_size`和`--context_parallel_size`。前两个只差一个后缀，含义却完全不同；第三个参数会在`MegatronBaseArguments.__post_init__`中同步给模板的`sequence_parallel_size`，但它背后跑的又不是`swift/sequence_parallel`那套Ulysses/Ring实现。再加上`--tensor_model_parallel_size`、`--pipeline_model_parallel_size`、`--expert_model_parallel_size`，很容易让人以为所有并行都在同一个层里被统一切分。

实际上ms-swift有两条不同的训练路径。`megatron sft`走Megatron-Core，模型和并行都由MCore Bridge接到Megatron上；`swift sft`/`swift rlhf`走HuggingFace Trainer，序列并行由ms-swift自己的`swift/sequence_parallel`实现。把这两条路径分开之后，每个参数切分哪一维、在哪一层生效、触发什么通信，才容易追踪。

本文聚焦ms-swift的MCore Bridge与TP/PP/CP/Ulysses+Ring并行机制，第8节对比Axolotl的并行策略。EP+FSDP的通用参数与显存账本可以回看[training-backend-landscape/readme.md](../../rlhf/training-backend-landscape/readme.md)，FSDP2基础在[torch/fsdp2/readme.md](../fsdp2/readme.md)。

路线图：

1. 先分清`megatron sft`与`swift sft`两条路径，以及三个容易混淆的"SP/CP"参数；
2. 看MCore Bridge为什么存在、它在外部包里接手了什么、ms-swift自己还保留哪些职责；
3. 沿TP、PP、CP、Ulysses/Ring四组机制看各自切什么、发什么通信、配置在哪生效；
4. 给出校验链、与Axolotl CP的机制对照，以及代码边界与验证口径。

## 1. 两条训练路径与三个"SP/CP"

先列出两条路径的入口，后面的概念归属就清楚了：ms-swift的仓库里同时存在两套训练管线。

- **Megatron路径**：`megatron sft`、`megatron rlhf`、`megatron export`，入口在`swift/megatron/pipelines/train/*.py`与`swift/megatron/trainers/*.py`。它用`MegatronArguments`解析并行参数，调用`initialize_megatron`初始化`mpu`，由`mcore_bridge`构建Megatron模型，训练循环交给Megatron-Core的`get_forward_backward_func`。
- **HF路径**：`swift sft`、`swift rlhf`，入口在`swift/pipelines/train/*.py`与`swift/trainers/*.py`。它加载HF模型，训练循环由HuggingFace/Accelerate驱动；当`--sequence_parallel_size > 1`时，`sequence_parallel.prepare(...)`会改写注意力和输入切分，启用`swift/sequence_parallel`里的Ulysses + Ring实现。

这两条路径共享数据模板、模型注册和部分训练框架，但并行机制各自独立。把关键词按归属列出来，分工一目了然：

| 参数 | 作用路径 | 实际含义 | 生效位置 |
| --- | --- | --- | --- |
| `--tensor_model_parallel_size` | Megatron路径 | 层内矩阵切分（TP） | `mpu.initialize_model_parallel` + Megatron模型 |
| `--pipeline_model_parallel_size` | Megatron路径 | 按层切stage（PP） | 同上 |
| `--expert_model_parallel_size` / `--expert_tensor_parallel_size` | Megatron路径 | MoE专家并行/专家TP（EP/ETP） | 同上 |
| `--sequence_parallel` | Megatron路径 | Megatron的TP-SP（沿TP切序列、层内all-gather） | Megatron-Core；要求TP>1 |
| `--context_parallel_size` | Megatron路径 | 上下文并行（CP）；数据按`2×CP` zigzag切，注意力内部由Megatron-Core处理 | `mpu` + `get_batch_on_this_cp_rank` |
| `--sequence_parallel_size` | HF路径 | ms-swift自研Ulysses + Ring序列并行 | `swift/sequence_parallel/ulysses.py` |

这里最容易被误读的是`--context_parallel_size`。`MegatronBaseArguments.__post_init__`里有一行`self.sequence_parallel_size = self.context_parallel_size`（[megatron_base_args.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/arguments/megatron_base_args.py#L39-L43)），但它只是把CP大小同步给数据模板，供`_get_megatron_cp_length`/`_handle_megatron_cp`按`2×CP`做padding，并不会调用`swift/sequence_parallel.prepare`。常见误读是把"CP等价于Sequence Parallel"当作全局结论：这只在HF路径上成立，在Megatron路径上必须拆成两层，CP是Megatron的上下文并行，`sequence_parallel_size`只是传给模板的长度参数。

<div align="center">
  <img src="./pics/mcore-bridge-dual-path.svg" alt="ms-swift Megatron路径与HF路径的双轨并行架构与参数归属" width="100%">
</div>

这张图也解释了为什么两条路径的"并行"不能混着谈：Megatron路径把切分、通信和调度都交给Megatron-Core与外部包`mcore-bridge`，ms-swift主要做配置校验、桥接调用和训练胶水；HF路径的并行实现则完整落在ms-swift自己的`swift/sequence_parallel/`里。

## 2. 为什么需要MCore Bridge

第1节把两条路径分开之后，Megatron路径最关键的一环就浮现出来：HF的权重、配置和模块命名如何变成Megatron-Core能训练的模型。这一节先看桥要解决的格式与布局差异，再看它在代码中的模块归属与生命周期。

### 2.1 它解决的是"格式与布局"问题

Megatron-Core的模型不是按HuggingFace的模块命名和参数布局组织的，最直接的差异集中在五类：

- **权重格式**：HF侧是safetensors（单文件或分片+`model.safetensors.index.json`），Megatron侧是`torch_dist`检查点或`mp_rank_*/model_optim_rng.pt`这样的分片；
- **权重布局**：HF的attention通常是`q_proj/k_proj/v_proj`分开，Megatron是`linear_qkv`融合；MLP的`gate_proj/up_proj`在Megatron侧融合为`linear_fc1`；MoE专家在HF侧可能按`experts.{i}.gate_proj`分散，Megatron侧则按专家维聚合；
- **词表**：Megatron要求词表大小对齐到`TP × make_vocab_size_divisible_by`，HF模型不必；加载和保存时要把`true_vocab_size`之外的部分裁掉或补齐；
- **PP层映射**：HF是一串连续的decoder layer，Megatron要按PP stage/VPP把layer分配到不同rank，第一个stage还可能包含embedding或视觉编码器等不均匀负载；
- **LoRA与RLHF**：LoRA的`A/B`增量权重在TP/EP切分下和全量权重的切法不同；GRPO/GKD还需要`Megatron→vLLM`的权重同步，要求bridge能流式导出权重。

如果没有这一层，用户训练一次就要手工跑"HF→Megatron转换脚本"、"配并行"、"训练"和"转回HF"四步。MCore Bridge的价值就是把这条链路收敛成"直接用`--model Qwen/...`加载safetensors、训练完直接`save_safetensors`"，ms-swift官方文档对此有明确说明：[Mcore-Bridge.md](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/docs/source/Megatron-SWIFT/Mcore-Bridge.md#L1-L16)。

### 2.2 桥接实现位于独立包`mcore-bridge`

在源码结构上，桥接实现已经从ms-swift仓库抽离为独立的`mcore-bridge`包，同时参数目录也位于`swift/megatron/arguments/`。`swift/megatron/init.py`直接校验外部包版本并导入`GPTBridge`：

```python
# swift/megatron/init.py:123-130
def _patch_mcore_bridge():
    require_version('mcore-bridge>=1.3.0', 'please install mcore-bridge via `pip install mcore-bridge -U`')
    import mcore_bridge
    from mcore_bridge import GPTBridge
    logger.info(f'mcore_bridge.__version__: {mcore_bridge.__version__}')
    origin_save_weights = GPTBridge.save_weights
    ...
```

[源码位置](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/init.py#L123-L130)

`init_megatron_env`会在初始化Megatron环境时调用这个patch，随后依次装上P2P和PyTorch DCP读取器的补丁（[init.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/init.py#L211-L228)）。`_patch_mcore_bridge`保留了原`GPTBridge.save_weights`的调用，再在保存权重之后追加HF配置、PEFT adapter config和processor相关文件的保存，这也是`save_safetensors`输出的目录能被`transformers`/vLLM直接识别的原因。早期位于仓库内的`gpt_bridge.py`与`io_utils.py`等转换实现现已归属独立仓库[modelscope/mcore-bridge](https://github.com/modelscope/mcore-bridge)，ms-swift仓库只保留调用点与补丁。

### 2.3 桥在ms-swift里的生命周期

把桥接进训练循环的入口在[`swift/megatron/trainers/base.py`](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/trainers/base.py#L184-L201)：

```python
# swift/megatron/trainers/base.py:184-201
def prepare_model(self):
    args = self.args
    self.unwrapped_models = get_mcore_model(args, self.template.config)
    self.config = self.unwrapped_models[0].config
    logger.info(f'model_config: {self.config}')
    self.bridge = self.config.bridge
    self.peft_models = self._prepare_peft_model(self.unwrapped_models)
    self.wrapped_models = wrap_model(args, self.unwrapped_models)

def _prepare_peft_model(self, models):
    args = self.args
    if args.mcore_model is None:
        self.bridge.load_weights(models, args.model_dir)
    peft_models = [prepare_mcore_model(args, model) for model in models]
    if args.tuner_type == 'lora' and args.adapters and args.mcore_adapter is None:
        assert len(args.adapters) == 1, 'Currently only support one adapter.'
        self.bridge.load_weights(models, args.adapters[0], peft_format=True, adapter_name='default')
    return peft_models
```

[源码位置](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/trainers/base.py#L184-L201)

这里有三个生命周期细节。第一，`get_mcore_model`返回的是一个模型列表（VPP场景下会有多个chunk），`config.bridge`是挂在Megatron模型config上的桥对象，而非ms-swift单独维护的全局单例。第二，当用户传入`--mcore_model`（`torch_dist`格式）时，`load_weights`会被跳过，改走Megatron的checkpoint加载；只有传`--model`（safetensors）时才由bridge执行HF→Megatron转换。第三，LoRA的加载同样经过bridge（`peft_format=True, adapter_name='default'`），如果用户同时给了`--mcore_adapter`，说明权重已经是Megatron格式，也会跳过转换。

导出侧落在`save_weights`与`export_weights`两处：训练保存safetensors时调用`self.bridge.save_weights(...)`，RLHF向vLLM同步权重时用`self.bridge.export_weights(...)`产出参数名到张量的迭代器（[trainers/base.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/trainers/base.py#L762-L796)、[rollout_mixin.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/trainers/rollout_mixin.py#L382-L423)）。`megatron export`的HF→mcore与mcore→HF独立转换也复用同一组接口（[convert.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/convert.py#L52-L56)、[convert.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/convert.py#L88-L101)）。

## 3. Bridge如何把HF模型变成Megatron模型

上一节确认了桥位于外部包并通过`config.bridge`挂在模型上；它构造模型时依赖的配置入口是`get_mcore_model_config`。`get_mcore_model`在[`swift/megatron/model/utils.py`](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/model/utils.py#L38-L84)里做两件事：先用`hf_to_mcore_config(hf_config)`把HF config转换成Megatron侧的基础字段，再把`MegatronArguments`里所有与`ModelConfig`同名的参数覆盖进去，最后构造`ModelConfig`。这段代码直接展示了哪些配置会进入模型：

```python
# swift/megatron/model/utils.py:38-54
def get_mcore_model_config(args, hf_config):
    kwargs = hf_to_mcore_config(hf_config)
    kwargs['mcore_model_type'] = args.megatron_model_meta.model_type
    kwargs['hf_config'] = hf_config
    for f in fields(ModelConfig):
        key, value = f.name, getattr(args, f.name, None)
        if value is None or isinstance(value, (list, tuple)) and len(value) == 0:
            continue
        kwargs[key] = value

    if args.task_type == 'seq_cls':
        ...
    kwargs['params_dtype'] = args.torch_dtype
    kwargs['num_layers_in_first_pipeline_stage'] = args.decoder_first_pipeline_num_layers
    kwargs['num_layers_in_last_pipeline_stage'] = args.decoder_last_pipeline_num_layers
```

[源码位置](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/model/utils.py#L38-L54)

这里有两个设计点。一是`for f in fields(ModelConfig)`的泛化覆盖：只要`MegatronArguments`里出现与`ModelConfig`同名的字段就会自动透传，新增并行布局参数时无需逐项手写映射。二是`decoder_first_pipeline_num_layers`/`decoder_last_pipeline_num_layers`被显式映射到`num_layers_in_first/last_pipeline_stage`，用于处理"PP层数不能被stage数整除"或"多模态模型首stage显存偏重"时的非均匀切分；如果模型没有MoE（`num_moe_experts is None`），代码会把`expert_model_parallel_size`与`expert_tensor_parallel_size`强制设成1（[model/utils.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/model/utils.py#L64-L68)），避免给dense模型留下无意义的EP配置。

随后`get_mcore_model`把`ModelConfig`交给`mcore_bridge`的`_get_mcore_model`，并把`config.bridge`挂到返回模型的config上（[model/utils.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/model/utils.py#L80-L84)）。在此之前，`mpu.initialize_model_parallel`必须先建立TP/PP/CP/EP/ETP进程组，否则模型构建时无法获取对应的并行组。

权重转换的内部细节（QKV融合、MLP融合、MoE分组、词表裁剪、PP层广播、LoRA增量）位于独立包`mcore-bridge`内，下文聚焦ms-swift侧的配置注入与生命周期调用点。ms-swift通过`ModelConfig`同时传入`hf_config`与`mcore_model_type`，加载时由bridge决定如何按TP/PP/EP切分，导出时由bridge负责把分片重新拼回HF名称。**桥接层知道目标并行布局，ms-swift只负责把布局参数传进去。**

## 4. TP：切矩阵的哪一维，通信发在哪

在Megatron路径里，TP的切分对象是层内矩阵，它与序列维上的SP/CP是两套正交的切法。按Megatron的惯例，`ColumnParallelLinear`把输出维切到TP组上（QKV投影、FC1属于这一类），`RowParallelLinear`把输入维切到TP组上（attention输出投影、FC2属于这一类），层归一化与embedding等小参数通常复制。一次MLP前向里，column-parallel侧各rank独立算出各自那段输出，row-parallel侧在K维上做局部乘加后，需要通过TP组all-reduce汇总部分和，反向则对应all-reduce/reduce-scatter与all-gather。Megatron的`--sequence_parallel`正是为TP配套设计的：它把LayerNorm/Dropout这些原本在TP间复制的激活区段改成按序列切分，在column-parallel前all-gather、在row-parallel后reduce-scatter，用来省掉各TP rank重复保存的激活显存。

在ms-swift这一层，TP的"配置生效"与"通信可见性"有六处直接落点：

- `MegatronArguments`里`tensor_model_parallel_size`默认1，`sequence_parallel`默认`False`；若开了`sequence_parallel`但`TP<=1`，代码会将其静默关闭；若开了`tp_comm_overlap`却没开`sequence_parallel`，会直接报错（[megatron_args.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/arguments/megatron_args.py#L790-L794)）。这说明TP-SP与TP的通信重叠都挂在`sequence_parallel`开关上。
- DP大小由`world_size // (TP × PP × CP)`算出，EP不参与这个除法（[megatron_args.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/arguments/megatron_args.py#L799-L815)）。Megatron-Core会为专家层单独构建专家网格`expert_data_parallel_size = world_size // (ETP × EP × PP)`（专家网格不含CP轴，参见[Megatron-LM parallel_state.py](https://github.com/NVIDIA/Megatron-LM/blob/4fe0daffe4fc45efc231efc7b5bfc3018d81d516/megatron/core/parallel_state.py#L869-L895)），因此常见误区里的`DP = world_size / (TP × PP × EP × CP)`并不符合实现。随后的`global_batch_size % (micro_batch_size × data_parallel_size)`校验与`num_microbatches`计算都建立在这个DP之上。
- 词表并行是TP最直接的"通信可见"场景。RLHF里要在TP切分的logits上算log_softmax、entropy和KL，`vocab_parallel_utils.py`的做法是先all-reduce全局max保证数值稳定，再all-reduce `exp`的和，最后用全局统计量归一化（[vocab_parallel_utils.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/trainers/vocab_parallel_utils.py#L19-L53)）。
- 精度验证与转换路径里，`forward_step_helper`拿到logits后若`TP>1`且不是`seq_cls`，会调用`gather_from_tensor_model_parallel_region`把词表维拼回来（[convert_utils.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/utils/convert_utils.py#L265-L274)），这是TP发生在输出层的一次具体通信。
- MoE下TP还有专家维度的变体：`expert_tensor_parallel_size`单独控制专家层内的TP，`expert_model_parallel_size`控制专家在rank间的分布，`tensor_model_parallel_size`与它们互不替代。
- 序列长度在TP-SP/CP下需要对齐：`get_padding_to`在TP-SP时按TP对齐，在CP时再乘CP，开启blockwise FP8时再乘128，开启FP8/FP4则乘16，若attention backend是`fused`还会至少对齐到64（[utils.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/utils/utils.py#L208-L223)）。这些对齐规则解释了为什么改动TP/CP或精度配置会连带改变batch的序列长度。

权重按参数类型切分到各TP rank、保存时再从TP组gather回来的逻辑位于`mcore-bridge`内部。ms-swift侧的验证实例是`megatron export`示例：同一模型分别以`TP=2, EP=2, PP=2`执行HF→mcore与mcore→HF，说明bridge的转换入口确实接收目标并行布局并产出对应分片（[Mcore-Bridge.md](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/docs/source/Megatron-SWIFT/Mcore-Bridge.md#L177-L204)）。LoRA在TP下同样由bridge处理，`LoraParallelLinear`直接从`mcore_bridge`导入（[trainers/base.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/trainers/base.py#L13)），`prepare_mcore_model`在加载权重之后决定哪些参数可训练（[utils.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/utils/utils.py#L173-L186)）。

## 5. PP与VPP：按层切，按stage传激活

TP切分的是层内矩阵，PP切分的则是层与层之间的归属。`pipeline_model_parallel_size`把层均匀分到各stage；`decoder_first_pipeline_num_layers`/`decoder_last_pipeline_num_layers`可以单独指定首尾stage的层数，用来处理"层数除不尽"或"首stage还带视觉编码器导致显存偏大"的情况；`pipeline_model_parallel_layout`则允许直接写一个stage布局字符串，代码会解析出stage数并推导VPP大小（[megatron_args.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/arguments/megatron_args.py#L849-L867)）。`virtual_pipeline_model_parallel_size`是VPP的显式入口；在ms-swift当前校验中，如果没有启用VPP，代码会将`overlap_p2p_comm`与`align_param_gather`统一关闭。

进程组和调度位于Megatron-Core内。`_initialize_mpu`把TP、PP、VPP、CP、EP、ETP一起传给`mpu.initialize_model_parallel`：

```python
# swift/megatron/utils/megatron_lm_utils.py:65-82
if mpu.model_parallel_is_initialized():
    logger.info('model parallel is already initialized')
else:
    distributed_timeout_minutes = args.ddp_timeout // 60
    with _patch_megatron_timeout(distributed_timeout_minutes):
        mpu.initialize_model_parallel(
            args.tensor_model_parallel_size,
            args.pipeline_model_parallel_size,
            args.virtual_pipeline_model_parallel_size,
            context_parallel_size=args.context_parallel_size,
            expert_model_parallel_size=args.expert_model_parallel_size,
            expert_tensor_parallel_size=args.expert_tensor_parallel_size,
            distributed_timeout_minutes=distributed_timeout_minutes,
        )
```

[源码位置](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/utils/megatron_lm_utils.py#L65-L82)

训练循环由`get_forward_backward_func()`返回的调度器执行，`forward_step_func=self.forward_step`负责产出一个stage的输出与loss function，调度器负责在stage之间发P2P激活并决定哪些micro-batch先做前向或反向（[trainers/base.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/trainers/base.py#L878-L898)）。`--overlap_p2p_comm`会把P2P通信与计算重叠，但前提是启用VPP。DP侧的all-reduce和参数all-gather由`DistributedDataParallel`与分布式优化器负责，`overlap_grad_reduce`、`overlap_param_gather`也是Megatron侧的开关。

ms-swift在PP上有两处显式胶水。第一是P2P的兼容补丁：`_batched_p2p_ops`把`group`强制设为`None`，以适配不同版本的Megatron-Core（[init.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/init.py#L24-L33)）。第二是"只有最后一个stage需要标签"：`get_batch_on_this_pp_rank`在非最后一个PP stage上把`labels`和`loss_scale`清空，只在最后一个stage保留（[trainers/utils.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/trainers/utils.py#L18-L31)）。这与`forward_step`返回`(output_tensor, loss_func)`的协议配合：前几个stage只传激活，最后一个stage才调`loss_func`。如果要在自定义trainer里支持PP，关键是不要在非last stage上依赖labels或loss，也不要重复计算loss。

RLHF侧还有一条额外约束：GRPO在计算reference model的logprob时会断言`len(ref_models) == 1`，即当前不支持VPP（[grpo_trainer.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/trainers/grpo_trainer.py#L969-L972)）。整体来看，PP的非均匀层分配、VPP调度与P2P通信都由Megatron-Core与`mcore-bridge`承担，ms-swift聚焦于"配置→mpu→调度→loss归属"这条边界链，而仓库里`examples/megatron/mcore_bridge/full/moe.sh`等脚本中的`decoder_first_pipeline_num_layers`取值可作为配置范例参考。

## 6. Megatron路径的CP：数据怎么切，loss怎么合

CP在Megatron路径里由`context_parallel_size`控制。`mpu.initialize_model_parallel(..., context_parallel_size=...)`建好CP组后，每个CP rank并不是拿到整条序列，而是拿`2×CP`切分后的两段：`get_batch_on_this_cp_rank`对`labels`、`position_ids`、`loss_scale`、`input_ids`等字段调用`split_cp_inputs`，并显式注释了"直接按CP均分会因为causal mask导致后段负载更重，所以先切成`2×CP`块，再把首尾配对给同一rank"（[megatron_lm_utils.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/utils/megatron_lm_utils.py#L682-L707)）：

```python
# swift/megatron/utils/megatron_lm_utils.py:682-707
def get_batch_on_this_cp_rank(args, batch: Dict[str, Any]):
    cp_size = mpu.get_context_parallel_world_size()
    if cp_size > 1:
        keys = ['labels', 'position_ids', 'loss_scale']
        if not args.is_multimodal:
            keys.append('input_ids')
        packed_seq_params = batch.get('packed_seq_params')
        for key, val in batch.items():
            if key not in keys:
                continue
            if args.task_type == 'seq_cls' and key == 'labels':
                continue
            if val is not None:
                batch[key] = split_cp_inputs(val, getattr(packed_seq_params, 'cu_seqlens_q', None), -1)
    return batch
```

[源码位置](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/utils/megatron_lm_utils.py#L682-L707)

数据模板会先把序列补到`2×CP`的倍数：`_handle_megatron_cp`对`input_ids`、`labels`、`loss_scale`补padding，`_get_megatron_cp_length`用`ceil(length / (cp_size*2)) * (cp_size*2)`计算目标长度（[template/base.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/template/base.py#L1481-L1500)）；在`padding_free`模式下，`position_ids`的padding段还会按`0..2*cp-1`循环填充，让varlen模式能通过`position_ids`构造出的`cu_seqlens`区分补齐段（[template/base.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/template/base.py#L1887-L1900)）。这套`2×CP`的zigzag规则和HF路径的Ring分片思路一致，但实现各自独立：Megatron路径的注意力内部CP由Megatron-Core完成，ms-swift负责数据布局、`packed_seq_params`与loss聚合。

loss侧的CP处理分散在具体trainer里：例如DPO在启用`rpo_alpha`且`context_parallel_size > 1`时，会对`[sum_loss, token_count]`构成的`nll_loss`做CP组all-reduce，再以`nll_loss[0] / nll_loss[1]`按有效token数归一化；此外在loss返回前还会无条件执行`loss = loss / mpu.get_context_parallel_world_size()`，源码注释标注为`# fix megatron-lm bug`（[dpo_trainer.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/trainers/dpo_trainer.py#L48-L75)）。GKD/GRPO也会在CP组上reduce `num_valid`、`total_loss`与统计量（[gkd_trainer.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/trainers/gkd_trainer.py#L530-L544)）。这说明**CP不只是注意力在切序列，训练目标也必须知道每个token在CP组上只算了一份**；如果自定义loss漏掉了CP组归约与归一化，聚合后的loss和梯度会随CP规模失真。

精度验证路径更直白地暴露了CP的通信语义：`convert_utils`在`CP>1`时对logits调用`gather_from_sequence_parallel_region(..., group=mpu.get_context_parallel_group())`，再执行`_undo_attention_load_balancing`（[convert_utils.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/utils/convert_utils.py#L265-L274)）。"attention load balancing"对应的就是上面`2×CP`的首尾分块方式，把各CP rank的logits拼回来时必须先撤销这种重排，才能和HF的输出对齐。

从配置角度，一个带CP的Megatron作业可以同时开启TP、PP、EP和CP，例如仓库里的GKD示例使用`--tensor_model_parallel_size 2 --pipeline_model_parallel_size 2 --context_parallel_size 2`（[gkd/dense.sh](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/examples/megatron/rlhf/gkd/dense.sh#L10-L17)），GRPO的MoE示例则采用`CP=2, TP=2, EP=4, PP=2`（[moe_colocate_lora.sh](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/examples/megatron/grpo/moe_colocate_lora.sh#L1-L13)）。按当前代码的DP公式，`world_size = 8`时GKD示例的DP为`8/(2×2×2)=1`，GRPO示例的DP也为`8/(2×2×2)=1`；GRPO的`EP=4`走专家层网格（ETP默认1，`EDP = 8/(1×4×2) = 1`），并不是在DP里再切一刀。这类示例说明多维并行要求`world_size`分别被密集网格`(TP×PP×CP)`与专家网格`(ETP×EP×PP)`整除，而不是把所有并行度直接连乘。

## 7. HF路径的SP：GCD分解与Ulysses/Ring

前面几节的CP是Megatron路径的数据与loss胶水；HF路径的Ulysses/Ring则是ms-swift内部的一套完整实现，入口是`--sequence_parallel_size`。两者都会把序列切到多张卡上，但谁切头、谁切序列、谁发all-to-all完全不同。

### 7.1 一个参数拆成sp与rp

HF路径由`--sequence_parallel_size N`触发。`SequenceParallel.prepare`在模型加载后执行，读入`N`和模型头数，初始化DeviceMesh，并patch注意力与输入切分。最核心的分解只有两行：

```python
# swift/sequence_parallel/ulysses.py:719-748
def _init_device_mesh(self):
    rank, local_rank, world_size, local_world_size = get_dist_setting()
    self.dp_world_size = world_size // self.world_size

    # 1. SP size is the greatest common divisor of num_heads and world_size.
    sp_world_size = math.gcd(self.num_heads, self.world_size)
    self.sp_world_size = sp_world_size

    # 2. RP size is the remaining factor of the model parallel world size.
    rp_world_size = self.world_size // self.sp_world_size
    self.rp_world_size = rp_world_size

    if self.rp_world_size > 1:
        self.device_mesh = init_device_mesh(
            get_device().split(':')[0],
            mesh_shape=(self.dp_world_size, self.rp_world_size, self.sp_world_size),
            mesh_dim_names=('data', 'ring', 'sequence'))
    else:
        self.device_mesh = init_device_mesh(
            get_device().split(':')[0],
            mesh_shape=(self.dp_world_size, self.sp_world_size),
            mesh_dim_names=('data', 'sequence'))
```

[源码位置](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L719-L748)

`sp_world_size = gcd(num_heads, N)`保证Ulysses的头切分永远整除，`rp_world_size = N // sp_world_size`把剩下的因子交给Ring在序列维切分，`dp_world_size = world_size // N`是数据并行。这样`N`不再需要整除头数：例如头数为32、`N=24`时得到`sp=8, rp=3`；`N=7`时得到`sp=1, rp=7`，退化成纯Ring。[`codes/gcd_split_check.py`](./codes/gcd_split_check.py)复算了这张表：`N=7/12/24/48`分别得到`sp/rp = 1/7、4/3、8/3、16/3`，全部满足`sp | 32`且`sp×rp=N`。

这里有一个容易忽略的实现口径：`prepare`读取`num_heads`时**优先取`num_key_value_heads`，取不到才回退到`num_attention_heads`**（[ulysses.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L419-L423)）。对GQA模型，这意味着`sp`的上限由KV头数决定，而不是Q头数。以`num_q=32, num_kv=2`为例，`N=8`时`gcd(2,8)=2`，实际得到`sp=2, rp=4`，而不是按Q头算出来的`sp=8, rp=1`。`single_all_to_all`仍然校验Q头数能否被`seq_world_size`整除（[ulysses.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L64-L79)）；由于`sp`整除KV头且Q头通常是KV头的整数倍，该条件自动满足。直接拿Q头数做估算会高估GQA模型的Ulysses并行度`sp`。

### 7.2 先Ulysses，再Ring

`DistributedAttention`是注意力层的包装器，执行顺序直接写在注释里：`gather ulysses first, ring-attention next`。先看它的主流程：

```python
# swift/sequence_parallel/ulysses.py:118-155
def forward(self, query, key, value, attention_mask, *args, **kwargs):
    if self.sequence_parallel.world_size == 1:
        return self.local_attn(query, key, value, attention_mask, *args, **kwargs)

    # gather ulysses first, ring-attention next
    if self.sequence_parallel.sp_world_size > 1:
        query_layer = _SeqAllToAll.apply(self.sequence_parallel.sp_group, query, self.scatter_idx, self.gather_idx)
        key_layer = _SeqAllToAll.apply(self.sequence_parallel.sp_group, key, self.scatter_idx, self.gather_idx)
        value_layer = _SeqAllToAll.apply(self.sequence_parallel.sp_group, value, self.scatter_idx, self.gather_idx)
    else:
        query_layer, key_layer, value_layer = query, key, value

    if self.sequence_parallel.rp_world_size > 1:
        kwargs.pop('position_ids', None)
        position_ids = self.sequence_parallel.real_position_ids
        position_ids = self.sequence_parallel.pad(position_ids, padding_value=-1, position_ids=position_ids)
    else:
        position_ids = kwargs.pop('position_ids')
        if position_ids is not None:
            position_ids = self.sequence_parallel.gather(position_ids.contiguous(), dim=-1, position_ids=None)

    context_layer = self.local_attn(
        query_layer, key_layer, value_layer, attention_mask, *args, position_ids=position_ids, **kwargs)

    if self.sequence_parallel.sp_world_size > 1:
        output = _SeqAllToAll.apply(self.sequence_parallel.sp_group, context_layer, self.gather_idx,
                                    self.scatter_idx)
    else:
        output = context_layer
    return output
```

[源码位置](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L118-L155)

对Q/K/V各做一次`_SeqAllToAll`（`scatter_idx=2, gather_idx=1`），在混合模式下把`[B, S/(sp·rp), H, D]`变换为`[B, S/rp, H/sp, D]`（`rp=1`的纯Ulysses场景即`[B, S/sp, H, D] → [B, S, H/sp, D]`）；代价是每层Q/K/V各一次all-to-all，算完再对输出做一次反向all-to-all。Ring分支不另做all-to-all，而是把`local_attn`换成zigzag ring的varlen attention：`position_ids`先按`rp_world_size`做zigzag pad，`real_position_ids`用来处理mrope（多模态模型的文本位置不是简单的`0..S-1`）。纯Ulysses分支则直接通过`sequence_parallel.gather`把各sp rank的`position_ids`拼成完整序列，不再手工调用`all_gather_into_tensor`。

<div align="center">
  <img src="./pics/ulysses-ring-tensor-layout.svg" alt="Ulysses与Ring混合序列并行的GCD分解、张量形状变换与Zigzag首尾配对" width="100%">
</div>

zigzag的分片规则在`_split_packed`里。每个packed子序列先切成`2×rp`份，当前rank取`[rp_rank]`和`[2*rp-1-rp_rank]`两段：

```python
# swift/sequence_parallel/ulysses.py:558-574
def _split_packed(self, value, cu_seqlens, dim=1):
    """Split and re-group in zigzag"""
    local_values = []
    for i in range(len(cu_seqlens) - 1):
        start, end = cu_seqlens[i], cu_seqlens[i + 1]
        sub_value = value[:, start:end] if dim == 1 else value[..., start:end]
        local_value = sub_value.chunk(2 * self.rp_world_size, dim=dim)
        local_values.extend([
            local_value[self.rp_rank],
            local_value[2 * self.rp_world_size - 1 - self.rp_rank],
        ])
    return torch.cat(local_values, dim=dim).contiguous()
```

[源码位置](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L558-L574)

当`rp=4`时，8个chunk的归属是rank 0拿`[0,7]`、rank 1拿`[1,6]`、rank 2拿`[2,5]`、rank 3拿`[3,4]`（与`codes/gcd_split_check.py`的复算一致）。这样每个rank都同时持有序列头尾各一段：头段查询只看本地及更早的K/V，尾段查询会看所有更早的K/V，因果掩码下的计算量因此更均衡。`split`在`rp>1`时要求`cu_seqlens`的每个累计长度都能被`2×rp`整除，因此`prepare`在`rp>1`且`padding_free=False`时会直接抛出`NotImplementedError`（[ulysses.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L449-L451)）。

### 7.3 Ring的KV轮转与LSE合并

Ring前向实现在`zigzag_ring_flash_attn_varlen_forward`。它先把`cu_seqlens`和`max_seqlen`除以ring world size（因为每个rank只持有本地段），随后在`step in range(rp)`里循环：先发起下一块K/V的P2P发送/接收，再根据`step`与当前rank的关系选择"全部Q × 本地K/V（causal）"、"全部Q × K/V前半（noncausal）"或"Q后半 × 全部K/V（noncausal）"三种注意力，最后用`update_out_and_lse`把当前块合并进累积输出（[zigzag_ring_attn.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/zigzag_ring_attn.py#L305-L385)）。`codes/gcd_split_check.py`对`rp=4`复算了每个rank的step形态：rank 0只有step 0走causal，后三步都是`q_tail × kv_all`；rank 3则在step 0后连续三步走`q_all × kv_front`。这解释了为什么causal的ring计算不会简单地按"rank顺序"递增，而是按zigzag配对切换计算区间。

<div align="center">
  <img src="./pics/zigzag-ring-timeline.svg" alt="Zigzag Ring Forward四卡调度矩阵、P2P通信重叠与LSE合并规则" width="100%">
</div>

LSE合并是Ring的正确性核心。两个block的softmax不能直接相加，必须按`logsumexp`重新归一化；代码用`sigmoid(block_lse - lse)`避免直接`exp`溢出，并用`logsigmoid`更新`lse`：

```python
# swift/sequence_parallel/zigzag_ring_attn.py:86-99
if out is None:
    out = block_out.to(torch.float32)
    lse = block_lse.transpose(-2, -1).unsqueeze(dim=-1)
    sig_diff = None
else:
    block_out = block_out.to(torch.float32)
    block_lse = block_lse.transpose(-2, -1).unsqueeze(dim=-1)
    diff = block_lse - lse
    sig_diff = torch.sigmoid(diff)
    out = out - sig_diff * (out - block_out)  # (..., D)
    lse = lse - F.logsigmoid(lse - block_lse)  # (..., 1)
return out, lse, sig_diff
```

[源码位置](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/zigzag_ring_attn.py#L86-L99)

反向传播比前向多两步：先按同样的ring顺序重算一遍每个block的`out/lse/sig`并保存，再从最后一个step往前用`lse_grad`反推每一块的`grad_out`与`grad_lse`；最后再正向走一遍ring调用flash-attn的`_flash_attn_varlen_backward`，同时用另一个`RingComm`轮转`dk/dv`，并在`step <= rank`与`step > rank`时把梯度累加到不同的半段（[zigzag_ring_attn.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/zigzag_ring_attn.py#L388-L580)）。这段代码保留了多处`assert`和NaN检查，表明zigzag因果边界对索引对齐与数值稳定性要求较高。

通信原语`RingComm`非常薄：构造时算好`send_rank=(rank+1)%rp`、`recv_rank=(rank-1)%rp`，`send_recv`用`dist.P2POp(isend/irecv)`把每个张量的发送和接收配对，`commit`调用`batch_isend_irecv`，`wait`等待所有request完成；`send_recv_kv`把K和V各发一次再`commit`，因此每个ring step的通信是两次P2P的批处理（[utils.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/utils.py#L175-L225)）。与每层固定做Q/K/V及输出共4次all-to-all的Ulysses相比，Ring需要执行`rp-1`步KV P2P轮转，总通信量随`rp`线性增加，但不受头数整除约束；GCD分解的意义就是让"能整除头数的部分"尽量走Ulysses，"剩下的因子"才交给Ring。

### 7.4 输入切分、Loss聚合与边界

HF路径的输入切分分成两步。`prepare_inputs`在每次batch前把`position_ids`存成`extra_kwargs['text_position_ids']`，并调用`pad_and_split_inputs`对`labels`做pad与切分（[ulysses.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L782-L802)）；`_prepare_forward_hook`注册在语言模型forward之前，调用`pad_and_split_inputs`只对`input_ids/inputs_embeds/position_ids/attention_mask`做pad与切分，对`labels`和`loss_scale`传入的都是`None`（[ulysses.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L355-L383)、[ulysses.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L621-L711)）。`labels`在切分前会先`roll(-1)`，保证每个token的预测目标是下一个token，且边界与完整序列一致。对MoE模型，`_prepare_moe_aux_loss`还会给`router_logits`注册一个forward hook，先通过`GatherLoss`把各SP rank的router logits拼回完整序列，再截到`real_position_ids`的长度（[ulysses.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L385-L417)）。

loss侧的`GatherLoss`用`sequence_parallel.gather`把各rank的loss与labels拼回完整序列，反向时把梯度乘回`world_size`再split/pad回各rank（[utils.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/utils.py#L31-L63)）；`GatherTensor`则用于需要完整序列的指标或后处理（[utils.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/utils.py#L14-L28)）。训练入口在`swift sft`的`_prepare_model_tokenizer`里调用`sequence_parallel.prepare(...)`（[sft.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/pipelines/train/sft.py#L48-L54)），dataloader在`sequence_parallel_size>1`时改用`SequenceParallelDispatcher`，按`dp_rank`分片而不是按全world size分片，评估与训练都会走这条路径（[mixin.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/trainers/mixin.py#L1212-L1215)、[mixin.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/trainers/mixin.py#L1272-L1281)）。

这套实现的约束边界可以直接作为选型清单：

- **Ring必须padding-free**：`prepare`在`rp_world_size > 1 and not padding_free`时直接拒绝，且依赖FlashAttention的varlen接口；SDPA在`rp>1`时会抛出`SDPA does not support Ring attention`（[ulysses.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L328-L347)）。
- **序列长度要能对齐**：`split`要求`cu_seqlens`每个累计长度能被`2×rp`整除；`pad`在`rp>1`时按`world_size×2`对齐，并按每个packed子序列分别pad（[ulysses.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L461-L497)）。
- **不是所有注意力都能用**：`local_sdpa_attn`在`rp>1`时不可用；Qwen3.5的linear attention同样不支持派生出的ring，`model/models/qwen.py`在`rp_world_size>1`时直接抛错并提示把`--sequence_parallel_size`降到`sp_world_size`（[qwen.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/model/models/qwen.py#L1389-L1397)）。
- **头数约束**：`sp_world_size = gcd(num_kv_heads, N)`保证KV头可整除；如果模型存在跨头共享或其他非标准attention，还需要单独确认`single_all_to_all`的Q头整除条件。

## 8. 与Axolotl CP的机制对照

把两条路径拆解完之后，拿ms-swift的HF路径去对照Axolotl的Context Parallelism，核心分歧落在通信层次与头数约束上：同样是长序列训练，ms-swift用"Ulysses + Ring"两层，把`sp = gcd(num_kv_heads, N)`交给Ulysses、把余因子交给Ring；Axolotl则走纯Ring CP，按用户指定的CP大小直接切序列，并通过hook在Attention前后挂载Ring通信。下表从机制维度列出两者的差异：

| 维度 | ms-swift（HF路径） | Axolotl（纯Ring CP机制） |
| --- | --- | --- |
| 序列切分策略 | 先Ulysses头切，再Ring序列切（GCD分解） | 纯Ring，按用户CP配置切分序列 |
| 头数约束 | 只约束`sp`；`rp`吸收余因子 | 无头数整除约束 |
| 通信模式 | Ulysses all-to-all + Ring P2P | Ring P2P（KV轮转）+ 梯度侧all-gather |
| 负载均衡 | zigzag首尾配对 + 分step的causal选择 | 取决于具体Ring策略（均匀切分或zigzag） |
| 集成方式 | 改写`ALL_ATTENTION_FUNCTIONS`与模型mask/forward hook，配合`sequence_parallel`单例 | 通过hook机制挂接注意力 |
| 主要代价 | Ulysses的每层all-to-all；Ring通信随`rp`线性增长 | Ring通信随CP线性增长；大CP下长序列轮转轮次更多 |
| 适用判断 | KV头数与并行度有较大gcd时能压低Ring占比；否则退化为纯Ring | 并行度与头数互质，或偏好纯Ring低集成复杂度时更直接 |

通信同步次数（每层固定all-to-all轮次与`O(rp)`轮转步数）只反映拓扑复杂度；实际吞吐取决于头数、序列长度、互联带宽与通信重叠策略，需要针对具体硬件与模型实测确定。

## 9. 配置如何生效：一张表与几条校验

把常用配置按"在哪个路径生效"整理成表，便于对照启动脚本：

| 配置 | 路径 | 作用 | 校验/约束 |
| --- | --- | --- | --- |
| `--tensor_model_parallel_size N` | Megatron | TP切层内矩阵 | 与`--sequence_parallel true`搭配时需`TP>1`；`tp_comm_overlap`依赖`sequence_parallel` |
| `--pipeline_model_parallel_size N` | Megatron | PP切层；`decoder_first/last_pipeline_num_layers`可非均匀分配 | `decoder_first/last`必须`PP>1`；VPP必须`PP>1`；`0 < freeze_parameters_ratio < 1`与`PP>1`不兼容 |
| `--virtual_pipeline_model_parallel_size V` / `--pipeline_model_parallel_layout` | Megatron | VPP调度；布局字符串可推导VPP | 无VPP时`overlap_p2p_comm`、`align_param_gather`会被关闭 |
| `--context_parallel_size C` | Megatron | CP数据切分与注意力内CP | 模板按`2×C` pad；RLHF loss需在CP组上reduce；`sequence_parallel_size = C`仅用于模板 |
| `--sequence_parallel true` | Megatron | TP配套的序列并行与通信重叠 | `TP<=1`时被静默关闭；`tp_comm_overlap`依赖它 |
| `--expert_model_parallel_size E` / `--expert_tensor_parallel_size ET` | Megatron | MoE专家并行与专家TP | 无MoE时被强制设为1；EP不参与DP除法，Megatron-Core单独构建专家网格`EDP = world_size // (ETP × EP × PP)`（不含CP轴） |
| `--sequence_parallel_size N` | HF | Ulysses+Ring序列并行 | `sp = gcd(num_kv_heads, N)`；Ring需要`padding_free`和FlashAttention varlen；`N=1`时不启用 |
| `--padding_free true` | 两条路径 | varlen打包输入 | Megatron路径CP/packing依赖；HF路径Ring必须 |

Megatron路径的校验链位于`MegatronArguments.__post_init__`与`_init_distributed`：`0 < freeze_parameters_ratio < 1`在`PP>1`时报错（[megatron_args.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/arguments/megatron_args.py#L414-L416)），`--decoder_first/last`要求`PP>1`，`--sequence_parallel`要求`TP>1`，`--tp_comm_overlap`要求`sequence_parallel`，`global_batch_size`必须能被`micro_batch_size × data_parallel_size`整除，`num_microbatches`至少为1（[megatron_args.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/arguments/megatron_args.py#L737-L740)、[megatron_args.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/arguments/megatron_args.py#L790-L815)）。HF路径的校验落在`SequenceParallel.prepare`与attention patch里：`rp>1`必须开启`padding_free`，SDPA不支持ring，`sp`必须整除Q头的约束在`single_all_to_all`中检查（[ulysses.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L64-L79)、[ulysses.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/sequence_parallel/ulysses.py#L449-L451)）。

启动脚本层面，仓库提供了可直接对照的配置示例：HF路径的`examples/train/sequence_parallel/sequence_parallel.sh`用8卡、`--sequence_parallel_size 8`、`--padding_free true`、`--attn_impl flash_attn`训练Qwen2.5-3B；`sequence_parallel_512k.sh`把`--max_length`设为512000，并在文件头标注了`8 * 80GiB`与`Training Speed 150s/it`（[sequence_parallel_512k.sh](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/examples/train/sequence_parallel/sequence_parallel_512k.sh#L1-L25)）。以上数值为仓库示例脚本的头部注释，用于确认参数组合，不代表实测基准。

## 10. 架构边界与验证口径

读完ms-swift的两条并行路径，有五条代码边界与验证口径需要明确记下：

- **桥接与并行内核位于外部包**：`mcore-bridge>=1.3.0`（[modelscope/mcore-bridge](https://github.com/modelscope/mcore-bridge)）承担权重融合、词表对齐、PP广播与LoRA转换的内部实现，TP/PP/EP/VPP的调度与通信由Megatron-Core执行；ms-swift仓库内保留参数校验、`mpu`初始化、批次/标签切分、DCP/P2P补丁以及`config.bridge`生命周期调用点（如`load_weights`/`save_weights`/`export_weights`）。
- **模块路径**：HF序列并行位于`swift/sequence_parallel/`，Megatron参数定义位于`swift/megatron/arguments/`。
- **两项容易误判的参数语义**：第一，HF路径的GCD分解优先读取`num_key_value_heads`，GQA模型会把`sp`压到KV头数的约数；第二，Megatron路径的DP公式为`world_size // (TP × PP × CP)`，不含EP，Megatron-Core为专家层单独构建专家网格`EDP = world_size // (ETP × EP × PP)`（不含CP轴）。这两点会直接决定多卡作业的合法并行度组合。
- **验证范围**：本地通过[`codes/gcd_split_check.py`](./codes/gcd_split_check.py)完成了GCD分解、GQA口径、zigzag分片、ring step计划与padding对齐的纯CPU算术复算；本地环境未安装`mcore-bridge`/`megatron-core`，未执行GPU分布式训练或吞吐实测，第8节的Axolotl对照属于机制层面比较。
- **蒸馏损失范围**：Megatron训练循环中可见`enable_dft_loss`与`enable_channel_loss`开关（[trainer.py](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/trainers/trainer.py#L50-L77)），本文聚焦并行路径与CP组loss归约，不展开蒸馏损失函数本身。

一句话总结：**Megatron路径把"层内切矩阵、层间切stage、专家切rank、序列按`2×CP`切"交给MCore Bridge与Megatron-Core；HF路径把"头分给Ulysses、剩余因子分给Ring"交给`swift/sequence_parallel`。两条路径共享参数模板与数据管线，但并行的所有权、通信原语和loss归约位置都不同。** 读ms-swift的并行配置时，先确认自己站在哪条路径上，再谈切什么、发什么通信。

---

### 参考与延伸

- ms-swift源码：`https://github.com/modelscope/ms-swift`，commit `637e8daff7fa787fed005c00e3bd8446758eea77`。
- Megatron-Core专家网格对照：`https://github.com/NVIDIA/Megatron-LM`，commit `4fe0daffe4fc45efc231efc7b5bfc3018d81d516`（`megatron/core/parallel_state.py#L869-L895`）。
- 桥接包：[modelscope/mcore-bridge](https://github.com/modelscope/mcore-bridge)（`swift/megatron/init.py`要求`mcore-bridge>=1.3.0`）。
- 算术复算脚本：[`codes/gcd_split_check.py`](./codes/gcd_split_check.py)与[`codes/README.md`](./codes/README.md)。
- 仓库内延伸阅读：通用训练后端横评见[training-backend-landscape/readme.md](../../rlhf/training-backend-landscape/readme.md)，FSDP2基础见[torch/fsdp2/readme.md](../fsdp2/readme.md)。

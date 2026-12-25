# Megatron Bridge：HuggingFace 与 Megatron-Core 之间的并行感知权重转换

去年把一份 Llama checkpoint 塞进 TP=2、PP=2 的 Megatron 作业时，我先写了一个"改名字 + 按 dim0 切块"的脚本。结果比预想更早卡住：QKV 合并后的行数对不上，GatedMLP 的 rank 0 拿到的是"全部 gate、没有 up"，rank 1 拿到的是"全部 up、没有 gate"，导出时非 owner rank 又在集合通信处直接挂住。那次之后我才认真看 Megatron Bridge：它解决的从来不是改名字，而是让同一份 HuggingFace checkpoint 在 TP、PP、VPP、CP、EP、ETP 各异的 Megatron 配置下，仍能按正确的布局切分、加载与回写。

本文聚焦 HF↔Megatron 这一条桥接链路（训练框架横向对比见[五个大模型训练框架的逐方法横向调研](../../rlhf/training-backend-landscape/readme.md)，通用权重更新机制见[深入理解权重更新机制](../../rlhf/sys-design/readme-1.md)），按四步展开：

1. 完整视图与分片视图之间的四个坐标问题；
2. 以 Llama-3.2-1B 为例，算清 QKV、GatedMLP 与 TP 分片的每一笔账；
3. 桥接层如何知道目标并行布局：注册、Provider 与 pre-wrap hook；
4. 双向转换的实现：任务规划、Mapping 引擎、加载与导出，以及各自的边界。

## 一、完整视图与分片视图

HuggingFace checkpoint 是**完整视图**：每个参数名对应一个未切分的完整张量，`model.layers.0.self_attn.q_proj.weight` 就是 `[hidden, hidden]`，与训练时用了几张卡无关。Megatron-Core 模型则是**分片视图**：参数名和本地 shape 都是并行拓扑的函数，TP 决定每行切在哪里，PP 决定哪些层根本不在这个 rank 上，EP 决定哪些 expert 归这个 rank，ETP 再对 expert 参数做一层张量切分。

于是任何一次转换都必须同时回答四个问题：

1. **命名与张量布局**：HF 的 `q_proj`/`k_proj`/`v_proj` 如何合并成 Megatron 的 `linear_qkv`，`gate_proj`/`up_proj` 如何合并成 `linear_fc1`，哪些命名只是别名（例如 fused LayerNorm 与独立 LayerNorm）。
2. **分片维度与进程组**：这个参数是 column-parallel、row-parallel 还是 replicated；expert 参数应使用 TP group 还是 ETP group。
3. **所有权**：这个参数由哪个 PP rank、哪个 VPP stage 持有；tied embedding 和 shared weight 又该由谁广播。
4. **集合通信顺序**：所有 rank 必须以相同顺序调用相同数量的 `scatter`、`broadcast`、`all_gather`，否则 NCCL 会死锁。

把这四个问题摊开之后，桥接层的职责边界就清楚了：**并行布局由 Megatron-Core 的模型/provider 拥有，Bridge 只负责读取它，并把每一个 HF 参数按这个布局翻译成分片视图。** 它不是另一套并行策略，也不改变 TP/PP/EP 的切分规则；它把"格式转换"和"分布变换"从每个模型脚本里拆出来复用。

### 从每模型脚本到"Mapping + 任务表"

最朴素的做法是给每个模型写一套转换脚本：手写 rename、手写 `chunk`、手写 `scatter`、手写导出时的 `all_gather`。在模型家族只有两三个时还能维护，到了几十个家族与多种 attention/MoE 变体时，组合爆炸的成本几乎都在重复写同一类通信原语。Megatron Bridge 的演进路径可以概括为三步：

- **基线**：每个模型独立写转换逻辑，格式与通信耦合在一起；
- **中间态**：把 QKV 合并、GatedMLP 合并等格式逻辑抽成函数，但通信仍由各模型自己发起；
- **当前实现**：`MegatronMappingRegistry` 用通配符把 Megatron 参数名映射到 HF 参数名，`QKVMapping`/`GatedMLPMapping` 等策略类负责格式，`ColumnParallelMapping`/`RowParallelMapping`/`ReplicatedMapping` 负责分布，最外层 `build_conversion_tasks` 统一规划全局顺序。

这条路径也决定了它和 Megatron-Core 自带 `dist_checkpointing` 的分工：后者的强项是**同格式、不同并行拓扑之间**的 sharded state dict 重分片；Bridge 的输入是完整的 HF checkpoint，输出是某个目标拓扑下的 Megatron 参数，每次转换都要求完整张量在 scatter/gather 的源端可见。两者不是替代关系，下面在边界一节还会回到这点。

## 二、Llama-3.2-1B 的一笔账

先看一个具体模型。以 Llama-3.2-1B 的公开配置（`hidden_size=2048`、`num_attention_heads=32`、`num_key_value_heads=8`、`head_dim=64`、`intermediate_size=8192`）为例，TP=2 时 HF 权重进入 Megatron 后的形状变化如下；这些数字都可以用公式自己验算，源码依据是 `QKVMapping` 与 `GatedMLPMapping` 的实现。

| 参数 | HF 原始形状 | Megatron 单 rank 形状 | 转换动作 |
| --- | --- | --- | --- |
| QKV 投影 | q `[2048, 2048]`，k/v `[512, 2048]` | `[1536, 2048]` | 合并为 `[3072, 2048]` 交错矩阵后沿 dim0 切成 2 份 |
| GatedMLP | gate/up 各 `[8192, 2048]` | `[8192, 2048]` | gate、up 各自切半，再拼成 `[gate_shard; up_shard]` |
| down_proj | `[2048, 8192]` | `[2048, 4096]` | 沿 dim1 切分 |
| embedding | `[128256, 2048]` | `[64128, 2048]` | 沿词表维切分（对齐后可能 pad） |
| RMSNorm | `[2048]` | `[2048]` | 全复制，不切分 |

<div align="center">
  <img src="./pics/qkv-gated-mlp-tp-layout.svg" alt="Llama-3.2-1B 在 TP=2 下的 QKV 交错合并、GatedMLP 配对切分与其余层分片布局" width="100%">
</div>

**QKV 的交错顺序**是第一个容易写错的地方。HF 把 Q/K/V 存成三个独立矩阵，Megatron 按 GQA 的 query group 交错排列：

```text
[q_group0(4×64), k0(64), v0(64), q_group1(4×64), k1(64), v1(64), ...]
```

8 个 query group 一共 `8 × (4+1+1) × 64 = 3072` 行。这个排列让 TP 按行切分时，每份自然包含完整的 query group：8 个 group 被 TP=2 切成 4+4，边界不会落在一个 group 中间。实现见 [`merge_qkv_weights`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/param_mapping.py#L2720-L2777)：

```python
head_num = provider.num_attention_heads
num_query_groups = provider.num_query_groups
heads_per_group = head_num // num_query_groups
head_size = provider.kv_channels or (provider.hidden_size // head_num)
...
qkv_weights = []
for i in range(num_query_groups):
    q_group = q_reshaped[i * heads_per_group : (i + 1) * heads_per_group]
    k_group = k_reshaped[i : i + 1]
    v_group = v_reshaped[i : i + 1]
    if getattr(provider, "attention_output_gate", False):
        z_group = z_reshaped[i * heads_per_group : (i + 1) * heads_per_group]
        qkv_weights.extend([q_group, z_group, k_group, v_group])
    else:
        qkv_weights.extend([q_group, k_group, v_group])

qkv = torch.cat(qkv_weights, dim=0)
```

这段代码先把 Q/K/V reshape 出 head 维度，再按 query group 依次放入 `q_group`、`k_group`、`v_group`；如果模型启用 `attention_output_gate`（如 Qwen3-Next 一类结构），还会在 k/v 之前插入 `z_group`。因此不能把交错格式理解成固定的"q,k,v"三段，导出方向的 `split_qkv_weights` 也必须用同一套 group 偏移反解（[`param_mapping.py:2835-2946`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/param_mapping.py#L2835-L2946)）。

由此可以推出一个更紧的整除约束：QKV 切分并不是简单要求 `num_attention_heads % tp_size == 0`，既然每个 query group 的行数相同，交错矩阵要被 TP 均匀切成整 group，真正需要成立的是 `num_query_groups % tp_size == 0`（否则切分边界会落在某个 group 中间）。在 Llama-3.2-1B 的 8 个 query group 上，TP=2、4、8 都能对齐，TP=16 就不行；这一约束来自合并与切分逻辑本身（源码只对 split 后张量形状做校验，没有显式 `assert`），用来检查配置比只看 head 数更可靠。

**GatedMLP** 是第二个容易写错的地方。HF 的 gate 和 up 是两个等宽矩阵（在 Llama-3.2-1B 中均为 `[8192, 2048]`），Megatron 的 `linear_fc1` 把它们按 `[gate; up]` 拼成一个矩阵；但 TP=2 切分不能先把两者 cat 成 `[16384, 2048]` 再整体 chunk，因为那样 rank 0 会拿到全部 gate 而没有 up，rank 1 则拿到全部 up 而没有 gate。正确做法是分别切分 gate 和 up，再按 rank 拼回（[`GatedMLPMapping.hf_to_megatron`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/param_mapping.py#L2302-L2354)）：

```python
gate_splits = torch.chunk(gate, self.tp_size, dim=0)
up_splits = torch.chunk(up, self.tp_size, dim=0)
splits = [torch.cat([gate_splits[i], up_splits[i]], dim=0) for i in range(self.tp_size)]
...
return self.scatter_to_tp_ranks(splits, output_shape, target_param.dtype, target_param.device)
```

每个 rank 得到 `[gate_shard_i; up_shard_i]`，前向时 SwiGLU 才能在自己的分片上同时拿到 gate 与 up 的对应部分。这也解释了为什么 `GatedMLPMapping` 自己调用 `scatter_to_tp_ranks` 而不是委托给 `ColumnParallelMapping`：切分边界依赖 gate/up 的配对关系。

**Row-parallel** 的权重则沿输入维切分。`RowParallelMapping.hf_to_megatron` 对 2D 权重执行 `torch.chunk(..., dim=1)`，而 bias 是一维向量、直接复制到每个 TP rank；导出时把各 rank 的 shard 沿 dim1 拼回（[`param_mapping.py:991-1076`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/param_mapping.py#L991-L1076)）。`ReplicatedMapping` 更简单：所有 rank 持有同一份完整张量，加载时由 rank 0 向 TP group 广播，导出时直接返回，只由最终写盘逻辑避免重复。

### 六个并行维度各自改了什么

这张表也是回答"桥接层如何知道目标布局"的入口：Bridge 不需要自己维护一张拓扑表，它读的是 Megatron-Core 已经建好的进程组与模块属性。

| 维度 | 对权重的影响 | Bridge 从哪里得知 | 转换动作 |
| --- | --- | --- | --- |
| TP | 线性层/embedding 按 column/row 切分 | `mpu` 或 `pg_collection.tp`，以及模块类型 | scatter/gather，按 dim0 或 dim1 切 |
| PP | 不同 stage 持有不同层 | `pp_group`、参数所属 module 与 `layer_number` | 任务表包含所有 stage 的全局参数名；导出先 broadcast |
| VPP | 同一 PP rank 持有多个不连续层区间 | `megatron_model` 是 `list`，`vp_stage` 即下标 | 遍历每个 chunk；导出时按 stage 归属 |
| CP | 权重本身不切分，只切输入与 KV | `mpu` 的 CP group；转换代码不读取它 | 无权重动作（源码里没有 CP 分支） |
| EP | 每个 EP rank 持有部分 expert | `ep_group` 与 `num_moe_experts` | 本地 expert 号 ↔ 全局 expert 号；导出跨 EP all_gather |
| ETP | expert 参数在 EP 内部再做 TP | `etp_group` | `tp_group` 属性对 expert 自动路由到 ETP group |

CP 这一行值得单独点明：**权重转换不感知 CP 是正确设计**，因为 CP 只改变前向时序列维的分布，不改变任何参数的 shape，因此不属于权重转换的分片维度（训练配置仍需按序列并行需求单独设置 CP）。

## 三、桥接层如何知道目标布局

### 3.1 从模型名到 Bridge

入口 [`AutoBridge.from_hf_pretrained`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/auto_bridge.py#L291-L361) 先读 config、校验架构、再构造一个惰性包装：

```python
config = safe_load_config_with_retry(path, trust_remote_code=trust_remote_code, **config_kwargs)
cls._validate_config(config, str(path))
...
return cls(PreTrainedCausalLM.from_pretrained(path, **kwargs))
```

`_validate_config` 做两层检查：`_causal_lm_architecture` 从 `config.architectures` 中筛出命中 `SUPPORTED_HF_ARCHITECTURES`（含 `ForCausalLM`、`ForConditionalGeneration`、`NemotronH_Nano_VL_V2`、`NemotronH_Nano_Omni_Reasoning_V3`、`Qwen2_5OmniModel`、`MinistralDiffEncoderModel` 共 6 项，[`auto_bridge.py:60-67`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/auto_bridge.py#L60-L67)）的项，然后按 `auto_map → HF 架构别名 → transformers 类 → 字符串键` 的次序解析，再确认 dispatch 注册表里有实现（[`auto_bridge.py:1501-1640`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/auto_bridge.py#L1501-L1640)）。`PreTrainedCausalLM.from_pretrained` 本身是惰性构造，不会立刻把模型权重读到 GPU；真正用到 `state` 时，若模型未加载，会落到 `SafeTensorsStateSource`，按 key 逐个从 safetensors 读张量（[`hf_pretrained/base.py:293-321`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/hf_pretrained/base.py#L293-L321)、[`state.py:583-644`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/hf_pretrained/state.py#L583-L644)）。这解释了为什么 70B 的 HF→Megatron 转换不必先一次性把整个 HF 模型放进 CPU 内存：主机内存峰值主要出现在 rank 0 逐个参数合并与切分的临时张量上。

`_model_bridge` 属性负责把架构解析结果交给 dispatch（[`auto_bridge.py:1482-1492`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/auto_bridge.py#L1482-L1492)）。每个模型 Bridge 用类装饰器自注册（[`model_bridge.py:1898-1962`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L1898-L1962)）；`create_bridge_decorator` 把 `SOURCE_NAME`、`MODEL_TYPE`、`PROVIDER_CLASS` 写到类上，并调用 `register_bridge_implementation` 同时在 `get_model_bridge`、`stream_weights_megatron_to_hf` 等 dispatch 对象上注册实现（[`model_bridge.py:1997-2100`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L1997-L2100)）。以 Llama 为例，装饰器只写着 `source=LlamaForCausalLM, target=GPTModel, model_type="llama"`（[`llama_bridge.py:34-45`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/llama/llama_bridge.py#L34-L45)）。

数量上，README 的"Supported Models"表列出 17 个模型家族；`src/megatron/bridge/models/`（不含 `conversion/`）下共有 44 个 `*_bridge.py`，包含 45 处 `@MegatronModelBridge.register_bridge` 装饰器与 1 处动态注册（[`ministral3_bridge.py:226-228`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/ministral3/ministral3_bridge.py#L226-L228)），覆盖同一家族的多个多模态与 MoE 变体。

### 3.2 布局由 Provider 决定，Hook 负责灌权重

Bridge 本身不配置 TP/PP。并行度写在 `ModelProviderMixin`（`GPTModelProvider` 等）上，`initialize_model_parallel` 把 `tensor_model_parallel_size`、`pipeline_model_parallel_size`、`expert_model_parallel_size`、`expert_tensor_parallel_size` 等传进 Megatron-Core 的 `parallel_state.initialize_model_parallel`（[`model_provider.py:254-281`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/model_provider.py#L254-L281)）。多 GPU 转换脚本正是沿着这条路径显式设置 provider 字段（[`convert_checkpoints_multi_gpu.py:127-146`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/examples/conversion/convert_checkpoints_multi_gpu.py#L127-L146)）：

```python
model_provider = bridge.to_megatron_provider(load_weights=True)
model_provider.tensor_model_parallel_size = tp
model_provider.pipeline_model_parallel_size = pp
model_provider.expert_model_parallel_size = ep
model_provider.expert_tensor_parallel_size = etp
...
model_provider.finalize()
model_provider.initialize_model_parallel(seed=0)
megatron_model = model_provider.provide_distributed_model(wrap_with_ddp=False)
```

注意这里的先后关系：**先有 provider 的并行配置和进程组，后有 Megatron 模型的分片骨架，最后才是权重加载**。`to_megatron_provider(load_weights=True)` 的职责只是把 HF 权重加载挂成 pre-wrap hook（[`auto_bridge.py:1343-1354`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/auto_bridge.py#L1343-L1354)）：

```python
if load_weights:
    ...
    provider.perform_initialization = False
    if hf_path is None:
        provider.register_pre_wrap_hook(
            partial(self._model_bridge.load_weights_hf_to_megatron, self.hf_pretrained)
        )
```

`perform_initialization = False` 表示跳过随机初始化。模型仍然会先按分片布局实例化出骨架，但参数内容先不填；等 `get_model` 走到 pre-wrap hook 时，再用 HF 权重覆盖。`get_model` 的执行顺序值得记住（[`model_provider.py:580-645`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/model_provider.py#L580-L645)）：

```python
if pre_wrap_hook:
    ...
    _model = pre_wrap_hook(model)
    if _model is not None:
        model = _model
...
if (
    not use_torch_fsdp2
    and not model_config.use_cpu_initialization
    and not model_config.init_model_with_meta_device
):
    for model_module in model:
        model_module.cuda(torch.cuda.current_device())
if (model_config.fp16 or model_config.bf16) and mixed_precision_wrapper is not None:
    model = [mixed_precision_wrapper(model_config, model_module) for model_module in model]
...
if wrap_with_ddp:
    model = _ddp_wrap(...)
```

我把这个顺序概括为"**先按拓扑搭骨架，再在搬上 GPU/套混合精度/DDP 之前灌入 HF 权重**"。这也解释了为什么不能直接在 `from_hf_pretrained` 里构造 Megatron 模型：在 `initialize_model_parallel` 之前，各 rank 根本不知道自己要持有哪些层、每个参数要切多宽。先按拓扑实例化出空骨架再覆盖权重，`perform_initialization=False` 直接跳过了随机初始化，只保留模块与参数张量分配的开销，换取 Bridge 无需修改 Megatron-Core 的模型构建器。

VPP 在这条链路里通过 `megatron_model` 是 `list` 体现：当 `virtual_pipeline_model_parallel_size` 非空且 PP>1 时，`_create_model` 为每个 `vp_stage` 调用一次 `provider.provide(..., vp_stage=i)`，并将返回的每个模型 chunk 直接放进 `list`（[`model_provider.py:650-702`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/model_provider.py#L650-L702)）。转换代码随后用 `enumerate(megatron_model)` 遍历这些 chunk，`vp_stage` 就是下标。

另外，`provide_distributed_model` 入口当前会发出 `DeprecationWarning`，提示迁移到 `ModelConfig + ModelBuilder`（[`model_provider.py:189-193`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/model_provider.py#L189-L193)）。这是一项进行中的迁移：多 GPU 转换脚本与当前 recipe 仍走该路径，运行期会发出警告但功能照常执行。

## 四、双向转换的实现

### 4.1 任务规划：为什么先收集全局参数名

加载与导出共用同一份任务列表。`build_conversion_tasks` 的第一步不是遍历并转换，而是先确认所有 PP rank 看到同一份全局参数名列表（[`model_bridge.py:779-805`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L779-L805)）：

```python
for vp_stage, model in enumerate(models_list):
    for local_param_name, _ in itertools.chain(model.named_parameters(), persistent_buffers(model)):
        if "_extra_state" in local_param_name:
            continue
        local_param_name = self._unwrap_name(local_param_name)
        global_param_name = _megatron_local_name_to_global(
            models_list, model_config, local_param_name, vp_stage
        )
        ...
        global_param_names.append(global_param_name)

gathered_global_param_names = [None] * pp_group.size()
torch.distributed.all_gather_object(gathered_global_param_names, global_param_names, group=pp_group)

flattened_names = list(set(sum(gathered_global_param_names, [])))
# the order matters here, casually re-order will cause a hang.
gathered_global_param_names = sorted(flattened_names, key=extract_sort_key)
```

这里有三个关键设计。第一，本地名先经过 `_megatron_local_name_to_global` 转成全局名：PP 下用 `layer_module.layer_number - 1` 把本地层号还原成全局层号；EP 下按 `num_experts_per_rank * ep_group.rank() + local_expert` 把本地 expert 号还原成全局 expert 号（[`model_bridge.py:258-318`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L258-L318)）。第二，`all_gather_object` 跨 PP group 收集后做**确定性排序**；`extract_sort_key` 先按层号、再按 expert 号、最后按字符串，保证多 rank 的顺序一致（[`conversion/utils.py:266-289`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/utils.py#L266-L289)）。第三，结果缓存在 `self._cached_param_names`，同一 Bridge 实例多次调用不重复收集。

拿到全局列表后，每个 rank 为本地持有的参数建 `WeightConversionTask`；对不在本 rank 上的参数，再补一轮"占位任务"，此时 `megatron_module=None`、`param_weight=None`，但 `mapping` 仍然查出来（[`model_bridge.py:1573-1643`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L1573-L1643)）：

```python
tasks[global_name_idx] = WeightConversionTask(
    pp_rank=pp_rank,
    vp_stage=vp_stage,
    param_name=local_name,
    global_param_name=global_name,
    megatron_module=local_module,
    param_weight=local_weights,
    mapping=mapping,
)
...
# Fill the remaining ones for pp communications
for idx, global_name in enumerate(sorted_global_param_names_all_pp_ranks):
    if tasks[idx] is None:
        mapping = mapping_registry.megatron_to_hf_lookup(self._get_lora_unwrapped_name(global_name))
        if mapping is None:
            continue
        tasks[idx] = WeightConversionTask(
            pp_rank=pp_rank,
            vp_stage=None,
            param_name=global_name,
            global_param_name=global_name,
            megatron_module=None,
            param_weight=None,
            mapping=mapping,
        )
```

> 为什么 HF→Megatron 方向也用占位任务？因为任务表是双向共用的：加载循环遇到 `megatron_module is None` 会直接跳过（[`model_bridge.py:1032-1035`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L1032-L1035)），但导出方向上这些占位任务要参与 PP broadcast 的接收端，否则拥有参数的 stage 会永远等在集合通信里。

还有两个不中断执行的跳过行为值得记录。其一，若某个全局参数在 registry 里查不到 mapping，主循环只打印一条 warning 并 `continue`（[`model_bridge.py:1587-1591`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L1589-L1591)），最终该参数被跳过；新增参数没注册映射时不会报错。其二，映射要求 `mapping.hf_param` 在 `hf_keys` 中存在，否则同样 warning 跳过；只有 `allow_hf_name_mismatch` 为真的映射（例如 fused expert 的融合名）才豁免（[`model_bridge.py:1593-1607`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L1593-L1607)）。

### 4.2 Mapping 引擎：格式与分布正交

`MegatronParamMapping` 基类在构造时快照 `mpu` 的 PP/EP/TP/ETP 进程组；当可选的去中心化 PG 路径没有初始化 `mpu` 时，`_install_pg_collection_on_mappings` 会把模型上的 `pg_collection` 重新装到每个 mapping 上（[`param_mapping.py:100-151`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/param_mapping.py#L100-L151)、[`model_bridge.py:239-255`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L239-L255)）。这解决了一个容易踩的坑：registry 构造 mapping 时 `mpu` 可能还没初始化，`tp_size` 会退化成 `world_size`，导致 shard 形状算错。

**ETP 的透明路由**是基类里最精巧的一处：

```python
@property
def tp_group(self):
    """Get the tensor model parallel group."""
    if self.is_expert:
        return self._etp_group
    return self._tp_group

@property
def is_expert(self) -> bool:
    return ".mlp.experts.linear_fc" in self.megatron_param or ".mlp.experts.local_experts." in self.megatron_param
```

（[`param_mapping.py:153-207`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/param_mapping.py#L153-L207)）所有 TP 原语都通过 `self.tp_group` 取组，所以 expert 参数自动走 ETP group，普通参数走 TP group，上层 mapping 不需要写条件分支。代价是 `is_expert` 依赖字符串模式：TEGroupedMLP 的 `.mlp.experts.linear_fc` 和 SequentialMLP 的 `.mlp.experts.local_experts.` 都能识别，但换一套 expert 命名就会静默走到错误的分组。

`AutoMapping` 负责"这个参数到底怎么切"。它在第一次调用时检查模块类型，先查 `_MODULE_TYPE_REGISTRY`（column 集合包含 `ColumnParallelLinear`、`VocabParallelEmbedding`、`TEColumnParallelLinear` 等；row 集合包含 `RowParallelLinear`、`TERowParallelLinear` 等；replicated 集合包含 `RMSNorm`、`LayerNorm`、`TopKRouter` 等），再回退到模块属性 `tensor_model_parallel`/`partition_dim`，最后对 `TELinear` 看 `parallel_mode`（[`param_mapping.py:1196-1339`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/param_mapping.py#L1196-L1339)）。检测结果缓存在 `_detected_type`/`_mapping` 上，之后委托给具体 mapping。这个设计使模型 Bridge 只需要声明"哪个 Megatron 参数对应哪个 HF 参数"，而不必逐个参数写 column/row。

模型 Bridge 声明映射时用的 `MegatronMappingRegistry` 支持两种通配符：`*` 只匹配数字，用来捕获层号；`**` 匹配任意字符，用来处理嵌套路径（[`mapping_registry.py:124-148`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/mapping_registry.py#L124-L148)）。查找时先做精确匹配，再用预编译正则匹配；命中后调用 `mapping.resolve(captures)` 把通配符替换成实际层号，返回一个新的 mapping 实例（[`mapping_registry.py:193-227`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/mapping_registry.py#L193-L227)）。Llama 的映射表就是一组字典项加两个特殊 mapping（[`llama_bridge.py:108-150`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/llama/llama_bridge.py#L108-L150)）：

| 映射类型 | 负责的格式问题 | 还负责并行通信吗 | 典型参数 |
| --- | --- | --- | --- |
| `AutoMapping` | 1:1 参数，可选 `permute_dims` | 是，运行时检测后委托给 Column/Row/Replicated | embedding、norm、`wo`、`down_proj` |
| `QKVMapping` | q/k/v 三个矩阵 ↔ 交错 QKV | 是，内部持有一个 `AutoMapping` 处理 TP | `linear_qkv` |
| `GatedMLPMapping` | gate/up 两个矩阵 ↔ `[gate; up]` | 是，自做"分别切分再配对" | `linear_fc1` |
| `FusedExpertMapping` / `FusedGatedExpertMapping` | `[num_experts, ...]` ↔ 每 expert 一个参数 | 导入委托 `AutoMapping`/`GatedMLPMapping`，导出走 grouped export | MoE experts |

把双向转换拆成两条并排泳道，可以直观看到"谁拥有完整张量"和"哪一步发生集合通信"：

<div align="center">
  <img src="./pics/bidirectional-conversion-collectives.svg" alt="Megatron Bridge 双向转换数据流与集合通信不对称性：加载组内分发与导出跨 PP/TP/ETP/EP 聚合" width="100%">
</div>

图中的关键不对称在于：加载方向的源端是完整的 HF 张量，`scatter` 只在 TP group 内发生，PP 之间只有一次参数名 `all_gather_object`（以及 tied embedding 的 broadcast）；导出方向则每个参数都要先跨 PP 广播，再跨 TP/EP 聚合。因此导出虽然只产出一次 HF checkpoint，通信路径比加载更长。

具体到通信原语，加载方向是 **rank 0 收集完整张量 → scatter 到 TP rank**。`scatter_to_tp_ranks` 在 `tp_size == 1` 时直接返回，否则在源 rank 上准备好 split list，再 `torch.distributed.scatter`（[`param_mapping.py:556-594`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/param_mapping.py#L556-L594)）；导出方向是 **PP broadcast → TP all_gather → EP all_gather → 格式反解**。`broadcast_from_pp_rank` 先 `all_gather_object` 收集每个 PP rank 的 `(shape, dtype, tensor_model_parallel, partition_dim)` 元数据，选出**编号最低**的 owner 作为源，再 `broadcast` 张量（[`param_mapping.py:328-411`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/param_mapping.py#L328-L411)）。选最低编号 owner 是为了处理 MTP、tied embedding 这类同一参数出现在多个 PP rank 上的情况：不能报错，必须确定性地选一个源。

**EP 聚合**发生在 TP gather 之后：`gather_from_ep_ranks` 计算 `num_experts_per_rank = num_moe_experts // ep_size`，由当前参数名的全局 expert 号推出本地索引，再对 `ep_group` 做 `all_gather`，把每个 EP rank 的结果重命名成对应的全局 expert 名返回（[`param_mapping.py:705-793`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/param_mapping.py#L705-L793)）。对于 HF 侧一个张量装下全部专家的融合格式，`FusedExpertMapping`/`FusedGatedExpertMapping` 在导入时按 `expert_idx` 取切片，再委托给 `AutoMapping` 或 `GatedMLPMapping`；导出时它们带 `is_grouped_export=True`，由 `_accumulate_grouped_export` 收集每个 expert 的结果，等 `num_experts` 到齐后 `torch.stack` 成 `[num_experts, ...]` 再 yield（[`model_bridge.py:887-951`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L887-L951)、[`param_mapping.py:2487-2623`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/param_mapping.py#L2487-L2623)）。

### 4.3 加载：按任务表逐个覆盖

加载主循环的结构和我们前面推导的四步一致（[`model_bridge.py:1032-1094`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L1032-L1094)）：

```python
hf_to_megatron_tasks = self.build_conversion_tasks(hf_pretrained, unwrapped_model_list)
hf_state_dict = hf_pretrained.state if hasattr(hf_pretrained, "state") else {}
...
for task in self._with_progress_tracking(hf_to_megatron_tasks, description):
    if task.megatron_module is None:
        continue
    hf_weights = self.maybe_modify_loaded_hf_weight(task.mapping.hf_param, hf_state_dict)
    converted_weights = task.mapping.hf_to_megatron(hf_weights, task.megatron_module)
    if converted_weights is not None:
        ...
        with torch.no_grad():
            task.param_weight.copy_(converted_weights)
self._broadcast_shared_embeddings(megatron_model)
```

每一行都有对应约束：`if task.megatron_module is None: continue` 跳过非本 rank 参数的占位任务；`hf_weights` 从惰性 state 读取，融合 expert 的同一 HF key 会通过 `_hf_import_cache` 复用；`task.mapping.hf_to_megatron` 完成格式转换与 TP scatter；copy 前校验 shape，不匹配时除非在 `allowed_mismatched_params` 白名单里，否则抛 `ValueError`（[`model_bridge.py:1058-1082`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L1058-L1082)）。循环结束后的 `_broadcast_shared_embeddings` 只在 `share_embeddings_and_output_weights=True` 且 PP>1 时触发，在 embedding group 内把权重从 rank 0 广播给首尾 stage（[`model_bridge.py:1473-1509`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L1473-L1509)）；这里的代码注释直接写着 `TODO(yuya): Fix for VPP, the vp stage needs to be passed in for stage checks`，是已知的 VPP + tied embeddings 边界。

### 4.4 导出：所有 rank 参与、rank 0 写盘

导出函数 `stream_weights_megatron_to_hf` 是一个生成器，按任务表顺序逐参数 yield `HFWeightTuple`（[`model_bridge.py:1175-1351`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L1175-L1351)）。每个任务的路径是：读取本地参数（FSDP 下先 `uneven_dtensor_to_full_tensor`）→ `task.mapping.megatron_to_hf` → 处理 grouped export 或 LoRA 合并 → yield。以 column-parallel 为例，`megatron_to_hf` 先 `broadcast_from_pp_rank` 让非 owner stage 也拿到张量，再 `gather_from_tp_ranks` 把各 TP shard `all_gather` 后 `torch.cat`，如果参数属于 expert 再走 `gather_from_ep_ranks`（[`param_mapping.py:937-962`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/param_mapping.py#L937-L962)）。虽然只有 rank 0 写盘，但 PP broadcast 与 TP/EP all_gather 都是集合操作，因此**导出时所有 rank 都必须完整耗尽生成器**。

[`save_generator`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/hf_pretrained/state.py#L689-L760) 把这一点写成了代码：非 rank 0 的分支只做 `for _ in generator: pass`，把集合通信走完；rank 0 才按原始 shard 结构写 safetensors（[`state.py:729-738`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/hf_pretrained/state.py#L729-L738)）。`save_hf_pretrained` 先写 config/tokenizer 等 artifacts，再调 `save_hf_weights`（[`auto_bridge.py:638-760`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/auto_bridge.py#L638-L760)）；如果 `hf_pretrained` 是 config-only（没有 `SafeTensorsStateSource`），则走另一条分支，把所有 yields 收进 CPU 字典后再切分写盘，代码注释明确提示 70B+ 可能占用大量主机内存（[`auto_bridge.py:839-878`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/auto_bridge.py#L839-L878)）。

tied embedding 的导出是另一处值得注意的边界。`stream_weights_megatron_to_hf` 在 `hf_name == "model.embed_tokens.weight"` 时检查 HF state 里是否有 `lm_head.weight`，有则额外 yield 一份克隆（若输入是 config-only 的 `PretrainedConfig`，则在 `:1341-1343` 无条件额外 yield 一份 `lm_head.weight`）；代码注释写着 `TODO(yuya): fix this hard coded naming`（[`model_bridge.py:1330-1348`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/model_bridge.py#L1330-L1348)）。对 Llama 这类使用 `model.embed_tokens.weight` 命名的模型可以正常工作，换用其他命名约定的模型则会触发映射漏配，这是源码里留下的明确维护风险。

### 4.5 单卡与多卡入口、双轨 checkpoint

单卡导入的入口是 `AutoBridge.import_ckpt`：它调用 `from_hf_pretrained`，再用 `to_megatron_model(wrap_with_ddp=False, use_cpu_initialization=True)` 建模型，最后 `save_megatron_model(..., low_memory_save=True)` 写 Megatron 格式 checkpoint（[`auto_bridge.py:1065-1086`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/auto_bridge.py#L1065-L1086)）。`to_megatron_model` 内部会先 `finalize()` provider，再 `provide_distributed_model`（[`auto_bridge.py:1287-1299`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/auto_bridge.py#L1287-L1299)）；如果进程组尚未初始化，`provide_distributed_model` 会按单 rank 环境初始化 NCCL（[`model_provider.py:198-204`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/model_provider.py#L198-L204)）。

单卡导出的入口是 `export_ckpt`，它先在 `temporary_distributed_context(backend="gloo")` 里 `load_megatron_model`，再 `save_hf_pretrained`（[`auto_bridge.py:1134-1151`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/auto_bridge.py#L1134-L1151)）。与导出不同，**`import_ckpt` 没有包 `temporary_distributed_context(backend="gloo")`**，而是依赖 `provide_distributed_model` 的隐式初始化；在源码中显式包临时 Gloo 上下文的是 `export_ckpt`（无条件，[`auto_bridge.py:1140`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/auto_bridge.py#L1140)）与 `export_adapter_ckpt`（仅在分布式未初始化时，[`auto_bridge.py:1274-1276`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/auto_bridge.py#L1274-L1276)），独立调用 `load_megatron_model` 时则由底层 `model_load_save.py` 按 `use_cpu_init` 决定临时上下文使用 `gloo` 还是 `nccl`（[`model_load_save.py:389-395`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/training/model_load_save.py#L389-L395)）。`examples/conversion/convert_checkpoints.py` 直接转发到 `AutoBridge.import_ckpt`（[`convert_checkpoints.py:118-124`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/examples/conversion/convert_checkpoints.py#L118-L124)）。

这也带出 checkpoint 的**双轨所有权**。Megatron 格式 checkpoint（`torch_dist`，带 optimizer/数据状态、可断点续训）由 Megatron-Core 训练侧持有；HF 格式 checkpoint 是训练后的显式导出产物，走 `save_hf_pretrained`/`export_ckpt`。当前 training 代码里没有自动调用 `save_hf_pretrained` 的路径，因此"训练结束就自动得到 HF 权重"并不成立，需要单独执行导出。Bridge 保持两套 checkpoint 格式独立，只负责在两者之间完成一次转换。

### 4.6 哪些并行组合被验证过

仓库内的功能测试覆盖了以下并行组合：多 GPU 转换测试显式包含 TP=2 与 PP=2 两种独立配置（[`test_multi_gpu_conversion.py:26-33`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/tests/functional_tests/test_groups/converter/test_multi_gpu_conversion.py#L26-L33)）；ETP=2 出现在 Gemma 4 VL（[`test_gemma4_vl_conversion.py:232-268`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/tests/functional_tests/test_groups/models/gemma_vl/test_gemma4_vl_conversion.py#L232-L268)）与 Qwen3-VL MoE（[`test_qwen3_vl_conversion.py:430-466`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/tests/functional_tests/test_groups/models/qwen_vl/test_qwen3_vl_conversion.py#L430-L466)）等转换用例中（量化与导出工作流测试也传入了 `--etp`）。VPP 转换在转换测试里没有显式传参，CP 因不参与权重转换也没有独立权重测试。

不同脚本的校验粒度各有侧重：roundtrip 脚本在 rank 0 上对非 FP8 导出权重与原 HF state 执行 `atol=1e-1` 的 `torch.allclose`（FP8 权重因反量化有损而跳过，[`hf_megatron_roundtrip_multi_gpu.py:174-237`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/examples/conversion/hf_megatron_roundtrip_multi_gpu.py#L174-L237)）；`test_multi_gpu_conversion.py` 则检查子进程退出码以及 `config.json` 和权重文件落盘（[`test_multi_gpu_conversion.py:79-97`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/tests/functional_tests/test_groups/converter/test_multi_gpu_conversion.py#L79-L97)），不验证逐参数数值误差。

## 五、边界与取舍

把上面的实现放在一起看，有几条边界直接影响使用方式：

| 场景 | 当前行为 | 影响 |
| --- | --- | --- |
| 从 TP=2 checkpoint 恢复到 TP=4 | Bridge 转换的是 HF↔Megatron；两个 Megatron 拓扑之间需要 Megatron `dist_checkpointing` 重分片 | 不要期待 `import_ckpt`/`export_ckpt` 完成跨拓扑 reshard |
| 超大模型、rank 0 主机内存有限 | QKV/GatedMLP 合并与 TP scatter 的完整张量在 rank 0 侧形成；config-only 导出还会把所有权重收进 CPU 字典 | 单张量合并/切分仍需在 rank 0 持有完整参数（config-only 导出则需在 CPU 字典收齐全部权重）；超规模场景需外部低内存转换方案 |
| VPP + tied embeddings | `_broadcast_shared_embeddings` 有 VPP 的 TODO；转换测试未覆盖 VPP | 该组合要单独验证，不能只看 TP/PP 用例 |
| 新 MoE 命名 | `is_expert` 用字符串匹配 `.mlp.experts.linear_fc` 或 `.mlp.experts.local_experts.` | 命名不同会静默落到普通 TP group |
| 非 Llama 命名的 tied embedding | 导出时硬编码 `model.embed_tokens.weight` | 可能不 yield `lm_head.weight` 或命名不匹配 |
| 导出生成器未耗尽 | 所有 rank 必须跑完集合通信；只有 rank 0 写盘 | 第三方直接调用 `export_hf_weights` 时若提前 break 会挂住 |
| GQA 与 QKV 交错 | 合并格式要求 `num_query_groups` 能被 TP 整除；`_get_shard_spec` 存在但当前只被 Minimax 桥用于特殊布局 | `num_query_groups < tp_size` 的复制型 KV 布局不能直接假设 QKV 路径支持 |

最后一行值得再解释一句：源码里确实有一个 `_get_shard_spec` 用来计算"多个 TP rank 共享同一 shard"的布局（[`param_mapping.py:511-554`](https://github.com/PraMamba/Megatron-Bridge/blob/804902182cb397e0a3d80d9ad3ef299a54b44915/src/megatron/bridge/models/conversion/param_mapping.py#L511-L554)），但当前 `ColumnParallelMapping`/`QKVMapping` 并未调用它，仅有 `minimax_m2_bridge.py` 在特定参数上使用；因此在 QKV 路径上实际只有"先按 group 交错，再按行切"这一条。

**设计上的核心取舍**可以压成一句话：Bridge 用"任务表 + 格式/分布分层"把新模型接入成本收拢为声明映射规则（无需按"模型 × 并行拓扑"组合手写通信），代价是每次转换都要让完整张量在 scatter/gather 的源端出现，并把一部分拓扑约束留给运行时 shape 校验。它专职 HF↔Megatron 的单次桥接且保持 Megatron-Core 无侵入；对于"从 HF Hub 拉取模型，按目标 TP/PP/EP 配置建分布式模型，训练后再导回 HF"这条主路径，这套取舍足够直接，而跨拓扑恢复或超大规模低内存转换则交由 `dist_checkpointing` 或外部流式方案配合完成。

## 复现范围与参考边界

本文源码引用均锁定在公开 fork [`PraMamba/Megatron-Bridge`](https://github.com/PraMamba/Megatron-Bridge)（非 NVIDIA 官方上游仓库）的 commit `804902182cb397e0a3d80d9ad3ef299a54b44915`，正文代码块为源码节选，省略处以 `...` 标出，完整片段可通过固定 commit 链接查看，图示与形状表均依据源码逻辑整理。

本文未在 GPU 上执行多卡转换或导出实验，因此不提供吞吐、显存或端到端耗时数字；Llama-3.2-1B 的分片形状由公开模型配置与 `QKVMapping`/`GatedMLPMapping` 实现推算得出，功能测试的覆盖情况依据 `tests/` 下的用例声明。与仓库内相邻文章的分工为：训练框架内部的并行拓扑与状态分布见[五个大模型训练框架的逐方法横向调研](../../rlhf/training-backend-landscape/readme.md)，通用权重更新机制见[深入理解权重更新机制](../../rlhf/sys-design/readme-1.md)，FSDP2 基础见[FSDP2 系统学习教程](../fsdp2/readme.md)。

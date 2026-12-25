# 被移除的FSDP2后端：slime最后一个成熟快照的机制走读

前几天顺着[rlhf/slime/fsdp/readme.md](../fsdp/readme.md)那篇公开博客，想在当前slime源码里找`slime/backends/fsdp_utils/actor.py`对照着读，结果翻遍了仓库也没有这个目录。查了提交历史才发现，FSDP支持已经在2026年3月4日的`e4faf633`（PR #1664"Remove FSDP support"）里被整体删掉；再往前，CP在`7785e5be`（PR #1443"remove cp in fsdp"）被拿掉，TIS在`824c867b`（PR #1444"remove fsdp tis"）被拿掉。当前`4c193f1f`主线的`--train-backend`只接受`megatron`，`slime/ray/actor_group.py`默认也只创建`MegatronTrainRayActor`，这条后端已经不在今天的slime里了。

这件事反而让我更想把旧代码读透。公开博客回答的是"为什么给slime加一个FSDP后端、整体怎么设计"，而真正接手过RL训练框架改造的人更关心后面的问题：**把FSDP2包在模型上只是拿到了分片能力，RL循环里还有一整套状态不在FSDP2手里**，包括变长轨迹怎么拼成一条token流、CP怎么切、reference model放哪里、optimizer和gradient在什么精度上累积、checkpoint怎么落盘、colocate时训练和推理怎么轮流占GPU、训练完的权重怎么回传给推理引擎。每一处都要改状态、都有生命周期成本；只包一层`fully_shard`，训练根本跑不起来。

本文沿"一次rollout从进入训练到权重回传推理引擎"的主链，走读slime移除FSDP2前的成熟快照`a1057307`（2025年12月3日，PR #1010），并梳理随后收缩与移除的提交时间线。路线图如下：

1. 先用状态所有权视角拆开"FSDP2负责什么、RL循环额外持有什么"，并把时间线与证据边界钉死。
2. 从2D DeviceMesh、`apply_fsdp2`和rank-0广播加载，看分片粒度与初始化成本。
3. 沿packing、position ids、CP padding与ring attention、logprob聚合，看数据面怎样改写序列状态。
4. 看一次训练步里的精度、梯度累积、optimizer、offload、checkpoint、colocate权重回传，以及CP与整个后端被先后移除留下的两个问号。

照理，感谢slime团队把这套实现开源出来，也感谢社区围绕该后端留下的源码分析讨论。

## 1. 只把模型包进`fully_shard`，为什么还是接不进RL循环

**FSDP2持有的状态是"按层切分的模型参数、梯度和优化器状态"，以及由DTensor描述的切分方式和通信网格。** 它负责在forward/backward前后按层all-gather参数、在backward里对梯度做reduce-scatter、让每个rank只保留1/N的参数分片；`MixedPrecisionPolicy`决定all-gather后拿什么精度算、归约用什么精度，`CPUOffloadPolicy`决定参数和梯度是不是留在CPU。除此之外，它默认模型是一个标准的HuggingFace模型，输入是一个标准的batch。

**RL训练循环额外持有另一组状态。** 一条轨迹进入训练前是变长的token列表、response长度、loss mask、reward、advantage、rollout阶段记下的logprob；进训练时要先按长度均衡地拼成若干条packed sequence，给每条子序列重置position ids并生成`cu_seqlens`；如果开了CP，还要把packed序列补到`cp_size`的倍数、切给不同rank，并把全局序列边界注册给ring attention。这些状态由slime自己持有，FSDP2完全不知道它们的存在。

于是"把FSDP2接进slime"实际要处理三类交接，每一类都会产生额外的状态改写点：

- **数据交接**：rollout产生的变长样本如何变成FSDP2模型能吃的固定长度张量；`cu_seqlens`、`position_ids`、`loss_mask`、`response_lengths`必须和packed布局严格对齐，CP下还要处理padding与跨rank拼接。
- **训练状态交接**：ref model、actor model、optimizer、grad clip、checkpoint、offload在什么时候持有GPU、什么时候搬到CPU、存成什么格式。
- **模型交接**：训练侧是FSDP2分片下的DTensor，推理侧是SGLang引擎；二者切分维度不同（FSDP沿DP切参数，SGLang按TP切模型），必须把分片all-gather成完整权重，再以SGLang能接收的方式传过去。

把这三类交接摊开，可以得到一张贯穿全文的状态表：

| 状态 | 主要持有者 | 什么时刻被改写 | 主要成本 |
| --- | --- | --- | --- |
| 分片参数/梯度/optimizer state | FSDP2（DTensor，每rank 1/DP） | 每次forward/backward、optimizer step、sleep/wake | all-gather与reduce-scatter、CPU/GPU搬运 |
| packed序列：tokens/position_ids/cu_seqlens | `data_packing.py`、`actor.py` | 每条rollout的`_packed_data`与CP padding | CPU打包、最多`cp_size-1`个padding token |
| CP切分与ring attention参数 | `actor.py`、`ring_flash_attn`全局状态 | 每次forward前`update_ring_flash_attn_params` | 每层KV环传、logprob/entropy一次all-gather |
| ref model及其权重 | 独立FSDP2实例，强制`CPUOffloadPolicy` | 初始化、每个rollout计算ref logprob、ref更新间隔 | 逐层CPU↔GPU加载；不使用`fsdp_cpu_offload`时还有整模型手动换出 |
| optimizer state | `torch.optim.AdamW`，跟随分片参数 | 首次`step()`、sleep/wake、checkpoint | 7B模型约14GB/GPU（DP=4、FP32） |
| checkpoint | DCP（`ModelState`/`OptimizerState`） | 周期性save、启动load | 全rank写盘、模型与optimizer分目录 |
| 推理权重 | SGLang引擎 | 初始化后、每个rollout训练结束后 | 全模型gather、分桶传输、RPC/NCCL广播 |

这张表也给出了本文要回答的驱动问题：**FSDP2集成里真正容易被忽略的，是分片之外那些状态由谁持有、在哪个生命周期被改写、代价记在谁头上**。下面从快照和入口开始。

## 2. 快照、入口与2D Mesh

下文源码链接统一锁定`a1057307`（2025-12-03，PR #1010"fix: FSDP runnable for Qwen3-30b-a3b"）；它与同日合并的`9d7f34d`（PR #1014）在`slime/backends/fsdp_utils/`目录下`git diff`为零，二者在这套FSDP2实现上完全等价。`4c193f1f`（2026-09-03）作为当前主线对照快照，用于确认该后端已经彻底移除。

| 时间 | commit | 事件 | 可复核证据 |
| --- | --- | --- | --- |
| 2025-12-03 | [`a1057307`](https://github.com/THUDM/slime/commit/a10573072f80dd8b2dc74ad2e26f57623e4774e7) | PR #1010，FSDP可跑Qwen3-30B；本文源码快照 | `git show -s --format='%cs %s' a1057307` |
| 2025-12-03 | [`9d7f34d`](https://github.com/THUDM/slime/commit/9d7f34d0ddaf2c3d8032b893147640d00d7437c8) | PR #1014；FSDP目录与`a1057307`逐字节相同 | `git diff a1057307 9d7f34d -- slime/backends/fsdp_utils`为空 |
| 2026-01-18 | [`7785e5be`](https://github.com/THUDM/slime/commit/7785e5bea860eba1da446dbb147cce6eccd2a963) | PR #1443，"[FSDP] remove cp in fsdp" | 删除`context_parallel_size`、CP padding与ring attention分支 |
| 2026-01-18 | [`824c867b`](https://github.com/THUDM/slime/commit/824c867b03dae38983cba4c49e57c4a69387d700) | PR #1444，"[fsdp] remove tis" | 删除FSDP的TIS重加权分支 |
| 2026-03-04 | [`e4faf633`](https://github.com/THUDM/slime/commit/e4faf633095ed5a99cdb22858673b94235ea9c8c) | PR #1664，"Remove FSDP support" | 删除`slime/backends/fsdp_utils/`及FSDP示例、测试与脚本 |
| 2026-09-03 | [`4c193f1f`](https://github.com/THUDM/slime/commit/4c193f1f37509cca70f0e88807a9305b70f63f4e) | 当前主线快照 | `git grep -il fsdp 4c193f1f -- slime`为空；`--train-backend`仅`megatron` |

<div align="center">
  <img src="./pics/fsdp2-removal-timeline.svg" alt="slime FSDP2后端从成熟快照到收缩与完整移除的提交时间线" width="100%">
</div>

在`a1057307`，入口仍走统一的后端分发：`--train-backend`可选`megatron`或`fsdp`，`slime/ray/actor_group.py`按`self.args.train_backend`选择`MegatronTrainRayActor`或`FSDPTrainRayActor`（[actor_group.py:78-89](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/ray/actor_group.py#L78-L89)）。FSDP分支的初始化入口是`FSDPTrainRayActor.init`（[actor.py:49-143](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L49-L143)），它先建立网格，再加载模型、包装、加载权重、建optimizer、加载checkpoint、建ref model和weight updater，最后按需sleep。

### 2.1 2D Mesh：DP与CP放进同一张网，但FSDP只拿DP那一维

`_setup_device_mesh`（[actor.py:164-209](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L164-L209)）无论是否开CP都建一个`(dp_size, cp_size)`的2D网格：

```python
# slime/backends/fsdp_utils/actor.py:178-192, 204-207
self.cp_size = self.args.context_parallel_size
self.dp_size = world_size // self.cp_size

# Create 2D device mesh: (dp_size, cp_size)
# Ranks laid out in row-major: mesh[dp_idx, cp_idx] = dp_idx * cp_size + cp_idx
# - CP groups: consecutive ranks along dim 1, e.g., [0,1], [2,3]...
# - DP groups: striped ranks along dim 0, e.g., [0,2,4,6], [1,3,5,7]
self.mesh = init_device_mesh("cuda", mesh_shape=(self.dp_size, self.cp_size), mesh_dim_names=("dp", "cp"))

self.dp_group = self.mesh.get_group("dp")  # For FSDP gradient sync, metric reduction
self.cp_group = self.mesh.get_group("cp")  # For Ring Flash Attention, logit gathering
self.dp_mesh = self.mesh["dp"]  # For FSDP

self.dp_rank = rank // self.cp_size
self.cp_rank = rank % self.cp_size

# ...
if self.cp_size > 1:
    substitute_hf_flash_attn(self.cp_group, heads_k_stride=1)
```

这段代码先定了两件事的边界。其一是**CP组是连续rank、DP组是跨步rank**：8卡、`cp_size=2`时，CP组是`[0,1]`、`[2,3]`……，DP组是`[0,2,4,6]`、`[1,3,5,7]`；同一个batch的序列由CP组内两个rank切分，不同batch沿DP组并行。其二是**FSDP只拿到`self.dp_mesh`这一维**：`apply_fsdp2`里的`fully_shard(..., mesh=dp_mesh)`只沿DP切参数，CP维度由ring flash attention单独处理，不参与参数分片。也就是说，FSDP2只负责沿DP切分参数，CP维度由ring flash attention独立维护。

<div align="center">
  <img src="./pics/device-mesh-cp-dp.svg" alt="slime FSDP2的2D DeviceMesh切分与DP/CP通信边界示意图" width="100%">
</div>

这里也埋着后文要讨论的一个结构性疑点：CP组跨越了两个不同的DP组（rank 0属于`[0,2,4,6]`，rank 1属于`[1,3,5,7]`），而每个DP组各自持有一份完整的FSDP分片模型；CP组内两个rank上的同号参数分片是两份副本，actor里却没有跨CP组的梯度归约。先把结构记住，第7节再展开。

### 2.2 包装粒度与初始化：按DecoderLayer切，再包顶层

`apply_fsdp2`（[actor.py:1016-1057](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L1016-L1057)）没有手工列层，而是读HuggingFace模型的`_no_split_modules`：

```python
# slime/backends/fsdp_utils/actor.py:1029-1056
offload_policy = CPUOffloadPolicy() if cpu_offload else None

layer_cls_to_wrap = model._no_split_modules
assert len(layer_cls_to_wrap) > 0 and layer_cls_to_wrap[0] is not None

modules = [
    module
    for name, module in model.named_modules()
    if module.__class__.__name__ in layer_cls_to_wrap
    or (isinstance(module, torch.nn.Embedding) and not model.config.tie_word_embeddings)
]

fsdp_kwargs = {
    "mp_policy": MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
    ),
    "offload_policy": offload_policy,
    "mesh": mesh,
}

for module in modules:
    fully_shard(module, **fsdp_kwargs)
fully_shard(model, **fsdp_kwargs)
return model
```

这段代码决定了三件事。第一，**分片粒度是"每个DecoderLayer一个FSDP组"**：`_no_split_modules`通常包含`Qwen3DecoderLayer`/`LlamaDecoderLayer`一类名字，`named_modules()`按类名匹配，把每一层都包一次；非tied的Embedding也被单独包，最后再把顶层模型包一次。这样forward/backward时all-gather和release的粒度和layer对齐，而不是整个模型一次性物化。第二，**混合精度策略只有两个旋钮**：`param_dtype=torch.bfloat16`管all-gather后用于计算的完整参数，`reduce_dtype=torch.float32`管梯度归约；`offload_policy`由`cpu_offload`开关决定是否带上`CPUOffloadPolicy`。第三，**顶层包装不是多余的**：lm_head或tied embedding这类不在`_no_split_modules`里的参数会落在顶层FSDP组里；这也是后文估算峰值显存时不能简单把"unsharded参数=整个模型BF16"当作峰值的理由。

加载流程与包装顺序紧密绑在一起。`init`先在`init_empty_weights`（非rank 0）或CPU（rank 0）上下文里用`AutoModelForCausalLM.from_pretrained`建出模型并取`full_state`，再`apply_fsdp2`，最后`_fsdp2_load_full_state_dict`（[actor.py:236-273](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L236-L273)）把权重灌进分片模型：rank 0把模型搬到CUDA，其他rank用`to_empty`分配空张量，然后调用`set_model_state_dict(model, full_state, options=StateDictOptions(full_state_dict=True, cpu_offload=..., broadcast_from_rank0=True))`；`set_model_state_dict`不会广播buffer，所以代码还手动对`named_buffers()`做了一次`dist.broadcast`。如果开了`fsdp_cpu_offload`，再把模型整体移到CPU，但buffer又被移回CUDA；这个细节说明FSDP2的`CPUOffloadPolicy`管的是参数和梯度，buffer的设备位置需要自行兜底。

ref model走同一套包装，但强制`cpu_offload=True`（[actor.py:768-809](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L768-L809)）。代码注释给的理由是"It is faster than model.cpu()"：ref模型只在算KL/logprob时用一次，FSDP2的`CPUOffloadPolicy`会按层按需加载，避免把整个模型一次性搬入GPU再搬走。

## 3. Packing与CP：把变长轨迹压成一条token流

初始化只做一次，真正每个rollout都要付的代价从数据面开始。`_packed_data`（[actor.py:378-445](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L378-L445)）先算出这一步要切几个micro-batch：动态batch路径对每个本地batch用`get_minimum_num_micro_batch_size`做first-fit装箱，然后对micro-batch数做一次`all_reduce(MAX, group=dp_group)`，保证所有DP rank在同一训练步里的micro-batch数一致（否则FSDP的reduce-scatter和loss缩放会错位）；CP下容量按`max_tokens_per_gpu * cp_size`算，因为一个CP组共享同一批序列，整组能容纳的token数是单卡上限的`cp_size`倍。随后`pack_sequences`按`num_packs=mbs_size`把这些序列用Karmarkar-Karp均衡地分成若干pack，每个pack是一条连续token流。

```python
# slime/backends/fsdp_utils/data_packing.py:71-83
for i in indices:
    seq_tokens = tokens[i]
    seq_mask = loss_masks[i]
    seq_positionids = list(range(len(seq_tokens)))

    flat_tokens.extend(seq_tokens)
    flat_positionids.extend(seq_positionids)
    flat_masks.extend(seq_mask)
    flat_advantages.extend(advantages[i])
    flat_returns.extend(returns[i])
    if rollout_log_probs:
        flat_rollout_log_probs.extend(rollout_log_probs[i])
    cu_seqlens.append(cu_seqlens[-1] + len(seq_tokens))
```

这段循环每拼接一条序列就做三件事：把`position_ids`重置为`0..len-1`（[data_packing.py:74](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/data_packing.py#L74)），把`cu_seqlens`累加，并把response-only的`loss_masks`、`advantages`、`returns`串起来。位置重置是RoPE语义的要求：拼接后第2条序列的第一个token如果沿用全局位置，它在RoPE里会被当成"长序列中间的位置"，与推理时从0开始的位置分布不一致；而`cu_seqlens`是给attention划边界的，和位置编码是两件不同的事。这里也决定了unpack时为什么不同字段用不同切片方式：`tokens`按`cu_seqlens`切，`loss_masks`/`advantages`按`response_lengths`的累加和切，`cur_log_probs`则要同时考虑两者。

Karmarkar-Karp的输入是序列长度列表与`k_partitions=num_packs`，`equal_size=False`；`get_seqlen_balanced_partitions`在`slime/utils/seqlen_balancing.py`里实现（[seqlen_balancing.py:146-177](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/utils/seqlen_balancing.py#L146-L177)）。它通过断言保证每个partition非空并覆盖全部序列；`_packed_data`在调用前已经算过`mbs_size`，所以KK是在"micro-batch数量已由first-fit和DP最大值确定"的前提下，再把本地序列均衡地塞进这些pack里。注意这里并不会产生空pack：每个rank都要把自己的`local_batch_size`条序列分成`mbs_size`个非空pack，被MAX拉高pack数的rank只是每个pack里的序列更少。

### 3.1 序列边界如何到达attention：CP显式传，非CP靠position ids

`_get_model_inputs_args`（[actor.py:811-831](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L811-L831)）是数据面与模型面的交界：

```python
# slime/backends/fsdp_utils/actor.py:811-831
def _get_model_inputs_args(self, packed_sequence: dict) -> dict:
    input_ids = packed_sequence["tokens"].unsqueeze(0)
    position_ids = packed_sequence["position_ids"].unsqueeze(0)
    if self.cp_size > 1:
        packed_sequence = pad_packed_sequence_with_cp(packed_sequence, self.cp_size)
        if not packed_sequence["cu_seqlens"].is_cuda:
            packed_sequence["cu_seqlens"] = packed_sequence["cu_seqlens"].cuda()
        cu_seqlens = packed_sequence["cu_seqlens"]
        update_ring_flash_attn_params(cu_seqlens, self.cp_group)

        input_ids = torch.chunk(packed_sequence["tokens"].unsqueeze(0), self.cp_size, dim=1)[self.cp_rank]
        position_ids = torch.chunk(packed_sequence["position_ids"].unsqueeze(0), self.cp_size, dim=1)[self.cp_rank]

    model_args = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "attention_mask": None,
    }
    return model_args
```

这段代码有两个容易忽略的细节。第一，**`cu_seqlens`只在`cp_size > 1`时显式传给ring-flash-attn**：它作为全局模块状态交给`update_ring_flash_attn_params`，同时`input_ids`/`position_ids`按`cp_size`均匀切成`cp_rank`的本地块；非CP路径只把重置后的`position_ids`和`attention_mask=None`交给模型，`cu_seqlens`并不会出现在`model_args`里。也就是说，纯DP下序列边界依赖所用transformers的FlashAttention从归零重置的`position_ids`推断packed序列（本地transformers 5.3提供`_is_packed_sequence`/`_prepare_from_posids`完成这一步，slime仓库本身未锁定transformers版本）。这属于"代码只保证输入约定、语义依赖外部库"的边界。

第二，**CP padding只补在末尾，且对所有字段一视同仁**。`pad_packed_sequence_with_cp`（[data_packing.py:165-185](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/data_packing.py#L165-L185)）：

```python
# slime/backends/fsdp_utils/data_packing.py:175-185
seq_length = len(packed_sequence["tokens"])
remainder = seq_length % cp_size
pad_length = (cp_size - remainder) % cp_size

if pad_length > 0:
    packed_sequence["tokens"] = F.pad(packed_sequence["tokens"], (0, pad_length), value=0)
    packed_sequence["position_ids"] = F.pad(packed_sequence["position_ids"], (0, pad_length), value=0)
    packed_sequence["loss_masks"] = F.pad(packed_sequence["loss_masks"], (0, pad_length), value=0)
    packed_sequence["cu_seqlens"][-1] += pad_length
return packed_sequence
```

补到`cp_size`倍数后，`cu_seqlens[-1]`被加上`pad_length`，等价于把padding算进最后一条序列。以3条长度`[5,5,3]`的序列拼成13个token、`cp_size=4`为例，需要补3个0变成16，切成4块后最后一块是`[tokens[12], pad, pad, pad]`；`cu_seqlens`从`[0,5,10,13]`变成`[0,5,10,16]`。这解释了为什么padding只让最后一个CP rank多算几个token，而不是每个rank都摊到padding。按公式padding不超过`cp_size-1`个token；3/13≈23%只是这一组短序列示例的比例。

### 3.2 CP下的logprob聚合与unpack：一次all-gather与一处潜在错位

CP下每个rank只有本地chunk的logits，但loss要的是整条序列的per-token logprob。`get_logprob_and_entropy_with_cp`（[actor.py:888-977](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L888-L977)）没有gather logits，而是把本地算好的`local_log_probs`和`entropy`堆成`[2, chunk_size]`，在`cp_group`上做一次可微的`all_gather`：

```python
# slime/backends/fsdp_utils/actor.py:958-975
# Merge with a single all_gather: stack as [2, chunk_size]
stacked_local = torch.stack([local_log_probs, entropy], dim=0)
gathered_stacked = torch.distributed.nn.functional.all_gather(stacked_local, group=cp_group)

# Concatenate by effective length (non-last rank=chunk_size, last rank=chunk_size-1)
lp_parts, ent_parts = [], []
for r in range(cp_size):
    eff_len = chunk_size if r < cp_size - 1 else max(0, chunk_size - 1)
    if eff_len > 0:
        lp_parts.append(gathered_stacked[r][0][:eff_len])
        ent_parts.append(gathered_stacked[r][1][:eff_len])

log_probs = torch.cat(lp_parts, dim=0) if lp_parts else local_log_probs.new_zeros((0,))
entropy_result = torch.cat(ent_parts, dim=0) if ent_parts else entropy.new_zeros((0,))

# Truncate to global effective length T-1 (packed tokens length is T)
log_probs = log_probs[: len(target_tokens) - 1]
entropy_result = entropy_result[: len(target_tokens) - 1]
```

这段代码的账很好算：每个rank传的是`chunk_size`个logprob加`chunk_size`个entropy，不是`chunk_size × vocab_size`的logits；调用处已通过`.float()`把logits转成FP32（[actor.py:352](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L352)、[564](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L564)），对vocab 15万的模型来说，单token的FP32 logits占600KB，而FP32的`[logprob, entropy]`只需8B，通信量差出7.5万倍（即便logits按BF16算也是3.75万倍），因此"只传logprob与entropy"是CP能否省显存和带宽的关键。跨块边界处理也集中在非末尾与末尾rank的差异上（[actor.py:925-938](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L925-L938)）：非末尾rank（`cp_rank < cp_size - 1`）需要从全局`target_tokens`切出`chunk_size + 1`个token，因为本地chunk最后一个token对应的预测目标位于下一个rank；末尾rank（`cp_rank == cp_size - 1`）后面没有下一个rank，直接丢弃最后一个位置（`logits[:-1, :]`）并读取自己的`model_input_ids.squeeze(0)`，随后把`local_log_probs`和`entropy`各补一个0对齐到`chunk_size`，拼接时按有效长度`chunk_size - 1`截取，最后整体截断到`len(target_tokens) - 1`。`torch.distributed.nn.functional.all_gather`本身可微，backward时会沿CP组把每个rank本地logprob的梯度reduce-scatter回来，这是训练时CP能正常反传的基础。

但unpack这一侧并不完全对称。`unpack_sequences`（[data_packing.py:115-162](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/data_packing.py#L115-L162)）用"tokens末尾连续0的个数"检测`pad_length`，然后对`log_probs`/`ref_log_probs`/`cur_log_probs`/`entropy`统一这么切：

```python
# slime/backends/fsdp_utils/data_packing.py:139-143
if key in ["log_probs", "ref_log_probs", "cur_log_probs", "entropy"]:
    # These are computed from logits[:-1] so they have length seq_len-1
    instance[key] = value[
        end_idx - 1 - response_lengths[i] - pad_length : end_idx - 1 - pad_length
    ]
```

对最后一条序列，减`pad_length`是对的：它的有效token结束于`end_idx - pad_length`，最后一个有效token的logprob在`end_idx - pad_length - 1`。但对前面的序列，padding并不在它们后面，`end_idx`本身就是有效边界；再减`pad_length`会让切片整体前移。拿前面的`[5,5,3]`、`cp_size=4`、`pad_length=3`、`response_lengths=[2,2,2]`为例（`cur_log_probs`长度应为15）：seq0（token索引`0..4`）的切片变成`[5-1-2-3 : 5-1-3] = [-1:1]`，在Python里会得到空切片；seq1（token索引`5..9`，最后两个response token为索引`8, 9`，对应的logprob按语义应为`[7:9]`）被切成了`[4:6]`；只有最后一条seq2的`[10:12]`对齐。这说明**CP padding路径对"一个pack里有多个序列"的unpack是不成立的**。该切片复算脚本位于`codes/check_cp_pack_slice.py`（纯CPU复现）；如果实际配置仅将CP用于单条超长序列（一个pack只有一条序列，且它必然是最后一条），则不会触发此分支。此外，以token id 0检测padding隐含"有效token不含0"的前提，若词表中0是合法token，pad检测会误判。

<div align="center">
  <img src="./pics/cp-pack-slice-layout.svg" alt="CP下packing、padding、logprob聚合与unpack切片错位示例图" width="100%">
</div>

CP的状态维护还有一半在`ring_flash_attn`的全局状态里：`substitute_hf_flash_attn(self.cp_group, heads_k_stride=1)`在初始化时把HuggingFace的attention替换成ring版本，之后每次forward前`update_ring_flash_attn_params(cu_seqlens, self.cp_group)`把当前batch的`cu_seqlens`写进库的全局状态。ring attention每层只传K/V、不传Q，Attention输出仍保持CP切分，后面的MLP、LayerNorm、residual都在本地chunk上做，直到算logprob时才在`cp_group`内all-gather。这意味着actor里没有"把激活gather回DP"的步骤：DP维度和CP维度是正交的，CP的all-gather只发生在logprob/entropy这一层。代价是每个attention层都要按CP环传K/V，共`cp_size-1`轮；具体通信量取决于层数、hidden size、head数和seq_len，源码本身没有做通信统计。

## 4. 一次训练步的精度、梯度与optimizer状态

数据面准备好之后，`_train_step`（[actor.py:561-747](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L561-L747)）做的是：`_get_model_inputs_args`→forward→`get_logprob_and_entropy_with_cp`→`unpack_sequences`→按GRPO/GSPO拼response-only张量→PPO clip、可选的OPSM/TIS/KL、entropy→`sum_of_sample_mean`→按梯度累积缩放loss→backward。这里挑三个和FSDP2状态直接相关的点。

**第一，loss按"DP×global batch"缩放，梯度累积点由`grad_accum`控制。** [actor.py:703-718](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L703-L718)：

```python
# slime/backends/fsdp_utils/actor.py:703-718
# Scale loss for gradient accumulation
loss = loss * self.dp_size / self.args.global_batch_size
loss.backward()

# Accumulate reported metrics (store tensors for later mean)
for k, v in reported.items():
    reported_accum.setdefault(k, []).append(v)

if (mbs_id + 1) in grad_accum:
    grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.clip_grad)
    grad_norm = float(grad_norm)

    self.optimizer.step()
    self.optimizer.zero_grad(set_to_none=True)
```

每个micro-batch的loss乘以`dp_size/global_batch_size`，这样同一训练步内累加多个micro-batch的梯度后，量级与"整批样本做一次平均"对齐；`grad_accum`是各训练步micro-batch数的前缀和，只有走到累积边界才clip并step。`zero_grad(set_to_none=True)`把梯度置空而不是清零，下一次backward会重新分配；这影响sleep时到底有没有梯度需要搬（optimizer step之后梯度已经被置空，除非在step前就sleep，而train流程不是这样）。`clip_grad_norm_`直接作用在作为DTensor的`self.model.parameters()`上，随后通过`float(grad_norm)`转成标量；源码只保留了这一行调用和注释"grad_norm used to be of DTensor"。

**第二，梯度累积在分片梯度上逐步完成，而非先在BF16累积局部梯度再统一转FP32归约。** `MixedPrecisionPolicy`设置为`param_dtype=torch.bfloat16, reduce_dtype=torch.float32`，forward/backward计算用的是all-gather后的BF16参数；slime没有关闭每步梯度同步，因此每次`loss.backward()`都会触发FSDP2的post-backward，梯度以`reduce_dtype=float32`做reduce-scatter，再cast回参数原始dtype（`orig_dtype`）并累加到`sharded_param.grad`，下一个micro-batch的backward继续往同一份分片梯度上累加。当模型以FP32加载时（下文细说），**多次backward之间累积的是FP32分片梯度**，不是BF16局部梯度；这点会直接影响对梯度累积数值误差的判断（上述行为核对自本地PyTorch 2.10 FSDP2实现，slime仓库未锁PyTorch小版本，实际部署需按所用PyTorch版本复核）。

**第三，分片参数与optimizer state的精度取决于加载dtype，而不是`MixedPrecisionPolicy`的`param_dtype`。** `MixedPrecisionPolicy`只决定all-gather后的计算精度和归约精度，分片参数保持模型原始dtype；`FSDPTrainRayActor.init`用`AutoModelForCausalLM.from_pretrained`加载时没有显式传`torch_dtype`（[actor.py:85-89](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L85-L89)），因此分片参数与AdamW两个状态均为FP32的前提是加载dtype为FP32。如果transformers或checkpoint config把模型加载成bf16，分片参数和AdamW状态会跟着变成bf16，下面的显存估算口径也随之减半。源码没有对加载dtype做断言，读代码时应把这一点记作显式前提。

按"FP32分片参数"口径估算，7B模型、DP=4、无offload时，每个GPU上的持久状态为：FP32分片参数`7B × 4B / 4 = 7GB`，FP32分片梯度同7GB，AdamW的`exp_avg`+`exp_avg_sq`共`7B × 8B / 4 = 14GB`，三者合计约28GB/GPU，之外还要叠加activations。这里不能把整个模型的BF16副本（14GB）直接加作临时峰值：`apply_fsdp2`按层包装、顶层再包一次，unshard峰值由最大的FSDP组（单个DecoderLayer或顶层`lm_head`等）决定，而不是把整模型一次性物化。

精度之外，`_train_step`里还有两段与算法状态相关但和FSDP2无直接耦合的逻辑：TIS用`old_log_probs - rollout_log_probs`的指数做重要性加权并clip，`sum_of_sample_mean`把per-token loss按每个样本的response长度切段后除以各自mask的和（[actor.py:980-997](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L980-L997)），保证不同长度的response在loss里权重一致。true on-policy模式还会用`enable_batch_invariant_mode(enable_bmm=False)`和`allow_compile=False`避免SGLang与训练端在RoPE bmm和`torch.compile`上的数值差异，并在CI里断言训练日志的`log_probs`等于`rollout_log_probs`（[actor.py:503-508](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L503-L508)）。这些是"让训推两个引擎的数值对齐"的状态，不属于FSDP2的职责；它们和FSDP2唯一的关系是：FSDP2决定了训练端计算精度，任何一处精度不一致都会破坏true on-policy的等式。

### 4.1 sleep/wake：什么时候把模型和optimizer搬下GPU

`FSDPTrainRayActor`的`offload_train`走的是手动全量搬运（[actor.py:275-298](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L275-L298)）：

```python
# slime/backends/fsdp_utils/actor.py:275-298
@timer
def sleep(self) -> None:
    if not self.args.offload_train:
        return
    print_memory("before offload model")
    self.model.cpu()
    move_torch_optimizer(self.optimizer, "cpu")
    clear_memory()
    dist.barrier(group=get_gloo_group())
    print_memory("after offload model")

@timer
def wake_up(self) -> None:
    if not self.args.offload_train:
        return
    self.model.cuda()
    move_torch_optimizer(self.optimizer, "cuda")
    dist.barrier(group=get_gloo_group())
    print_memory("after wake_up model")
```

`model.cpu()`把DTensor参数（仍是Sharded、仍是DTensor，只是device变成CPU）搬到内存；`move_torch_optimizer`（[actor.py:1000-1013](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L1000-L1013)）遍历`optimizer.state[param]`里所有Tensor，用`value.to(device, non_blocking=True)`搬到目标设备，最后`torch.cuda.synchronize()`；`clear_memory()`清缓存；gloo barrier确保所有rank都搬完再进入下一阶段。`wake_up`是对称操作。因为`tensor.to()`对已在目标设备的Tensor是no-op，重复调用是幂等的；但源码没有显式调用`pin_memory()`，因此`non_blocking=True`能否与计算重叠取决于实际内存固定情况和allocator行为。

`offload_train`和`fsdp_cpu_offload`是两种不同的offload策略，**不能同时开**：`init`里如果两者都为True，会把`offload_train`强制设为False（[actor.py:59-62](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L59-L62)），因为`fsdp_cpu_offload`通过`CPUOffloadPolicy`让参数/梯度逐层offload、optimizer step也在CPU上跑，比手动整模型搬运更激进。`offload_train`由主循环驱动：`train.py`里`offload_train`调用`actor_model.offload()`，而`slime/utils/arguments.py`在`--colocate`下默认把`offload_train`和`offload_rollout`都设为True（[arguments.py:1458-1476](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/utils/arguments.py#L1458-L1476)）。因此**colocate模式下每个rollout都会执行一次`wake_up→train→sleep→update_weights`**，并非只在初始化时sleep一次：

```python
# train.py:92-94
offload_train()
onload_rollout()
actor_model.update_weights()
```

`offload_train()`在`args.offload_train`为真时走`actor_model.offload()`→`sleep()`；下一次训练进入`train()`时再`wake_up()`。这意味着optimizer state在每个rollout都会往返于CPU与GPU之间。按7B、DP=4、FP32参数+AdamW估算，每GPU约21GB（参数7GB+optimizer 14GB）在每次sleep/wake中往返；按PCIe 4.0 x16理论带宽27.2GB/s折算，单向约0.8秒、往返约1.6秒（纯带宽下界，实际还包含内存分配、同步与大量小张量传输）。这个代价正是colocate模式用GPU时间复用换来的。

Ref model的显存策略又不同：它总是`CPUOffloadPolicy`；如果actor本身没开`fsdp_cpu_offload`，`_compute_log_prob("ref")`会在算ref之前手动`self.model.cpu()`、`empty_cache()`、barrier，算完再把actor `cuda()`回来（[actor.py:332-376](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L332-L376)）。这解释了为什么"ref model使用FSDP2原生`CPUOffloadPolicy`"和"actor手动换出"可以共存：前者实现ref的逐层加载，后者保证actor与ref不会同时整模型驻留GPU（当`fsdp_cpu_offload=True`时actor已在CPU上，跳过手动搬运）。

## 5. Checkpoint：DCP分片与"HF兼容"的距离

FSDP2的checkpoint由`checkpoint.py`管理（[checkpoint.py:18-46](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/checkpoint.py#L18-L46)、[163-214](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/checkpoint.py#L163-L214)）。`ModelState.state_dict()`调用`get_state_dict(self.model, optimizers=[])`，`OptimizerState.state_dict()`调用`get_state_dict(self.model, optimizers=self.optimizer)`，然后`dcp.save`分别写到`iter_XXXXXXX/model`和`iter_XXXXXXX/optimizer`；`rng.pt`、`meta.json`和`latest_checkpointed_iteration.txt`由rank 0写。注意代码没有传`StateDictOptions`，因此**`get_state_dict`采用默认`full_state_dict=False`**，保存的是DTensor分片状态的DCP格式，而不是把所有参数gather成完整tensor的HF风格state_dict（在PyTorch 2.10中`StateDictOptions()`默认`full_state_dict=False, cpu_offload=False, broadcast_from_rank0=False`）；这也符合DCP的常规用法：每个rank写自己的分片，加载时按当前mesh重新切分。

```python
# slime/backends/fsdp_utils/checkpoint.py:183-192
# Save model weights
model_state = ModelState(actor.model)
state_dict = {"model_state": model_state}
dcp.save(state_dict, checkpoint_id=str(model_dir))

# Save optimizer state
if hasattr(actor, "optimizer") and actor.optimizer is not None:
    optimizer_state = OptimizerState(actor.model, actor.optimizer)
    optim_state_dict = {"optim_state": optimizer_state}
    dcp.save(optim_state_dict, checkpoint_id=str(optimizer_dir))
```

保存端把模型和optimizer分目录，加载端`load`（[checkpoint.py:65-132](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/checkpoint.py#L65-L132)）支持只加载模型、跳过optimizer（`no_load_optim`）、跳过RNG（`no_load_rng`）和用`ckpt_step`指定步数；`finalize_load`恢复RNG、`global_step`、`micro_step`和`start_rollout_id`。加载模型权重不经过DCP的路径则是初始化时的HF直接加载：`AutoModelForCausalLM.from_pretrained`→`apply_fsdp2`→`_fsdp2_load_full_state_dict`，这利用了FSDP2参数名和HF state_dict key一致的特点，和Checkpoint的DCP格式是两条不同的读写路径。

因此，DTensor保留HF的key与shape使初始化可直接加载HF权重，但**默认保存出来的DCP分片并不能直接当作HF单文件模型读取**，要导出HF格式需要另走`full_state_dict=True`或转换工具。在`a1057307`的`tools/`目录下尚未提供FSDP→HF转换脚本（当时的`convert_to_hf.py`面向Megatron）；这也是为什么FSDP后端的权重回传另走一条`update_weight_utils`的实时转换路径，而不是靠checkpoint。

## 6. Colocate与权重回传：训练结束后的第二条数据面

FSDP2训练完模型后，参数仍是DTensor分片，推理引擎SGLang却需要完整权重。`train.py`的编排把这一步放在训练与休眠之后（[train.py:61-99](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/train.py#L61-L99)），`rollout_manager.offload()`调用SGLang引擎的`release_memory_occupation`（[rollout.py:129-133](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/ray/rollout.py#L129-L133)），完整生命周期如下：

<div align="center">
  <img src="./pics/rlhf-step-lifecycle.svg" alt="Colocate模式下单次RLHF Rollout各组件的状态所有权与GPU/CPU生命周期图" width="100%">
</div>

注意这里的顺序：`offload_train()`在`update_weights()`之前执行；也就是说**权重回传发生时，训练模型通常已经在CPU上**。FSDP的`update_weights`没有像Megatron那样先`wake_up()`，它靠`UpdateWeight.update_weights`里的`param = param.cuda()`把每个bucket的参数临时搬到GPU，再gather并发送。这样才能在colocate模式下让SGLang先恢复、训练模型留在CPU，避免两份完整模型同时占GPU。

抽象基类`UpdateWeight.update_weights`（[update_weight_utils.py:45-74](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/update_weight_utils.py#L45-L74)）做了三件事：按`update_weight_buffer_size`把`model.state_dict()`的参数分桶、把每个参数搬到GPU并用`DTensor.redistribute([Replicate()]*ndim, async_op=True)`异步all-gather成完整张量、等通信完成后调子类`update_bucket_weights`：

```python
# slime/backends/fsdp_utils/update_weight_utils.py:45-74
def update_weights(self) -> None:
    bucket = []
    bucket_size = 0
    for name, param in self.model.state_dict().items():
        param_size = param.numel() * param.element_size()
        if bucket and bucket_size + param_size >= self.args.update_weight_buffer_size:
            self.wait_and_update_bucket_weights(bucket)
            del bucket
            bucket = []
            bucket_size = 0

        param = param.cuda()
        if isinstance(param, DTensor):
            # async version of param.full_tensor
            param = param.redistribute(
                placements=[Replicate()] * param.device_mesh.ndim,
                async_op=True,
            ).to_local()
        bucket.append((name, param))
        bucket_size += param_size
    if bucket:
        self.wait_and_update_bucket_weights(bucket)
```

这段代码解释了回传的成本构成。第一，**每个参数都要从Shard(0) redistribute成Replicate**，通信量是一个完整参数（不只是本rank分片）；第二，**bucket把峰值显存限制在`update_weight_buffer_size`附近**，否则所有完整参数同时物化会把GPU撑爆；第三，`state_dict()`里的DTensor dtype是参数原始dtype，所以回传体积是`numel × element_size`，如果模型按FP32加载，回传的是FP32完整权重，不是BF16；第四，`async_op=True`只重叠**同一个bucket内**各个参数的all-gather，循环在装满当前bucket后会同步执行`wait_and_update_bucket_weights(bucket)`（先`wait()`再发送），待当前bucket发完才开始搬运并gather下一桶的第一个参数，因此并不是跨bucket异步流水线。

具体传输有两种实现，对应两种部署：

| 维度 | `UpdateWeightFromTensor`（colocate） | `UpdateWeightFromDistributed`（disaggregated） |
| --- | --- | --- |
| 选择条件 | `self.args.colocate`为真 | 非colocate |
| 通信组 | 按每个SGLang引擎占用的GPU rank范围建Gloo子组 | rank 0与所有推理GPU建临时NCCL组，world_size=`rollout_num_gpus+1` |
| 传输方式 | 按dtype分组的`FlattenedTensorBucket`→`MultiprocessingSerializer`→`gather_object`到引擎源rank→RPC `update_weights_from_tensor` | 先发元数据RPC，再逐参数`dist.broadcast`到引擎，最后flush cache |
| 源rank | 每个引擎GPU范围的起始rank | 训练rank 0 |
| 额外要求 | 训练与推理GPU编号对应；`rollout_num_gpus_per_engine`能整除 | 需要能建NCCL组；rank 0作为广播源 |

colocate分支的`connect_rollout_engines`（[update_weight_utils.py:89-115](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/update_weight_utils.py#L89-L115)）按引擎的GPU范围建Gloo组并记录`tp_rank = dist.get_rank() - start_rank`；`update_bucket_weights`（[117-171](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/update_weight_utils.py#L117-L171)）按dtype把参数分组、用`FlattenedTensorBucket`扁平化、序列化后`gather_object`到该组的源rank，再由源rank调用`_ipc_engine.update_weights_from_tensor`和`flush_cache`。这里每个引擎只收到自己TP组内各训练rank传去的完整参数分桶（bucket），SGLang再按自己的TP配置切分；训练侧的FSDP分片与推理侧的TP切分没有直接映射，全部通过"完整权重"解耦。

distributed分支（[update_weight_utils.py:174-258](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/update_weight_utils.py#L174-L258)）在rank 0上初始化NCCL组，各引擎加入的rank是`i*rollout_num_gpus_per_engine+1`，然后对每个参数`param.data.contiguous()`后异步broadcast、再等所有handle和RPC。两种路径都没有版本号协议：`weight_updater`不维护`weight_version`，依赖训练循环"一次train→一次update"的同步顺序保证推理端拿到最新权重；如果训练和推理要异步重叠，这个假设就不够了。当前slime主线Megatron路径有更完善的版本/增量同步机制，但那是另一个后端的故事。

回传路径的状态代价可以这样记：FSDP2在train时保留的是`DP`维分片；推理时需要的是完整权重；`redistribute(Replicate)`是一次全量all-gather；随后`FlattenedTensorBucket`做一次dtype分组的拷贝与序列化；最后是RPC/NCCL把数据送到推理引擎。每一步都至少让一份完整权重在某个rank上物化，所以bucket size和是否colocate决定了峰值显存；而colocate时训练模型在CPU、推理模型在GPU，还额外依赖`update_weights`里`param.cuda()`的临时搬运策略。这就是为什么同样叫"权重同步"，FSDP2后端和Megatron后端的实现不能直接复用：前者要先把DTensor分片还原，后者要从TP/PP/EP的Megatron布局转回HF布局，二者最后都落到SGLang的`update_weights_from_tensor`/`update_weights_from_distributed`。

## 7. 演进去向，以及读代码留下的两个问号

以下提交标题与diff记录了这条后端在消失前的两次收缩与最终移除：`7785e5be`（PR #1443）把FSDP的`context_parallel_size`、`pad_packed_sequence_with_cp`、`get_logprob_and_entropy_with_cp`、2D mesh和`update_ring_flash_attn_params`全部删掉（`actor.py`、`arguments.py`、`data_packing.py`合计+25/-171行），`_setup_device_mesh`退化成纯DP的1D mesh；`824c867b`（PR #1444）删掉TIS分支（`actor.py`+4/-43行）；最后`e4faf633`（PR #1664）一次性删除了`slime/backends/fsdp_utils/`整个目录、后来在`a1057307`之后补入的`tools/convert_fsdp_to_hf.py`、`scripts/run-qwen3-4B-fsdp.sh`、`examples/true_on_policy/`、`examples/true_on_policy_vlm/`以及4份FSDP测试（`tests/test_fsdp_import.py`、`test_qwen3_0.6B_megatron_fsdp_align.py`、`test_qwen3_4B_fsdp_true_on_policy.py`、`test_qwen3_vl_4B_fsdp.py`），`slime/ray/actor_group.py`不再有FSDP分支并默认创建`MegatronTrainRayActor`，`setup.py`里的FSDP依赖也一并移除（共51个文件、+146/-5112行）。当前`4c193f1f`的`--train-backend`只剩`megatron`，主线是Ray→Megatron→SGLang。

快照中的CP路径还存在两个结构性问题：

1. **CP组跨越DP组后，参数副本的梯度是否被同步？** `fully_shard`只拿`self.dp_mesh`（[actor.py:187-192](https://github.com/THUDM/slime/blob/a10573072f80dd8b2dc74ad2e26f57623e4774e7/slime/backends/fsdp_utils/actor.py#L187-L192)），而CP组是同一`dp_rank`下不同`cp_rank`的连续rank；在`(dp, cp)`的2D布局里，rank 0和rank 1属于不同的DP组、却持有相同的参数分片。`get_logprob_and_entropy_with_cp`只在CP组内all-gather logprob/entropy（可微，但只把梯度回传给各自chunk），`_train_step`里除指标统计外没有跨CP组的梯度all-reduce。按这个结构推导，每个CP列会用自己那部分token的梯度独立更新同一份参数分片，CP列之间可能分叉；要严格成立，需要一次跨CP的梯度求和或把FSDP分片网格扩成DP×CP。这是由2D网格布局与通信调用直接推出的静态结构风险（未在GPU上复现）。
2. **CP padding与多序列pack的unpack错位。** 第3.2节用`[5,5,3]`、`cp_size=4`的切片算例说明了`unpack_sequences`对非末尾序列会减掉全局`pad_length`；如果实际配置里CP总是单序列、或总长度恰好整除`cp_size`，这个分支不会被触发。源码没有断言保护，相关FSDP测试也已随移除提交删除。

把这两点和后来CP被单独移除放在一起看，可以感受到这条路径原本覆盖的范围很窄：FSDP2后端在slime里主要承担"快速接新架构、VLM RL、不需要TP/EP/PP"的角色，CP是在这个后端上后加的序列并行；一旦它和DP网格、packing、unpack、梯度同步之间的耦合变复杂，维护成本就会快速上升。作为一个对照，从slime派生、同样选择Megatron训练加独立推理引擎路线的vime，把更多状态边界显式拆到了`TensorBackuper`和权重迭代器里（见[rlhf/vime/readme.md](../../vime/readme.md)），两篇可以对照着看"保留一条训练后端"和"维护两条训练后端"在状态所有权上的差别。

## 8. 验证范围与阅读分工

本文的源码行号全部锁定在THUDM/slime的[`a1057307`](https://github.com/THUDM/slime/commit/a10573072f80dd8b2dc74ad2e26f57623e4774e7)（与[`9d7f34d`](https://github.com/THUDM/slime/commit/9d7f34d0ddaf2c3d8032b893147640d00d7437c8)在`slime/backends/fsdp_utils/`下无差异），演化与移除记录核对自[`7785e5be`](https://github.com/THUDM/slime/commit/7785e5bea860eba1da446dbb147cce6eccd2a963)、[`824c867b`](https://github.com/THUDM/slime/commit/824c867b03dae38983cba4c49e57c4a69387d700)、[`e4faf633`](https://github.com/THUDM/slime/commit/e4faf633095ed5a99cdb22858673b94235ea9c8c)和[`4c193f1f`](https://github.com/THUDM/slime/commit/4c193f1f37509cca70f0e88807a9305b70f63f4e)；关于FSDP2默认梯度归约路径、DCP `StateDictOptions`默认值与FlashAttention `position_ids`推断的外部库行为核对自本地PyTorch 2.10与transformers 5.3环境。实验验证仅包含`codes/check_cp_pack_slice.py`的CPU切片公式复算，未在GPU上运行slime，文中涉及的GB与秒数均为按给定假设推导的量级估算。

与仓库内其他文章的分工：公开博客[rlhf/slime/fsdp/readme.md](../fsdp/readme.md)写于该后端仍在维护时期，侧重引入动机、整体设计与使用方式；[torch/fsdp2/readme.md](../../../torch/fsdp2/readme.md)是通用FSDP2原理教程；[rlhf/slime/code-walk-through/readme.md](../code-walk-through/readme.md)走读slime整体架构；若想横向了解slime如何组织异步rollout与训练，可进一步阅读[rlhf/async-rl-training-landscape/readme.md](../../async-rl-training-landscape/readme.md)。
